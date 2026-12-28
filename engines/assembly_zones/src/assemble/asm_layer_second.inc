/* asm_layer_second.inc -- (2026-12-26, vesuvius-c-a0; EXPERIMENT, off by default) the numbers looked at once more; part of asm_layer_place.inc.
 *
 * The one solve takes only a fifth of what two patches over each other say (VESUVIUS_LAYER_PLACE's s), and for good reason: a sheet that the mesher found twice, a split
 * sheet and the glued joint of two papyrus sheets (2.4 cm wide, over the whole height) hold two layers on one turn.  The price is a turn lost here and there: two layers
 * that lie a turn apart get one number, the layout lays the one on the other, the overlap rounds set it aside, and it stays a small island one turn off.
 *
 * What tells the two apart is what the solve refused on the way.  Where a turn was lost, the joins that lead the layer on past the place were refused, and they fit when
 * the place is set apart; a doubled layer just ends and leaves no such join behind.  VESUVIUS_LAYER_SECOND="x[,q[,n]]" asks for up to n (4) more rounds:
 *   - pairs over each other in one piece whose outer patch has no higher number, and their places: such pairs, and the patches of them that joins in force connect;
 *   - Q of a place: the odds of the refused joins that would fit if its outer patches went one number up, or its inner ones one down;
 *   - every such pair costs x * v^2/9.2 * Q/(Q+q) more than it was asked at (v its full log odds; q 3).  A price never falls; the numbers are solved for again, until none grows.
 * No distance and no size decides, and there is no threshold: a place without refused joins stays as it is.
 *
 * Counted on PHerc0139's 42^3 cubes against the two public numberings (64,495 such pairs): the outer patch is really further out in 24% and 6% of the pairs whose place has
 * no refused join, in 86% and 65% of those with Q over 50; the distance between the two says nothing beyond that.  In the two boxes with a key 84 to 98% of the first kind
 * are one sheet, 12% of the pairs with Q over 20. */

/* "x", "x,q" or "x,q,n": 0 < x <= 100, 0 < q <= 1000, 1 <= n <= ALA_SECOND_MOST; "0" or nothing: off.  0, or -1 (and off) for anything else */
static int ala_second_read(const char *env, AlaPlace *st)
{
    char *end = NULL; st->second = 0; st->second_half = ALA_SECOND_HALF; st->second_rounds = ALA_SECOND_ROUNDS; if (!env || !*env) return 0;
    double x = strtod(env, &end), q = ALA_SECOND_HALF; long n = ALA_SECOND_ROUNDS; if (end == env || !(x >= 0) || x > 100) return -1;
    if (*end == ',') { const char *next = end+1; q = strtod(next, &end); if (end == next || !(q > 0) || q > 1000) return -1; }
    if (*end == ',') { const char *next = end+1; n = strtol(next, &end, 10); if (end == next || n < 1 || n > ALA_SECOND_MOST) return -1; }
    if (*end) return -1;
    st->second = x; st->second_half = q; st->second_rounds = (int)n; return 0;
}

static int32_t ala_second_root(int32_t *p, int32_t x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; }
static void ala_second_tie(int32_t *p, int32_t a, int32_t b) { a = ala_second_root(p, a); b = ala_second_root(p, b); if (a < b) p[b] = a; else if (b < a) p[a] = b; }

/* The new prices s->dn of the pairs (relations links..s->m) that number[] contradicts inside one piece, the pieces being made by the joins with keep[] 1.  first[]: what the pairs
 * were asked at.  Returns how many got dearer; *seen: what there was. */
static size_t ala_second_raise(Arena_T arena, size_t nc, AlaPlaceSum *s, size_t links, const double *first, const AlaPlace *st, const int32_t *number, const uint8_t *keep, AlaSecond *seen)
{
    Arena_Mark mark = Arena_save(arena); size_t pairs = s->m-links; memset(seen, 0, sizeof *seen);
    int32_t *piece = ARENA_ALLOC(arena, (nc+1)*sizeof *piece), *place = ARENA_ALLOC(arena, (nc+1)*sizeof *place); uint8_t *role = ARENA_CALLOC(arena, nc+1, 1), *bad = ARENA_CALLOC(arena, pairs+1, 1);
    double *up = ARENA_CALLOC(arena, nc+1, sizeof *up), *down = ARENA_CALLOC(arena, nc+1, sizeof *down), *votes = ARENA_CALLOC(arena, nc+1, sizeof *votes);
    for (size_t c = 0; c < nc; c++) piece[c] = place[c] = (int32_t)c;
    for (size_t e = 0; e < links; e++) {   /* pieces; and for every patch the odds of the refused joins that fit when it goes one number up or down */
        int32_t a = s->a[e], b = s->b[e], off = number[b]-number[a]-ala_place_target(s, e, st->turn); if (keep[e] == 1) ala_second_tie(piece, a, b);
        if (off == 1) { up[a] += s->up[e]; down[b] += s->up[e]; } else if (off == -1) { down[a] += s->up[e]; up[b] += s->up[e]; }
    }
    for (size_t e = links; e < s->m; e++) {
        int32_t a = s->a[e], b = s->b[e]; if (!s->step[e] || number[b]-number[a] >= ala_place_target(s, e, st->turn) || ala_second_root(piece, a) != ala_second_root(piece, b)) continue;
        bad[e-links] = 1; role[a] |= 1; role[b] |= 2; ala_second_tie(place, a, b); seen->pairs++;   /* a lies inside, b outside */
    }
    for (size_t e = 0; e < links; e++) if (keep[e] == 1 && role[s->a[e]] && role[s->b[e]]) ala_second_tie(place, s->a[e], s->b[e]);
    for (size_t c = 0; c < nc; c++) if (role[c]) { int32_t p = ala_second_root(place, (int32_t)c); votes[p] += (role[c] & 2 ? up[c] : 0)+(role[c] & 1 ? down[c] : 0); seen->places += p == (int32_t)c; }
    for (size_t e = links; e < s->m; e++) if (bad[e-links]) {
        double q = votes[ala_second_root(place, s->a[e])], v = first[e-links]/st->stack, price = first[e-links]+st->second*v*v/ALA_SECOND_TOP*q/(q+st->second_half);
        if (price > s->dn[e]+ALA_SECOND_LEAST) { s->dn[e] = price; seen->dearer++; }
    }
    Arena_restore(arena, mark); return seen->dearer;
}

/* patches whose number changed: the numbers are only good up to one constant, so against the change that most patches made */
static size_t ala_second_moved(Arena_T arena, size_t nc, const int32_t *was, const int32_t *is)
{
    int64_t lo = INT64_MAX, hi = INT64_MIN; if (!nc) return 0;
    for (size_t c = 0; c < nc; c++) { int64_t d = (int64_t)is[c]-was[c]; if (d < lo) lo = d; if (d > hi) hi = d; }
    if (hi-lo >= (int64_t)1 << 20) return nc;
    Arena_Mark mark = Arena_save(arena); size_t *many = ARENA_CALLOC(arena, (size_t)(hi-lo)+1, sizeof *many), most = 0;
    for (size_t c = 0; c < nc; c++) { size_t k = ++many[(int64_t)is[c]-was[c]-lo]; if (k > most) most = k; }
    Arena_restore(arena, mark); return nc-most;
}

/* The rounds after the first solve: number[] and keep[] as ala_place_numbers left them, and leaves them.  0, or -1 when a solver failed. */
static int ala_second_rounds(Arena_T arena, size_t nc, const AlaPlaceSum *s, size_t links, const double *size, AlaPlace *st, int32_t *number, uint8_t *keep)
{
    Arena_Mark mark = Arena_save(arena); AlaPlaceSum t = *s; int rc = 0; int32_t *next = ARENA_ALLOC(arena, (nc+1)*sizeof *next); st->second_done = 0;
    t.dn = ARENA_ALLOC(arena, (s->m+1)*sizeof *t.dn); memcpy(t.dn, s->dn, s->m*sizeof *t.dn);
    for (int k = 0; k < st->second_rounds && k < ALA_SECOND_MOST && !rc; k++) {
        AlaSecond *r = st->second_at+k; size_t dearer = ala_second_raise(arena, nc, &t, links, s->dn+links, st, number, keep, r); st->second_done = k+1; if (!dearer) break;
        rc = ala_place_numbers(arena, nc, &t, links, size, st, st->turn, next, keep);
        if (!rc) { r->moved = ala_second_moved(arena, nc, number, next); memcpy(number, next, nc*sizeof *number); for (size_t e = 0; e < links; e++) r->refused += keep[e] != 1; }
    }
    Arena_restore(arena, mark); return rc;
}

/* a round in words */
static void ala_second_tell(const char *who, const AlaPlace *st, int k)
{
    const AlaSecond *r = st->second_at+k;
    fprintf(stderr, "%s numbers looked at again (VESUVIUS_LAYER_SECOND=%g,%g,%d), round %d: %zu pairs over each other have one number or the wrong order in one piece, at %zu places; %zu of them cost more now%s",
        who, st->second, st->second_half, st->second_rounds, k+1, r->pairs, r->places, r->dearer, r->dearer ? "" : ", so the numbers stay\n");
    if (r->dearer) fprintf(stderr, "; %zu patches got another number, %zu joins are not in force\n", r->moved, r->refused);
}
