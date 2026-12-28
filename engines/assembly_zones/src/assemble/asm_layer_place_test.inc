/* asm_layer_place_test.inc -- (2026-12-25, vesuvius-c-a0) the unit tests of asm_layer_place.inc. */

/* Charts are single points on circles around an axis at y = x = 0: chart c at radius rad[c] and angle deg[c], its normal outward
 * (inward where flip[c]).  A join has its witness at the two points, a layer pair one hit. */
typedef struct AlaPlaceTest { AlaRegroupTest t; AlaAxis ax; double z[2], y[2], x[2]; } AlaPlaceTest;
static void ala_place_make(Arena_T arena, AlaPlaceTest *q, int nc, int nr, int nl, const double *rad, const double *deg, const uint8_t *flip)
{
    ala_regroup_make(arena, &q->t, nc, nr, nl); AsmRun *run = &q->t.run; memset(run->corr, 0, run->n_corr*sizeof *run->corr);
    run->layer_hits = ARENA_CALLOC(arena, nl ? (size_t)nl : 1, sizeof *run->layer_hits); run->n_layer_hits = (size_t)nl;
    q->z[0] = 0; q->z[1] = 100; q->y[0] = q->y[1] = q->x[0] = q->x[1] = 0; q->ax.z = q->z; q->ax.y = q->y; q->ax.x = q->x; q->ax.n = 2;
    for (int c = 0; c < nc; c++) {
        AsmChart *C = q->t.ch+c; double a = deg[c]*ALA_PI/180; C->xyz = ARENA_CALLOC(arena, 3, sizeof *C->xyz); C->nrm = ARENA_CALLOC(arena, 3, sizeof *C->nrm);
        C->faces = ARENA_CALLOC(arena, 3, sizeof *C->faces); C->nf = 1; C->xyz[0] = 50; C->xyz[1] = (float)(rad[c]*sin(a)); C->xyz[2] = (float)(rad[c]*cos(a));
        C->nrm[1] = (float)(flip[c] ? -sin(a) : sin(a)); C->nrm[2] = (float)(flip[c] ? -cos(a) : cos(a));
    }
}
/* b lies `gap` vox outward of a (inward when gap < 0), as relate would write it */
static void ala_place_over(AlaPlaceTest *q, int k, int a, int b, double gap, int order, const uint8_t *flip)
{
    AsmLayerPair *l = q->t.layer+k; AsmLayerHit *h = q->t.run.layer_hits+k; memset(l, 0, sizeof *l); memset(h, 0, sizeof *h);
    l->a = h->a = a; l->b = h->b = b; l->count = 20; l->d_median = fabs(gap); l->k = (int8_t)order; l->hit_first = k; l->hit_count = 1;
    l->side = h->side = (int8_t)((gap > 0) != (flip[a] != 0) ? 1 : -1); l->nsign = h->nsign = (int8_t)(flip[a] == flip[b] ? 1 : -1);
}

/* (2026-12-26, ZONES) pairs of patches whose places are set by hand.  number[], sum->turn and sum->height: a pair's place is the mean of its two patches' */
typedef struct AlaZoneTest { AlaPlaceSum s; int32_t *number; double *turn, *height; size_t patches; } AlaZoneTest;
static void ala_zone_make(Arena_T arena, AlaZoneTest *q, size_t pairs)
{
    ala_place_sum_make(arena, pairs, &q->s); q->patches = 0; q->number = ARENA_CALLOC(arena, 2*pairs+1, sizeof *q->number); q->turn = ARENA_CALLOC(arena, 2*pairs+1, sizeof *q->turn); q->height = ARENA_CALLOC(arena, 2*pairs+1, sizeof *q->height);
    q->s.turn = q->turn; q->s.height = q->height;
}
/* `many` pairs `apart` turns from each other whose mean place is (at, height) by the papyrus' own count; the second lies a whole turn about the axis further, so the angle must be taken in */
static void ala_zone_add(AlaZoneTest *q, int many, int apart, double at, double height, int nigh, int way)
{
    for (int k = 0; k < many; k++) {
        size_t e = q->s.m++, a = q->patches++, b = q->patches++; q->s.a[e] = (int32_t)a; q->s.b[e] = (int32_t)b; q->s.step[e] = 1; q->s.turns[e] = 1; q->s.dn[e] = 1; q->s.up[e] = 7; q->s.nigh[e] = (uint8_t)nigh;
        q->number[a] = k%5; q->number[b] = q->number[a]+apart-way; q->turn[a] = way*(at-q->number[a]+.25); q->turn[b] = way*(at-q->number[b]-.25); q->height[a] = height-10; q->height[b] = height+10;
    }
}

/* the bits of the steps that fail */
static int ala_selftest_zones(Arena_T arena)
{
    int bad = 0; AlaPlace rd; memset(&rd, 0, sizeof rd);
    static const char *const wrong[] = {"-1", "x", ".7,", "11", ".7,.4", ".7,3,.5", ".7,3,1792,-1", ".7,3,1792,1000,0", ".7,3,1792,1000,21", ".7,3,1792,1000,6,1", ".7,3,1792,1000,6,", "nan"};
    for (size_t k = 0; k < sizeof wrong/sizeof *wrong; k++) bad |= ala_zone_read(wrong[k], &rd) != -1 || rd.zone > 0;
    bad |= ala_zone_read(NULL, &rd) || rd.zone > 0 || ala_zone_read("", &rd) || ala_zone_read("0", &rd) || rd.zone > 0 || ala_zone_read(".75", &rd) || rd.zone != .75 || rd.zone_turns != ALA_ZONE_TURNS || rd.zone_height != ALA_ZONE_HEIGHT || rd.zone_lean != ALA_ZONE_LEAN || rd.zone_rounds != ALA_ZONE_ROUNDS ||
        ala_zone_read("1,4,896,250,3", &rd) || rd.zone != 1 || rd.zone_turns != 4 || rd.zone_height != 896 || rd.zone_lean != 250 || rd.zone_rounds != 3;
    {   /* what a pair is: nothing between, near enough for a price (reach 3), and 1 to 2.5 pitches with 5 rays to tell */
        AlaPlace st; memset(&st, 0, sizeof st); st.reach = 3; AsmLayerPair l; memset(&l, 0, sizeof l);
        static const double gap[7] = {.5, 1, 2.5, 2.6, 3.1, 1.5, 1.5}; static const int order[7] = {1, 1, 1, 0, 1, 2, 1}, rays[7] = {20, 5, 20, 20, 20, 20, 4}, is[7] = {1, 3, 3, 1, 0, 0, 1};
        for (int k = 0; k < 7; k++) { l.d_median = (float)(gap[k]*12); l.k = (int8_t)order[k]; l.count = rays[k]; if (ala_zone_near(&st, &l, 12) != is[k]) bad |= 2; }
        l.d_median = NAN; l.k = 1; l.count = 20; if (ala_zone_near(&st, &l, 12) || ala_zone_near(&st, &l, 0)) bad |= 2;
    }
    for (int way = -1; way < 2; way += 2) {   /* the prices: two places far apart, one with 1 second turn in 30, one with 1 in 2 */
        AlaZoneTest q; ala_zone_make(arena, &q, 1000); AlaPlace st; memset(&st, 0, sizeof st); st.stack = .2; st.turn = way; ala_zone_read(".5,3,1000,0", &st); AlaZone seen, again;
        ala_zone_add(&q, 300, 1, 10, 500, 3, way); ala_zone_add(&q, 10, 2, 10, 500, 3, way); ala_zone_add(&q, 200, 1, 40, 500, 3, way); ala_zone_add(&q, 100, 2, 40, 500, 3, way);
        const size_t odd = q.s.m; ala_zone_add(&q, 1, 1, 10, 500, 1, way); ala_zone_add(&q, 1, 0, 40, 500, 3, way); ala_zone_add(&q, 1, 5, 40, 500, 3, way); ala_zone_add(&q, 1, 1, 40, 500, 0, way); ala_zone_add(&q, 1, 1, 25, 500, 1, way);
        if (ala_zone_prices(arena, &q.s, 0, &st, q.number, &seen, NULL) || seen.one != 500 || seen.two != 110) { bad |= 4; continue; }
        const double rare = .1*log(30), often = .1*log(2), box = .1*log((500+100*8./9)/(110+100./9));
        if (fabs(q.s.up[0]-rare) > 1e-4 || fabs(q.s.up[305]-rare) > 1e-4 || fabs(q.s.up[400]-often) > 1e-4 || fabs(q.s.up[odd]-rare) > 1e-4 || fabs(q.s.up[odd+1]-often) > 1e-4 || fabs(q.s.up[odd+2]-often) > 1e-4 || q.s.up[odd+3] != 7) bad |= 8;
        if (fabs(q.s.up[odd+4]-box) > 1e-9 || fabs(seen.most-rare) > 1e-4 || fabs(seen.least-often) > 1e-4) bad |= 8;     /* nobody lives at turn 25: the box's own price */
        double was[3] = {q.s.up[0], q.s.up[400], q.s.up[odd+4]}; for (size_t c = 0; c < q.patches; c++) q.number[c] += 17;     /* a constant added to all numbers */
        if (ala_zone_prices(arena, &q.s, 0, &st, q.number, &again, NULL) || fabs(q.s.up[0]-was[0]) > 1e-9 || fabs(q.s.up[400]-was[1]) > 1e-9 || fabs(q.s.up[odd+4]-was[2]) > 1e-9 || again.two != seen.two) bad |= 16;
        st.zone_lean = 1e9; if (ala_zone_prices(arena, &q.s, 0, &st, q.number, &again, NULL) || fabs(q.s.up[0]-box) > 1e-4 || fabs(q.s.up[400]-box) > 1e-4) bad |= 32;   /* leaning on the box alone */
        for (size_t e = 0; e < q.s.m; e++) q.s.nigh[e] &= 1;                                                                  /* nobody tells: 8 to 1 everywhere, as the constant 2.1 has it */
        if (ala_zone_prices(arena, &q.s, 0, &st, q.number, &again, NULL) || again.one || again.two || fabs(q.s.up[0]-.1*log(8)) > 1e-9 || fabs(again.least-again.most) > 1e-12) bad |= 32;
        q.s.nigh[0] = 3; q.number[1] += 1 << 28; q.s.nigh[1] = 3; if (!ala_zone_prices(arena, &q.s, 0, &st, q.number, &again, NULL) && again.one+again.two > 1) bad |= 32;   /* a pair that many turns apart does not tell */
    }
    for (int way = -1; way < 2; way += 2) for (int high = 0; high < 2; high++) {   /* the height alone tells two places apart as well; second turns more common than first ones cost nothing, never less */
        AlaZoneTest q; ala_zone_make(arena, &q, 200); AlaPlace st; memset(&st, 0, sizeof st); st.stack = .2; st.turn = way; ala_zone_read("1,3,500,0", &st); AlaZone seen;
        ala_zone_add(&q, 60, 1, 10, 0, 3, way); ala_zone_add(&q, 2, 2, 10, 0, 3, way); ala_zone_add(&q, 20, 1, 10, high ? 4000 : 0, 3, way); ala_zone_add(&q, 60, 2, 10, high ? 4000 : 0, 3, way);
        if (ala_zone_prices(arena, &q.s, 0, &st, q.number, &seen, NULL) || seen.least < 0 || (high ? fabs(q.s.up[0]-.2*log(30)) > 1e-3 || fabs(q.s.up[100]) > 1e-12 : fabs(q.s.up[0]-q.s.up[100]) > 1e-12)) bad |= 64;
    }
    for (int way = -1; way < 2; way += 2) for (int k = 0; k < 3; k++) {   /* the rounds.  Patch 0 holds everything: at turn 10 neighbours are one apart but for 1 in 21, at turn 40 every third is two apart.  At each place one more
         * pair whose join (.3) says two: the first solve's price (.42) refuses both, the learned one lets the second in, where that is common.  k 1: off.  k 2: one round, not enough to know that they stay */
        enum { RARE = 21, OFTEN = 30, PAIRS = RARE+OFTEN+2, NODES = 2*PAIRS+1, LINKS = 2*PAIRS };
        AlaPlaceSum s; ala_place_sum_make(arena, LINKS+PAIRS, &s); double turn[NODES] = {0}, height[NODES] = {0}; int32_t number[NODES]; uint8_t keep[LINKS]; AlaPlace st; memset(&st, 0, sizeof st); st.stack = .2;
        if (k != 1) ala_zone_read(k ? "1,3,1000,0,1" : "1,3,1000,0", &st);
        s.turn = turn; s.height = height;
        for (int p = 0; p < PAIRS; p++) {
            int second = p < RARE ? p == 0 : p < RARE+OFTEN ? p%3 == 0 : 1, odd = p >= RARE+OFTEN, place = p < RARE || p == RARE+OFTEN ? 10 : 40; size_t e = s.m;
            s.a[e] = 0; s.b[e] = 1+2*p; s.turns[e] = -way*place; s.up[e] = s.dn[e] = 50; s.m++;
            e = s.m; s.a[e] = 1+2*p; s.b[e] = 2+2*p; s.turns[e] = -way*(1+second); s.up[e] = s.dn[e] = odd ? .3 : 20; s.m++;
        }
        for (int p = 0; p < PAIRS; p++) { size_t e = s.m++; s.a[e] = 1+2*p; s.b[e] = 2+2*p; s.turns[e] = 0; s.step[e] = 1; s.dn[e] = 1.8; s.up[e] = .42; s.nigh[e] = 3; }
        for (size_t e = 0; e < LINKS; e++) s.step[e] = 0;
        if (ala_place_decide(arena, NODES, &s, LINKS, NULL, &st, number, keep) || st.turn != way) { bad |= 128; continue; }
        int last = 2*(RARE+OFTEN); if (number[last+2]-number[last+1] != 1 || number[last+4]-number[last+3] != (k == 1 ? 1 : 2) || number[1]-number[0] != 10 || number[last+3]-number[0] != 40) bad |= 128;
        if (keep[last+1] || keep[last+3] != (k != 1) || st.zone_done != (k == 0 ? 2 : k == 1 ? 0 : 1) || st.zone_settled != (k == 0)) bad |= 256;
        if (k == 0 && (st.zone_at[0].moved != 1 || st.zone_at[1].moved || st.zone_at[0].two != 11 || st.zone_at[1].two != 12 || st.zone_at[1].refused != 1)) bad |= 256;
        for (size_t e = LINKS; e < s.m; e++) if (s.up[e] < .42 || s.up[e] > .42) bad |= 256;                                 /* the caller's sum stays as it was asked */
    }
    {   /* what a round moved: a constant for everybody is nothing; by area, or by count */
        static const int32_t was[4] = {1, 2, 3, 4}, is[4] = {8, 9, 10, 12}, far_off[4] = {1, 2, 3, 4+(1 << 21)}; static const double size[4] = {5, 5, 5, 85};
        if (fabs(ala_zone_moved(arena, 4, was, is, size)-.15) > 1e-12 || fabs(ala_zone_moved(arena, 4, was, is, NULL)-.25) > 1e-12 || fabs(ala_zone_moved(arena, 4, was, was, size)) > 0 || fabs(ala_zone_moved(arena, 4, was, far_off, size)-1) > 0 || fabs(ala_zone_moved(arena, 0, was, is, size)) > 0) bad |= 512;
    }
    return bad;
}

static int ala_selftest_place(void)
{
    Arena_T arena = Arena_new(); int fails = 0; double s = 7, u = 7, v = 7, r = 7, m = 7;
    if (ala_place_read(NULL, &s, &u, &v, &r, &m) || ala_place_read("", &s, &u, &v, &r, &m) || ala_place_read("0", &s, &u, &v, &r, &m) || ala_place_read("-1", &s, &u, &v, &r, &m) || ala_place_read("1,", &s, &u, &v, &r, &m) ||
        ala_place_read("1,-1", &s, &u, &v, &r, &m) || ala_place_read("1,2,-3", &s, &u, &v, &r, &m) || ala_place_read("1,2,", &s, &u, &v, &r, &m) || ala_place_read("1,2,3,.5", &s, &u, &v, &r, &m) || ala_place_read("1,2,3,11", &s, &u, &v, &r, &m) || ala_place_read("1,2,3,4,5,6", &s, &u, &v, &r, &m) || ala_place_read("1,2,3,4,-5", &s, &u, &v, &r, &m) || ala_place_read("1,2,3,4,", &s, &u, &v, &r, &m) || ala_place_read("nan", &s, &u, &v, &r, &m) ||
        ala_place_read("x", &s, &u, &v, &r, &m) || s != 7 || u != 7 || v != 7 || r != 7 || m != 7) fails++;
    if (!ala_place_read("0.5", &s, &u, &v, &r, &m) || s != .5 || u != 0 || v != 0 || !ala_place_read("2,0.25", &s, &u, &v, &r, &m) || s != 2 || u != .25 || v != 0 || !ala_place_read(".3,0,8", &s, &u, &v, &r, &m) || s != .3 || u != 0 || v != 8 || r != ALA_PLACE_REACH || !ala_place_read(".3,.6,8,3", &s, &u, &v, &r, &m) || u != .6 || r != 3 || m != 0 || !ala_place_read(".3,.6,8,3,5000", &s, &u, &v, &r, &m) || v != 8 || m != 5000) fails++;
    if (ala_place_pair_odds(.2, 1, 20) >= -2 || ala_place_pair_odds(.4, 1, 20) >= 0 || ala_place_pair_odds(1, 1, 20) != 2.9 || ala_place_pair_odds(9, 1, 20) != 3.5 ||
        ala_place_pair_odds(1.2, 2, 20) != 4 || ala_place_pair_odds(.2, 2, 20) != 0 || ala_place_pair_odds(9, 1, 2) != 2.3 || ala_place_pair_odds(NAN, 1, 20) != 0) fails++;
    for (double g = 0; g < 2; g += .01) if (ala_place_pair_odds(g+.01, 1, 20) < ala_place_pair_odds(g, 1, 20)) fails++;   /* never surer when closer */
    static const double price[ALA_ODDS] = {6, 5, 5, 4, 4, 4, 1, 0, 0, 0}; const double off = 0; (void)off;
    int one = fails, two = 0, three = 0, four = 0, five = 0;
    {   /* two sheets side by side, 0-1-2 inside and 3-4-5 outside, and one wrong join 2-3 through a weak seam.  Every outer patch lies over
         * its inner one: all three pairs name that one join, whatever way the patches' normals point; opening the good joins costs more. */
        static const double rad[6] = {100, 100, 100, 112, 112, 112}, deg[6] = {0, 5, 10, 0, 5, 10}; static const uint8_t flip[6] = {0, 1, 0, 1, 1, 0};
        for (int turn = 0; turn < 2; turn++) {   /* turn 1: the same with the branch cut of the angle in the middle */
            double at[6]; for (int c = 0; c < 6; c++) at[c] = deg[c]+(turn ? 175 : 0);
            AlaPlaceTest q; ala_place_make(arena, &q, 6, 5, 3, rad, at, flip); uint8_t leaf[6] = {1, 1, 1, 1, 1, 1}, allowed[5] = {1, 1, 1, 1, 1}; int32_t number[6]; AlaPlace st;
            ala_regroup_join(q.t.rel, 0, 1, 0, 6, 100); ala_regroup_join(q.t.rel+1, 1, 2, 0, 6, 100); ala_regroup_join(q.t.rel+2, 3, 4, 0, 6, 100);
            ala_regroup_join(q.t.rel+3, 4, 5, 0, 6, 100); ala_regroup_join(q.t.rel+4, 2, 3, ASM_REL_WEAK, 6, 100);
            for (int c = 0; c < 3; c++) ala_place_over(&q, c, c == 1 ? c+3 : c, c == 1 ? c : c+3, c == 1 ? -12 : 12, 1, flip);
            memset(&st, 0, sizeof st); st.stack = 1;
            if (ala_place_cuts(arena, &q.t.run, leaf, &q.ax, price, 1, allowed, number, &st) || allowed[4] || !allowed[0] || !allowed[1] || !allowed[2] || !allowed[3] ||
                st.opened != 1 || st.opened_class[3] != 1 || st.pairs != 3 || st.short_of || number[3]-number[0] != 1 || number[5]-number[2] != 1 || fabs(st.pitch-12) > 1e-6) two |= 1;
            st.stack = .1; memset(allowed, 1, sizeof allowed); st.opened = st.short_of = st.pairs = 0;                /* pairs that hardly count open nothing */
            if (ala_place_cuts(arena, &q.t.run, leaf, &q.ax, price, 1, allowed, number, &st) || st.opened || st.short_of != 3 || !allowed[4]) two |= 2;
            /* what was no candidate stays none; without join 1-2 only one pair (2.9) speaks against the weak join (5), so it stays */
            memset(allowed, 1, sizeof allowed); allowed[1] = 0; st.stack = 1; st.opened = st.short_of = 0;
            if (ala_place_cuts(arena, &q.t.run, leaf, &q.ax, price, 1, allowed, number, &st) || allowed[1] || st.links != 4 || st.opened || st.short_of != 1 || !allowed[4]) two |= 4;
            st.stack = 2; st.opened = st.short_of = 0;                                                                 /* counted twice (5.8) it does not */
            if (ala_place_cuts(arena, &q.t.run, leaf, &q.ax, price, 1, allowed, number, &st) || st.opened != 1 || st.short_of || allowed[4]) two |= 8;
        }
    }
    {   /* one spiral sheet of 12 patches, 40 degrees each, 1 1/3 turns, 12 vox further out after a turn: its end lies over its beginning, which
         * is no reason to open anything -- either way round the scroll, and with patches drawn upside down */
        for (int way = -1; way < 2; way += 2) {
            double rad[12], deg[12]; uint8_t flip[12], leaf[12], allowed[11]; int32_t number[12]; AlaPlace st; memset(&st, 0, sizeof st); st.stack = 1;
            for (int c = 0; c < 12; c++) { rad[c] = 100+12*c*40/360.; deg[c] = way*(170+40*c); flip[c] = (uint8_t)(c%3 == 1); leaf[c] = 1; }
            AlaPlaceTest q; ala_place_make(arena, &q, 12, 11, 3, rad, deg, flip); memset(allowed, 1, sizeof allowed);
            for (int i = 0; i < 11; i++) ala_regroup_join(q.t.rel+i, i, i+1, 0, 6, 100);
            for (int k = 0; k < 3; k++) ala_place_over(&q, k, k, k+9, 12, 1, flip);
            if (ala_place_cuts(arena, &q.t.run, leaf, &q.ax, price, 1, allowed, number, &st) || st.opened || st.short_of || st.cost[st.turn < 0] || !(st.cost[st.turn > 0] > 0)) three++;
        }
    }
    {   /* the same sheet found twice: 1 is a copy of 0, 0.2 pitches off, both joined to 2; and a pair with no outer side says nothing */
        static const double rad[5] = {100, 102, 100, 112, 124}, deg[5] = {0, 0, 5, 0, 0}; static const uint8_t flip[5] = {0, 0, 0, 0, 0};
        AlaPlaceTest q; ala_place_make(arena, &q, 5, 2, 4, rad, deg, flip); uint8_t leaf[5] = {1, 1, 1, 1, 1}, allowed[2] = {1, 1}; int32_t number[5]; AlaPlace st; memset(&st, 0, sizeof st); st.stack = 1;
        ala_regroup_join(q.t.rel, 0, 2, 0, 6, 100); ala_regroup_join(q.t.rel+1, 1, 2, 0, 6, 100);
        ala_place_over(&q, 0, 0, 1, 2.4, 1, flip); ala_place_over(&q, 1, 0, 3, 12, 1, flip); ala_place_over(&q, 2, 3, 4, 12, 1, flip); ala_place_over(&q, 3, 1, 4, 22, 2, flip);
        if (ala_place_cuts(arena, &q.t.run, leaf, &q.ax, price, 1, allowed, number, &st) || st.opened || st.twice != 1 || number[0] != number[1] || number[3] <= number[0] || number[4] <= number[3]) four++;
        memset(q.t.ch[3].nrm, 0, 3*sizeof(float)); memset(q.t.ch[4].nrm, 0, 3*sizeof(float)); st.sideless = 0;
        if (ala_place_cuts(arena, &q.t.run, leaf, &q.ax, price, 1, allowed, number, &st) || st.sideless != 1) four++;
        memset(leaf, 0, sizeof leaf); allowed[0] = allowed[1] = 1; st.links = st.pairs = 0;                       /* nothing in play: nothing asked, nothing opened */
        if (ala_place_cuts(arena, &q.t.run, leaf, &q.ax, price, 1, allowed, number, &st) || st.links || st.opened || !allowed[0]) four++;
    }
    {   /* two triangles of ordinary joins (6 each, so every patch hangs on 12) tied by a weak join (5) and a cross-wrap one (4): 9 in all */
        static const double rad[6] = {100, 100, 100, 100, 100, 100}, deg[6] = {0, 5, 10, 15, 20, 25}, least[5] = {0, 9, 9.01, 12, 12.01}; static const size_t weak[5] = {0, 0, 2, 2, 8}; static const uint8_t flip[6] = {0, 0, 0, 0, 0, 0};
        for (int k = 0; k < 5; k++) {
            AlaPlaceTest q; ala_place_make(arena, &q, 6, 8, 0, rad, deg, flip); uint8_t leaf[6] = {1, 1, 1, 1, 1, 1}, allowed[8]; int32_t number[6]; AlaPlace st; memset(&st, 0, sizeof st); st.stack = 1; st.least = least[k]; memset(allowed, 1, sizeof allowed);
            static const int end[8][2] = {{0, 1}, {1, 2}, {0, 2}, {3, 4}, {4, 5}, {3, 5}, {2, 3}, {1, 4}};
            for (int i = 0; i < 8; i++) ala_regroup_join(q.t.rel+i, end[i][0], end[i][1], i == 6 ? ASM_REL_WEAK : i == 7 ? ASM_REL_CROSSWRAP : 0, 6, 100);
            if (ala_place_cuts(arena, &q.t.run, leaf, &q.ax, price, 1, allowed, number, &st) || st.opened || st.weak != weak[k] || allowed[6] != (weak[k] == 0) || allowed[7] != (weak[k] == 0) || allowed[0] != (weak[k] < 8)) five++;
            if (weak[k] == 2 && (st.weak_class[3] != 1 || st.weak_class[5] != 1)) five++;
            /* the same with the two triangles smaller than m, and with triangles just as large: the first come together again, the others stay apart */
            for (int big = 0; big < 2; big++) {
                double half = 0; for (int c = 0; c < 3; c++) half += q.t.run.charts[c].area3d;
                memset(allowed, 1, sizeof allowed); memset(&st, 0, sizeof st); st.stack = 1; st.least = least[k]; st.attach = big ? half*(1-1e-9) : half*1.01;
                if (ala_place_cuts(arena, &q.t.run, leaf, &q.ax, price, 1, allowed, number, &st) || (weak[k] == 2 && (allowed[6] != !big || allowed[7] != !big || st.attached != !big || st.weak != (big ? 2u : 0u)))) five++;
                if (weak[k] == 8 && (st.attached < 4 || !allowed[0] || !allowed[3] || (allowed[6] != 0) != !big)) five++;
            }
        }
    }
    int six = 0;
    {   /* the odds of single joins from a table: 0-1-2 in a row and 3 on 2; the table prices join 0-1 (either way round), speaks against 1-2, names a join
         * of other patches (not used) and none of 2-3 (priced as ever); a table without a column, with a broken row or for another run is refused */
        static const double rad[4] = {100, 100, 100, 100}, deg[4] = {0, 5, 10, 15}; static const uint8_t flip[4] = {0, 0, 0, 0};
        AlaPlaceTest q; ala_place_make(arena, &q, 4, 3, 0, rad, deg, flip); uint8_t leaf[4] = {1, 1, 1, 1}, allowed[3] = {1, 1, 1}; int32_t number[4]; AlaPlace st; memset(&st, 0, sizeof st); st.stack = 1;
        for (int i = 0; i < 3; i++) ala_regroup_join(q.t.rel+i, i, i+1, 0, 6, 100);
        static const char *const text[6] = {"relation,note,odds,b,a\n0,x,3.25,0,1\n1,\"y\",-0.5,2,1\r\n2,z,7,1,0\n9,z,7,1,0\n\n", "relation,a,b\n0,0,1\n", "relation,a,b,odds\n0,0,1,3\n1,1,2,x\n",
                                            "relation,a,b,odds\n0,2,3,3\n", "", "relation,a,b,odds\n0.5,0,1,3\n"};
        char folder[1024], path[1100]; six += ves_selftest_dir(folder, sizeof folder, "layer_odds") != 0; snprintf(path, sizeof path, "%s/layer_odds_test.csv", folder); double saved[ALA_ODDS]; memcpy(saved, ala_odds_table, sizeof saved); memcpy(ala_odds_table, price, sizeof saved);
        for (int k = 5; k >= 0; k--) {
            FILE *fp = fopen(path, "wb"); if (!fp || fputs(text[k], fp) < 0) six++; if (fp) fclose(fp);
            int bad = ala_given_read(path, &q.t.run); six += k ? !bad || ala_given.n || ala_given.odds : bad != 0;
        }
        if (ala_given.rows != 4 || ala_given.known != 2 || ala_given.against != 1 || fabs(ala_odds(&q.t.run, q.t.rel, 1)-3.25) > 1e-6 || ala_odds(&q.t.run, q.t.rel+1, 1) != .05 || ala_odds(&q.t.run, q.t.rel+2, 1) != 6) six++;
        if (ala_place_cuts(arena, &q.t.run, leaf, &q.ax, price, 1, allowed, number, &st) || st.links != 2 || st.against != 1 || allowed[1] || !allowed[0] || !allowed[2]) six++;
        q.t.rel[0].b = 3; if (ala_odds(&q.t.run, q.t.rel, 1) != 6) six++;                                        /* other patches by now: priced as ever */
        ala_given_drop(); if (isfinite(ala_given_at(&q.t.run, q.t.rel+1)) || !ala_given_read("no such file", &q.t.run)) six++;
        memcpy(ala_odds_table, saved, sizeof saved); remove(path); if (!six) ves_selftest_clean(folder);
    }
    int seven = 0;
    {   /* two rows of three that a pair holds on one number: one join says so too (2), three say that the second row lies one number away, two of them seen from the
         * other side.  Together they weigh 4.5 (NET opens the one join) or 1.5 (it stays); without NET it stays anyway */
        for (int k = 0; k < 6; k++) {
            AlaPlaceSum sum; ala_place_sum_make(arena, 9, &sum); AlaPlace st; memset(&st, 0, sizeof st); st.net = k%3 != 2; const double w = k%3 == 1 ? .5 : 1.5; int32_t number[6]; uint8_t keep[8] = {0};
            static const int end[9][3] = {{0, 1, 0}, {1, 2, 0}, {3, 4, 0}, {4, 5, 0}, {2, 3, 0}, {0, 3, 1}, {4, 1, -1}, {5, 2, -1}, {0, 4, 0}};
            if (k >= 3) st.least = 2.5;                                                                       /* t cuts what NET left: the one join is worth less */
            for (int e = 0; e < 9; e++) { sum.a[e] = end[e][0]; sum.b[e] = end[e][1]; sum.turns[e] = end[e][2]; sum.step[e] = 0; sum.up[e] = sum.dn[e] = e < 4 ? 20 : e == 4 ? 2 : e < 8 ? w : 50; sum.m++; }
            int opened = 0; if (ala_place_decide(arena, 6, &sum, 8, NULL, &st, number, keep)) { seven++; continue; }
            for (int c = 1; c < 6; c++) seven += number[c] != number[0];
            for (int e = 0; e < 4; e++) seven += keep[e] != 1;
            for (int e = 5; e < 8; e++) opened += keep[e] == 0;
            seven += opened != 3 || keep[4] != (k%3 == 0 ? 3 : k >= 3 ? 2 : 1);
        }
    }
    int eight = 0;
    {   /* (2026-12-26, SECOND) rows 0-1-2 inside and 3-4-5 outside that two layers one over the other should number one apart; a wrong join 1-4 (9) holds them on one number against the three
         * pairs (1.8 each).  k 0: the row goes on, 2-3, one number further out (3): that join was refused, and it fits when the two rows are set apart: they are.  k 1: no such join, a sheet found
         * twice: they stay.  k 2: a refused join that asks for the opposite says nothing for it.  k 3: held by a tie that is too weak (least 10): not one piece, not looked at.  k 4: x too small to
         * change the numbers: the price grows once and never falls.  6-7: which way round. */
        AlaPlace rd; memset(&rd, 0, sizeof rd);
        static const char *const wrong[] = {"-1", "x", "1,", "1,0", "1,-3", "1,3,0", "1,3,41", "1,3,2,1", "101", "nan", "1,3,"};
        for (size_t k = 0; k < sizeof wrong/sizeof *wrong; k++) eight |= ala_second_read(wrong[k], &rd) != -1 || rd.second > 0;
        eight |= ala_second_read(NULL, &rd) || rd.second > 0 || ala_second_read("", &rd) || ala_second_read("0", &rd) || rd.second > 0 || ala_second_read("1.5", &rd) || rd.second != 1.5 || rd.second_half != ALA_SECOND_HALF || rd.second_rounds != ALA_SECOND_ROUNDS ||
            ala_second_read("2,5,3", &rd) || rd.second != 2 || rd.second_half != 5 || rd.second_rounds != 3;
        for (int way = -1; way < 2; way += 2) for (int k = 0; k < 5; k++) {
            AlaPlaceSum sum; ala_place_sum_make(arena, 11, &sum); AlaPlace st; memset(&st, 0, sizeof st); st.stack = .2; if (k == 3) st.least = 10; int32_t number[8]; uint8_t keep[7] = {0};
            ala_second_read(k == 4 ? ".01" : "1", &st);
            static const int end[11][2] = {{0, 1}, {1, 2}, {3, 4}, {4, 5}, {1, 4}, {2, 3}, {6, 7}, {0, 3}, {1, 4}, {2, 5}, {6, 7}};
            for (int e = 0; e < 11; e++) {   /* a join's target is -way*turns in the sense `way`, a pair's one more */
                sum.a[e] = end[e][0]; sum.b[e] = end[e][1]; sum.turns[e] = e == 5 ? (k == 2 ? way : -way) : e == 6 ? -way : 0; sum.step[e] = e > 6; sum.up[e] = e > 6 ? 0 : e == 4 ? 9 : e == 5 ? (k == 1 ? 0 : 3) : 20; sum.dn[e] = e > 6 ? 1.8 : sum.up[e]; sum.m++;
            }
            double first[4]; memcpy(first, sum.dn+7, sizeof first); int bit = 2 << k;
            if (ala_place_decide(arena, 8, &sum, 7, NULL, &st, number, keep) || st.turn != way || memcmp(first, sum.dn+7, sizeof first)) { eight |= bit; continue; }
            int apart = number[3]-number[0], whole = number[1] == number[0] && number[2] == number[0] && number[4] == number[3] && number[5] == number[3] && number[7]-number[6] == 1;
            if (!whole || apart != (k == 0) || keep[4] != (k == 0 ? 0 : k == 3 ? 2 : 1) || keep[5] != (k == 0)) eight |= bit;
            const AlaSecond *at = st.second_at;
            if (k == 0 && (st.second_done != 2 || at[0].pairs != 3 || at[0].places != 1 || at[0].dearer != 3 || at[0].moved != 3 || at[1].pairs || at[1].dearer)) eight |= bit;
            if ((k == 1 || k == 2) && (st.second_done != 1 || at[0].pairs != 3 || at[0].dearer)) eight |= bit;
            if (k == 3 && (st.second_done != 1 || at[0].pairs)) eight |= bit;
            if (k == 4 && (st.second_done != 2 || at[0].dearer != 3 || at[0].moved || at[1].pairs != 3 || at[1].dearer)) eight |= bit;
            st.second = 0; st.second_done = 0; int32_t plain[8]; if (ala_place_decide(arena, 8, &sum, 7, NULL, &st, plain, keep) || st.second_done || plain[3] != plain[0]) eight |= bit;   /* off: the first solve alone */
        }
    }
    int nine = ala_selftest_zones(arena); fails += nine != 0; if (nine) fprintf(stderr, "  a second turn priced where the patches lie: steps %d fail\n", nine);
    fprintf(stderr, "  layer assembly a second turn priced where the patches lie (ZONES), off by default: %s\n", nine ? "FAIL" : "ok");
    fails += eight != 0; if (eight) fprintf(stderr, "  numbers looked at again: steps %d fail\n", eight);
    fprintf(stderr, "  layer assembly numbers looked at again where refused joins speak for it (SECOND), off by default: %s\n", eight ? "FAIL" : "ok");
    fails += seven; fprintf(stderr, "  layer assembly joins that contradict the numbers (NET), off by default: %s\n", seven ? "FAIL" : "ok");
    fails += six; fprintf(stderr, "  layer assembly the odds of single joins from a table (ODDS), off by default: %s\n", six ? "FAIL" : "ok");
    int solver = L1Sync_selftest(); fails += !!two+three+four+five+solver; if (two) fprintf(stderr, "  one wrong join between two sheets: steps %d fail\n", two);
    fprintf(stderr, "  layer assembly cuts placed at once (PLACE), off by default: settings and odds %s, one wrong join between two sheets %s, a spiral on itself %s, copies and sideless pairs %s, weak ties %s, solver %s\n",
            one ? "FAIL" : "ok", two ? "FAIL" : "ok", three ? "FAIL" : "ok", four ? "FAIL" : "ok", five ? "FAIL" : "ok", solver ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}
