/* asm_layer_rejoin_test.inc -- (2026-12-26, vesuvius-c-a0) the unit tests of asm_layer_rejoin.inc. */

/* a join of n rows between sheets a and b: points along a line from (x, y) by (dx, dy) on a's side, where `back` takes them on b's, each up to `noise` off */
static AlaRejoinSeam ala_rejoin_test_seam(size_t rel, size_t a, size_t b, double x, double y, double dx, double dy, size_t n, const AlaRejoinMove *back, double noise, uint32_t *state)
{
    double p[64], q[64]; AlaRejoinSeam s; memset(&s, 0, sizeof s); assert(n <= 32);
    for (size_t k = 0; k < n; k++) {
        p[2*k] = x+dx*(double)k; p[2*k+1] = y+dy*(double)k; ala_rejoin_go(back, p+2*k, q+2*k); for (int d = 0; d < 2; d++) q[2*k+(size_t)d] += noise*ala_pose_test_random(state);
    }
    s.rel = rel; s.rows = n; s.odds = 3; s.s = ala_pose_test_seam(a, b, p, q, n, 1); return s;
}

/* the switch; motions there and back; the sums of two joins against the points themselves; the fit of a motion */
static int ala_selftest_rejoin_sums(void)
{
    int fails = 0, first = 0; uint32_t state = 11; static const char *const off[] = {NULL, "", "0", "-1", "nan", "4,", "4,0", "4,2", "4,.01,0", "4,.01,10", "4x", "4,.01,1x", "inf"};
    double was[2] = {ala_rejoin_least, ala_rejoin_share}; int was_n = ala_rejoin_passes;
    for (size_t k = 0; k < sizeof off/sizeof *off; k++) { ala_rejoin_read(off[k]); fails += ALA_POSE_BAD(ala_rejoin_least > 0 || ala_rejoin_passes); }
    ala_rejoin_read("4"); fails += ALA_POSE_BAD(fabs(ala_rejoin_least-4) > 0 || fabs(ala_rejoin_share-ASM_LAYER_REJOIN_SHARE) > 0 || ala_rejoin_passes != 1);
    ala_rejoin_read("2.5,.01,3"); fails += ALA_POSE_BAD(fabs(ala_rejoin_least-2.5) > 0 || fabs(ala_rejoin_share-.01) > 0 || ala_rejoin_passes != 3);
    ala_rejoin_least = was[0]; ala_rejoin_share = was[1]; ala_rejoin_passes = was_n;
    double worst = 0;
    for (int trial = 0; trial < 200; trial++) {
        double th = 3.1*ala_pose_test_random(&state), x[2] = {900*ala_pose_test_random(&state), 900*ala_pose_test_random(&state)}, y[2], z[2]; AlaRejoinMove f = {cos(th), sin(th), {500*ala_pose_test_random(&state), 500*ala_pose_test_random(&state)}}, b = ala_rejoin_back(&f), g = ala_rejoin_then(&f, &b);
        ala_rejoin_go(&f, x, y); ala_rejoin_go(&b, y, z); worst = fmax(worst, hypot(z[0]-x[0], z[1]-x[1])); ala_rejoin_go(&g, x, z); worst = fmax(worst, hypot(z[0]-x[0], z[1]-x[1]));
        /* two joins, 9 and 14 rows, noise .7: their sums together are those of the 23 rows */
        double p[46], q[46]; for (size_t k = 0; k < 23; k++) for (int d = 0; d < 2; d++) p[2*k+(size_t)d] = 300*ala_pose_test_random(&state); for (size_t k = 0; k < 23; k++) { ala_rejoin_go(&b, p+2*k, q+2*k); for (int d = 0; d < 2; d++) q[2*k+(size_t)d] += .7*ala_pose_test_random(&state); }
        AlaPoseSeam all = ala_pose_test_seam(1, 2, p, q, 23, 2), one = ala_pose_test_seam(1, 2, p, q, 9, 2), two = ala_pose_test_seam(1, 2, p+18, q+18, 14, 2), sum; memset(&sum, 0, sizeof sum); ala_rejoin_add(&sum, &one); ala_rejoin_add(&sum, &two);
        const double *s = &all.w, *t = &sum.w; for (int k = 0; k < 9; k++) fails += ALA_POSE_BAD(!(fabs(s[k]-t[k]) <= 1e-9*(1+fabs(s[k]))));   /* w, p, q, vp, vq, dot, cross */
        AlaRejoinMove m = ala_rejoin_fit(&sum); double ss = 0, off_by = 0; for (size_t k = 0; k < 23; k++) { ala_rejoin_go(&m, q+2*k, y); ss += (y[0]-p[2*k])*(y[0]-p[2*k])+(y[1]-p[2*k+1])*(y[1]-p[2*k+1]); off_by = fmax(off_by, hypot(y[0]-p[2*k], y[1]-p[2*k+1])); }
        fails += ALA_POSE_BAD(!(off_by < 2.5) || fabs(ala_rejoin_gap(&sum, &m)-sqrt(ss/23)) > 1e-6 || fabs(m.co*f.co+m.si*f.si-1) > 1e-4);
        AlaRejoinMove nudge = m; nudge.t[0] += .01; fails += ALA_POSE_BAD(!(ala_rejoin_gap(&sum, &nudge) > ala_rejoin_gap(&sum, &m))); nudge = m; nudge.co = cos(.001)*m.co-sin(.001)*m.si; nudge.si = sin(.001)*m.co+cos(.001)*m.si; fails += ALA_POSE_BAD(!(ala_rejoin_gap(&sum, &nudge) > ala_rejoin_gap(&sum, &m)));
        AlaPoseSeam turned = sum; ala_rejoin_swap(&turned); AlaRejoinMove r = ala_rejoin_fit(&turned), back = ala_rejoin_back(&m); fails += ALA_POSE_BAD(turned.a != 2 || turned.b != 1 || fabs(r.co-back.co) > 1e-9 || fabs(r.si-back.si) > 1e-9);
    }
    fails += ALA_POSE_BAD(!(worst < 1e-9));
    fprintf(stderr, "  layer assembly joins closed again (REJOIN): the switch, off for anything else; motions and the sums of joins against their points: %s (%d failed, the first at line %d)\n", fails ? "FAIL" : "ok", fails, first); return fails != 0;
}

/* joins of one pair of sheets: seven where the papyrus goes on, nine a turn away, one of no company */
static int ala_selftest_rejoin_groups(void)
{
    int fails = 0, first = 0; uint32_t state = 5; AlaRejoinSeam s[17]; int group[17]; uint8_t work[34]; memset(work, 7, sizeof work); double th = .4; AlaRejoinMove on = {cos(th), sin(th), {40, -90}}, next = {cos(th+.01), sin(th+.01), {1500, 700}}, lone = {cos(1.9), sin(1.9), {-300, 20}};
    for (size_t k = 0; k < 17; k++) s[k] = ala_rejoin_test_seam(k, 0, 1, 100+400*(double)(k%9), 50*(double)(k%4), 6, 1, k%2 ? 12 : 9, k == 16 ? &lone : k%2 ? &on : &next, .8, &state);
    s[7] = ala_rejoin_test_seam(7, 0, 1, 900, 20, 6, 1, 12, &on, .8, &state);
    int found = ala_rejoin_groups(s, 17, group, work), first_of[2] = {group[1], group[0]}; fails += ALA_POSE_BAD(found != 3);
    for (size_t k = 0; k < 16; k++) fails += ALA_POSE_BAD(group[k] != first_of[k%2 ? 0 : 1]); fails += ALA_POSE_BAD(first_of[0] == first_of[1] || group[16] == first_of[0] || group[16] == first_of[1] || !group[16]);
    AlaRejoinSeam lone_seam = s[3]; int one[1]; fails += ALA_POSE_BAD(ala_rejoin_groups(&lone_seam, 1, one, work) != 1 || one[0] != 1);
    fails += ALA_POSE_BAD(ala_rejoin_groups(s, 0, group, work) != 0);
    /* the same as links, given in another order: every join in one link, its evidence and its rows the sums */
    Arena_T arena = Arena_new(); AlaRejoinSeam *t = ARENA_ALLOC(arena, 18*sizeof *t); for (size_t k = 0; k < 17; k++) t[k] = s[(5*k)%17]; t[17] = s[2]; t[17].rel = 40; t[17].s.b = 2; qsort(t, 18, sizeof *t, ala_rejoin_seam_order);
    AlaRejoinLink *link = NULL; size_t nl = ala_rejoin_links(arena, t, 18, &link), seen[2] = {0, 0}; fails += ALA_POSE_BAD(nl != 4);
    for (size_t l = 0; l < nl; l++) {
        double odds = 0; size_t rows = 0, least = SIZE_MAX; for (size_t q = 0; q < link[l].count; q++) { const AlaRejoinSeam *e = t+link[l].first+q; odds += e->odds; rows += e->rows; if (e->rel < least) least = e->rel; seen[e->s.b-1]++; }
        fails += ALA_POSE_BAD(fabs(odds-link[l].odds) > 1e-9 || rows != link[l].rows || least != link[l].rel || !(link[l].misfit < 1.2) || link[l].a || link[l].b != (l+1 < nl ? 1u : 2u));
    }
    fails += ALA_POSE_BAD(seen[0] != 17 || seen[1] != 1); Arena_dispose(&arena);
    fprintf(stderr, "  layer assembly joins closed again (REJOIN): 17 joins of one pair of sheets ask for %d motions, told apart: %s (%d failed, the first at line %d)\n", found, fails ? "FAIL" : "ok", fails, first); return fails != 0;
}

/* sheet g: the rectangle [x, x+w] x [y, y+h] of its own frame, in squares */
static void ala_rejoin_test_sheet(AlaRejoinSheet *s, double x, double y, double w, double h)
{
    size_t nx = (size_t)lround(w/ALA_REJOIN_SQUARE), ny = (size_t)lround(h/ALA_REJOIN_SQUARE); memset(s, 0, sizeof *s); s->square = malloc(nx*ny*sizeof *s->square); s->area = w*h; if (!s->square) return;
    for (size_t i = 0; i < nx; i++) for (size_t j = 0; j < ny; j++) s->square[s->n++] = ala_rejoin_key(x+ALA_REJOIN_SQUARE*((double)i+.5), y+ALA_REJOIN_SQUARE*((double)j+.5));
    s->n = ala_rejoin_unique(s->square, s->n); s->lo[0] = x+4; s->lo[1] = y+4; s->hi[0] = x+w-4; s->hi[1] = y+h-4;
}
/* a link that asks for b's frame to be laid on a's by m, spoken for along the line from p by d */
static AlaRejoinLink ala_rejoin_test_link(size_t a, size_t b, size_t rel, double x, double y, double dx, double dy, const AlaRejoinMove *m, double odds, uint32_t *state)
{
    AlaRejoinMove back = ala_rejoin_back(m); AlaRejoinSeam s = ala_rejoin_test_seam(rel, a, b, x, y, dx, dy, 20, &back, .1, state); AlaRejoinLink L; memset(&L, 0, sizeof L); L.a = a; L.b = b; L.rel = rel; L.count = 1; L.rows = 40; L.odds = odds; L.sum = s.s; return L;
}

/* how much of a sheet lies on another, alone and as a merged sheet; what merges, in which order, and which loops close */
static int ala_selftest_rejoin_merge(void)
{
    enum { NS = 7, NL = 8 }; Arena_T arena = Arena_new(); int fails = 0, first = 0; uint32_t state = 3; AlaRejoinSheet s[NS]; AlaRejoinMove move[NS], still = ala_rejoin_still; size_t root[NS];
    /* four sheets of 800 x 800 round a corner, the frame of each turned and shifted; one of 1600 x 400 a turn above the first two; a strip four vox wide; a small one */
    static const double at[NS][4] = {{0, 0, 800, 800}, {800, 0, 800, 800}, {800, 800, 800, 800}, {0, 800, 800, 800}, {0, 0, 1600, 400}, {1600, 0, 4, 800}, {1800, 1500, 160, 160}};
    for (size_t g = 0; g < NS; g++) ala_rejoin_test_sheet(s+g, at[g][0], at[g][1], at[g][2], at[g][3]);
    fails += ALA_POSE_BAD(s[0].n != 10000 || s[5].n != 100 || s[6].n != 400);
    #define ALA_REJOIN_ALONE(big, small, m) ala_rejoin_cover(s, NS, NULL, NULL, big, small, &(m), s[small].n, ALA_REJOIN_PAIR_SQUARES)
    fails += ALA_POSE_BAD(fabs(ALA_REJOIN_ALONE(0, 1, still)) > 1e-12);                                  /* side by side */
    AlaRejoinMove shift = {1, 0, {-200, 0}}, half = {1, 0, {-4, 0}}, turn = {cos(.5), sin(.5), {0, 0}};
    double quarter = ALA_REJOIN_ALONE(0, 1, shift), most = ALA_REJOIN_ALONE(4, 0, still); fails += ALA_POSE_BAD(!(quarter > .2 && quarter < .26) || !(most > .45 && most < .51) || ALA_REJOIN_ALONE(0, 1, half) > 1e-12);   /* a quarter; half; half a square is a rim */
    fails += ALA_POSE_BAD(!(ALA_REJOIN_ALONE(0, 5, still) < 0));                                          /* four vox wide: nothing to say */
    AlaRejoinMove away = {cos(.5), sin(.5), {5000, 0}}; double turned = ALA_REJOIN_ALONE(0, 6, turn); fails += ALA_POSE_BAD(fabs(turned) > 1e-12 || fabs(ALA_REJOIN_ALONE(0, 6, away)) > 1e-12);
    #undef ALA_REJOIN_ALONE
    size_t next[NS] = {1, SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX}; AlaRejoinMove placed[NS]; for (size_t g = 0; g < NS; g++) placed[g] = still; placed[1].t[1] = 40;   /* 0 with 1 beside it, 40 up */
    double both = ala_rejoin_cover(s, NS, next, placed, 0, 4, &still, s[4].n, ALA_REJOIN_SHEET_SQUARES), parts = ala_rejoin_cover(s, NS, next, placed, 4, 0, &still, s[0].n+s[1].n, ALA_REJOIN_SHEET_SQUARES);
    fails += ALA_POSE_BAD(!(both > .9 && both < .98) || !(parts > .43 && parts < .49));                   /* on the second part too; a part of the small sheet is placed first */
    /* the links: round the corner (0-1, 1-2, 2-3 and the loop 3-0), the wide sheet that lies on both, the strip, the small sheet by too little, and a loop that does not close */
    AlaRejoinMove to[NS]; for (size_t g = 0; g < NS; g++) { double th = .7*(double)g; AlaRejoinMove f = {cos(th), sin(th), {300*(double)g, -70*(double)g}}; to[g] = f; }   /* true place -> the frame its squares are given in */
    for (size_t g = 0; g < NS; g++) {   /* put the squares of g into its own frame, by the corners of small faces */
        AsmChart c; memset(&c, 0, sizeof c); size_t nx = (size_t)lround(at[g][2]/4)+1, ny = (size_t)lround(at[g][3]/4)+1, k = 0, t = 0; c.nv = nx*ny; c.nf = 2*(nx-1)*(ny-1); c.area3d = at[g][2]*at[g][3];
        c.placed_uv = malloc(2*c.nv*sizeof *c.placed_uv); c.faces = malloc(3*c.nf*sizeof *c.faces); if (!c.placed_uv || !c.faces) { fails++; free(c.placed_uv); free(c.faces); continue; }
        for (size_t j = 0; j < ny; j++) for (size_t i = 0; i < nx; i++) { double x[2] = {at[g][0]+4*(double)i, at[g][1]+4*(double)j}; ala_rejoin_go(to+g, x, c.placed_uv+2*k++); }
        for (size_t j = 0; j+1 < ny; j++) for (size_t i = 0; i+1 < nx; i++) { int32_t a = (int32_t)(j*nx+i), b = a+1, d = a+(int32_t)nx, e = d+1, f[6] = {a, b, e, a, e, d}; for (int q = 0; q < 6; q++) c.faces[t++] = f[q]; }
        AsmRun run; memset(&run, 0, sizeof run); run.charts = &c; run.n_charts = 1; size_t zero = 0; free(s[g].square); fails += ALA_POSE_BAD(ala_rejoin_squares(&run, &zero, 1, s+g) != 0 || fabs(s[g].area-c.area3d) > 1e-6); free(c.placed_uv); free(c.faces);
    }
    AlaRejoinLink link[NL]; static const struct { size_t a, b; double x, y, dx, dy, odds, off; } ask[NL] = {{0, 3, 100, 800, 30, 0, 9, 0}, {0, 1, 800, 100, 0, 30, 9, 0}, {2, 3, 800, 900, 0, 30, 9, 0}, {1, 2, 900, 800, 30, 0, 9, 0}, {0, 4, 100, 10, 30, 0, 90, 0}, {1, 5, 1600, 50, 0, 30, 9, 0}, {2, 6, 1590, 1590, 1, 1, 1, 0}, {1, 3, 800, 750, 0, 3, 9, 400}};
    for (size_t l = 0; l < NL; l++) {   /* what lays b on a in the frames given: out of b's frame, `off` aside, into a's; the points are a's */
        AlaRejoinMove out = ala_rejoin_back(to+ask[l].b), aside = {1, 0, {ask[l].off, 0}}, m = ala_rejoin_then(&out, &aside); m = ala_rejoin_then(&m, to+ask[l].a); double p[2], d[2], x[2] = {ask[l].x, ask[l].y}, x1[2] = {ask[l].x+ask[l].dx, ask[l].y+ask[l].dy}; ala_rejoin_go(to+ask[l].a, x, p); ala_rejoin_go(to+ask[l].a, x1, d);
        link[l] = ala_rejoin_test_link(ask[l].a, ask[l].b, l, p[0], p[1], d[0]-p[0], d[1]-p[1], &m, ask[l].odds, &state);
    }
    long merged = ala_rejoin_merge(arena, s, NS, link, NL, 4, .005, 1, root, move); static const int want[NL] = {ALA_REJOIN_CLOSED, ALA_REJOIN_CLOSED, ALA_REJOIN_LOOP_CLOSED, ALA_REJOIN_CLOSED, ALA_REJOIN_PAIR, ALA_REJOIN_THIN, ALA_REJOIN_THIN, ALA_REJOIN_LOOP_APART};
    if (getenv("VESUVIUS_SELFTEST_ONLY")) for (size_t l = 0; l < NL; l++) fprintf(stderr, "    [rejoin] link %zu: %s, %.4f alone, %.4f merged, loop %.2f\n", l, ala_rejoin_says[link[l].outcome], link[l].share[0], link[l].share[1], link[l].gap);
    fails += ALA_POSE_BAD(merged != 3); for (size_t l = 0; l < NL; l++) fails += ALA_POSE_BAD(l != 2 && l != 3 && link[l].outcome != want[l]);   /* of the last two sides of the square one merges and one closes the loop */
    fails += ALA_POSE_BAD(!((link[2].outcome == ALA_REJOIN_CLOSED && link[3].outcome == ALA_REJOIN_LOOP_CLOSED) || (link[3].outcome == ALA_REJOIN_CLOSED && link[2].outcome == ALA_REJOIN_LOOP_CLOSED)));
    double off_by = 0; for (size_t g = 0; g < 4; g++) { fails += ALA_POSE_BAD(root[g] != root[0]); double x[2] = {at[g][0]+400, at[g][1]+400}, y[2], z[2]; ala_rejoin_go(to+g, x, y); ala_rejoin_go(move+g, y, y); ala_rejoin_go(to+root[0], x, z); off_by = fmax(off_by, hypot(y[0]-z[0], y[1]-z[1])); }
    fails += ALA_POSE_BAD(!(off_by < 2) || root[4] != 4 || root[5] != 5 || root[6] != 6);
    /* the wide sheet first tied to a small one on it that is worth nothing: alone it covers no more than it may, with what the other has been merged with it does */
    link[4].odds = 9; link[4].a = 0; static const double low[4] = {0, -400, 1600, 400}; free(s[4].square); ala_rejoin_test_sheet(s+4, low[0], low[1], low[2], low[3]); free(s[6].square); ala_rejoin_test_sheet(s+6, 0, 0, 160, 160);
    AlaRejoinLink two[2]; AlaRejoinMove up = {1, 0, {0, 0}}, far_right = {1, 0, {900, -300}}; two[0] = ala_rejoin_test_link(4, 6, 0, 10, 0, 7, 0, &up, 9, &state); two[1] = ala_rejoin_test_link(4, 6, 1, 910, -200, 3, 0, &far_right, 9, &state);
    merged = ala_rejoin_merge(arena, s, NS, two, 2, 4, .005, 1, root, move); fails += ALA_POSE_BAD(merged != 1 || two[0].outcome != ALA_REJOIN_CLOSED || two[1].outcome != ALA_REJOIN_PAIR || root[6] != 4);
    two[1] = ala_rejoin_test_link(6, 5, 1, 160, 10, 0, 7, &up, 9, &state); free(s[5].square); ala_rejoin_test_sheet(s+5, 160, -80, 80, 160);   /* beside the small sheet, half of it on the wide one below */
    merged = ala_rejoin_merge(arena, s, NS, two, 2, 4, .005, 1, root, move); fails += ALA_POSE_BAD(merged != 1 || two[0].outcome != ALA_REJOIN_CLOSED || two[1].outcome != ALA_REJOIN_SHEETS || !(two[1].share[0] < .005) || !(two[1].share[1] > .3) || root[5] != 5);
    for (size_t g = 0; g < NS; g++) free(s[g].square); Arena_dispose(&arena);
    fprintf(stderr, "  layer assembly joins closed again (REJOIN): a sheet on another %.0f%% and %.0f%%, the four round a corner merge %.2f vox from their places and close their loop, one that lies on them stays off, one that lies only on what the other was merged with too: %s (%d failed, the first at line %d)\n",
            100*quarter, 100*both, off_by, fails ? "FAIL" : "ok", fails, first); return fails != 0;
}

/* Six charts of 30 x 30 along a square spiral, 4 and 5 a turn (1.5 vox) outside 0 and 1; the sheets 0-1-2 and 3-4-5 are cut apart between 2 and 3, and the second lies turned elsewhere.  A wrong join (0's end to 5's beginning, one turn
 * off) asks for it to lie on the first.  The pass closes the right one, the solve then takes the whole row, the sheets stay merged, also when the rounds cut as many joins
 * inside them as the pass closed (the rule until 2026-12-26 undid that); when the parts that the rounds leave are no larger, by their squared areas, than the two sheets were, everything is back bit for bit. */
static int ala_selftest_rejoin_run(void)
{
    enum { NC = 6, NR = 6, NW = 256, SIDE = 30 }; Arena_T arena = Arena_new(), scratch = Arena_new(); int fails = 0, first = 0, threads = AsmField_threads(1); double gap = 0;
    AsmChart c[NC]; AsmRelation rel[NR]; AsmCorr *corr = ARENA_CALLOC(arena, NW, sizeof *corr); AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = c; run.n_charts = NC; run.rels = rel; run.n_rels = NR; run.corr = corr; double *was[NC]; size_t sides = 0;
    double was_switch[2] = {ala_rejoin_least, ala_rejoin_share}; int was_n = ala_rejoin_passes; ala_rejoin_read("4,.005");
    for (int k = 0; k < NC; k++) {
        static const double way[4][2] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}}, from[NC][2] = {{0, 30}, {0, 0}, {30, 0}, {30, 30}, {-1.5, 30}, {-1.5, -1.5}}; const double *d = way[(k+3)%4];   /* in x and z; where the chart begins */
        AsmChart *C = c+k; ala_test_patch(arena, C, SIDE*k+(k > 3 ? .75*(k-3) : 0), 0, SIDE, SIDE, 0, 0, NULL); C->id = k; C->placed = 1; C->placement_state = ASM_PLACE_ROOT; C->boundary = ARENA_CALLOC(arena, C->nv, 1); C->nrm = ARENA_CALLOC(arena, 3*C->nv, sizeof *C->nrm); C->vid = ARENA_ALLOC(arena, C->nv*sizeof *C->vid);
        for (int y = 0; y <= SIDE; y++) for (int x = 0; x <= SIDE; x++) { size_t v = (size_t)(y*(SIDE+1)+x); C->xyz[3*v] = (float)(from[k][0]+x*d[0]); C->xyz[3*v+2] = (float)(from[k][1]+x*d[1]); C->nrm[3*v] = (float)d[1]; C->nrm[3*v+2] = (float)-d[0]; C->vid[v] = (int32_t)v; C->boundary[v] = (uint8_t)(!x || !y || x == SIDE || y == SIDE); }
    }
    for (int k = 0; k+1 < NC; k++) ala_test_seam(&run, (size_t)k, k, 1, k+1, 0, 2, 27, 0);
    ala_test_seam(&run, NR-1, 0, 1, 5, 0, 2, 27, 0);   /* 5's left side on 0's right one: 5 on 1, 4 on 0 */
    uint8_t all[NC], join[NR] = {1, 1, 0, 1, 1, 0}, play[NC], polish[NC], bad[NC], tried[NR] = {0}, drop[NR] = {0}, detach[NC] = {0}; double w10[NC], w25[NC]; size_t carry[NC]; memset(all, 1, sizeof all);
    if (AsmContinuity_retrim(arena, &run, all, &sides) || sides != 2*run.n_corr) fails += ALA_POSE_BAD(1);
    AlaTouch touch; ala_touch_build(arena, &run, &touch); AlaRejoinMove aside = {cos(2.), sin(2.), {4000, 77}}; for (int k = 3; k < NC; k++) for (size_t v = 0; v < c[k].nv; v++) ala_rejoin_go(&aside, c[k].placed_uv+2*v, c[k].placed_uv+2*v);
    for (int k = 0; k < NC; k++) { was[k] = ARENA_ALLOC(arena, 2*c[k].nv*sizeof **was); memcpy(was[k], c[k].placed_uv, 2*c[k].nv*sizeof **was); play[k] = 0; polish[k] = k == 4; bad[k] = k == 1; w10[k] = .5+.01*k; w25[k] = .9; carry[k] = 3; }
    ala_given_drop(); ala_given.ends = malloc(2*NR*sizeof *ala_given.ends); ala_given.odds = malloc(NR*sizeof *ala_given.odds); ala_given.n = NR; for (int j = 0; ala_given.ends && ala_given.odds && j < NR; j++) { ala_given.ends[2*j] = rel[j].a; ala_given.ends[2*j+1] = rel[j].b; ala_given.odds[j] = j == NR-1 ? 9.f : 5.f; }
    size_t n_ov = 3, cap_ov = 3, n_extra = 3; int64_t *ov_key = malloc(3*sizeof *ov_key), extra[3] = {ala_pair_key(2, 3), ala_pair_key(0, 5), ala_pair_key(1, 1)}; double *ov_area = malloc(3*sizeof *ov_area); if (!ov_key || !ov_area) { fails++; goto done; }
    #define ALA_REJOIN_LISTED() do { n_ov = 3; ov_key[0] = ala_pair_key(0, 1); ov_area[0] = 4; ov_key[1] = ala_pair_key(3, 5); ov_area[1] = 7; ov_key[2] = ala_pair_key(4, 4); ov_area[2] = 1; } while (0)
    ALA_REJOIN_LISTED();
    AlaRejoinCase k = {&run, &touch, all, NULL, join, play, polish, bad, w10, w25, carry, &ov_key, &ov_area, &n_ov, &cap_ov, extra, &n_extra, NULL, 1}; AlaRejoin r; memset(&r, 0, sizeof r); r.tried = tried; r.io = 1;
    if (getenv("VESUVIUS_SELFTEST_ONLY")) {
        size_t of[NC] = {0, 0, 0, 1, 1, 1}, n = 0; AlaRejoinSeam *q = ala_rejoin_open(scratch, &run, all, NULL, join, tried, of, &n);
        for (size_t i = 0; q && i < n && n != SIZE_MAX; i++) { AlaRejoinMove m = ala_rejoin_fit(&q[i].s); fprintf(stderr, "    [rejoin] join %zu: sheets %zu %zu, %zu rows, odds %.2f, weight %.3f, p %.2f %.2f, q %.2f %.2f, vp %.2f vq %.2f dot %.2f cross %.2f, turn %.4f %.4f, to %.2f %.2f, misfit %.4f\n", q[i].rel, q[i].s.a, q[i].s.b, q[i].rows, q[i].odds, q[i].s.w, q[i].s.p[0], q[i].s.p[1], q[i].s.q[0], q[i].s.q[1], q[i].s.vp, q[i].s.vq, q[i].s.dot, q[i].s.cross, m.co, m.si, m.t[0], m.t[1], ala_rejoin_gap(&q[i].s, &m)); }
    }
    long closed = ala_rejoin_pass(scratch, &k, &r, 7);
    if (getenv("VESUVIUS_SELFTEST_ONLY")) fprintf(stderr, "    [rejoin] closed %ld joins %d%d%d%d%d%d tried %d%d from %d merged %zu pair %zu sheets %zu loops %zu+%zu links %zu candidates %zu listed %zu apart %zu\n", closed, join[0], join[1], join[2], join[3], join[4], join[5], tried[2], tried[5], r.from, r.merged, r.pair, r.sheets, r.loops, r.loops_open, r.links, r.candidates, n_ov, n_extra);
    fails += ALA_POSE_BAD(closed != 1 || !join[2] || join[5] || !tried[2] || tried[5] || !r.open || r.from != 8 || r.merged != 1 || r.pair != 1 || r.links != 2 || n_ov || n_extra != 0);
    for (int q = 0; q < NC; q++) fails += ALA_POSE_BAD(!play[q] || carry[q] || bad[q] || !(w10[q] > .999) || polish[q] != (q == 4));
    {   /* the merged sheet, solved as the next round solves it */
        size_t order[NC] = {0, 1, 2, 3, 4, 5}; AlaShared sh = {&run, order, join, drop, detach, &touch}; AlaJob j; memset(&j, 0, sizeof j); j.count = NC; ala_job(&sh, &j);
        fails += ALA_POSE_BAD(!j.ok || j.failing_seams || j.n_contact || j.seams != 5); free(j.contact); free(j.contact_area); free(j.contact_split); free(j.contact_count); free(j.bad); free(j.fit_seams); free(j.end_seams);
        for (int y = 0; y <= SIDE; y++) { size_t row = SIDE+1, v = (size_t)y*row; gap = fmax(gap, hypot(c[2].placed_uv[2*(v+SIDE)]-c[3].placed_uv[2*v], c[2].placed_uv[2*(v+SIDE)+1]-c[3].placed_uv[2*v+1])); }
        fails += ALA_POSE_BAD(!(gap < .5));
    }
    memset(play, 0, sizeof play); fails += ALA_POSE_BAD(ala_rejoin_settle(&k, &r) || r.open || r.undone || r.stayed != 1 || !join[2]); fails += ALA_POSE_BAD(ala_rejoin_settle(&k, &r) != 0);   /* nothing open: nothing done */
    for (int again = 3; again >= 0; again--) {   /* from the start, and list an overlap: the rounds cut one end off (1+25 against 9+9: it stays; first, the checks below want everything back), both ends (1+16+1), the closed join itself (9+9), each sheet in two (4+4+4) */
        for (int q = 0; q < NC; q++) { memcpy(c[q].placed_uv, was[q], 2*c[q].nv*sizeof **was); play[q] = 0; polish[q] = q == 4; bad[q] = q == 1; w10[q] = .5+.01*q; w25[q] = .9; }
        ALA_REJOIN_LISTED(); join[0] = join[1] = join[3] = join[4] = 1; join[2] = join[5] = 0; memset(tried, 0, sizeof tried); memset(&r, 0, sizeof r); r.tried = tried; r.io = 1; closed = ala_rejoin_pass(scratch, &k, &r, 7); fails += ALA_POSE_BAD(closed != 1);
        if (again == 0) join[1] = join[3] = 0; else if (again == 1) join[2] = 0; else { join[0] = 0; if (again == 2) join[4] = 0; }
        ov_key[n_ov] = ala_pair_key(2, 3); ov_area[n_ov++] = 50; polish[0] = 1; bad[3] = 1; c[1].placed_uv[5] += 1; play[5] = 1;
        if (again == 3) {
            const double at = c[1].placed_uv[5]; fails += ALA_POSE_BAD(ala_rejoin_settle(&k, &r) || r.undone || r.undone_joins || r.stayed != 1 || r.cut != 1 || r.open || join[0] || !join[1] || !join[2] || !join[3] || !join[4] || join[5] || n_ov != 1 || memcmp(&at, c[1].placed_uv+5, sizeof at) != 0 || !polish[0] || !bad[3] || !play[5]);
            continue;
        }
        fails += ALA_POSE_BAD(ala_rejoin_settle(&k, &r) || r.undone != 2 || r.stayed || r.undone_joins != (again == 1 ? 0u : 2u) || join[2] || join[5] || !join[0] || !join[1] || !join[3] || !join[4] || n_ov != 3);
        for (size_t q = 0; q < n_ov; q++) fails += ALA_POSE_BAD(!((ov_key[q] == ala_pair_key(0, 1) && fabs(ov_area[q]-4) < 1e-12) || (ov_key[q] == ala_pair_key(3, 5) && fabs(ov_area[q]-7) < 1e-12) || (ov_key[q] == ala_pair_key(4, 4) && fabs(ov_area[q]-1) < 1e-12)));
        for (int q = 0; q < NC; q++) fails += ALA_POSE_BAD(memcmp(c[q].placed_uv, was[q], 2*c[q].nv*sizeof **was) != 0 || play[q] || polish[q] != (q == 4) || bad[q] != (q == 1) || fabs(w10[q]-.5-.01*q) > 1e-12 || fabs(w25[q]-.9) > 1e-12);
        r.pass = 0; closed = ala_rejoin_pass(scratch, &k, &r, 7); fails += ALA_POSE_BAD(closed != 0 || r.open);   /* a join is tried once */
    }
    uint8_t none[NR] = {0}; memset(tried, 0, sizeof tried); k.allowed = none; fails += ALA_POSE_BAD(ala_rejoin_pass(scratch, &k, &r, 7) != 0); k.allowed = NULL;   /* not allowed: not asked */
    ala_rejoin_least = 6; fails += ALA_POSE_BAD(ala_rejoin_pass(scratch, &k, &r, 7) != 0 || r.open); for (int q = 0; q < NC; q++) fails += ALA_POSE_BAD(memcmp(c[q].placed_uv, was[q], 2*c[q].nv*sizeof **was) != 0);   /* too little evidence */
    {   /* however the rounds end: the step runs once, asks for more rounds, and after them it is done; switched off it does nothing */
        AlaJoinTrace trace; memset(&trace, 0, sizeof trace);
        for (int q = 0; q < NC; q++) { memcpy(c[q].placed_uv, was[q], 2*c[q].nv*sizeof **was); play[q] = 0; }
        ALA_REJOIN_LISTED(); join[0] = join[1] = join[3] = join[4] = 1; join[2] = join[5] = 0; memset(tried, 0, sizeof tried); memset(&r, 0, sizeof r); r.tried = tried; r.io = 1;
        ala_rejoin_least = 0; fails += ALA_POSE_BAD(ala_rejoin_over(scratch, &k, &r, &trace, extra, 7) != 0 || r.pass || r.open || join[2]);
        ala_rejoin_least = 4; fails += ALA_POSE_BAD(ala_rejoin_over(scratch, &k, &r, &trace, extra, 7) != 1 || r.pass != 1 || !r.open || !join[2] || !play[0] || !play[5]);
        memset(play, 0, sizeof play); fails += ALA_POSE_BAD(ala_rejoin_over(scratch, &k, &r, &trace, extra, 8) != 0 || r.pass != 1 || r.open || !join[2] || r.stayed != 1);
        ala_rejoin_passes = 2; fails += ALA_POSE_BAD(ala_rejoin_over(scratch, &k, &r, &trace, extra, 8) != 0 || r.pass != 2 || r.open || !join[2]);   /* a second pass finds nothing more */
    }
    #undef ALA_REJOIN_LISTED
done:
    if (r.open) Arena_dispose(&r.keep);
    ala_given_drop(); free(ov_key); free(ov_area); ala_rejoin_least = was_switch[0]; ala_rejoin_share = was_switch[1]; ala_rejoin_passes = was_n; AsmField_threads(threads); Arena_dispose(&scratch); Arena_dispose(&arena);
    fprintf(stderr, "  layer assembly joins closed again (REJOIN): two sheets of three charts merge by the right one of two joins and are solved as one (%.2g vox apart at it), stay so when the rounds cut as many joins as were closed, and are back bit for bit when the rounds leave parts no larger than the sheets were: %s (%d failed, the first at line %d)\n", gap, fails ? "FAIL" : "ok", fails, first);
    return fails != 0;
}

static int ala_selftest_rejoin(void) { return ala_selftest_rejoin_sums()+ala_selftest_rejoin_groups()+ala_selftest_rejoin_merge()+ala_selftest_rejoin_run(); }
