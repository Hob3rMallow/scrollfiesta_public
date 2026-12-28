/* asm_sheet_windows_test.inc -- (2026-12-25, vesuvius-c-a0) the unit tests of asm_sheet_windows.inc. */

#define ASW_BAD(x) ((x) ? (fprintf(stderr, "  sheet windows selftest, line %d: %s\n", __LINE__, #x), 1) : 0)

typedef struct AswTest { AsmRun run; AswSheet s; AsmAxis *axis; double *turn; int *column, *up; double length; } AswTest;

/* A made-up roll of `around` patches a turn and `rows` one above the other, its radius growing by 60 vox a turn from 400, laid out in the
 * plane as an arc that turns by `bend` degrees from end to end; the patches of a block (columns, rows) may be missing, a hole.  Every
 * patch is joined to its neighbours.  way = -1: the roll winds the other way round. */
static void asw_test_roll(Arena_T arena, AswTest *t, int around, int rows, int columns, double bend, int way, const int hole[4])
{
    memset(t, 0, sizeof *t); const double high = 100, pitch = 60, r0 = 400, end = (double)columns/around; size_t n = 0; AsmRun *run = &t->run;
    int *at = ARENA_ALLOC(arena, (size_t)(columns*rows)*sizeof *at); static int32_t tri[] = {0, 1, 2, 0, 2, 3}; static uint8_t rim[] = {1, 1, 1, 1};
    for (int i = 0; i < columns*rows; i++) {
        int c = i/rows, u = i%rows; at[i] = hole && c >= hole[0] && c < hole[1] && u >= hole[2] && u < hole[3] ? -1 : (int)n++;
    }
    run->arena = arena; run->continuity_ready = 1; run->layer_d_global = pitch; run->n_charts = n; run->charts = ARENA_CALLOC(arena, n, sizeof *run->charts);
    run->rels = ARENA_CALLOC(arena, 2*n, sizeof *run->rels); asw_open(arena, &t->s, n, 2*n);
    t->turn = ARENA_CALLOC(arena, n, sizeof *t->turn); t->column = ARENA_CALLOC(arena, n, sizeof *t->column); t->up = ARENA_CALLOC(arena, n, sizeof *t->up);
    double origin[3] = {0, 0, 0}, along[3] = {1, 0, 0}, whole = ASW_TAU*(r0*end+.5*pitch*end*end), turned = bend*ASW_TAU/360; t->axis = AsmAxis_line(arena, origin, along, 0, high*rows); t->length = whole;
    for (int i = 0; i < columns*rows; i++) if (at[i] >= 0) {
        AsmChart *ch = run->charts+at[i]; int c = i/rows, u = i%rows; float *xyz = ARENA_ALLOC(arena, 12*sizeof *xyz), *uv = ARENA_ALLOC(arena, 8*sizeof *uv); double *placed = ARENA_ALLOC(arena, 8*sizeof *placed);
        for (int v = 0; v < 4; v++) {
            double q = (double)(c+(v == 1 || v == 2))/around, h = high*(u+(v >= 2)), r = r0+pitch*q, s = ASW_TAU*(r0*q+.5*pitch*q*q), f = turned*s/whole, bow = whole/(turned != 0 ? turned : 1e-9);
            xyz[3*v] = (float)h; xyz[3*v+1] = (float)(r*cos(ASW_TAU*q)); xyz[3*v+2] = (float)(way*r*sin(ASW_TAU*q));
            placed[2*v] = bow*sin(f)-h*sin(f)+300; placed[2*v+1] = bow*(1-cos(f))+h*cos(f)-70; uv[2*v] = (float)placed[2*v]; uv[2*v+1] = (float)placed[2*v+1];
            for (int d = 0; d < 3; d++) ch->centroid[d] += (double)xyz[3*v+d]/4;
        }
        ch->id = at[i]; ch->nv = 4; ch->nf = 2; ch->area3d = high*ASW_TAU*(r0+pitch*(c+.5)/around)/around; ch->xyz = xyz; ch->uv = uv; ch->placed_uv = placed; ch->faces = tri; ch->boundary = rim;
        ch->placed = 1; ch->placement_state = ASM_PLACE_ROOT; t->turn[at[i]] = (c+.5)/around; t->column[at[i]] = c; t->up[at[i]] = u; t->s.chart[at[i]] = (size_t)at[i];
        int left = c ? at[i-rows] : -1, below = u ? at[i-1] : -1;
        for (int k = 0; k < 2; k++) {
            int o = k ? below : left; if (o < 0) continue;
            AswEdge *e = t->s.edge+t->s.ne++; e->a = o; e->b = at[i]; e->length = k ? ch->area3d/high : high;
            AsmRelation *l = run->rels+run->n_rels++; l->a = o; l->b = at[i]; l->corr_first = -1; l->continuity = ASM_CONT_REQUIRED; l->flags = way < 0 ? 0 : 0;
        }
    }
}

/* Every window is one part of the sheet that joins in force hold together: returns the parts beyond one a window */
static size_t asw_test_parts(Arena_T arena, const AswSheet *s)
{
    size_t *root = ARENA_ALLOC(arena, s->n*sizeof *root), parts = 0; for (size_t k = 0; k < s->n; k++) root[k] = k;
    for (size_t e = 0; e < s->ne; e++) if (!s->edge[e].fits && s->window[s->edge[e].a] == s->window[s->edge[e].b]) {
        size_t a = apr_root(root, (size_t)s->edge[e].a), b = apr_root(root, (size_t)s->edge[e].b); if (a != b) root[a > b ? a : b] = a < b ? a : b;
    }
    for (size_t k = 0; k < s->n; k++) parts += root[k] == k;
    return parts-s->windows;
}

static int asw_test_divide(void)
{
    Arena_T arena = Arena_new(); int fails = 0; double area[10], length[10], radius[10], way[10]; size_t cut[11]; AswBins b = {10, 0, area, length, radius, way}; AswLimits l = {5, 3, 100};
    for (int i = 0; i < 10; i++) { area[i] = length[i] = radius[i] = 1; way[i] = 0; }
    double sum = 0; size_t cuts = asw_divide(arena, &b, &l, cut), last = 0, most = 0;
    for (size_t k = 0; k <= cuts && k < 10; k++) { size_t to = k < cuts ? cut[k] : 10, wide = to-last; sum += (double)(wide*wide); if (wide > most) most = wide; last = to; }
    fails += ASW_BAD(cuts != 3 || most != 3 || fabs(sum-26) > 1e-9);                                    /* 3 + 3 + 2 + 2, never 3 + 3 + 3 + 1 */
    area[4] = 5; cuts = asw_divide(arena, &b, &l, cut); size_t alone = 0; for (size_t k = 0; k+1 < cuts; k++) alone += cut[k] == 4 && cut[k+1] == 5;
    fails += ASW_BAD(cuts != 4 || alone != 1);                                                         /* a step past the limit is a window of its own */
    area[4] = 1; for (int i = 0; i < 10; i++) way[i] = 1.5*i; l.area = 100; cuts = asw_divide(arena, &b, &l, cut);
    fails += ASW_BAD(cuts != 2 || cut[0] < 3 || cut[1]-cut[0] > 4 || 10-cut[1] > 4);                       /* at most 5 degrees: 4 steps */
    way[9] = 0; for (int i = 0; i < 9; i++) way[i] = 0; fails += ASW_BAD(asw_divide(arena, &b, &l, cut) != 0);
    int32_t in[4] = {3, 1, 3, 5}; AswSheet few; memset(&few, 0, sizeof few); few.n = 4; few.windows = 6; few.window = in;      /* windows 0, 2 and 4 are empty, 5 was split off 1 */
    size_t from[6] = {0, 3, 5, 9, 12, 4}, to[6] = {3, 5, 9, 12, 15, 5}; const size_t part_of[6] = {0, 0, 0, 0, 0, 1};
    fails += ASW_BAD(asw_number(arena, &few, 5, from, to, part_of) != 3 || few.windows != 3 || in[0] != 2 || in[1] != 0 || in[2] != 2 || in[3] != 1);
    fails += ASW_BAD(from[0] != 0 || to[0] != 5 || from[1] != 4 || to[1] < 5 || from[2] != 9 || to[2] != 15);
    Arena_dispose(&arena);
    static const struct { const char *text; int on; double length; } text[] = {{NULL, 0, 0}, {"", 0, 0}, {"0", 0, 0}, {"6,6e7", 1, ASM_WINDOW_LENGTH_VOX}, {"6,6e7,15000", 1, 15000},
        {"6", -1, 0}, {"6,x", -1, 0}, {"0,5", -1, 0}, {"6,0", -1, 0}, {"6,6e7,", -1, 0}, {"6,6e7,15000,3", -1, 0}, {"200,6e7", -1, 0}};
    fprintf(stderr, "[sheet windows selftest] seven refused settings follow\n");
    for (size_t k = 0; k < sizeof text/sizeof *text; k++) { int on = asw_limits(text[k].text, &l); fails += ASW_BAD(on != text[k].on || (on > 0 && (l.bend != 6 || l.area != 6e7 || l.length != text[k].length))); }
    return fails;
}

static int asw_test_sheet(void)
{
    int fails = 0; const int around = 24, rows = 8, columns = 96;
    for (int way = -1; way < 2; way += 2) for (int wrong = 0; wrong < 2; wrong++) {
        Arena_T arena = Arena_new(); AswTest t; AswLimits l = {12, 1e9, 1e9}; asw_test_roll(arena, &t, around, rows, columns, 40, way, NULL); AswSheet *s = &t.s;
        if (wrong) { AswEdge *e = s->edge+s->ne++; e->a = 5*rows+3; e->b = e->a+around*rows; e->length = 5; }                   /* a join that skips a turn */
        asw_measure(&t.run, t.axis, s); fails += ASW_BAD(asw_phase(arena, s) != 0); double off = 0, outward = asw_outward(s);
        for (size_t k = 0; k < s->n; k++) off = fmax(off, fabs(s->turn[k]-way*(t.turn[k]-t.turn[0])));
        int bad = ASW_BAD(!(off < (wrong ? .3 : 1e-3)) || !(wrong ? s->worst > .3 : s->worst < 1e-3) || outward*way <= 0);
        if (outward < 0) for (size_t k = 0; k < s->n; k++) s->turn[k] = -s->turn[k];
        bad += ASW_BAD(asw_sheet(arena, &t.run, s, &l, ASM_WINDOW_HOLE_WEIGHT) != 0 || s->windows != 4 || !(s->bend > 34 && s->bend < 40.1) || asw_test_parts(arena, s) != 0);
        if (bad) fprintf(stderr, "    way %d, wrong join %d: places off by %.4g, joins by %.4g turn; %zu windows, bend %.2f, %zu loose parts\n", way, wrong, off, s->worst, s->windows, s->bend, asw_test_parts(arena, s));
        fails += bad;
        double papyrus = 0, whole = 0; for (size_t k = 0; k < s->n; k++) whole += s->area[k];
        for (size_t w = 0; w < s->windows && s->row; w++) { papyrus += s->row[w].area; fails += ASW_BAD(!(s->row[w].bend <= 12) || !(s->row[w].area > .1*whole)); }
        fails += ASW_BAD(!(fabs(papyrus-whole) < 1e-6*whole));
        for (size_t k = 0; k < s->n; k++) for (int o = 0; !wrong && o < 1; o++)                                                 /* window 0 holds the outer end */
            if (t.column[k] == columns-1) fails += ASW_BAD(s->window[k] != 0); else if (t.column[k] == 0) fails += ASW_BAD(s->window[k] != 3);
        free(s->holes.hole); free(s->holes.rim); Arena_dispose(&arena);
    }
    /* a hole of 3 x 3 patches where the middle cut wants to run: it stays whole in one window, unless a hole costs nothing */
    for (int free_holes = 0; free_holes < 2; free_holes++) {
        Arena_T arena = Arena_new(); AswTest t; AswLimits l = {22, 1e9, 1e9}; const int hole[4] = {51, 54, 3, 6}; asw_test_roll(arena, &t, around, rows, columns, 40, 1, hole); AswSheet *s = &t.s;
        asw_measure(&t.run, t.axis, s); fails += ASW_BAD(asw_phase(arena, s) != 0 || asw_sheet(arena, &t.run, s, &l, free_holes ? 0 : ASM_WINDOW_HOLE_WEIGHT) != 0 || s->windows != 2);
        size_t crossed = 0; double size = 0, want = 0; for (int c = hole[0]; c < hole[1]; c++) want += 300*ASW_TAU*(400+60*(c+.5)/around)/around;
        for (size_t k = 0; k < s->holes.n; k++) { crossed += (size_t)s->holes.hole[k].crossed; size = fmax(size, s->holes.hole[k].area); }
        fails += ASW_BAD(!(fabs(size-want) < .15*want) || crossed != (size_t)free_holes || asw_test_parts(arena, s) != 0);
        free(s->holes.hole); free(s->holes.rim); Arena_dispose(&arena);
    }
    return fails;
}

/* A slit along the sheet: the two sides of a window hold together only through the windows beside it, and across the slit lies one pair that merely
 * fits.  A side as large as the other becomes a window of its own, a narrow or a short one goes to its neighbour; a real join in the slit's place
 * keeps the window whole. */
static int asw_test_slit(void)
{
    int fails = 0; const int around = 24, rows = 8, columns = 96;
    for (int which = 0; which < 4; which++) {                                  /* 0: a long slit with a pair that fits, 1: the same with a join, 2: a strip of the top row, tied on one side only, 3: the long slit under the top row */
        Arena_T arena = Arena_new(); AswTest t; AswLimits l = {12, 1e9, 1e9}; asw_test_roll(arena, &t, around, rows, columns, 40, 1, NULL); AswSheet *s = &t.s; size_t kept = 0; const int row = which > 1 ? 6 : 3, from = which == 2 ? 60 : 44;
        for (size_t e = 0; e < s->ne; e++) {
            const AswEdge j = s->edge[e]; int up = t.up[j.a] != t.up[j.b], c = t.column[j.b];
            if (up && t.up[j.a] == row && c >= from && c < 74) { if (which == 2 || c != 58) continue; s->edge[kept] = j; s->edge[kept++].fits = which != 1; continue; }
            if (which == 2 && !up && t.up[j.b] == 7 && c == from) continue;
            s->edge[kept++] = j;
        }
        s->ne = kept; asw_measure(&t.run, t.axis, s); fails += ASW_BAD(asw_phase(arena, s) != 0 || asw_sheet(arena, &t.run, s, &l, ASM_WINDOW_HOLE_WEIGHT) != 0);
        int bad = ASW_BAD(s->windows != (which ? 4u : 5u) || asw_test_parts(arena, s) != 0 || s->loose != 0); size_t strip = 0, other = 0; int32_t top = -1, low = -1; double most = 0;
        for (size_t k = 0; k < s->n; k++) {
            if (t.column[k] == 58 && t.up[k] == 1) low = s->window[k];
            if (t.column[k] == 58 && t.up[k] == (which == 3 ? 7 : 6)) top = s->window[k];
            if (which == 2 && t.up[k] == 7 && t.column[k] >= from && t.column[k] < 74) { strip++; other += s->window[k] != 0; }
        }
        for (size_t w = 0; w < s->windows; w++) most = fmax(most, s->row[w].bend);
        bad += ASW_BAD(which == 0 ? top == low || (top-low != 1 && low-top != 1) : which == 1 ? top != low : which == 2 ? !strip || other : top == low);      /* the halves follow each other; the strip lies with the outer end's window */
        bad += ASW_BAD(!(which == 2 ? most > 12 && most < 20 : which == 3 ? most > 12 && most < 25 : most <= 12.5));
        if (bad) fprintf(stderr, "    slit %d: %zu windows, %zu loose parts, %zu left, windows %d and %d, strip %zu of %zu elsewhere, bend at most %.2f\n", which, s->windows, asw_test_parts(arena, s), s->loose, (int)top, (int)low, other, strip, most);
        fails += bad; free(s->holes.hole); free(s->holes.rim); Arena_dispose(&arena);
    }
    return fails;
}

/* The whole step on a run, then the pack: the joins across windows are marked and no obligation any more, the tables are written, and the
 * windows lie side by side from the outer end inward */
static int asw_test_run(void)
{
    Arena_T arena = Arena_new(); int fails = 0; AswTest t; AswLimits l = {12, 1e8, 1e9}, wide = {90, 1e8, 1e9}; asw_test_roll(arena, &t, 24, 8, 96, 40, 1, NULL); AsmRun *run = &t.run; char dir[1024], path[1100];
    fails += ASW_BAD(asw_cut(run, t.axis, &wide, NULL, NULL) != 0 || run->window_sheet != NULL);                                       /* within the limits: untouched */
    for (size_t i = 0; i < run->n_rels; i++) fails += ASW_BAD(run->rels[i].flags != 0);
    if (ves_selftest_dir(dir, sizeof dir, "sheet_windows")) { Arena_dispose(&arena); return fails+1; }
    fails += ASW_BAD(asw_cut(run, t.axis, &l, NULL, dir) != 0 || !run->window_sheet || !run->window_number); size_t across = 0;
    for (size_t i = 0; run->window_number && i < run->n_rels; i++) {
        const AsmRelation *r = run->rels+i; int two = run->window_number[r->a] != run->window_number[r->b]; across += (size_t)two;
        fails += ASW_BAD(!!(r->flags & ASM_REL_WINDOW) != two || AsmField_relation_required(r) == two || AsmField_relation_torn(r));
    }
    fails += ASW_BAD(across < 24 || across > 60);                                                                              /* three cuts of 8 rows */
    const char *name[] = {"sheet_windows.csv", "sheet_windows_charts.csv", "sheet_windows_holes.csv", "sheet_windows_cuts.csv", "sheet_windows.json"}; const size_t least[] = {5, 769, 1, 25, 1};
    for (int k = 0; k < 5; k++) {
        snprintf(path, sizeof path, "%s/%s", dir, name[k]); FILE *f = fopen(path, "rb"); size_t lines = 0; int ch; while (f && (ch = fgetc(f)) != EOF) lines += ch == '\n';
        fails += ASW_BAD(!f || lines < least[k]); if (f) fclose(f);
    }
    AsmField *f = AsmField_new_local(arena, run, NULL, NULL); AnpStats st; fails += ASW_BAD(!f);
    if (f && run->window_number) {
        int kept = anp_pack_layout(run, f, 8, 0, &st, NULL, 1, t.axis, asv_piece_owners(arena, run, f), NULL, NULL); double lo[4], hi[4];
        fails += ASW_BAD(!kept || st.regions != 4); if (!kept) fprintf(stderr, "  the pack: %s\n", st.reason);
        for (int w = 0; w < 4; w++) { lo[w] = INFINITY; hi[w] = -INFINITY; }
        for (size_t c = 0; kept && c < run->n_charts; c++) for (size_t v = 0; v < 4; v++) {
            int w = run->window_number[c]; lo[w] = fmin(lo[w], f->uv[2*(f->vertex_offset[c]+v)]); hi[w] = fmax(hi[w], f->uv[2*(f->vertex_offset[c]+v)]);
        }
        for (int w = 0; kept && w < 3; w++) fails += ASW_BAD(!(lo[w+1] > hi[w]));
    }
    if (!fails) ves_selftest_clean(dir);
    Arena_dispose(&arena); return fails;
}

/* The row: the windows of a sheet side by side in their order, the sheet where its outer end lies, everything else as before */
static int asw_test_order(void)
{
    AnpRegion r[6]; memset(r, 0, sizeof r); int32_t sheet[6] = {-1, 1, 1, -1, 1, -1}, number[6] = {-1, 2, 0, -1, 1, -1}; const double lo[6] = {9, 1, 5, 6, 3, 2}, hi[6] = {9.5, 3, 8, 7, 5, 2.5}; int fails = 0;
    AsmRun run; memset(&run, 0, sizeof run); run.n_charts = 6; run.window_sheet = sheet; run.window_number = number;
    for (size_t k = 0; k < 6; k++) { r[k].root = k; r[k].turn_lo = lo[k]; r[k].turn_hi = hi[k]; }
    anp_window_keys(&run, r, 6); qsort(r, 6, sizeof *r, anp_window_order); const size_t want[6] = {0, 2, 4, 1, 3, 5};
    for (size_t k = 0; k < 6; k++) fails += ASW_BAD(r[k].root != want[k]);
    for (size_t k = 0; k < 6; k++) sheet[k] = number[k] = -1;
    anp_window_keys(&run, r, 6); qsort(r, 6, sizeof *r, anp_window_order); const size_t old[6] = {0, 3, 2, 4, 5, 1};
    for (size_t k = 0; k < 6; k++) fails += ASW_BAD(r[k].root != old[k]);
    return fails;
}

/* The parts of small sheets with angles and joins at random: moved as wholes they reach the least cost of all numberings (tried one by one), so
 * nothing more had to be cut; the kept joins that fit the places hold every part together and lead to no other; the parts are in order from the outer end */
static int asw_test_evidence(void)
{
    enum { N = 6, M = 6, O = 6, WAYS = 15625 }; int fails = 0, cut_some = 0, whole = 0; uint64_t seed = 12345;
#define ASW_NEXT() (seed = seed*6364136223846793005ull+1442695040888963407ull, (double)(seed >> 11)/9007199254740992.0)
    for (int trial = 0; trial < 120; trial++) {
        Arena_T arena = Arena_new(); AswSheet s; asw_open(arena, &s, N, M); s.open = ARENA_CALLOC(arena, O, sizeof *s.open); s.ne = M; s.no = trial%4 ? O : 0; const double way = trial%2 ? 1 : -1;
        for (int k = 0; k < N; k++) { s.theta[k] = ASW_NEXT()-.5; s.area[k] = 50+100*ASW_NEXT(); }
        for (int e = 0; e < M+O; e++) {
            AswEdge *j = e < M ? s.edge+e : s.open+(e-M); j->a = e < N-1 ? e : (int32_t)(ASW_NEXT()*N); j->b = e < N-1 ? e+1 : (j->a+1+(int32_t)(ASW_NEXT()*(N-1)))%N;      /* a chain, so the sheet is one, and others */
            if (e < M) { j->length = 5; s.price[e] = ASW_NEXT() < .2 ? 0 : 3*ASW_NEXT(); } else j->length = 4*ASW_NEXT();
        }
        fails += ASW_BAD(asw_phase(arena, &s)); for (int k = 0; k < N; k++) s.turn[k] *= way;
        if (asw_parts(arena, &s, way)) { fails += ASW_BAD(1); Arena_dispose(&arena); continue; }
        int m = M+(int)s.no, np = (int)s.parts, want[M+O], off[M+O]; const AswEdge *join[M+O]; double w[M+O], best = INFINITY, reach = INFINITY, at[N] = {0}, size[N] = {0};
        for (int e = 0; e < m; e++) {
            const AswEdge *j = join[e] = e < M ? s.edge+e : s.open+(e-M); double d = s.theta[j->b]-s.theta[j->a]; want[e] = d > .5 ? -1 : d < -.5 ? 1 : 0; off[e] = asw_off(&s, j, way); w[e] = e < M ? fmax(s.price[e], ASM_WINDOW_LEAST_PRICE) : j->length;
        }
        size_t root[N], pieces = 0; for (size_t k = 0; k < N; k++) root[k] = k;                    /* a kept join that does not fit may lie inside a part: its two sides then hang together another way round */
        for (int e = 0; e < M; e++) {
            const AswEdge *j = join[e]; double miss = way*(s.turn[j->b]-s.turn[j->a])-asw_wrap(s.theta[j->b]-s.theta[j->a]); fails += ASW_BAD(fabs(miss-off[e]) > 1e-9);
            if (!off[e] && s.part[j->a] == s.part[j->b]) { size_t u = apr_root(root, (size_t)j->a), v = apr_root(root, (size_t)j->b); if (u != v) root[u > v ? u : v] = u < v ? u : v; }
        }
        for (size_t k = 0; k < N; k++) pieces += apr_root(root, k) == k;
        fails += ASW_BAD(pieces != s.parts);
        for (int go = 0; go < WAYS; go++) {
            int x[N], left = go, inside = 1; double cost = 0, moved = 0; for (int k = 0; k < N; k++) { x[k] = left%5-2; left /= 5; inside &= k < np || x[k] == 0; }
            for (int e = 0; e < m; e++) { cost += w[e]*abs(x[join[e]->b]-x[join[e]->a]-want[e]); moved += w[e]*abs(off[e]+x[s.part[join[e]->b]]-x[s.part[join[e]->a]]); }
            best = fmin(best, cost); if (inside) reach = fmin(reach, moved);
        }
        for (int k = 0; k < N; k++) { at[s.part[k]] -= s.area[k]*s.turn[k]; size[s.part[k]] += s.area[k]; }
        for (int p = 0; p < np; p++) fails += ASW_BAD(!(size[p] > 0) || (p && at[p]/size[p] < at[p-1]/size[p-1]-1e-9));
        fails += ASW_BAD(!(fabs(reach-best) < 2e-2)); cut_some += np > 1; whole += np == 1;
        Arena_dispose(&arena);
    }
#undef ASW_NEXT
    fails += ASW_BAD(cut_some < 10 || whole < 10); return fails;
}

/* A roll of four turns that hangs together in its middle by two joins, while six open ones say that the inner half lies a turn away: it comes apart
 * there and only there; with weaker open joins, or without prices, it does not. */
static int asw_test_apart(void)
{
    int fails = 0; enum { AROUND = 24, ROWS = 8, COLUMNS = 96, MIDDLE = 48 }; char dir[1024], path[1100]; if (ves_selftest_dir(dir, sizeof dir, "sheet_parts")) return 1;
    for (int way = -1; way < 2; way += 2) for (int kind = 0; kind < 4; kind++) {                      /* 0: they outweigh the kept ones; 1: they do not; 2: no prices; 3: as 0 and cut into windows as well */
        Arena_T arena = Arena_new(); AswTest t; asw_test_roll(arena, &t, AROUND, ROWS, COLUMNS, 40, way, NULL); AsmRun *run = &t.run; AswLimits l = {kind == 3 ? 12 : 90, 1e8, 1e9}; size_t nr = run->n_rels, left = 0;
        AsmRelation *rels = ARENA_CALLOC(arena, nr+6, sizeof *rels); double *price = ARENA_ALLOC(arena, (nr+6)*sizeof *price); memcpy(rels, run->rels, nr*sizeof *rels); run->rels = rels;
        for (size_t i = 0; i < nr; i++) {
            AsmRelation *r = rels+i; int a = t.column[r->a], b = t.column[r->b], across = (a == MIDDLE-1 && b == MIDDLE) || (b == MIDDLE-1 && a == MIDDLE); price[i] = 3;
            if (across && t.up[r->a] >= 2) { r->continuity = 0; price[i] = -1; } else left += (size_t)across;
        }
        for (int k = 0; k < 6; k++) {
            AsmRelation *r = rels+run->n_rels; r->corr_first = -1; r->a = r->b = -1; price[run->n_rels++] = kind == 1 ? .9 : 3;
            for (size_t c = 0; c < run->n_charts; c++) if (t.up[c] == k+1) { if (t.column[c] == MIDDLE-1) r->a = (int32_t)c; else if (t.column[c] == MIDDLE+AROUND) r->b = (int32_t)c; }
        }
        fails += ASW_BAD(left != 2 || asw_cut(run, t.axis, &l, kind == 2 ? NULL : price, dir) != 0);
        int apart = kind == 0 || kind == 3; size_t across = 0; int32_t most = -1; fails += ASW_BAD((run->window_number != NULL) != apart);
        for (size_t i = 0; run->window_number && i < nr; i++) {
            const AsmRelation *r = rels+i; int two = run->window_number[r->a] != run->window_number[r->b], middle = (t.column[r->a] < MIDDLE) != (t.column[r->b] < MIDDLE);
            across += (size_t)(two && r->continuity); fails += ASW_BAD((middle && !two) || (r->continuity && !!(r->flags & ASM_REL_WINDOW) != two));
        }
        for (size_t c = 0; run->window_number && c < run->n_charts; c++) {
            int outer = t.column[c] >= MIDDLE; most = run->window_number[c] > most ? run->window_number[c] : most;
            if (kind == 0) fails += ASW_BAD(run->window_number[c] != !outer);                          /* the outer half first */
        }
        if (kind == 0) fails += ASW_BAD(across != 2 || most != 1);
        if (kind == 3) fails += ASW_BAD(most != 3 || across <= 2);                                      /* 40 degrees in two parts of 20: two windows each */
        for (int k = 0; apart && k < 3; k++) {
            static const char *const name[3] = {"sheet_parts.csv", "sheet_parts_joins.csv", "sheet_windows_cuts.csv"}; char line[512]; size_t rows = 0, evidence = 0; snprintf(path, sizeof path, "%s/%s", dir, name[k]); FILE *f = fopen(path, "rb"); double v[9] = {0};
            while (f && fgets(line, sizeof line, f)) { rows++; evidence += strstr(line, ",evidence") != NULL; if (k == 1 && rows > 1) { char *x = line; for (int q = 0; q < 9; q++) { v[q] += strtod(x, &x); x += *x == ','; } } }
            if (f) fclose(f);
            fails += ASW_BAD(!f || (k == 0 && rows != 3) || (k == 1 && (rows != 3 || v[4] != 2 || fabs(v[6]-6) > 1e-9 || v[7] != 6 || fabs(v[8]-18) > 1e-9)) || (k == 2 && evidence != 2));
        }
        Arena_dispose(&arena);
    }
    /* the table of prices: read by its headings, refused when it is another layout's */
    AsmRun few; memset(&few, 0, sizeof few); AsmRelation r[3]; memset(r, 0, sizeof r); double price[3]; few.rels = r; few.n_rels = 3; for (int k = 0; k < 3; k++) { r[k].a = k; r[k].b = k+5; }
    snprintf(path, sizeof path, "%s/prices.csv", dir); static const char *const text[4] = {"relation,a,b,class,own_step,odds\n0,0,5,1,-1.5,10.5\n2,2,7,3,0.2,-0.75\n", "relation,a,b,class,own_step,odds\r\n0,0,5,1,-1.5,3\r\n1,1,7,3,0.2,2\r\n", "relation,a,b,class\n0,0,5,1\n", "relation,a,b,odds\n7,0,5,1\n"};
    fprintf(stderr, "[sheet windows selftest] three refused tables follow\n");
    for (int k = 0; k < 4; k++) {
        FILE *f = fopen(path, "wb"); fails += ASW_BAD(!f || fputs(text[k], f) < 0); if (f) fclose(f);
        int rc = asw_prices(&few, path, price); fails += ASW_BAD((rc != 0) != (k > 0) || (!k && (price[0] != ASM_WINDOW_MOST_PRICE || price[1] != -1 || price[2] != 0)));
    }
    if (!fails) ves_selftest_clean(dir);
    return fails;
}

static int asw_selftest(void)
{
    int fails = asw_test_evidence()+asw_test_divide()+asw_test_sheet()+asw_test_slit()+asw_test_run()+asw_test_apart()+asw_test_order();
    fprintf(stderr, "[sheet windows selftest] %d failure(s)\n", fails);
    return fails;
}

/* `sheet_assemble --windows-selftest`: the tests of this step alone (they are part of --selftest too) */
int AsmRepair_windows_selftest(void) { return asw_selftest(); }
