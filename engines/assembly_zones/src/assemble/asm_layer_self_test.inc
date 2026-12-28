/* asm_layer_self_test.inc -- (2026-12-25, vesuvius-c-a0) the unit tests of asm_layer_self.inc. */

enum { ALA_SELF_TEST_ROUND = 30, ALA_SELF_TEST_COPIES = 12 };

/* Three sheets of 30 patches each around the axis, 4 degrees and 12 vox apart; every patch is joined to the next two of its sheet.  Twelve patches of the
 * middle sheet were found twice (2.4 vox off, joined to the same neighbours).  Every seventh patch is also joined to the next sheet, through a seam that
 * steps by 2 vox.  Pairs: neighbouring sheets, the first over the third, the copies; every eleventh names the wrong side. */
typedef struct AlaSelfTest { AlaPlaceTest q; int nc, nr, nl, wrong_from; uint8_t *leaf, *allowed; } AlaSelfTest;
static void ala_self_test_make(Arena_T arena, AlaSelfTest *t)
{
    enum { R = ALA_SELF_TEST_ROUND, C = ALA_SELF_TEST_COPIES, NC = 3*R+C }; static double rad[NC], deg[NC]; static uint8_t flip[NC]; static int ends[8*NC][2], over[8*NC][2]; static double gap[8*NC]; int nr = 0, nl = 0;
    for (int s = 0; s < 3; s++) for (int i = 0; i < R; i++) { rad[s*R+i] = 100+12*s; deg[s*R+i] = 4*i; flip[s*R+i] = (uint8_t)((s+i)%3 == 0); }
    for (int k = 0; k < C; k++) { rad[3*R+k] = 114.4; deg[3*R+k] = 4*(2*k+2); flip[3*R+k] = 0; }
    for (int s = 0; s < 3; s++) for (int i = 0; i < R; i++) for (int j = 1; j < 3; j++) if (i+j < R) { ends[nr][0] = s*R+i; ends[nr++][1] = s*R+i+j; }
    for (int k = 0; k < C; k++) for (int j = -1; j < 2; j++) if (j) { ends[nr][0] = 3*R+k; ends[nr++][1] = R+2*k+2+j; }
    t->wrong_from = nr;
    for (int s = 0; s < 2; s++) for (int i = 0; i+1 < R; i++) if ((3*s+i)%3 == 1) { ends[nr][0] = s*R+i; ends[nr++][1] = (s+1)*R+i+1; }
    for (int s = 0; s < 2; s++) for (int i = 0; i < R; i++) for (int j = -1; j < 2; j++) if (i+j >= 0 && i+j < R) { over[nl][0] = s*R+i; over[nl][1] = (s+1)*R+i+j; gap[nl++] = 12; }
    for (int i = 0; i < R; i++) { over[nl][0] = i; over[nl][1] = 2*R+i; gap[nl++] = 24; }
    for (int k = 0; k < C; k++) { over[nl][0] = R+2*k+2; over[nl][1] = 3*R+k; gap[nl++] = 2.4; }
    t->nc = NC; t->nr = nr; t->nl = nl; ala_place_make(arena, &t->q, NC, nr, nl, rad, deg, flip); t->leaf = ARENA_ALLOC(arena, NC); t->allowed = ARENA_ALLOC(arena, (size_t)nr); memset(t->leaf, 1, NC); memset(t->allowed, 1, (size_t)nr);
    for (int i = 0; i < nr; i++) {
        AsmRelation *r = t->q.t.rel+i; int bad = i >= t->wrong_from; ala_regroup_join(r, ends[i][0], ends[i][1], bad && i%2 ? ASM_REL_WEAK : i%5 == 0 ? ASM_REL_SHORT : 0, 6+i%7, 60+i%11);
        r->normal_gap = bad ? 2+.05*(i%4) : .1*(i%4); r->rms = bad ? 1.2 : .4+.1*(i%5); r->mean_gap = .5+.1*(i%6);
    }
    for (int k = 0; k < nl; k++) ala_place_over(&t->q, k, over[k][0], over[k][1], k%11 == 5 && gap[k] > 10 ? -gap[k] : gap[k], gap[k] > 20 ? 2 : 1, flip);
}

static double ala_blocks_peak(void);   /* asm_layer_blocks_test.inc */

/* the next n numbers of a table's column into col[]; 0 when the file ends before */
static int ala_self_column(FILE *fp, float *col, size_t n) { return fread(col, sizeof *col, n, fp) == n; }

static int ala_self_save(const char *path, const char *end, const void *data, size_t size, size_t n)
{ char name[2048]; snprintf(name, sizeof name, "%s.%s", path, end); FILE *fp = fopen(name, "wb"); int bad = !fp; if (fp) { bad = fwrite(data, size, n, fp) != n; bad |= fclose(fp) != 0; } return bad; }

/* (not a test: with VESUVIUS_LAYER_SELF_BENCH="file;threads") the prices a box of any size sets itself, from a table of its joins and pairs (scripts/c42_table.py), and the one
 * solve with them.  Settings: VESUVIUS_LAYER_SELF and VESUVIUS_LAYER_PLACE.  Writes file.numbers (a chart's number), file.odds (a join's) and file.tied (a chart's group at each threshold). */
static void ala_self_bench(const char *arg)
{
    char path[1024]; snprintf(path, sizeof path, "%s", arg); char *cut = strrchr(path, ';'); int workers = cut ? (int)strtol(cut+1, NULL, 10) : 1; if (cut) *cut = 0;
    FILE *fp = fopen(path, "rb"); uint64_t head[8] = {0}; if (!fp || workers < 1 || fread(head, 8, 8, fp) != 8 || head[0] != 31000002) { fprintf(stderr, "  SELF bench %s: not readable\n", path); if (fp) fclose(fp); return; }
    size_t nc = (size_t)head[1], nr = (size_t)head[2], np = (size_t)head[3], most = nc > np ? nc : np, nd = 0; most = most > nr ? most : nr; Arena_T arena = Arena_new(); double begin = ves_clock_sec();
    AsmRun run; memset(&run, 0, sizeof run); run.n_charts = nc; run.charts = ARENA_CALLOC(arena, nc, sizeof *run.charts); run.n_rels = nr; run.rels = ARENA_CALLOC(arena, nr, sizeof *run.rels); run.n_layers = np; run.layers = ARENA_CALLOC(arena, np, sizeof *run.layers);
    float *col = ARENA_ALLOC(arena, most*sizeof *col); int8_t *cls = ARENA_ALLOC(arena, nr); double *measure = ARENA_ALLOC(arena, 3*nr*sizeof *measure), *d = ARENA_ALLOC(arena, np*sizeof *d); uint8_t *mask = ARENA_ALLOC(arena, nc); memset(mask, 1, nc);
    AlaPlaceAsk q; memset(&q, 0, sizeof q); q.link = ARENA_ALLOC(arena, nr*sizeof *q.link); q.pair = ARENA_ALLOC(arena, np*sizeof *q.pair); q.turns = ARENA_ALLOC(arena, (nr+np)*sizeof *q.turns); q.side = ARENA_ALLOC(arena, np*sizeof *q.side); q.links = nr;
    int io = ala_self_column(fp, col, nc); for (size_t c = 0; c < nc; c++) run.charts[c].area3d = (double)col[c];
    for (int f = 0; f < 12 && io; f++) {                                                /* a, b, class, seam length, fit error, mean gap, normal gap, matches, levels, far, own step, turns */
        io = ala_self_column(fp, col, nr);
        for (size_t i = 0; i < nr && io; i++) {
            AsmRelation *r = run.rels+i; double v = (double)col[i];
            if (f == 0) r->a = (int32_t)v; else if (f == 1) r->b = (int32_t)v; else if (f == 2) cls[i] = (int8_t)v; else if (f == 3) r->seam_len = v; else if (f == 4) r->rms = v; else if (f == 5) r->mean_gap = v;
            else if (f == 6) r->normal_gap = v; else if (f == 7) r->corr_count = (int32_t)v; else if (f < 11) measure[3*i+(size_t)(f-8)] = v; else { q.turns[i] = (int32_t)v; q.link[i] = i; }
        }
    }
    float *side = ARENA_ALLOC(arena, np*sizeof *side), *turns = ARENA_ALLOC(arena, np*sizeof *turns);
    for (int f = 0; f < 7 && io; f++) {                                                 /* a, b, distance, order, hits, side, turns */
        float *to = f == 5 ? side : f == 6 ? turns : col; io = ala_self_column(fp, to, np);
        for (size_t i = 0; i < np && io && f < 5; i++) {
            AsmLayerPair *l = run.layers+i; double v = (double)col[i];
            if (f == 0) l->a = (int32_t)v; else if (f == 1) l->b = (int32_t)v; else if (f == 2) l->d_median = v; else if (f == 3) l->k = (int8_t)v; else l->count = (int32_t)v;
        }
    }
    fclose(fp); if (!io) { fprintf(stderr, "  SELF bench %s: ends too early\n", path); Arena_dispose(&arena); return; }
    for (size_t i = 0; i < np; i++) { const AsmLayerPair *l = run.layers+i; if (l->k <= 1 && l->count >= 5 && ala_stack_pair(&run, l, mask) && isfinite(l->d_median)) d[nd++] = l->d_median; }
    if (nd) qsort(d, nd, sizeof *d, ala_place_double_order);
    q.pitch = nd ? d[nd/2] : 1;
    for (size_t i = 0; i < np; i++) if (ala_stack_pair(&run, run.layers+i, mask)) { q.side[q.pairs] = (double)side[i]; q.turns[nr+q.pairs] = (int32_t)turns[i]; q.pair[q.pairs++] = i; }
    AlaSelf st; AlaPlace place; memset(&st, 0, sizeof st); memset(&place, 0, sizeof place); st.joins = nr; st.pairs = q.pairs;
    if (!ala_self_read(getenv("VESUVIUS_LAYER_SELF"), &st.rounds, &st.least)) ala_self_read("3", &st.rounds, &st.least);
    if (!ala_place_read(getenv("VESUVIUS_LAYER_PLACE"), &place.stack, &place.beyond, &place.least, &place.reach, &place.attach)) ala_place_read(".3,1.333,0,2", &place.stack, &place.beyond, &place.least, &place.reach, &place.attach);
    fprintf(stderr, "  SELF bench: %zu charts, %zu joins, %zu of %zu pairs, pitch %.2f vox, read in %.1f s; %d rounds, held by %g, %d threads\n", nc, nr, q.pairs, np, q.pitch, ves_clock_sec()-begin, st.rounds, st.least, workers);
    size_t all = nr+q.pairs; double *join = ARENA_ALLOC(arena, nr*sizeof *join), *pair = ARENA_ALLOC(arena, (q.pairs+1)*sizeof *pair); begin = ves_clock_sec();
    AlaSelfSays says = {ARENA_CALLOC(arena, all+1, sizeof *says.off), ARENA_CALLOC(arena, all+1, sizeof *says.alone), ARENA_CALLOC(arena, all+1, sizeof *says.group)}; AlaSelfCells n; memset(&n, 0, sizeof n);
    ala_self_drop(); int bad = ala_self_rounds(arena, &run, &q, cls, measure, &place, workers, join, pair, &says, &n, &st);
    fprintf(stderr, "  SELF bench: status %d, %.1f s, a turn leads %s, peak so far %.2f GB\n", bad, ves_clock_sec()-begin, st.turn < 0 ? "in" : "out", ala_blocks_peak());
    for (int k = 0; k < st.rounds && !bad; k++) fprintf(stderr, "  SELF bench: round %d: the rest speaks about %zu joins, %.2f%% of them wrong, and about %zu pairs, %.2f%% in the wrong order; the joins' prices moved by %.3f, %d turns\n", k+1,
        st.told[k], st.told[k] ? 100*(double)st.wrong[k]/(double)st.told[k] : 0, st.pairs_told[k], st.pairs_told[k] ? 100*(double)st.pairs_wrong[k]/(double)st.pairs_told[k] : 0, st.moved[k], st.steps[k]);
    if (!bad) {
        for (int j = 0; j < 2; j++) {
            fprintf(stderr, "%s the rest is mistaken about a %s where 2, 4, 8, 16, 32 holds:", j ? "\n  SELF bench:" : "  SELF bench:", j ? "pair" : "join"); const double *p = j ? st.pairs_miss : st.miss;
            for (int f = 0; f < 3; f++) { fprintf(stderr, " | %s contradicted", f == 0 ? "nothing else" : f == 1 ? "a tenth" : "a third"); for (int k = 2; k < 33; k *= 2) fprintf(stderr, " %.2f%%", 100*ala_self_miss_at(p, k, f == 0 ? 0 : f == 1 ? .1 : 1/3.)); }
        }
        fprintf(stderr, "\n"); for (int r = 0; r < ALA_SELF_ROWS; r++) { fprintf(stderr, "  SELF bench: pairs from %.2f pitches:", ala_self_distance[r]); for (int h = 0; h < ALA_SELF_HITS; h++) fprintf(stderr, " %.2f", ala_self_pairs.z[r][h]); fprintf(stderr, "\n"); }
        fprintf(stderr, "  SELF bench: price "); for (int k = 0; k < ALA_SELF_TERMS; k++) fprintf(stderr, "%s%.4f", k ? "," : "", ala_self_price.c[k]);
        fprintf(stderr, " medians %.3f,%.3f,%.3f\n", ala_self_price.median[0], ala_self_price.median[1], ala_self_price.median[2]); begin = ves_clock_sec();
        float *odds = ARENA_ALLOC(arena, nr*sizeof *odds); AlaPlaceSum s; ala_place_sum_make(arena, all, &s); size_t *of = ARENA_ALLOC(arena, nr*sizeof *of), joins = 0, against = 0; int32_t *x = ARENA_ALLOC(arena, nc*sizeof *x), left[2] = {0, 0}; L1SyncStats ls; memset(&ls, 0, sizeof ls);
        for (size_t k = 0; k < nr; k++) {
            odds[k] = (float)ala_self_odds(&run, run.rels+k, cls[k], measure[3*k], measure[3*k+1], measure[3*k+2]); if (odds[k] < 0) { against++; continue; }
            ala_place_add_join(&run, &q, k, fmin(fmax((double)odds[k], .05), 9.2), &s); of[joins++] = k;
        }
        for (size_t k = 0; k < q.pairs; k++) {
            const AsmLayerPair *l = run.layers+q.pair[k]; double z = ala_place_weight(l, q.pitch)*place.stack; if (fabs(z) < .05*place.stack || (z > 0 && !(fabs(q.side[k]) >= ALA_PLACE_SURE_SIDE))) continue;
            ala_place_add_pair(&run, &q, k, z, ala_place_beyond(&place, l, q.pitch), &s);
        }
        bad = ala_place_solve(arena, nc, &s, st.turn, x, &ls, left); size_t open = 0, kept = 0; int32_t *label = ARENA_ALLOC(arena, 7*nc*sizeof *label); double *area = ARENA_ALLOC(arena, nc*sizeof *area);
        fprintf(stderr, "  SELF bench: the one solve: status %d, %zu joins offered, %zu against them, %zu pairs, %.1f s, peak so far %.2f GB\n", bad, joins, against, s.m-joins, ves_clock_sec()-begin, ala_blocks_peak());
        for (size_t e = 0; e < joins && !bad; e++) { if (x[s.b[e]]-x[s.a[e]] != ala_place_target(&s, e, st.turn)) { open++; continue; } s.a[kept] = s.a[e]; s.b[kept] = s.b[e]; s.up[kept] = s.up[e]; kept++; }
        static const double least[7] = {.01, 2, 3, 4, 6, 8, 10};
        for (int t = 0; t < 7 && !bad; t++) {
            int weak = 0; begin = ves_clock_sec(); int32_t *g = label+(size_t)t*nc; bad |= L1Sync_tied((int32_t)nc, (int32_t)kept, s.a, s.b, s.up, ALA_PLACE_UNITS, least[t], g, &weak) != 0; memset(area, 0, nc*sizeof *area); size_t cut_ = 0; double big = 0;
            for (size_t e = 0; e < kept; e++) cut_ += g[s.a[e]] != g[s.b[e]];
            for (size_t c = 0; c < nc; c++) { area[g[c]] += run.charts[c].area3d; big = fmax(big, area[g[c]]); }
            fprintf(stderr, "  SELF bench: tied by %g: %zu joins open and %zu more, the largest group %.4g vox^2, %.1f s\n", least[t], open, cut_, big, ves_clock_sec()-begin);
        }
        bad |= ala_self_save(path, "numbers", x, sizeof *x, nc) | ala_self_save(path, "odds", odds, sizeof *odds, nr) | ala_self_save(path, "tied", label, sizeof *label, 7*nc);
        fprintf(stderr, "  SELF bench: %s\n", bad ? "FAILED" : "written");
    }
    ala_self_drop(); Arena_dispose(&arena);
}

static int ala_selftest_self(void)
{
    if (getenv("VESUVIUS_LAYER_SELF_BENCH")) ala_self_bench(getenv("VESUVIUS_LAYER_SELF_BENCH"));
    Arena_T arena = Arena_new(); int one = 0, two = 0, three = 0, four = 0, rounds = 7; double least = 7, saved[ALA_ODDS]; memcpy(saved, ala_odds_table, sizeof saved); ala_given_drop(); ala_self_drop();
    static const char *const no[8] = {"", "0", "11", "x", "3,", "3,0", "3,4,", "3,1001"};
    one += ala_self_read(NULL, &rounds, &least); for (int k = 0; k < 8; k++) one += ala_self_read(no[k], &rounds, &least);
    one += rounds != 7 || least != 7 || !ala_self_read("3", &rounds, &least) || rounds != 3 || least != ALA_SELF_LABEL || !ala_self_read("10,2.5", &rounds, &least) || rounds != 10 || least != 2.5;
    {   /* the regression: one yes-or-no measure, 90 right and 10 wrong without it, 30 right and 70 wrong with it: log odds ln(10/90) and ln(70/30) */
        enum { N = 10400, K = ALA_SELF_TERMS }; float *row = ARENA_CALLOC(arena, N*K, sizeof *row), *wrong = ARENA_ALLOC(arena, N*sizeof *wrong);
        for (size_t i = 0; i < N; i++) {
            size_t k = i%208; float *v = row+i*ALA_SELF_TERMS; v[0] = 1; v[7] = 2.5f; v[3] = k >= 100 && k < 200 ? 1.f : 0.f; wrong[i] = k >= 200 ? -1.f : (float)(k < 100 ? k < 10 : k < 170);   /* v[7] never changes: it gets no say */
            if (k >= 200) v[3] = 9;
        }
        double c[2][ALA_SELF_TERMS]; int steps[2] = {0, 0}; memset(c, 0, sizeof c);
        if (ala_self_fit(row, K, wrong, NULL, N, 1, 0, c[0], steps) || ala_self_fit(row, K, wrong, NULL, N, 3, 0, c[1], steps+1) || memcmp(c[0], c[1], sizeof c[0]) || steps[0] != steps[1]) two |= 1;
        if (fabs(c[0][0]-log(1/9.)) > 1e-5 || fabs(c[0][3]-log(7/3.)+log(1/9.)) > 1e-5 || fabs(c[0][7]) > 1e-9 || fabs(c[0][5]) > 1e-9) two |= 2;
        int again = 0; if (ala_self_fit(row, K, wrong, NULL, N, 2, 0, c[0], &again) || again > 1) two |= 4;                               /* started at its own answer it is done at once */
        double held[ALA_SELF_TERMS] = {0}; if (ala_self_fit(row, K, wrong, NULL, 208, 1, 2, held, NULL) || !(held[3] > 2.6 && held[3] < 3.03)) two |= 8;   /* 200 labels, held a little */
        for (size_t i = 0; i < 208; i++) if (wrong[i] >= 0) wrong[i] = row[i*ALA_SELF_TERMS+3] > 0 ? 1.f : 0.f;                             /* told apart without an error: still an answer */
        memset(held, 0, sizeof held); if (ala_self_fit(row, K, wrong, NULL, 208, 1, 2, held, NULL) || !(held[3] > 4 && held[3] < 40)) two |= 16;
        for (size_t i = 0; i < N; i++) wrong[i] = -1;
        if (!ala_self_fit(row, K, wrong, NULL, N, 1, 2, held, NULL)) two |= 32;
        static const float few[4] = {1, 0, 1, 1}, share[2] = {.1f, .7f}; static const double many[2] = {100, 100}; double line[2] = {0, 0};   /* the same labels as two rows that count a hundred times each */
        if (ala_self_fit(few, 2, share, many, 2, 1, 0, line, NULL) || fabs(line[0]-log(1/9.)) > 1e-5 || fabs(line[1]-log(7/3.)+log(1/9.)) > 1e-5) two |= 64;
    }
    {   /* labels that are themselves mistaken, the less often the more holds and the quieter it is around: 1/(1+exp(-(-.5-sqrt(h)+4 sqrt(u)))).  Of the joins without a measure 1 in 1000 is wrong, with it 1
         * in 5.  The plain regression makes the first ones 40 and more of 1000; asked together with the mistakes both come out as they are, and so do the mistakes; the threads do not matter; the pairs' cells the same way */
        enum { N = 160000 }; static const double truth[3] = {-.5, -1, 4}, own[2] = {.001, .2}; double c[2][ALA_SELF_TERMS], p[2][3] = {{0, -1, 0}, {0, -1, 0}}, plain[ALA_SELF_TERMS]; int turns[2] = {0, 0}; Arena_Mark mark = Arena_save(arena);
        float *row = ARENA_CALLOC(arena, (size_t)N*ALA_SELF_TERMS, sizeof *row), *hard = ARENA_ALLOC(arena, N*sizeof *hard); int8_t *said = ARENA_ALLOC(arena, N); uint16_t *state = ARENA_ALLOC(arena, N*sizeof *state); AlaSelfSaid *of = ARENA_CALLOC(arena, 1, sizeof *of); AlaSelfCells n; memset(&n, 0, sizeof n);
        for (int i = 0; i < N; i++) {                                              /* 2 kinds x 8 steps of firmness x 4 of unrest, 2500 each, the first so many of them called wrong */
            int kind = i%2, at = (11+4*((i/2)%8))*ALA_SELF_UNREST+5*((i/16)%4), k = i/64; double e = ala_self_miss(truth, at), q = e+(1-2*e)*own[kind]; float *v = row+(size_t)i*ALA_SELF_TERMS; v[0] = 1; v[6] = (float)kind; said[i] = k < q*2500-.5; hard[i] = (float)said[i]; state[i] = (uint16_t)at;
            int r = kind ? 6 : 10; of->of[r][3][at][said[i]]++; n.told[r][3]++;
        }
        for (int k = 0; k < 2; k++) { memset(c[k], 0, sizeof c[k]); c[k][0] = -3; if (ala_self_doubt(row, said, state, N, k ? 3 : 1, 0, c[k], p[k], turns+k)) two |= 128; }
        if (memcmp(c[0], c[1], sizeof c[0]) || memcmp(p[0], p[1], sizeof p[0]) || turns[0] != turns[1] || turns[0] < 1) two |= 256;
        double without = ala_self_chance(c[0][0]), with = ala_self_chance(c[0][0]+c[0][6]); if (!(without < .0025) || fabs(with-.2) > .01) two |= 512;
        for (int f = 11; f < 43; f += 8) for (int u = 0; u < 16; u += 5) { int at = f*ALA_SELF_UNREST+u; if (fabs(ala_self_miss(p[0], at)-ala_self_miss(truth, at)) > .1*ala_self_miss(truth, at)+.0005) two |= 1024; }
        memset(plain, 0, sizeof plain); if (ala_self_fit(row, ALA_SELF_TERMS, hard, NULL, N, 2, 0, plain, NULL) || !(ala_self_chance(plain[0]) > .02)) two |= 2048;
        double pairs[3] = {0, -1, 0}; int more = 0; if (ala_self_doubt_pairs(of, &n, pairs, &more) || !(n.wrong[10][3] < .003*(double)n.told[10][3]) || fabs(n.wrong[6][3]/(double)n.told[6][3]-.2) > .01 || more < 1) two |= 4096;
        memset(of, 0, sizeof *of); memset(&n, 0, sizeof n); if (ala_self_doubt_pairs(of, &n, pairs, &more) || n.wrong[10][3] > 0) two |= 8192;       /* nothing said: nothing wrong */
        if (ala_self_firm(0) || ala_self_firm(-1) || ala_self_firm(4) != 16 || ala_self_firm(61.9) != 62 || ala_self_firm(62.1) != 63 || ala_self_firm(HUGE_VAL) != 63 || ala_self_unrest(0) || ala_self_unrest(.25) != 16 || ala_self_unrest(1) != 31) two |= 16384;
        /* four patches in a row: the joins 0-1 (held by 9) and 1-2 (by 16) are contradicted, 2-3 is not, a pair 0-2 at one pitch is; a join held by 1 has no say; one's own word does not count */
        AsmRun four_run; AsmRelation rel[4]; AsmLayerPair over; memset(&four_run, 0, sizeof four_run); memset(rel, 0, sizeof rel); memset(&over, 0, sizeof over); four_run.n_charts = 4; four_run.rels = rel; four_run.n_rels = 4; four_run.layers = &over; four_run.n_layers = 1;
        for (int k = 0; k < 4; k++) { rel[k].a = k%3; rel[k].b = k%3+1; }
        over.a = 0; over.b = 2; over.d_median = 12; size_t link[4] = {0, 1, 2, 3}, pair = 0; double side = 1, alone[5] = {9, 16, 9, 1, 100}, group[5] = {HUGE_VAL, HUGE_VAL, HUGE_VAL, HUGE_VAL, 25}; int32_t off[5] = {1, -1, 0, 1, -1}; int8_t cls[4] = {1, 2, 1, 1}; uint16_t got[5];
        AlaPlaceAsk ask; memset(&ask, 0, sizeof ask); ask.links = 4; ask.pairs = 1; ask.link = link; ask.pair = &pair; ask.side = &side; ask.pitch = 12; AlaSelfSays word = {off, alone, group}; ala_self_states(arena, &four_run, &ask, &word, cls, 2, got);
        static const double part[5] = {1.02/2, 1.02/2, 2.02/3, 2.02/3, 1.02/2};   /* 0-1: patch 0 has the pair, patch 1 the join 1-2 (1 of 1 each); 1-2: 1 of 1, and 1 of 2; 2-3: 2 of 2; the weak join 0-1: 2 of 2; the pair: 1 of 1, and 1 of 2 */
        static const double firm[5] = {9, 16, 9, 1, 25}; for (int k = 0; k < 5; k++) if (got[k] != ala_self_firm(firm[k])*ALA_SELF_UNREST+ala_self_unrest(part[k])) two |= 32768;
        if (two >= 128) fprintf(stderr, "  SELF: found %.5f and %.4f, mistaken %.3f %.3f %.3f, plain %.4f, %d turns; states %d %d %d %d %d\n", without, with, p[0][0], p[0][1], p[0][2], ala_self_chance(plain[0]), turns[0], got[0], got[1], got[2], got[3], got[4]);
        Arena_restore(arena, mark);
    }
    {   /* the pairs: nothing told says nothing; many in order weigh more than few; mostly one number says so */
        AlaSelfCells n; double z[ALA_SELF_ROWS][ALA_SELF_HITS]; memset(&n, 0, sizeof n); ala_self_weigh(&n, z);
        for (int r = 0; r < ALA_SELF_ROWS; r++) for (int h = 0; h < ALA_SELF_HITS; h++) if (fabs(z[r][h]) > 1e-9) three |= 1;
        n.told[10][3] = 1000; n.wrong[10][3] = 10; n.told[10][0] = 40; n.wrong[10][0] = 10; n.told[1][2] = 50; n.wrong[1][2] = 45; ala_self_weigh(&n, z);
        if (!(z[10][3] > 4 && z[10][3] < 4.6) || !(z[10][0] > 1 && z[10][0] < 2.5) || !(z[1][2] < -1.5 && z[1][2] > -2.3) || !(z[12][3] > 3) || !(z[1][0] < 0)) three |= 2;
        int r = 0, h = 0; ala_self_cell(.61, 12, &r, &h); if (r != 6 || h != 3) three |= 4;
        ala_self_cell(.609, 11, &r, &h); if (r != 5 || h != 2) three |= 8;
        ala_self_cell(50, 1000, &r, &h); if (r != ALA_SELF_ROWS-1 || h != ALA_SELF_HITS-1) three |= 16;
        ala_self_cell(0, 0, &r, &h); if (r || h) three |= 32;
    }
    {   /* the box: its own prices tell the joins between the sheets from the others, find the copies and open what is wrong; one or four threads, the same prices */
        AlaSelfTest t; ala_self_test_make(arena, &t); AlaPlace place; AlaSelf st[2]; memset(&place, 0, sizeof place); memset(st, 0, sizeof st); place.stack = .3; place.beyond = .667; place.reach = 3;
        float *odds = ARENA_ALLOC(arena, (size_t)t.nr*sizeof *odds); double weights[ALA_SELF_ROWS][ALA_SELF_HITS]; char folder[1024]; if (ves_selftest_dir(folder, sizeof folder, "layer_self")) four |= 1;
        for (int k = 0; k < 2; k++) {
            st[k].rounds = 3; st[k].least = 4;
            if (ala_self_measure(arena, &t.q.t.run, t.leaf, &t.q.ax, &place, k ? 4 : 1, t.allowed, k ? folder : NULL, st+k) || !ala_self_price.on || !ala_self_pairs.on || ala_given.n != (size_t)t.nr) { four |= 2; break; }
            if (!k) { memcpy(odds, ala_given.odds, (size_t)t.nr*sizeof *odds); memcpy(weights, ala_self_pairs.z, sizeof weights); }
            else if (memcmp(odds, ala_given.odds, (size_t)t.nr*sizeof *odds) || memcmp(weights, ala_self_pairs.z, sizeof weights)) four |= 4;
        }
        if (!four) {
            double low = 99, high = -99; for (int i = 0; i < t.nr; i++) { double z = (double)ala_given.odds[i]; if (i < t.wrong_from) low = fmin(low, z); else high = fmax(high, z); }
            if (!(low > 1 && high < 0)) four |= 8;
            if (st[1].told[2] < (size_t)(.7*t.nr) || st[1].wrong[2] < (size_t)(.7*(t.nr-t.wrong_from)) || st[1].wrong[2] > (size_t)(t.nr-t.wrong_from)+4 || st[1].against != (size_t)(t.nr-t.wrong_from)) four |= 16;
            if (!(ala_place_weight(t.q.t.layer, 12) > 1) || !(ala_place_weight(t.q.t.layer+t.nl-1, 12) < -1)) four |= 32;
            int32_t number[3*ALA_SELF_TEST_ROUND+ALA_SELF_TEST_COPIES]; static const double none[ALA_ODDS] = {0}; uint8_t *use = ARENA_ALLOC(arena, (size_t)t.nr); memcpy(use, t.allowed, (size_t)t.nr);
            if (ala_place_cuts(arena, &t.q.t.run, t.leaf, &t.q.ax, none, 1, use, number, &place)) four |= 64;
            else {
                for (int i = 0; i < t.nr; i++) if (use[i] != (i < t.wrong_from)) four |= 128;
                for (int i = 0; i < 3*ALA_SELF_TEST_ROUND; i++) if (number[i]-number[0] != i/ALA_SELF_TEST_ROUND) four |= 256;
                for (int k = 0; k < ALA_SELF_TEST_COPIES; k++) if (number[3*ALA_SELF_TEST_ROUND+k]-number[0] != 1) four |= 512;
            }
            AsmRelation *r = t.q.t.rel; int kind = ala_class(&t.q.t.run, r, t.leaf); double had = ala_odds(&t.q.t.run, r, kind); r->b = 5;   /* a join of other patches by now: the same regression */
            if (kind != 2 || fabs(ala_odds(&t.q.t.run, r, kind)-had) > 1e-4 || ala_odds(&t.q.t.run, r, 0) != 9.2) four |= 1024;
            r->b = 1; char path[1100]; static const char *const file[2] = {"layer_self.csv", "layer_self_pairs.csv"}; const int want[2] = {t.nr+1, ALA_SELF_ROWS*ALA_SELF_HITS+1};
            for (int k = 0; k < 2; k++) {
                snprintf(path, sizeof path, "%s/%s", folder, file[k]); FILE *fp = fopen(path, "rb"); int lines = 0, c = 0; if (!fp) { four |= 2048; continue; }
                while ((c = fgetc(fp)) != EOF) lines += c == '\n';
                fclose(fp); if (lines != want[k]) four |= 2048;
                remove(path);
            }
        }
        ala_given_drop(); ala_self_drop();
        {   /* nothing wrong among the joins: every join gets one price, and it is a good one */
            memcpy(saved, ala_odds_table, sizeof saved); int all = t.nr; t.q.t.run.n_rels = (size_t)t.wrong_from; AlaSelf quiet; memset(&quiet, 0, sizeof quiet); quiet.rounds = 1; quiet.least = 4;
            if (ala_self_measure(arena, &t.q.t.run, t.leaf, &t.q.ax, &place, 2, t.allowed, NULL, &quiet) || quiet.wrong[0] || !(ala_given.odds[0] > 4) || fabsf(ala_given.odds[0]-ala_given.odds[7]) > 0) four |= 4096;
            t.q.t.run.n_rels = (size_t)all;
        }
        ala_given_drop(); ala_self_drop(); static const double price[ALA_ODDS] = {6, 5, 5, 4, 4, 4, 1, 0, 0, 0}; memcpy(ala_odds_table, price, sizeof price);
        if (fabs(ala_odds(&t.q.t.run, t.q.t.rel+1, 1)-(6+log(.61))) > 1e-9) four |= 8192;                                       /* and without it everything is as it was */
        if (!four) ves_selftest_clean(folder);
    }
    memcpy(ala_odds_table, saved, sizeof saved);
    fprintf(stderr, "  layer assembly prices set by the box itself (SELF), off by default: settings %s, regression %s (%d), weights of pairs %s (%d), three sheets with joins between them and copies %s (%d)\n",
            one ? "FAIL" : "ok", two ? "FAIL" : "ok", two, three ? "FAIL" : "ok", three, four ? "FAIL" : "ok", four);
    Arena_dispose(&arena); return one+!!two+!!three+!!four;
}
