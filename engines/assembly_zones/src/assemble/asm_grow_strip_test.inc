/* (2026-12-26, vesuvius-c-a0) the strip where two groups meet (asm_grow_strip.inc) against the whole charts' transaction: the same verdict and the
 * same number of new, worse and unmeasured pairs, over random sheets with holes, loose parts, doubled and turned faces, laid beside, on the
 * edge of and over each other; a chart with a cut inside; a chart moved and one trimmed between two questions. */
static double agk_test_rand(uint64_t *seed) { *seed = *seed*6364136223846793005ull+1442695040888963407ull; return (double)(*seed >> 33)/2147483648.0; }

/* a K x K sheet with what a real one has: a hole or two, single faces gone, a part cut loose, a doubled face, a turned face */
static void agk_test_sheet(Arena_T arena, AsmChart *ch, int K, uint64_t *seed, double tu, double tv)
{
    double step = .8+1.4*agk_test_rand(seed);
    agj_test_grid(arena, ch, K, 0, 0, 0, 6.283185307179586*agk_test_rand(seed), step, step*(.8+.4*agk_test_rand(seed)), tu, tv);
    int hole[2][4]; for (int h = 0; h < 2; h++) { hole[h][0] = (int)(agk_test_rand(seed)*K); hole[h][1] = (int)(agk_test_rand(seed)*K); hole[h][2] = 1+(int)(agk_test_rand(seed)*4); hole[h][3] = 1+(int)(agk_test_rand(seed)*4); }
    int loose = agk_test_rand(seed) < .4 ? 2+(int)(agk_test_rand(seed)*(K-4)) : -1; double gone = agk_test_rand(seed) < .5 ? .03 : 0;
    int32_t *faces = ARENA_ALLOC(arena, 3*(ch->nf+8)*sizeof *faces); size_t n = 0;
    for (size_t f = 0; f < ch->nf; f++) {
        int j = (int)(f/2)/(K-1), i = (int)(f/2)%(K-1), out = j == loose || agk_test_rand(seed) < gone;
        for (int h = 0; h < 2; h++) out |= i >= hole[h][0] && i < hole[h][0]+hole[h][2] && j >= hole[h][1] && j < hole[h][1]+hole[h][3];
        if (!out) { memcpy(faces+3*n, ch->faces+3*f, 3*sizeof *faces); n++; }
    }
    if (n && agk_test_rand(seed) < .1) { memcpy(faces+3*n, faces+3*(n/2), 3*sizeof *faces); n++; }                      /* strict: an edge of three faces */
    if (n && agk_test_rand(seed) < .1) { int32_t x = faces[3*(n/3)+1]; faces[3*(n/3)+1] = faces[3*(n/3)+2]; faces[3*(n/3)+2] = x; }   /* strict: neighbours that run the same way */
    if (agk_test_rand(seed) < .3) ch->flags |= ASM_CHART_MIRROR;
    ch->faces = faces; ch->nf = n;
}

/* the pairs between the groups a query finds, printed where the other one (faces matched by their corners' places) lacks them */
typedef struct AgkList { size_t *p; double *area; size_t n, cap; const int32_t *side; } AgkList;
static void agk_test_list(void *context, size_t a, size_t b, double area)
{ AgkList *l = context; if (l->side[a] == l->side[b] || l->n == l->cap) return; l->p[2*l->n] = a; l->p[2*l->n+1] = b; l->area[l->n++] = area; }
static int agk_test_same(const AgjContactTransfer *x, size_t f, const AgjContactTransfer *y, size_t g)
{ for (int c = 0; c < 3; c++) if (memcmp(x->trial+2*(size_t)x->faces[3*f+c], y->trial+2*(size_t)y->faces[3*g+c], 2*sizeof(double))) return 0; return 1; }
static void agk_test_lacks(Arena_T arena, const char *who, AgjContactTransfer *x, AgjContactTransfer *y)
{
    enum { MOST = 65536 }; AgkList l[2]; AgjContactTransfer *q[2] = {x, y}; AsmContactStats st; int shown = 0;
    for (int k = 0; k < 2; k++) { l[k] = (AgkList){ARENA_ALLOC(arena, 2*MOST*sizeof(size_t)), ARENA_ALLOC(arena, MOST*sizeof(double)), 0, MOST, q[k]->frames}; if (AsmContacts_measure(q[k]->query, q[k]->trial, NULL, agk_test_list, l+k, &st)) return; }
    for (size_t i = 0; i < l[0].n && shown < 5; i++) {
        int found = 0; size_t *p = l[0].p+2*i;
        for (size_t j = 0; j < l[1].n && !found; j++) { size_t *r = l[1].p+2*j; found = (agk_test_same(x, p[0], y, r[0]) && agk_test_same(x, p[1], y, r[1])) || (agk_test_same(x, p[0], y, r[1]) && agk_test_same(x, p[1], y, r[0])); }
        if (found) continue;
        size_t at[2] = {SIZE_MAX, SIZE_MAX}; for (size_t f = 0; f < y->nf; f++) for (int e = 0; e < 2; e++) if (at[e] == SIZE_MAX && agk_test_same(x, p[e], y, f)) at[e] = f;
        fprintf(stderr, "    only %s: faces %zu %zu, area %.6g; in the other: %s, %s; asked there again: %.6g, the other way round %.6g\n", who, p[0], p[1], l[0].area[i], at[0] == SIZE_MAX ? "no" : "yes", at[1] == SIZE_MAX ? "no" : "yes",
                at[0] == SIZE_MAX || at[1] == SIZE_MAX ? -1.0 : AsmContacts_pair_faces(y->query, y->trial, at[0], at[1], NULL, NULL), at[0] == SIZE_MAX || at[1] == SIZE_MAX ? -1.0 : AsmContacts_pair_faces(y->query, y->trial, at[1], at[0], NULL, NULL));
        shown++;
    }
}

/* both ways: 0 alike, 1 different, 2 the whole charts' walk could not finish, 3 it counts pairs inside the moved group as new and is alike without them, -1 failed; *hits the whole transaction's new pairs, *taken the strip's faces */
static int agk_test_both(const AsmRun *run, const size_t *a, size_t na, const size_t *b, size_t nb, const AgjMotion *t, const double *box, const AgjContactOpt *opt, size_t *hits, size_t *taken, int *refused)
{
    Arena_T arena = Arena_new(); AgjContactTransfer strip, whole; AgjContactStats s, h; int rc = -1; size_t ma[8], mb[8], ka = na, kb = nb;
    memcpy(ma, a, na*sizeof *ma); memcpy(mb, b, nb*sizeof *mb); agj_local_charts(arena, box, ma, na, mb, nb, t, &ka, &kb);
    if (agk_contact(arena, run, ma, ka, mb, kb, t, box, opt, &strip, &s) || agj_contact_new_opt(arena, run, a, na, b, nb, opt, &whole)) goto done;
    agj_contact_group(&whole, run, a, na, 0, 0, NULL, NULL); agj_contact_group(&whole, run, b, nb, 0, 0, t, NULL);
    int x = agk_refuses(&s), y = agj_contact_check(&whole, &h); *hits = h.new_pairs; *taken = strip.nf; *refused = y;
    rc = h.invalid && !s.invalid ? 2 : !!x != !!y || s.new_pairs != h.new_pairs || s.invalid != h.invalid;
    size_t inside = rc == 1 ? agk_rounded(&whole) : 0; if (rc == 1 && !s.invalid && (inside || h.worsened) && h.new_pairs == s.new_pairs+inside) rc = 3;
    if (rc == 1) fprintf(stderr, "  strip: %s (%zu new, %zu unmeasured, invalid %d) of %zu faces; whole: %s (%zu new, %zu inside a group, %zu worse, %zu unmeasured, invalid %d) of %zu\n", x ? "refused" : "clear", s.new_pairs, s.unmeasured, s.invalid, strip.nf,
                         y ? "refused" : "clear", h.new_pairs, inside, h.worsened, h.unmeasured, h.invalid, whole.nf);
    if (rc == 1 && strip.query && whole.query) { agk_test_lacks(arena, "the whole charts", &whole, &strip); agk_test_lacks(arena, "the strip", &strip, &whole); }
done:
    Arena_dispose(&arena); return rc;
}

static int agk_selftest(void)
{
    int fails = AsmContacts_part_selftest(), box_was = AsmContacts_band_box(1); const AgjContactOpt opt = {1, 1, NULL, NULL};   /* the exact check: else a verdict can hang on the edges' order */
    if (agk_mode(NULL) || agk_mode("") || agk_mode("0") || agk_mode("on") || agk_mode("1") != 1 || agk_mode("2") != 2) fails++;
    {   int f0 = fails;   /* random pairs of groups, two sheets each, a's in a row, b's edge laid -3 to 14 vox over a's, or b well inside a */
        size_t cases = 0, clear = 0, hits = 0, taken = 0, whole = 0, unfinished = 0, rounded = 0; uint64_t seed = 20261226;
        for (int c = 0; c < 400; c++) {
            Arena_T arena = Arena_new(); AsmChart ch[4]; AsmRun run; memset(&run, 0, sizeof run); double box[16]; const int K = 14+(int)(agk_test_rand(&seed)*22);
            /* each group in a frame of its own; every fourth case the two frames lie on each other, as the grown pieces' never do */
            for (int k = 0; k < 4; k++) { agk_test_sheet(arena, ch+k, K, &seed, 1000.0*k*agk_test_rand(&seed), 40*agk_test_rand(&seed)+(k > 1 && c%4 ? 5000 : 0)); ch[k].id = k; agj_chart_box(ch+k, box+4*k); }
            run.arena = arena; run.charts = ch; run.n_charts = 4; size_t a[2] = {0, 1}, b[2] = {2, 3}; AgjMotion t = agj_identity(); double turn = 6.283185307179586*agk_test_rand(&seed);
            t.c = cos(turn); t.s = sin(turn); t.m = agk_test_rand(&seed) < .2; double moved[4]; agk_hull(&t, box+8, moved);
            double over = c%8 == 0 ? 25 : -3+17*agk_test_rand(&seed);
            t.tx = box[1]-over-moved[0]; t.ty = box[2]-moved[2]+(box[3]-box[2])*(agk_test_rand(&seed)-.5);
            size_t n = 0, got = 0; int refused = 0;
            if (agk_begin(4, 1, 1)) { fails++; Arena_dispose(&arena); break; }
            int rc = agk_test_both(&run, a, 2, b, 2, &t, box, &opt, &n, &got, &refused); if (rc == 2) { unfinished++; fails += c%4 != 0; } else if (rc == 3) rounded++;
            else if (rc) { fails++; fprintf(stderr, "  strip case %d %s\n", c, rc < 0 ? "failed" : "differs"); }
            cases++; clear += !refused; hits += n; taken += got; for (int k = 0; k < 4; k++) whole += ch[k].nf;
            if (!rc && c%5 == 0 && ch[2].nf > 40) {                /* the same slots after b's first sheet has moved, then lost a tenth of its faces */
                AgjMotion d = agj_identity(); d.tx = 7*agk_test_rand(&seed); d.ty = -5*agk_test_rand(&seed);
                for (size_t v = 0; v < ch[2].nv; v++) { double p[2] = {ch[2].placed_uv[2*v], ch[2].placed_uv[2*v+1]}; agj_apply(&d, p, ch[2].placed_uv+2*v); }
                agj_chart_box(ch+2, box+8); agk_moved(2);
                if ((rc = agk_test_both(&run, a, 2, b, 2, &t, box, &opt, &n, &got, &refused)) != 0) { unfinished += rc == 2; rounded += rc == 3; fails += rc < 2; if (rc < 2) fprintf(stderr, "  strip case %d differs once b has moved\n", c); }
                hits += n; ch[2].nf -= ch[2].nf/10;
                if ((rc = agk_test_both(&run, a, 2, b, 2, &t, box, &opt, &n, &got, &refused)) != 0) { unfinished += rc == 2; rounded += rc == 3; fails += rc < 2; if (rc < 2) fprintf(stderr, "  strip case %d differs once b is trimmed\n", c); }
                hits += n; cases += 2;
            }
            agk_end(-1); Arena_dispose(&arena);
        }
        if (cases < 400 || clear < 40 || clear > cases-100 || hits < 5000 || taken*3 > whole*2 || unfinished+rounded > cases/50) fails++;
        fprintf(stderr, "  strip where two groups meet == the whole charts: %zu random pairs (%zu clear, %zu contacts in all; %zu the whole charts could not finish, %zu where they count a pair inside the moved group), %.0f%% of the faces read: %s\n", cases, clear, hits, unfinished, rounded, whole ? 100.0*(double)taken/(double)whole : 0.0, fails > f0 ? "FAIL" : "ok");
    }
    {   /* a chart cut along its diagonal (agj_selftest_join_fast's): the cut is no boundary, so b laid over it is a contact; without the cut's row it is one */
        int f0 = fails; Arena_T arena = Arena_new(); AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; size_t with = 0, without = 0;
        float xyz[] = {0,0,0, 12,0,0, 12,12,0, 0,12,0, 0,0,0, 12,12,0}, uvl[] = {0,0, 12,0, 12,12, 0,12, 0,0, 12,12}; double uv[12]; for (int k = 0; k < 12; k++) uv[k] = uvl[k];
        int32_t faces[] = {0,1,2, 4,5,3}, vid[] = {0,1,2,3,0,2}; AsmChart ch[2]; memset(ch, 0, sizeof ch);
        ch[0].id = 0; ch[0].parent = -1; ch[0].nv = 6; ch[0].nf = 2; ch[0].xyz = xyz; ch[0].uv = uvl; ch[0].placed_uv = uv; ch[0].vid = vid; ch[0].faces = faces; ch[0].placed = 1; ch[0].placement_state = ASM_PLACE_ROOT;
        AsmRelation rel; memset(&rel, 0, sizeof rel); rel.flags = ASM_REL_WEAK; rel.corr_count = 2; rel.n_corr = 2; rel.continuity = ASM_CONT_SOURCE|ASM_CONT_CUT|ASM_CONT_REQUIRED|ASM_CONT_INTRACHART_CUT;
        AsmCorr corr[2]; memset(corr, 0, sizeof corr);
        for (int k = 0; k < 2; k++) { corr[k].va = k ? 2 : 0; corr[k].vb = k ? 5 : 4; corr[k].valid = 3; corr[k].trim_a.valid = corr[k].trim_b.valid = 1; corr[k].trim_b.face = 1; }
        run.charts = ch; run.n_charts = 2; run.rels = &rel; run.n_rels = 1; run.corr = corr; run.n_corr = 2;
        for (int way = 0; way < 2; way++) for (int at = 0; at < 60; at++) {
            size_t *cs = NULL, *cl = NULL, a = 0, b = 1, n = 0, got = 0; int refused = 0; double box[8]; run.n_rels = way ? 0 : 1;
            agj_test_grid(arena, ch+1, 10, 50, 0, 0, 0, 1, 1, 100, 100); ch[1].id = 1; for (int c = 0; c < 2; c++) agj_chart_box(ch+c, box+4*c);
            AgjMotion t = agj_identity(); t.tx = -106+(double)(at%10)*1.6; t.ty = -106+(double)(at/10)*2.7;
            if (agj_cut_index_build(&run, &cs, &cl) || agk_begin(2, 1, 1)) { fails++; free(cs); free(cl); break; }
            const AgjContactOpt cut = {1, 1, cs, cl};
            if (agk_test_both(&run, &a, 1, &b, 1, &t, box, &cut, &n, &got, &refused)) fails++;
            if (way) without += n; else with += n;
            agk_end(-1); free(cs); free(cl);
        }
        if (!(with > without)) fails++;
        fprintf(stderr, "  strip over a chart with a cut inside == the whole chart (%zu contacts, %zu when the cut counts as an edge): %s\n", with, without, fails > f0 ? "FAIL" : "ok");
        Arena_dispose(&arena);
    }
    AsmContacts_band_box(box_was); return fails;
}
