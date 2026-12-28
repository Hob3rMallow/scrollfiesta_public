/* asm_layer_regroup_test.inc -- (2026-12-24, vesuvius-c-a0) the unit tests of asm_layer_order.inc and asm_layer_recut.inc. */

typedef struct AlaRegroupTest { AsmRun run; AsmChart *ch; AsmRelation *rel; AsmLayerPair *layer; } AlaRegroupTest;
static void ala_regroup_make(Arena_T arena, AlaRegroupTest *t, int nc, int nr, int nl)
{
    memset(t, 0, sizeof *t); float *uv = ARENA_CALLOC(arena, 2, sizeof *uv);
    t->ch = ARENA_CALLOC(arena, (size_t)nc, sizeof *t->ch); t->rel = ARENA_CALLOC(arena, (size_t)nr, sizeof *t->rel);
    t->layer = ARENA_CALLOC(arena, nl ? (size_t)nl : 1, sizeof *t->layer);
    t->run.arena = arena; t->run.charts = t->ch; t->run.n_charts = (size_t)nc; t->run.rels = t->rel; t->run.n_rels = (size_t)nr;
    t->run.corr = ARENA_CALLOC(arena, 256, sizeof *t->run.corr); t->run.n_corr = 256; t->run.layers = t->layer; t->run.n_layers = (size_t)nl;
    for (int c = 0; c < nc; c++) { t->ch[c].id = c; t->ch[c].uv = uv; t->ch[c].nv = 1; t->ch[c].area3d = 100; t->ch[c].parent = -1; }
}
static void ala_regroup_join(AsmRelation *r, int a, int b, uint32_t flags, int count, double len)
{
    memset(r, 0, sizeof *r); r->a = a; r->b = b; r->flags = flags; r->corr_count = count; r->rms = .5; r->seam_len = len;
    r->continuity = ASM_CONT_SOURCE;
}
static void ala_regroup_stack(AsmLayerPair *l, int a, int b)
{ memset(l, 0, sizeof *l); l->a = a; l->b = b; l->count = ASM_LAYER_STACK_HITS; l->d_median = 2*ASM_LAYER_STACK_VOX; }

/* A short seam of 30 vox and a long weak one want chart 1, and only one can have it (0 lies on 2); a chart's own cut goes first
 * whatever its length. */
static int ala_selftest_order(void)
{
    Arena_T arena = Arena_new(); int fails = 0, saved = ala_order_mode; AlaRegroupTest t; ala_regroup_make(arena, &t, 5, 4, 2);
    ala_regroup_join(t.rel, 0, 1, ASM_REL_SHORT, 6, 30); ala_regroup_join(t.rel+1, 1, 2, ASM_REL_WEAK, 6, 200);
    ala_regroup_join(t.rel+2, 3, 4, 0, 6, 500); ala_regroup_join(t.rel+3, 1, 3, 0, 6, 8); t.rel[3].continuity |= ASM_CONT_CUT;
    ala_regroup_stack(t.layer, 0, 2); ala_regroup_stack(t.layer+1, 1, 4);
    uint8_t leaf[5] = {1, 1, 1, 1, 1}, join[4], mirror[5]; size_t root[5]; AlaGroupStats gs;
    static const uint8_t want[3][4] = {{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 1, 0, 1}};
    for (int mode = 0; mode < 3; mode++) {
        ala_order_mode = mode; memset(join, 9, sizeof join);
        ala_group(arena, &t.run, leaf, NULL, NULL, 0, join, mirror, root, &gs, NULL, NULL, NULL, 0, 1);
        if (memcmp(join, want[mode], sizeof join)) fails++;
    }
    AsmRelation *r = t.rel; r->seam_len = NAN;
    if (ala_evidence(r, 2, 1) != 0 || ala_evidence(t.rel+1, 3, 2) != 200 || fabs(ala_evidence(t.rel+1, 3, 1)-60) > 1e-12 ||
        fabs(ala_evidence(t.rel+2, 1, 1)-500) > 1e-12 || ASM_LAYER_ORDER != 0) fails++;
    ala_order_mode = saved;
    fprintf(stderr, "  layer assembly candidate order by evidence (ORDER), off by default: %s\n", fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

/* What must hold of any grouping: every joined relation inside one group with the parity it asks for, every other candidate
 * between two groups or against the parity, each group connected, no layer pair inside a group, the counts true.  0 = holds. */
static int ala_regroup_wrong(Arena_T arena, const AsmRun *run, const uint8_t *mask, const uint8_t *join, const uint8_t *mirror, const size_t *root,
                             const uint8_t *decision, const AlaGroupStats *gs)
{
    int bad = 0; size_t nc = run->n_charts, joined = 0, cycles = 0, stacked = 0, parity = 0, trees = 0, groups = 0; (void)arena;
    for (size_t i = 0; i < run->n_rels; i++) {
        const AsmRelation *r = run->rels+i; if (ala_class(run, r, mask) < 0) continue;
        int same = root[r->a] == root[r->b], fits = (mirror[r->a] ^ mirror[r->b]) == ((r->flags & ASM_REL_PARITY) ? 1 : 0);
        if (join[i] ? !(same && fits) || (decision[i] != 1 && decision[i] != 2) : (same ? fits || decision[i] != 4 : decision[i] != 3)) bad++;
        joined += join[i]; trees += decision[i] == 1; cycles += decision[i] == 2; stacked += decision[i] == 3; parity += decision[i] == 4;
    }
    for (size_t c = 0; c < nc; c++) if (mask[c]) { groups += root[c] == c; if (root[root[c]] != root[c] || mirror[root[c]]) bad++; }
    if (trees+groups != nc) bad++;   /* (every chart is in the mask) a spanning tree a group: connected */
    for (size_t k = 0; k < run->n_layers; k++) if (root[run->layers[k].a] == root[run->layers[k].b]) bad++;
    size_t sum = 0; for (int c = 0; c < 6; c++) sum += gs->joined[c];
    return bad || sum != joined || gs->cycles != cycles || gs->refused_stack != stacked || gs->refused_parity != parity;
}

static int ala_selftest_recut(void)
{
    Arena_T arena = Arena_new(); int fails = 0, part = 0; AlaRecut out; AlaGroupStats gs;
    {   /* chart 4 hangs on sheet 0-1 by one poor ordinary join, and two good short ones to sheet 2-3 are refused for it: it moves,
         * mirrored as those two ask; the parity of a third disagrees with them, so it stays refused */
        AlaRegroupTest t; ala_regroup_make(arena, &t, 5, 6, 1);
        ala_regroup_join(t.rel, 0, 1, 0, 60, 90); ala_regroup_join(t.rel+1, 2, 3, 0, 60, 90); ala_regroup_join(t.rel+2, 1, 4, 0, 6, 9);
        ala_regroup_join(t.rel+3, 4, 2, ASM_REL_SHORT | ASM_REL_PARITY, 40, 60); ala_regroup_join(t.rel+4, 3, 4, ASM_REL_SHORT | ASM_REL_PARITY, 40, 60);
        ala_regroup_join(t.rel+5, 4, 3, ASM_REL_SHORT, 8, 12); ala_regroup_stack(t.layer, 1, 2); t.ch[4].area3d = 300;
        uint8_t leaf[5] = {1, 1, 1, 1, 1}, join[6], mirror[5], decision[6]; size_t root[5];
        ala_group(arena, &t.run, leaf, NULL, NULL, 0, join, mirror, root, &gs, decision, NULL, NULL, 0, 1);
        static const uint8_t first[6] = {1, 1, 1, 0, 0, 0}, then[6] = {1, 1, 0, 1, 1, 0};
        if (memcmp(join, first, sizeof join) || root[4] != root[0]) fails++;
        uint8_t j0[6], m0[5], d0[6]; size_t r0[5]; memcpy(j0, join, sizeof j0); memcpy(m0, mirror, sizeof m0); memcpy(d0, decision, sizeof d0); memcpy(r0, root, sizeof r0);
        AlaGroupStats g0 = gs; ala_recut(arena, &t.run, leaf, NULL, 0, join, mirror, root, decision, &gs, &out);   /* off: nothing at all */
        if (memcmp(join, j0, sizeof j0) || memcmp(mirror, m0, sizeof m0) || memcmp(root, r0, sizeof r0) || memcmp(decision, d0, sizeof d0) ||
            memcmp(&gs, &g0, sizeof gs) || out.passes) fails++;
        ala_recut(arena, &t.run, leaf, NULL, 9, join, mirror, root, decision, &gs, &out);
        if (memcmp(join, then, sizeof join) || root[4] != root[2] || root[0] != root[1] || root[0] == root[2] || (mirror[4] ^ mirror[2]) != 1 ||
            decision[2] != 3 || decision[5] != 4 || out.cut != 1 || out.charts != 1 || out.glued || out.passes != 2 || !(out.after < out.before) ||
            fabs(out.size_before-(500*500+200*200)/700.) > 1e-9 || fabs(out.size_after-(200*200+500*500)/700.) > 1e-9 ||
            ala_regroup_wrong(arena, &t.run, leaf, join, mirror, root, decision, &gs)) fails++;
        for (int c = 0; c < 5; c++) leaf[c] = 1;
        ala_regroup_join(t.rel+2, 1, 4, 0, 200, 300);   /* the ordinary join is the better one: the greedy division is the cheapest and stays, bit for bit */
        ala_group(arena, &t.run, leaf, NULL, NULL, 0, join, mirror, root, &gs, decision, NULL, NULL, 0, 1);
        memcpy(j0, join, sizeof j0); memcpy(m0, mirror, sizeof m0); memcpy(d0, decision, sizeof d0); memcpy(r0, root, sizeof r0); g0 = gs;
        ala_recut(arena, &t.run, leaf, NULL, 9, join, mirror, root, decision, &gs, &out);
        if (memcmp(join, j0, sizeof j0) || memcmp(mirror, m0, sizeof m0) || memcmp(root, r0, sizeof r0) || memcmp(decision, d0, sizeof d0) ||
            memcmp(&gs, &g0, sizeof gs) || out.cut || out.glued || !out.taken || out.passes != 1) fails++;
        fprintf(stderr, "  layer assembly re-cut (RECUT), off by default: a patch moves to the sheet it is better joined to; nothing to gain, nothing changes: %s\n",
                fails ? "FAIL" : "ok"); part = fails;
    }
    {   /* 2 keeps 0 and 1 apart (it lies on 1); once it has gone to 3, where its better joins are, 0 and 1 are glued */
        AlaRegroupTest t; ala_regroup_make(arena, &t, 4, 3, 2);
        ala_regroup_join(t.rel, 0, 2, 0, 10, 15); ala_regroup_join(t.rel+1, 2, 3, ASM_REL_SHORT, 90, 130); ala_regroup_join(t.rel+2, 0, 1, ASM_REL_SHORT, 12, 18);
        ala_regroup_stack(t.layer, 2, 1); ala_regroup_stack(t.layer+1, 0, 3);
        uint8_t leaf[4] = {1, 1, 1, 1}, join[3], mirror[4], decision[3]; size_t root[4];
        ala_group(arena, &t.run, leaf, NULL, NULL, 0, join, mirror, root, &gs, decision, NULL, NULL, 0, 1);
        if (!join[0] || join[1] || join[2]) fails++;
        ala_recut(arena, &t.run, leaf, NULL, 9, join, mirror, root, decision, &gs, &out);
        if (join[0] || !join[1] || !join[2] || out.cut != 1 || out.glued != 1 || root[0] != root[1] || root[2] != root[3] || root[0] == root[2] ||
            ala_regroup_wrong(arena, &t.run, leaf, join, mirror, root, decision, &gs)) fails++;
    }
    /* 300 random small runs against brute force: what must hold does, the refused price never rises, and at the end no pair of
     * groups can be divided at a lower price in any of the 2^n ways that keep its layer pairs apart */
    uint32_t seed = 20261224u; size_t moved = 0, checked = 0;
    for (int trial = 0; trial < 300; trial++) {
        enum { NC = 9, NR = 20, NL = 5 };
        Arena_Mark mark = Arena_save(arena); AlaRegroupTest t; ala_regroup_make(arena, &t, NC, NR, NL);
        #define ALA_DRAW(m) (seed = seed*1664525u+1013904223u, (int)((seed >> 12)%(uint32_t)(m)))
        for (int i = 0; i < NR; i++) {
            static const uint32_t kind[4] = {0, 0, ASM_REL_SHORT, ASM_REL_WEAK};
            int a = ALA_DRAW(NC), b = (a+1+ALA_DRAW(NC-1))%NC; uint32_t flags = kind[ALA_DRAW(4)] | (ALA_DRAW(4) ? 0 : ASM_REL_PARITY);
            ala_regroup_join(t.rel+i, a, b, flags, 6+ALA_DRAW(60), 10+ALA_DRAW(200));
        }
        for (int k = 0; k < NL; k++) { int a = ALA_DRAW(NC), b = (a+1+ALA_DRAW(NC-1))%NC; ala_regroup_stack(t.layer+k, a, b); }
        #undef ALA_DRAW
        uint8_t leaf[NC], join[NR], mirror[NC], decision[NR]; size_t root[NC]; memset(leaf, 1, sizeof leaf);
        ala_group(arena, &t.run, leaf, NULL, NULL, 0, join, mirror, root, &gs, decision, NULL, NULL, 0, 1);
        int before_ok = !ala_regroup_wrong(arena, &t.run, leaf, join, mirror, root, decision, &gs);
        ala_recut(arena, &t.run, leaf, NULL, 50, join, mirror, root, decision, &gs, &out); moved += out.cut+out.glued;
        if (!before_ok || ala_regroup_wrong(arena, &t.run, leaf, join, mirror, root, decision, &gs) || out.after > out.before*(1+1e-12) ||
            (out.cut+out.glued && !(out.after < out.before))) fails++;
        for (size_t A = 0; A < NC; A++) for (size_t B = A+1; B < NC; B++) {
            if (root[A] != A || root[B] != B) continue;
            size_t m[NC], n = 0, na = 0; int64_t vote[2] = {0, 0}, best = INT64_MAX;
            for (size_t c = 0; c < NC; c++) if (root[c] == A) m[n++] = c;
            na = n; for (size_t c = 0; c < NC; c++) if (root[c] == B) m[n++] = c;
            int at[NC]; for (size_t c = 0; c < NC; c++) at[c] = -1;
            for (size_t k = 0; k < n; k++) at[m[k]] = (int)k;
            for (int i = 0; i < NR; i++) {
                int x = at[t.rel[i].a], y = at[t.rel[i].b]; if (x < 0 || y < 0 || (x < (int)na) == (y < (int)na)) continue;
                vote[mirror[t.rel[i].a] ^ mirror[t.rel[i].b] ^ ((t.rel[i].flags & ASM_REL_PARITY) ? 1 : 0)] += ala_mincut_weight(&t.run, t.rel+i, leaf);
            }
            int turn = vote[1] > vote[0]; if (!vote[turn]) continue;
            for (uint32_t w = 0; w < 1u << n; w++) {   /* bit k: chart m[k] on the second side */
                int legal = 1; int64_t cost = 0;
                for (int k = 0; k < NL && legal; k++) {
                    int x = at[t.layer[k].a], y = at[t.layer[k].b]; if (x < 0 || y < 0 || (x < (int)na) == (y < (int)na)) continue;
                    if (x >= (int)na) { int z = x; x = y; y = z; }
                    legal = !(w >> x & 1u) && (w >> y & 1u);
                }
                if (!legal) continue;
                for (int i = 0; i < NR; i++) {
                    int x = at[t.rel[i].a], y = at[t.rel[i].b]; if (x < 0 || y < 0) continue;
                    int odd = mirror[t.rel[i].a] ^ mirror[t.rel[i].b] ^ ((t.rel[i].flags & ASM_REL_PARITY) ? 1 : 0), across = (x < (int)na) != (y < (int)na);
                    if (odd == (across ? turn : 0) && (w >> x & 1u) != (w >> y & 1u)) cost += ala_mincut_weight(&t.run, t.rel+i, leaf);
                }
                if (cost < best) best = cost;
            }
            checked++; if (best < vote[turn]) fails++;   /* a cheaper division was left */
        }
        Arena_restore(arena, mark);
    }
    if (!moved || !checked) fails++;
    if (ASM_LAYER_RECUT != 0) fails++;
    fprintf(stderr, "  layer assembly re-cut: two groups no longer kept apart are glued; 300 random runs against brute force (%zu changes, %zu pairs of groups checked): %s\n",
            moved, checked, fails > part ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

/* 0 and 2 land on each other.  0-1 is one ordinary join of 40 vox, 1-2 are two cross-wrap ones of 150: the present price opens
 * those two, the odds say that one wrong ordinary join is likelier than two wrong long seams at once. */
static int ala_selftest_price(void)
{
    Arena_T arena = Arena_new(); int fails = 0, saved = ala_odds_on, order = ala_order_mode; double table[ALA_ODDS]; memcpy(table, ala_odds_table, sizeof table);
    static const char *good = "6.44,4.43,4.39,2.67,3.03,2,1.09,-0.81,-0.5,-0.6"; double t[ALA_ODDS] = {9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9};
    if (ala_odds_read(NULL, t) || ala_odds_read("", t) || ala_odds_read("1,2,3,4,5,6,7,8,9", t) || ala_odds_read("1,2,3,4,5,6,7,8,9,10,11,12", t) ||
        ala_odds_read("1,2,3,4,5,6,7,8,9,10,", t) || ala_odds_read("1,2,3,4,5,6,7,8,9,10,11,", t) || ala_odds_read("1,2,3,4,5,6,7,8,9,10,x", t) ||
        ala_odds_read("1,2,3,4,5,6,7,8,9,x", t) || ala_odds_read("1,2,3,4,5,6,7,8,9,nan", t) || t[0] != 9 || t[9] != 9 || t[10] != 9 ||
        !ala_odds_read("1,2,3,4,5,6,7,8,9,10,-2.3", t) || t[9] != 10 || t[10] != -2.3 || !ala_odds_read(good, t) ||
        t[0] != 6.44 || t[7] != -.81 || t[9] != -.6 || t[10] != 0 || saved) fails++;
    const double fit = -.6*(log(.55)+.7);   /* the test joins' rms is .5, their gap .5 and nothing across */
    AlaRegroupTest q; ala_regroup_make(arena, &q, 3, 3, 0); uint8_t leaf[3] = {1, 1, 1};
    ala_regroup_join(q.rel, 0, 1, 0, 30, 40); ala_regroup_join(q.rel+1, 1, 2, ASM_REL_CROSSWRAP, 90, 150); ala_regroup_join(q.rel+2, 2, 1, ASM_REL_CROSSWRAP, 90, 150);
    for (int i = 0; i < 3; i++) q.rel[i].mean_gap = .5;
    AlaTouch touch; ala_touch_build(arena, &q.run, &touch); int64_t pair[1] = {ala_pair_key(0, 2)};
    int64_t old[2] = {ala_mincut_weight(&q.run, q.rel, leaf), ala_mincut_weight(&q.run, q.rel+1, leaf)};
    if (old[0] != llround(ASM_LAYER_MINCUT_SCALE*ASM_LAYER_MINCUT_W_JOIN*30/1.5) || old[1] != llround(ASM_LAYER_MINCUT_SCALE*ASM_LAYER_MINCUT_W_CROSSWRAP*90/1.5)) fails++;
    for (int on = 0; on < 2; on++) {
        ala_odds_on = on; if (on) memcpy(ala_odds_table, t, sizeof t);
        uint8_t join[3] = {1, 1, 1}; size_t pairs = 0, rels = 0; double price = 0;
        ala_cut_cannot_links(arena, &q.run, &touch, leaf, join, pair, 1, 1, &pairs, &rels, &price);
        if (pairs != 1 || join[0] == on || join[1] != on || join[2] != on || rels != (size_t)(on ? 1 : 2)) fails++;
    }
    if (ala_mincut_weight(&q.run, q.rel, leaf) != llround(ASM_LAYER_MINCUT_SCALE*(6.44+1.09*log(.4)+fit)) || fabs(ala_odds(&q.run, q.rel+1, 5)-(3.03+1.09*log(1.5)+fit)) > 1e-12 ||
        fabs(ala_odds(&q.run, q.rel, 0)-(2*6.44+1.09*log(.4)+fit)) > 1e-12) fails++;
    q.ch[2].flags = ASM_CHART_CONTACT_CHILD; q.ch[2].parent = 1;                 /* a contact child's rejoin has its own number */
    if (fabs(ala_odds(&q.run, q.rel+1, 5)-(2+1.09*log(1.5)+fit)) > 1e-12) fails++;
    q.rel[2].mean_gap = 1.5; q.rel[2].normal_gap = -2; if (fabs(ala_odds(&q.run, q.rel+2, 5)-(2+1.09*log(1.5)-.81-1+fit)) > 1e-12) fails++;
    q.rel[2].mean_gap = .5; q.rel[2].normal_gap = 0; q.rel[1].mean_gap = 1e9; q.rel[1].rms = NAN; q.rel[1].seam_len = NAN; if (fabs(ala_odds(&q.run, q.rel+1, 5)-.05) > 1e-12) fails++;   /* never free, never undefined */
    AlaCand cand[3] = {{0, 1, 0}, {1, 5, 0}, {2, 5, 0}}; q.ch[2].flags = 0; q.rel[1].mean_gap = q.rel[1].rms = .5; q.rel[1].seam_len = 9; q.rel[2].seam_len = 5000;
    ala_order_mode = 3; ala_sort_candidates(&q.run, cand, 3); if (cand[0].rel != 2 || cand[1].rel != 0 || cand[2].rel != 1) fails++;
    ala_order_mode = order; ala_odds_on = saved; memcpy(ala_odds_table, table, sizeof table);
    fprintf(stderr, "  layer assembly joins priced by the odds that they are right (PRICE), off by default: %s\n", fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

/* the plain way: every vertex against every other one */
static double ala_step_plain(const AsmChart *a, const AsmChart *b, double sign, size_t *pairs)
{
    double sum = 0; *pairs = 0;
    for (int way = 0; way < 2; way++) {
        const AsmChart *x = way ? b : a, *y = way ? a : b;
        for (size_t i = 0; i < x->nv; i++) if (x->boundary[i]) {
            double best = 81, n[3], len = 0, s = 0; size_t at = y->nv;
            for (size_t j = 0; j < y->nv; j++) if (y->boundary[j]) {
                double d = 0; for (size_t k = 0; k < 3; k++) { double e = (double)y->xyz[3*j+k]-(double)x->xyz[3*i+k]; d += e*e; }
                if (d < best) { best = d; at = j; }
            }
            if (at == y->nv) continue;
            for (size_t k = 0; k < 3; k++) { n[k] = (double)x->nrm[3*i+k]+sign*(double)y->nrm[3*at+k]; len += n[k]*n[k]; s += n[k]*((double)y->xyz[3*at+k]-(double)x->xyz[3*i+k]); }
            if (len > 1e-20) sum += fabs(s)/sqrt(len);
            (*pairs)++;
        }
    }
    return *pairs >= 3 ? sum/(double)*pairs : NAN;
}

/* two rows of ten border vertices, 1 vox apart in the sheet and `up` across it; then random clouds against the plain way */
static int ala_selftest_step(void)
{
    Arena_T arena = Arena_new(); int fails = 0, on = ala_odds_on; double table[ALA_ODDS]; memcpy(table, ala_odds_table, sizeof table);
    enum { N = 60 }; float *xyz[2], *nrm[2]; uint8_t *edge[2]; AlaRegroupTest q; ala_regroup_make(arena, &q, 3, 2, 0); AlaStepWork w = {NULL, 0}; size_t pairs = 0, same = 0;
    for (int c = 0; c < 2; c++) {
        xyz[c] = ARENA_CALLOC(arena, 3*N, sizeof **xyz); nrm[c] = ARENA_CALLOC(arena, 3*N, sizeof **nrm); edge[c] = ARENA_CALLOC(arena, N, 1);
        q.ch[c].xyz = xyz[c]; q.ch[c].nrm = nrm[c]; q.ch[c].boundary = edge[c]; q.ch[c].nv = 11;
        for (int i = 0; i < 11; i++) { xyz[c][3*i] = c ? 2.f : 0.f; xyz[c][3*i+1] = (float)i; xyz[c][3*i+2] = (float)c; nrm[c][3*i] = 1; edge[c][i] = i < 10; }
    }
    ala_regroup_join(q.rel, 0, 1, 0, 30, 100); ala_regroup_join(q.rel+1, 1, 2, 0, 30, 100);
    if (fabs(ala_step_relation(&q.run, q.rel, &w, &pairs)-2) > 1e-12 || pairs != 20) fails++;
    for (int i = 0; i < 11; i++) nrm[1][3*i] = -1;                            /* b upside down: the join says so, or the two normals cancel */
    if (ala_step_relation(&q.run, q.rel, &w, &pairs) != 0) fails++;
    q.rel[0].flags = ASM_REL_PARITY; if (fabs(ala_step_relation(&q.run, q.rel, &w, &pairs)-2) > 1e-12) fails++;
    for (int i = 0; i < 11; i++) { nrm[1][3*i] = 0; nrm[1][3*i+2] = -1; }     /* b's normal lies in the sheet: the mean of the two is taken */
    if (fabs(ala_step_relation(&q.run, q.rel, &w, &pairs)-3/sqrt(2)) > 1e-6) fails++;
    if (isfinite(ala_step_relation(&q.run, q.rel+1, &w, &pairs)) || pairs) fails++;      /* chart 2 has no geometry */
    memcpy(ala_odds_table, (double[ALA_ODDS]){5, 5, 5, 5, 5, 5, 0, 0, 0, 0, -2}, sizeof table); ala_odds_on = 1;
    if (ala_steps_measure(&q.run, 2, NULL) || ala_steps.n != 2 || fabs(ala_odds(&q.run, q.rel, 1)-(5-2*log(3/sqrt(2)+.1))) > 1e-6 ||
        fabs(ala_odds(&q.run, q.rel+1, 1)-(5-2*log(.4))) > 1e-12) fails++;     /* nothing faces: the unknown step */
    for (int i = 0; i < 11; i++) { nrm[1][3*i] = -1; nrm[1][3*i+2] = 0; }
    if (fabs(ala_step(&q.run, q.rel)-3/sqrt(2)) > 1e-6) fails++;               /* the kept value */
    q.rel[0].b = 0; q.rel[0].a = 1; if (fabs(ala_step(&q.run, q.rel)-2) > 1e-12) fails++;   /* another join in its place: measured now */
    ala_steps_drop(); uint32_t seed = 12345u;
    for (int t = 0; t < 400; t++) {
        double plain = 0; size_t want = 0; int parity = t & 1; float wide = t%4 < 2 ? 12.f : 40.f;
        for (int c = 0; c < 2; c++) {
            seed = seed*1664525u+1013904223u; q.ch[c].nv = 1+(seed>>16)%N;
            for (size_t i = 0; i < q.ch[c].nv; i++) {
                double len = 0; for (size_t k = 0; k < 3; k++) {
                    seed = seed*1664525u+1013904223u; xyz[c][3*i+k] = (float)(seed>>16)/65536.f*wide+(t%5 ? 0.f : (float)c*8.f); seed = seed*1664525u+1013904223u;
                    nrm[c][3*i+k] = (float)(seed>>16)/65536.f-.5f; len += (double)nrm[c][3*i+k]*(double)nrm[c][3*i+k];
                }
                len = sqrt(len > 0 ? len : 1); for (size_t k = 0; k < 3; k++) nrm[c][3*i+k] = (float)((double)nrm[c][3*i+k]/len);
                edge[c][i] = (seed>>9)%4 != 0;
            }
        }
        plain = ala_step_plain(q.ch, q.ch+1, parity ? -1 : 1, &want); double got = ala_step_between(q.ch, q.ch+1, parity, &w, &pairs);
        if (pairs != want || isfinite(got) != isfinite(plain) || (isfinite(got) && fabs(got-plain) > 1e-9)) fails++;
        same += isfinite(got) != 0;
    }
    free(w.point); ala_odds_on = on; memcpy(ala_odds_table, table, sizeof table);
    fprintf(stderr, "  layer assembly own step of a join (PRICE's eleventh number): sides, tilt, no geometry, 400 random pairs against the plain way (%zu with a step): %s\n", same, fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

static int ala_selftest_regroup(void) { return ala_selftest_order()+ala_selftest_recut()+ala_selftest_price()+ala_selftest_step(); }
