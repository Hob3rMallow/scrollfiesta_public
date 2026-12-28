/* asm_layer_ordinary_test.inc -- (2026-12-24, vesuvius-c-a0) the unit tests of asm_layer_ordinary.inc. */

/* (A1) the first grouping's candidates by class: a chain of an ordinary, a short, a weak, a layer-cut and a cross-wrap seam,
 * and a contact child's rejoin.  Limit 1 keeps the ordinary one and the rejoin; the grouping then joins only those. */
static int ala_selftest_class_max(void)
{
    enum { NC = 7, NR = 6 };
    Arena_T arena = Arena_new(); int fails = 0, saved = ala_child_rejoin;
    AsmChart ch[NC]; memset(ch, 0, sizeof ch); AsmCorr corr[6]; memset(corr, 0, sizeof corr);
    AsmRelation rel[NR]; memset(rel, 0, sizeof rel);
    static const uint32_t flag[NR] = {0, ASM_REL_SHORT, ASM_REL_WEAK, ASM_REL_LAYER_CUT | ASM_REL_DROPPED, ASM_REL_CROSSWRAP, 0};
    for (int i = 0; i < NR; i++) {
        rel[i].a = i; rel[i].b = i+1; rel[i].corr_count = 6; rel[i].continuity = ASM_CONT_SOURCE; rel[i].flags = flag[i];
    }
    for (int c = 0; c < NC; c++) { ch[c].id = c; ch[c].parent = -1; ch[c].area3d = 100; }
    ch[6].flags = ASM_CHART_CONTACT_CHILD; ch[6].parent = 5;
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = NC; run.rels = rel; run.n_rels = NR;
    run.corr = corr; run.n_corr = 6;
    uint8_t mask[NC], allowed[NR], join[NR], mirror[NC]; size_t left[6], children = 0, root[NC]; memset(mask, 1, sizeof mask);
    ala_child_rejoin = 1;
    size_t out = ala_class_allowed(&run, mask, 1, allowed, left, &children);
    if (out != 4 || children != 1 || left[2] != 1 || left[3] != 1 || left[4] != 1 || left[5] != 1 || left[0] || left[1] ||
        allowed[0] != 1 || allowed[1] || allowed[2] || allowed[3] || allowed[4] || allowed[5] != 1) fails++;
    AlaGroupStats gs; memset(join, 0, sizeof join); memset(mirror, 0, sizeof mirror);
    ala_group(arena, &run, mask, allowed, NULL, 0, join, mirror, root, &gs, NULL, NULL, NULL, 0, 1);
    if (!join[0] || join[1] || join[2] || join[3] || join[4] || !join[5]) fails++;
    out = ala_class_allowed(&run, mask, 3, allowed, left, &children);
    if (out != 2 || !allowed[1] || !allowed[2] || allowed[3] || allowed[4]) fails++;
    out = ala_class_allowed(&run, mask, 5, allowed, left, &children);   /* every class: every candidate stays */
    for (int i = 0; i < NR; i++) fails += allowed[i] != 1;
    if (out) fails++;
    ala_child_rejoin = 0;                                               /* the rejoin switched off: no candidate at all */
    ala_class_allowed(&run, mask, 5, allowed, left, &children);
    if (allowed[5] || children) fails++;
    mask[0] = 0; ala_class_allowed(&run, mask, 1, allowed, left, &children);
    if (allowed[0]) fails++;                                            /* a chart outside the mask joins nothing */
    ala_child_rejoin = saved;
    if (ala_class_max(NULL) != ASM_LAYER_CLASS_MAX || ASM_LAYER_CLASS_MAX != 5 || ala_class_max("1") != 1 || ala_class_max("0") != 0 ||
        ala_class_max("5") != 5 || ala_class_max("6") != ASM_LAYER_CLASS_MAX || ala_class_max("") != ASM_LAYER_CLASS_MAX ||
        ala_class_max("12") != ASM_LAYER_CLASS_MAX) fails++;
    if (ASM_LAYER_SET_ASIDE > 0 || ala_env_number(NULL, 0, 1, 0) > 0 || fabs(ala_env_number("0.02", 0, 1, 0)-.02) > 1e-15 ||
        ala_env_number("2", 0, 1, 0) > 0 || ala_env_number("x", 0, 1, 0) > 0 || ala_env_number("0.5x", 0, 1, 0) > 0 ||
        ala_env_number("nan", 0, 1, 0) > 0 || ala_env_number("", 0, 1, 0) > 0) fails++;
    fprintf(stderr, "  layer assembly ordinary joins first (CLASS_MAX) and its switches, off by default: %s\n", fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

/* A flat patch: the square [u, u+side] x [v, v+side] of the layout in cells x cells squares, lying in the scroll at x = level +
 * slope*(its u).  Its leaf (when given) is the same patch moved to (1000, 0). */
static void ala_test_patch(Arena_T arena, AsmChart *c, double u, double v, double side, int cells, double level, double slope, double **leaf)
{
    size_t row = (size_t)cells+1, at = 0; memset(c, 0, sizeof *c); c->nv = row*row; c->nf = 2*(size_t)cells*(size_t)cells;
    c->xyz = ARENA_ALLOC(arena, 3*c->nv*sizeof *c->xyz); c->faces = ARENA_ALLOC(arena, 3*c->nf*sizeof *c->faces);
    c->placed_uv = ARENA_ALLOC(arena, 2*c->nv*sizeof *c->placed_uv); c->area3d = side*side; c->parent = -1;
    c->uv = ARENA_CALLOC(arena, 2*c->nv, sizeof *c->uv);   /* the mesher's map: without it a chart is in no field (AsmChart_in_layout) and its seams have no frames */
    if (leaf) *leaf = ARENA_ALLOC(arena, 2*c->nv*sizeof **leaf);
    for (size_t k = 0; k < c->nv; k++) {
        double pu = u+side*(double)(k%row)/cells, pv = v+side*(double)(k/row)/cells;
        c->placed_uv[2*k] = pu; c->placed_uv[2*k+1] = pv; c->uv[2*k] = (float)pu; c->uv[2*k+1] = (float)pv; if (leaf) { (*leaf)[2*k] = 1000+pu; (*leaf)[2*k+1] = pv; }
        c->xyz[3*k] = (float)(level+slope*pu); c->xyz[3*k+1] = (float)pv; c->xyz[3*k+2] = (float)pu;
    }
    for (int y = 0; y < cells; y++) for (int x = 0; x < cells; x++) {
        int32_t a = (int32_t)(y*(int)row+x), b = a+1, d = a+(int32_t)row, e = d+1, tri[2][3] = {{a, b, e}, {a, e, d}};
        for (int q = 0; q < 2; q++) for (int k = 0; k < 3; k++) c->faces[at++] = tri[q][k];
    }
}

/* (A2) The distance of two charts on one spot: a copy cut differently, a wrap 12 vox away, a drift of 9 along the sheet, a patch that leaves the sheet, no
 * shared spot; the sweep against all pairs of faces on random triangles. */
static int ala_selftest_chart_gap(void)
{
    Arena_T arena = Arena_new(); int fails = 0; double u[2] = {-1, -1}; AlaPairGap g;
    double a[3][2] = {{0, 0}, {4, 0}, {0, 4}}, b[3][2] = {{0, 0}, {0, 4}, {4, 0}}, away[3][2] = {{9, 9}, {10, 9}, {9, 10}};
    double half[3][2] = {{2, 0}, {6, 0}, {2, 4}};
    if (fabs(ala_tri_clip(a, a, u)-8) > 1e-12 || fabs(u[0]-4/3.) > 1e-12 || fabs(u[1]-4/3.) > 1e-12) fails++;
    if (fabs(ala_tri_clip(a, b, u)-8) > 1e-12) fails++;                    /* the other orientation */
    if (fabs(ala_tri_clip(a, half, u)-2) > 1e-12 || fabs(u[0]-8/3.) > 1e-12 || fabs(u[1]-2/3.) > 1e-12) fails++;
    u[0] = 7; if (ala_tri_clip(a, away, u) > 0 || fabs(u[0]-7) > 0) fails++;   /* apart: 0, u untouched */
    AsmChart c[6];
    ala_test_patch(arena, c, 0, 0, 20, 8, 0, 0, NULL);
    ala_test_patch(arena, c+1, 13, 4, 10, 7, 0, 0, NULL);       /* the same sheet, 7 x 10 shared */
    ala_test_patch(arena, c+2, 13, 4, 10, 7, 12, 0, NULL);      /* the next wrap */
    ala_test_patch(arena, c+3, 40, 0, 5, 2, 0, 0, NULL);        /* beside it */
    ala_test_patch(arena, c+4, 0, 0, 6, 24, 0, 1, NULL);        /* leaves the sheet at 45 degrees: 4 of 6 vox within the bound */
    ala_test_patch(arena, c+5, 0, 0, 10, 40, 0, 1, NULL);       /* 4 of 10 */
    ala_chart_gap(arena, c, c+1, 4, &g); if (fabs(g.shared-70) > 1e-3 || fabs(g.within-70) > 1e-3 || g.mean > 1e-4 || !ala_pair_copy(&g)) fails++;
    ala_chart_gap(arena, c+1, c, 4, &g); if (fabs(g.shared-70) > 1e-3 || !ala_pair_copy(&g)) fails++;
    ala_chart_gap(arena, c, c+2, 4, &g); if (fabs(g.shared-70) > 1e-3 || g.within > 0 || fabs(g.mean-12) > 1e-4 || ala_pair_copy(&g)) fails++;
    for (int s = 0; s < 2; s++) if (fabs(g.at[s][0]-12*s) > 1e-3 || fabs(g.at[s][1]-9) > 1e-3 || fabs(g.at[s][2]-16.5) > 1e-3) fails++;   /* where they meet, on each */
    ala_chart_gap(arena, c, c+2, 1e9, &g); if (!ala_pair_copy(&g)) fails++;   /* the A/B's "every pair a copy" */
    ala_chart_gap(arena, c, c+3, 4, &g); if (g.shared > 0 || ala_pair_copy(&g)) fails++;
    ala_chart_gap(arena, c, c+4, 4, &g); if (fabs(g.within/g.shared-4/6.) > .05 || !ala_pair_copy(&g)) fails++;
    ala_chart_gap(arena, c, c+5, 4, &g); if (fabs(g.within/g.shared-.4) > .05 || ala_pair_copy(&g)) fails++;
    AsmChart drift; ala_test_patch(arena, &drift, 13, 4, 10, 7, 0, 0, NULL); for (size_t v = 0; v < drift.nv; v++) drift.xyz[3*v+2] += 9;   /* one layer, 9 along it */
    ala_chart_gap(arena, c, &drift, 4, &g);
    if (g.within > 0 || fabs(g.level-70) > 1e-3 || g.across > 1e-4 || fabs(g.along-9) > 1e-4 || ala_pair_copy(&g) || strcmp(ala_pair_kind(&g), "shift")) fails++;
    for (size_t v = 0; v < drift.nv; v++) drift.xyz[3*v] = 12;                             /* and the next wrap, 9 along: 15 in all */
    for (size_t t = 0; t < drift.nf; t++) { int32_t s = drift.faces[3*t+1]; drift.faces[3*t+1] = drift.faces[3*t+2]; drift.faces[3*t+2] = s; }   /* either orientation */
    ala_chart_gap(arena, c, &drift, 4, &g);
    if (g.level > 0 || fabs(g.across-12) > 1e-4 || fabs(g.along-9) > 1e-4 || fabs(g.mean-15) > 1e-4 || strcmp(ala_pair_kind(&g), "apart")) fails++;
    ala_chart_gap(arena, c, c+1, 4, &g); if (fabs(g.level-70) > 1e-3 || g.along > 1e-4 || strcmp(ala_pair_kind(&g), "copy")) fails++;
    AsmChart none; memset(&none, 0, sizeof none); ala_chart_gap(arena, c, &none, 4, &g); if (g.shared > 0 || ala_pair_copy(&g)) fails++;
    uint64_t rng = 5; double sum = 0;
    for (int trial = 0; trial < 60; trial++) {
        AsmChart r[2]; double shared = 0, within = 0, mean = 0, across = 0, along = 0; memset(r, 0, sizeof r);
        for (int s = 0; s < 2; s++) {
            r[s].nf = 1+(size_t)(ala_test_rng(&rng)%30); r[s].nv = 3*r[s].nf; r[s].faces = ARENA_ALLOC(arena, r[s].nv*sizeof *r[s].faces);
            r[s].placed_uv = ARENA_ALLOC(arena, 2*r[s].nv*sizeof *r[s].placed_uv); r[s].xyz = ARENA_ALLOC(arena, 3*r[s].nv*sizeof *r[s].xyz);
            for (size_t v = 0; v < r[s].nv; v++) {
                r[s].faces[v] = (int32_t)v;
                for (int d = 0; d < 2; d++) r[s].placed_uv[2*v+(size_t)d] = (double)(ala_test_rng(&rng)%1000)/100;
                for (int d = 0; d < 3; d++) r[s].xyz[3*v+(size_t)d] = (float)(ala_test_rng(&rng)%1000)/100;
            }
        }
        for (size_t i = 0; i < r[0].nf; i++) for (size_t k = 0; k < r[1].nf; k++) {
            double qa[3][2], qb[3][2], w[2], pa[3], pb[3]; ala_chart_corners(r, i, qa); ala_chart_corners(r+1, k, qb);
            double area = ala_tri_clip(qa, qb, w); if (!(area > 0)) continue;
            ala_chart_spot(r, i, qa, w, pa); ala_chart_spot(r+1, k, qb, w, pb);
            double d = sqrt((pa[0]-pb[0])*(pa[0]-pb[0])+(pa[1]-pb[1])*(pa[1]-pb[1])+(pa[2]-pb[2])*(pa[2]-pb[2]));
            shared += area; mean += area*d; if (d <= 4) within += area;
            double off[3] = {pa[0]-pb[0], pa[1]-pb[1], pa[2]-pb[2]}, s1, s2; ala_spot_split(r, i, r+1, k, off, &s1, &s2);
            across += area*s1; along += area*s2; if (fabs(s1*s1+s2*s2-d*d) > 1e-9*(1+d*d)) fails++;
        }
        ala_chart_gap(arena, r, r+1, 4, &g); sum += shared;
        if (fabs(g.shared-shared) > 1e-9*(1+shared) || fabs(g.within-within) > 1e-9*(1+shared) || fabs(g.mean*g.shared-mean) > 1e-9*(1+mean) ||
            fabs(g.across*g.shared-across) > 1e-9*(1+mean) || fabs(g.along*g.shared-along) > 1e-9*(1+mean)) fails++;
    }
    AsmRun run; memset(&run, 0, sizeof run); run.charts = c; run.n_charts = 6; AlaPairGap many[12], one;   /* the parallel list: each its own */
    int64_t pair[12]; uint8_t want[12];
    for (int k = 0; k < 12; k++) { pair[k] = ala_pair_key(0, (size_t)(1+k%5)); want[k] = k != 7; }
    ala_pair_gaps(&run, pair, want, 12, 4, 4, many);
    for (int k = 0; k < 12; k++) {
        ala_chart_gap(arena, c, c+1+k%5, 4, &one); if (k == 7) memset(&one, 0, sizeof one);
        fails += memcmp(&one, many+k, sizeof one) != 0;
    }
    fprintf(stderr, "  layer assembly 3-D distance of overlapping charts (SET_ASIDE), sweep == all pairs: %s\n", fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails || !(sum > 0);
}

/* (A2) A chart's price against taking it out and looking, and the cover against the plain greedy: random graphs, groups that
 * are part of the charts, joins leaving the group, repeated and self joins. */
static int ala_selftest_aside_cover(void)
{
    Arena_T arena = Arena_new(); int fails = 0; uint64_t rng = 91; size_t covers = 0, holding = 0;
    for (int trial = 0; trial < 300; trial++) {
        size_t nc = 2+(size_t)(ala_test_rng(&rng)%24), nr = (size_t)(ala_test_rng(&rng)%(2*nc)), want = (size_t)(ala_test_rng(&rng)%60), n = 0, count = 0;
        AsmChart *ch = ARENA_CALLOC(arena, nc, sizeof *ch); AsmRelation *rel = ARENA_CALLOC(arena, nr ? nr : 1, sizeof *rel);
        AsmRun run; memset(&run, 0, sizeof run); run.charts = ch; run.n_charts = nc; run.rels = rel; run.n_rels = nr;
        uint8_t *join = ARENA_CALLOC(arena, nr ? nr : 1, 1), *has = ARENA_CALLOC(arena, nc*nc, 1), *aside = ARENA_CALLOC(arena, nc, 1);
        size_t *group = ARENA_ALLOC(arena, nc*sizeof *group); double *price = ARENA_CALLOC(arena, nc, sizeof *price);
        for (size_t c = 0; c < nc; c++) { ch[c].area3d = ala_test_rng(&rng)%9 ? (double)(1+ala_test_rng(&rng)%12) : 0; if (ala_test_rng(&rng)%6) group[count++] = c; }
        if (count < 2) continue;
        for (size_t i = 0; i < nr; i++) {
            rel[i].a = (int32_t)(ala_test_rng(&rng)%nc); rel[i].b = (int32_t)(ala_test_rng(&rng)%nc); join[i] = ala_test_rng(&rng)%5 != 0;
        }
        AlaTouch touch; ala_touch_build(arena, &run, &touch);
        ala_leave_prices(arena, &run, &touch, join, group, count, price);
        for (size_t k = 0; k < count; k++) {   /* the part of k, then what is left of it without k */
            uint8_t *in = ARENA_CALLOC(arena, nc, 1), *part = ARENA_CALLOC(arena, nc, 1); double total = 0, largest = 0; size_t parts = 0;
            for (size_t q = 0; q < count; q++) in[group[q]] = 1;
            part[group[k]] = 1;
            for (int grew = 1; grew; ) {
                grew = 0;
                for (size_t i = 0; i < nr; i++) if (join[i] && in[rel[i].a] && in[rel[i].b] && part[rel[i].a] != part[rel[i].b]) { part[rel[i].a] = part[rel[i].b] = 1; grew = 1; }
            }
            for (size_t c = 0; c < nc; c++) { if (part[c]) total += ch[c].area3d; else in[c] = 0; }
            size_t *rest = ARENA_ALLOC(arena, nc*sizeof *rest), m = 0; for (size_t c = 0; c < nc; c++) if (in[c]) rest[m++] = c;
            uint8_t *out = ARENA_CALLOC(arena, nc, 1); out[group[k]] = 1;
            largest = ala_aside_rest(arena, &run, &touch, join, rest, m, out, &parts); holding += parts > 1;
            fails += fabs(price[k]-(total-largest)) > 1e-9;
        }
        int64_t *pair = ARENA_ALLOC(arena, (want ? want : 1)*sizeof *pair);
        for (size_t i = 0; i < want; i++) {
            size_t a = group[ala_test_rng(&rng)%count], b = group[ala_test_rng(&rng)%count], lo = a < b ? a : b, hi = a < b ? b : a;
            if (a == b || has[lo*nc+hi]) continue;
            has[lo*nc+hi] = 1; pair[n++] = ala_pair_key(a, b);
        }
        uint8_t *plain = ARENA_CALLOC(arena, count, 1), *hit = ARENA_CALLOC(arena, n ? n : 1, 1);
        size_t got = ala_aside_cover(arena, group, count, price, pair, n, aside), marked = 0; covers += got > 0;
        for (;;) {
            size_t best = SIZE_MAX; double cost = INFINITY;
            for (size_t s = 0; s < count; s++) {
                size_t d = 0, c = group[s]; for (size_t i = 0; i < n; i++) d += !hit[i] && ((size_t)(pair[i] >> 32) == c || (size_t)(pair[i] & 0xffffffff) == c);
                if (d && price[s]/(double)d < cost) { cost = price[s]/(double)d; best = s; }
            }
            if (best == SIZE_MAX) break;
            plain[best] = 1;
            for (size_t i = 0; i < n; i++) if ((size_t)(pair[i] >> 32) == group[best] || (size_t)(pair[i] & 0xffffffff) == group[best]) hit[i] = 1;
        }
        for (;;) {   /* the dearest chart to spare goes back (ties: the higher id), one at a time */
            size_t worst = SIZE_MAX;
            for (size_t s = 0; s < count; s++) {
                if (!plain[s] || (worst != SIZE_MAX && price[s] < price[worst])) continue;
                int spare = 1;
                for (size_t i = 0; i < n; i++) {
                    size_t a = (size_t)(pair[i] >> 32), b = (size_t)(pair[i] & 0xffffffff);
                    if ((a == group[s] && !plain[ala_group_slot(group, count, b)]) || (b == group[s] && !plain[ala_group_slot(group, count, a)])) spare = 0;
                }
                if (spare) worst = s;
            }
            if (worst == SIZE_MAX) break;
            plain[worst] = 0;
        }
        for (size_t s = 0; s < count; s++) { fails += plain[s] != aside[group[s]]; marked += aside[group[s]]; }
        for (size_t i = 0; i < n; i++) fails += !aside[(size_t)(pair[i] >> 32)] && !aside[(size_t)(pair[i] & 0xffffffff)];
        fails += marked != got;
        int64_t outside = ala_pair_key(group[0], nc+5); fails += ala_aside_cover(arena, group, count, price, &outside, 1, aside) != 0;
    }
    fprintf(stderr, "  layer assembly set-aside prices == taking the chart out (%zu that hold others on), cover == the plain greedy (%zu): %s\n",
            holding, covers, fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails || !covers || !holding;
}

/* (A2) One group through both stages.  Charts 0-1-2-3-4 in a chain and 5 on 1; 3 and 4 (1 vox^2 each) lie on 0 (100) as copies;
 * 6-7 is a second piece whose two charts lie on each other one wrap apart. */
static int ala_selftest_aside_group(void)
{
    enum { NC = 8, NR = 6 };
    Arena_T arena = Arena_new(); int fails = 0, io = 1; AsmChart ch[NC]; AsmRelation rel[NR]; memset(rel, 0, sizeof rel); double *leaf[NC];
    static const int32_t end[NR][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {1, 5}, {6, 7}};
    static const double at[NC][3] = {{0, 0, 10}, {20, 0, 7}, {40, 0, 6}, {2, 2, 1}, {6, 6, 1}, {20, 20, 3}, {60, 0, 5}, {62, 0, 5}};
    static const double size[NC] = {100, 50, 48, 1, 1, 10, 25, 25};
    for (int i = 0; i < NR; i++) { rel[i].a = end[i][0]; rel[i].b = end[i][1]; }
    for (int c = 0; c < NC; c++) { ala_test_patch(arena, ch+c, at[c][0], at[c][1], at[c][2], 3, c == 7 ? 12 : 0, 0, leaf+c); ch[c].area3d = size[c]; }
    AsmRun run; memset(&run, 0, sizeof run); run.charts = ch; run.n_charts = NC; run.rels = rel; run.n_rels = NR;
    AlaTouch touch; ala_touch_build(arena, &run, &touch);
    int64_t contact[3] = {ala_pair_key(0, 3), ala_pair_key(0, 4), ala_pair_key(1, 2)}; double area[3] = {1, 1, 5};
    uint8_t split[3] = {1, 1, 0}, aside[NC], copy[3], join[NR] = {1, 1, 1, 1, 1, 1}, in_play[NC]; memset(aside, 0, sizeof aside); memset(copy, 0, sizeof copy);
    size_t order[NC] = {0, 1, 2, 3, 4, 5, 6, 7}, cut_of[NC]; AlaAsideTry t; memset(in_play, 0, sizeof in_play); memset(cut_of, 0, sizeof cut_of);
    AlaJob j; memset(&j, 0, sizeof j); j.count = 6; j.area = 210; j.solved = 1; j.split_pairs = 2; j.n_contact = 3; j.contact = contact;
    j.contact_area = area; j.contact_split = split;
    AlaAside a; memset(&a, 0, sizeof a); a.gap = 4; a.stages = 3; a.workers = 1;
#define ALA_PLAN_LATE(late) ala_aside_plan(arena, &run, &touch, join, order, &j, 0, 0, &a, late, aside, copy, &t, NULL, &io)
#define ALA_PLAN() ALA_PLAN_LATE(0)
    if (ALA_PLAN() || a.glue.groups) fails++;                                              /* the switch off */
    a.limit = .02; a.stages = 2; if (ALA_PLAN() || a.glue.groups) fails++;                 /* the qualification only */
    a.stages = 0; if (ALA_PLAN() || a.glue.groups != 1 || a.glue.copies != 2 || a.glue.kept || a.glue.over || aside[3] || aside[4]) fails++;   /* measured only */
    memset(&a.glue, 0, sizeof a.glue);
    a.stages = 3; a.limit = .005; if (ALA_PLAN() || a.glue.over != 1 || aside[3] || aside[4]) fails++;   /* 2 of 210 is beyond half a percent */
    a.limit = .02; j.failing_seams = 1; if (ALA_PLAN() || a.glue.groups != 1) fails++;     /* a seam fails: as ever */
    j.failing_seams = 0; j.unseated = 1; if (ALA_PLAN()) fails++;
    j.unseated = 0; j.failed_solve = 1; if (ALA_PLAN()) fails++;
    j.failed_solve = 0; j.ok = 1; if (ALA_PLAN() || a.glue.groups != 1) fails++;
    j.ok = 0; for (size_t v = 0; v < ch[4].nv; v++) ch[4].xyz[3*v] = 12;                   /* one pair apart: cut there, the copy waits */
    memset(copy, 0, sizeof copy); if (ALA_PLAN() != 2 || a.glue.apart != 1 || a.glue.waiting_groups != 1 || !copy[0] || copy[1] || copy[2] || aside[3] || aside[4]) fails++;
    a.stages = 0; if (ALA_PLAN() || a.glue.waiting_groups != 1 || a.glue.apart != 2) fails++;   /* measured only: no copy waits */
    a.stages = 3; a.glue.apart_groups--;
    for (size_t v = 0; v < ch[3].nv; v++) ch[3].xyz[3*v] = 12;                             /* both apart: as ever */
    memset(copy, 0, sizeof copy); if (ALA_PLAN() != 0 || a.glue.apart_groups != 2 || copy[0] || copy[1]) fails++;
    a.gap = 1e9; if (ALA_PLAN() != 1 || !aside[3] || !aside[4]) fails++;                   /* the A/B's "every pair a copy" */
    memset(aside, 0, sizeof aside); a.gap = 4; for (int c = 3; c < 5; c++) for (size_t v = 0; v < ch[c].nv; v++) ch[c].xyz[3*v] = 0;
    memset(&a.glue, 0, sizeof a.glue);
    if (ALA_PLAN() != 1 || a.glue.kept != 1 || a.glue.charts != 2 || fabs(a.glue.area-2) > 1e-12 || fabs(a.glue.left-2) > 1e-12 || t.parts != 1 || fabs(t.left-2) > 1e-12 || fabs(t.total-210) > 1e-12 ||
        aside[0] || !aside[3] || !aside[4]) fails++;
    /* CARRY_ON's last rounds: open seams no longer stand in the way, and in the last one neither does the share */
    AlaAsideTry was = t; memset(aside, 0, sizeof aside); j.failing_seams = 1; if (ALA_PLAN() || aside[3] || aside[4]) fails++;
    if (ALA_PLAN_LATE(1) != 1 || !aside[3] || !aside[4] || aside[0]) fails++;
    memset(aside, 0, sizeof aside); a.limit = .005; if (ALA_PLAN_LATE(1) || aside[3] || aside[4]) fails++;
    if (ALA_PLAN_LATE(2) != 1 || !aside[3] || !aside[4] || aside[0]) fails++;
    memset(aside, 0, sizeof aside); a.gap = 1e-9; if (ALA_PLAN_LATE(2) != 1 || !aside[3] || !aside[4]) fails++;   /* pairs apart as well */
    j.unseated = 1; if (ALA_PLAN_LATE(2)) fails++;
    j.unseated = 0; j.failing_seams = 0; a.gap = 4; a.limit = .02; t = was;
#undef ALA_PLAN
#undef ALA_PLAN_LATE
    size_t cut = ala_aside_apply(&run, &touch, leaf, aside, join, in_play, cut_of);         /* 3 and 4 leave together: 2-3 goes, 3-4 stays */
    if (cut != 1 || !join[0] || !join[1] || join[2] || !join[3] || !join[4] || !join[5] || cut_of[3] != 1 || cut_of[4] || !in_play[3] || !in_play[4] || in_play[0]) fails++;
    for (int c = 0; c < NC; c++) fails += (ch[c].placed_uv[0] > 900) != (c == 3 || c == 4);
    /* a chart that holds others on: 1 lies on 2.  1 would take 0 and 5 off the rest (110 of 210), 2 only 3 and 4 (50): 2 leaves, or nothing */
    int64_t bridge = ala_pair_key(1, 2); memset(join, 1, sizeof join); memset(aside, 0, sizeof aside);
    if (ala_aside_try(arena, &run, &touch, join, order, 6, &bridge, 1, .2, aside, &t) || aside[1] || aside[2]) fails++;
    if (!ala_aside_try(arena, &run, &touch, join, order, 6, &bridge, 1, .25, aside, &t) || aside[1] || !aside[2] || t.parts != 2 || fabs(t.left-50) > 1e-12) fails++;
    /* the qualification: piece 0's copies leave, each alone; the pair apart in piece 1 stays for the minimum cut */
    memset(aside, 0, sizeof aside); memset(&a.fix, 0, sizeof a.fix);
    for (int c = 3; c < 5; c++) for (size_t v = 0; v < ch[c].nv; v++) ch[c].placed_uv[2*v] -= 1000;
    size_t starts[2] = {0, 6}, counts[2] = {6, 2}, comp[NC] = {0, 0, 0, 0, 0, 0, 1, 1}, rels = 0;
    int64_t ov[4] = {ala_pair_key(6, 7), ala_pair_key(0, 3), ala_pair_key(0, 4), ala_pair_key(1, 2)}; double ova[4] = {15, 1, 1, 5};
    uint8_t unresolved[4] = {1, 1, 1, 0}, why[4] = {1, 2, 3, 0}, cutc[NC], bad[NC]; memset(cutc, 0, sizeof cutc); memset(bad, 1, sizeof bad);
    a.stages = 1; if (ala_aside_fix(arena, &run, &touch, leaf, order, starts, counts, comp, ov, ova, why, unresolved, 4, 2, &a, aside, join, cutc, bad, NULL, &rels)) fails++;
    a.stages = 0; if (ala_aside_fix(arena, &run, &touch, leaf, order, starts, counts, comp, ov, ova, why, unresolved, 4, 2, &a, aside, join, cutc, bad, NULL, &rels) || rels || !unresolved[1] || !unresolved[2] || cutc[3] || a.fix.copies != 2 || a.fix.apart != 1 || a.fix.kept || a.n_row) fails++;   /* measured only */
    memset(&a.fix, 0, sizeof a.fix);
    a.stages = 3; long did = ala_aside_fix(arena, &run, &touch, leaf, order, starts, counts, comp, ov, ova, why, unresolved, 4, 2, &a, aside, join, cutc, bad, NULL, &rels);
    if (did != 2 || rels != 2 || !unresolved[0] || unresolved[1] || unresolved[2] || !cutc[3] || !cutc[4] || cutc[0] || cutc[6] || cutc[7] || bad[3] || !bad[0] ||
        !join[0] || !join[1] || join[2] || join[3] || !join[4] || !join[5] || a.fix.kept != 1 || a.fix.apart_groups != 1 || a.fix.joins_cut != 2) fails++;
    for (int c = 0; c < NC; c++) fails += (ch[c].placed_uv[0] > 900) != (c == 3 || c == 4) || aside[c];
    if (a.n_row != 2 || a.row[0].round != 402 || a.row[0].chart != 3 || a.row[1].chart != 4 || a.row[0].joins_cut != 2 || a.row[1].joins_cut != 0) fails++;
    for (int i = 0; i < 200 && !fails; i++) fails += ala_aside_record(&a, (AlaAsideRow){i, 1, 2, 3, 4, t}) != 0;
    if (a.n_row != 202 || a.row[201].round != 199) fails++;
    free(a.row); if (!io) fails++;
    fprintf(stderr, "  layer assembly overlapping copies set aside, pairs apart cut, the rest kept, in both stages (SET_ASIDE): %s\n", fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

/* (FIX_CLEAR) The overlap test against all pairs of faces, and the list: a pair the trim cleaned in one round is what the next
 * round could not tell from one it cannot clear; it leaves the list, a pair still overlapping and everything not of one piece stay. */
static int ala_selftest_ov_clear(void)
{
    enum { NC = 7 };
    Arena_T arena = Arena_new(); int fails = 0; uint64_t rng = 17; size_t meet = 0; AsmChart c[NC];
    static const double at[NC][3] = {{0, 0, 20}, {18, 4, 10}, {20, 0, 5}, {19.9995, 6, 5}, {19.99, 12, 5}, {40, 0, 5}, {17, 0, 6}};
    for (int k = 0; k < NC; k++) ala_test_patch(arena, c+k, at[k][0], at[k][1], at[k][2], k ? 10 : 20, 0, 0, NULL);
    static const uint8_t over[NC] = {1, 1, 0, 0, 1, 0, 1};   /* 2 in (a fifth of it: the trim takes a quarter at most); an edge shared; half a thousandth in; a hundredth in; beside; 3 in */
    for (int k = 0; k < NC; k++) fails += ala_charts_overlap(arena, c, c+k) != over[k] || ala_charts_overlap(arena, c+k, c) != over[k];
    AsmChart none; memset(&none, 0, sizeof none); if (!ala_charts_overlap(arena, c, &none)) fails++;   /* what the trim would refuse stays listed */
    for (int trial = 0; trial < 400; trial++) {
        AsmChart r[2]; int all = 0; memset(r, 0, sizeof r);
        for (int s = 0; s < 2; s++) {
            r[s].nf = 2+(size_t)(ala_test_rng(&rng)%4); r[s].nv = 3*r[s].nf; r[s].faces = ARENA_ALLOC(arena, r[s].nv*sizeof *r[s].faces);
            r[s].placed_uv = ARENA_ALLOC(arena, 2*r[s].nv*sizeof *r[s].placed_uv);
            for (size_t f = 0; f < r[s].nf; f++) {
                double o[2]; for (int d = 0; d < 2; d++) o[d] = (double)(ala_test_rng(&rng)%1000)/100;
                for (size_t v = 3*f; v < 3*f+3; v++) { r[s].faces[v] = (int32_t)v; for (int d = 0; d < 2; d++) r[s].placed_uv[2*v+(size_t)d] = o[d]+(double)(ala_test_rng(&rng)%200)/100; }
            }
        }
        for (size_t i = 0; i < r[0].nf; i++) for (size_t k = 0; k < r[1].nf; k++) {
            double q[3][2], x[6], y[6]; ala_chart_corners(r, i, q); memcpy(x, q, sizeof x); ala_chart_corners(r+1, k, q); memcpy(y, q, sizeof y);
            all |= ala_tri_overlap(x, y, 1e-3);
        }
        fails += ala_charts_overlap(arena, r, r+1) != all; meet += (size_t)all;
    }
    if (meet < 40 || meet > 360) fails++;   /* both answers occur */
    AsmRun run; memset(&run, 0, sizeof run); run.charts = c; run.n_charts = NC;
    AlaTouch touch; ala_touch_build(arena, &run, &touch);
    int64_t key[8] = {ala_pair_key(0, 1), ala_pair_key(0, 2), ala_pair_key(0, 4), ala_pair_key(0, 5), ala_pair_key(3, 3), ala_pair_key(0, 6), ala_pair_key(2, 5), ala_pair_key(0, 3)};
    double area[8] = {30, 1, 2, 3, 4, 5, 6, 7}; size_t n = 8, comp[NC] = {0, 0, 0, 0, 0, 1, 0}; uint8_t cut[NC] = {0, 0, 0, 0, 0, 0, 1}, join[1] = {0};
    if (ala_ov_clear(arena, &run, &touch, 1, key, area, &n, cut, comp, 4) != 2 || n != 6) fails++;   /* 0-2 and 0-3 are clear; 0-5 and 2-5 lie in two pieces, 3-3 is a chart on itself, 6 is cut out */
    static const double left[6] = {30, 2, 3, 4, 5, 6}; for (int k = 0; k < 6; k++) fails += fabs(area[k]-left[k]) > 0;
    size_t removed = 0, seams = 0; double gone = 0;   /* the trim takes 1's faces off 0; run again it finds nothing to remove and no seam in the way */
    if (ala_trim_overlap(arena, &run, &touch, join, 1, 0, &removed, &gone, NULL, NULL, &seams) || !removed || seams) fails++;
    if (ala_trim_overlap(arena, &run, &touch, join, 1, 0, &removed, &gone, NULL, NULL, &seams) || removed || seams) fails++;
    if (ala_ov_clear(arena, &run, &touch, 1, key, area, &n, cut, comp, 1) != 1 || n != 5 || key[0] != ala_pair_key(0, 4)) fails++;
    n = 0; if (ala_ov_clear(arena, &run, &touch, 1, key, area, &n, cut, comp, 4) || n) fails++;
    fprintf(stderr, "  layer assembly overlaps an earlier round trimmed away leave the list (FIX_CLEAR), sweep == all pairs: %s\n", fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

/* (FIX_CLEAR 2) The contact of two charts alone against the measurement of the whole group that lists them, on random layouts of
 * patches; the contact bound: a strip 3 wide is no contact, one 6 wide is; the pairs the trims left, and the list. */
static int ala_selftest_two_contact(void)
{
    enum { NC = 7 };
    Arena_T arena = Arena_new(); int fails = 0; uint64_t rng = 23; size_t touching = 0, tolerated = 0; AsmRun run; memset(&run, 0, sizeof run);
    for (int trial = 0; trial < 40; trial++) {
        AsmChart *c = ARENA_CALLOC(arena, NC, sizeof *c);
        for (int k = 0; k < NC; k++) {
            ala_test_patch(arena, c+k, (double)(ala_test_rng(&rng)%400)/10, (double)(ala_test_rng(&rng)%400)/10, 8+(double)(ala_test_rng(&rng)%120)/10, 3+(int)(ala_test_rng(&rng)%8), 0, 0, NULL);
            c[k].id = k; c[k].placed = 1; c[k].placement_state = ASM_PLACE_ROOT;
        }
        run.arena = arena; run.charts = c; run.n_charts = NC; AlaTouch touch; ala_touch_build(arena, &run, &touch);
        AsmField *f = AsmField_new_local(arena, &run, NULL, NULL); AlaContactCtx ctx; memset(&ctx, 0, sizeof ctx); ctx.f = f; AsmContactStats st; memset(&st, 0, sizeof st);
        if (!f || AsmField_build_contacts(f) || AsmContacts_measure(f->contacts, f->uv, NULL, ala_contact, &ctx, &st) || !st.complete) { fails++; free(ctx.keys); free(ctx.area); continue; }
        int64_t pair[NC*(NC-1)/2]; double want[NC*(NC-1)/2], got[NC*(NC-1)/2]; size_t n = 0;
        for (size_t a = 0; a < NC; a++) for (size_t b = a+1; b < NC; b++) {
            pair[n] = ala_pair_key(a, b); want[n] = 0;
            for (size_t i = 0; i < ctx.n; i++) if (ctx.keys[i] == pair[n]) want[n] += ctx.area[i];
            n++;
        }
        ala_two_contacts(&run, &touch, pair, NULL, n, trial%2 ? 4 : 1, got);
        for (size_t i = 0; i < n; i++) {
            size_t a = (size_t)(pair[i] >> 32), b = (size_t)(pair[i] & 0xffffffff);
            fails += !(fabs(got[i]-want[i]) <= 1e-9*(1+want[i])) || (want[i] > 0) != (got[i] > 0); touching += got[i] > 0;
            tolerated += !(got[i] > 0) && ala_charts_overlap(arena, c+a, c+b);
#ifdef ALA_ORDINARY_VERBOSE
            if (!(fabs(got[i]-want[i]) <= 1e-9*(1+want[i])) || (want[i] > 0) != (got[i] > 0))
                fprintf(stderr, "trial %d pair %zu-%zu: group %.17g, two alone %.17g; overlap %d; u %.2f / %.2f v %.2f / %.2f cells %zu / %zu\n", trial, a, b, want[i], got[i],
                        ala_charts_overlap(arena, c+a, c+b), c[a].placed_uv[0], c[b].placed_uv[0], c[a].placed_uv[1], c[b].placed_uv[1], c[a].nf, c[b].nf);
#endif
        }
        free(ctx.keys); free(ctx.area);
    }
    if (touching < 50 || tolerated < 10) fails++;   /* contacts, and overlaps within the bound, both occur */
    AsmChart c[NC]; static const double u[NC] = {0, 17, 14, 20, 60, 0, 17};   /* 3 in, 6 in, beside, far, and a second piece with 3 in */
    for (int k = 0; k < NC; k++) { ala_test_patch(arena, c+k, u[k], k > 4 ? 100 : 0, 20, 10, 0, 0, NULL); c[k].id = k; c[k].placed = 1; c[k].placement_state = ASM_PLACE_ROOT; }
    run.charts = c; run.n_charts = NC; AlaTouch touch; ala_touch_build(arena, &run, &touch);
    if (fabs(ala_two_contact(arena, &run, &touch, 0, 1)) > 0 || !ala_charts_overlap(arena, c, c+1) || !(ala_two_contact(arena, &run, &touch, 0, 2) > 0) ||
        fabs(ala_two_contact(arena, &run, &touch, 0, 3)) > 0 || fabs(ala_two_contact(arena, &run, &touch, 0, 4)) > 0) fails++;
    AsmChart none = c[1]; none.placed_uv = NULL; c[1] = none; if (!(ala_two_contact(arena, &run, &touch, 0, 1) < 0)) fails++;   /* not measured: no answer */
    ala_test_patch(arena, c+1, 17, 0, 20, 10, 0, 0, NULL); c[1].id = 1; c[1].placed = 1; c[1].placement_state = ASM_PLACE_ROOT;
    int64_t key[5] = {ala_pair_key(0, 1), ala_pair_key(0, 2), ala_pair_key(5, 6), ala_pair_key(0, 3), ala_pair_key(2, 2)}; double area[5] = {1, 2, 3, 4, 5};
    uint8_t left[5] = {1, 1, 0, 1, 1}, cut[NC]; size_t n = 5, comp[NC] = {0, 0, 0, 0, 0, 1, 1}; memset(cut, 0, sizeof cut);
    if (ala_left_clear(arena, &run, &touch, key, left, 5, 4) != 2 || left[0] || !left[1] || left[2] || left[3] || !left[4]) fails++;   /* 3 in and beside go; 6 in and a chart on itself stay */
    if (ala_ov_clear(arena, &run, &touch, 1, key, area, &n, cut, comp, 4) != 1 || n != 4) fails++;                                   /* mode 1: only the pair beside each other */
    if (ala_ov_clear(arena, &run, &touch, 2, key, area, &n, cut, comp, 4) != 2 || n != 2 || key[0] != ala_pair_key(0, 2) || key[1] != ala_pair_key(2, 2)) fails++;
    fprintf(stderr, "  layer assembly contact of two charts == their group's, pairs within the contact bound resolved (FIX_CLEAR 2): %s\n", fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

/* (TRIM_BAND) Patches of 40 x 40 cells, the first columns 1.2 times as wide in the layout as on the papyrus: inside the 25% band, outside the 10% one.  Three such columns are
 * 7.5% of the area, which passes.  A trim that takes 12 good columns leaves 3 of 28, 10.7%: found, with its shares.  One that loses three good columns passes, and so does one
 * whose bad columns went.  An untrimmed failing patch, a cut one and one already listed stay as they are. */
static int ala_selftest_trim_band(void)
{
    enum { NC = 6, N = 40 };
    static const int bad[NC] = {3, 3, 6, 6, 6, 6}, from[NC] = {0, 0, 6, 0, 0, 0}, upto[NC] = {28, 37, 40, 40, 40, 40};   /* columns out of the band, the columns that stay */
    static const uint8_t trimmed[NC] = {1, 1, 1, 0, 1, 1}, cut[NC] = {0, 0, 0, 0, 1, 0};
    Arena_T arena = Arena_new(); int fails = 0; AsmChart c[NC];
    for (int pass = 0; pass < 2; pass++) {
        for (int k = 0; k < NC; k++) {
            ala_test_patch(arena, c+k, 0, 100*k, N, N, 0, 0, NULL); c[k].id = k; c[k].placed = 1; c[k].placement_state = ASM_PLACE_ROOT; size_t w = 0;
            for (size_t v = 0; v < c[k].nv; v++) { int x = (int)(v%(N+1)); c[k].placed_uv[2*v] = x+.2*(x < bad[k] ? x : bad[k]); }
            for (size_t t = 0; t < c[k].nf; t++) {   /* what the trims took: whole columns */
                int x = (int)(t/2%N); if (x < from[k] || x >= upto[k]) continue;
                memmove(c[k].faces+3*w, c[k].faces+3*t, 3*sizeof *c[k].faces); w++;
            }
            c[k].nf = w; c[k].area3d = (double)w/2;
        }
        AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = c; run.n_charts = NC; AlaTouch touch; ala_touch_build(arena, &run, &touch);
        uint8_t listed[NC] = {0, 0, 0, 0, 0, 1}; double w10[NC] = {1, 1, 1, 1, 1, .5}, w25[NC] = {1, 1, 1, 1, 1, .5};
        if (ala_trim_band(arena, &run, &touch, trimmed, cut, pass ? 4 : 1, listed, w10, w25) != 1) fails++;
        fails += !listed[0] || listed[1] || listed[2] || listed[3] || listed[4] || !listed[5] || fabs(w10[0]-25/28.) > 1e-6 || fabs(w25[0]-1) > 1e-6 || fabs(w10[5]-.5) > 0 || fabs(w25[5]-.5) > 0;
        for (int k = 1; k < 5; k++) fails += fabs(w10[k]-1) > 0 || fabs(w25[k]-1) > 0;
        if (ala_trim_band(arena, &run, &touch, trimmed, cut, 1, listed, w10, w25)) fails++;   /* a listed chart is not new */
    }
    fprintf(stderr, "  layer assembly trimmed charts measured on the faces they have left (TRIM_BAND): %s\n", fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

/* (FREE_TRIM) Two patches 5 deep in each other lose the overlap from the smaller one and nothing is left in contact; a chart that is
 * refined or would lose too much is not trimmed and its partner gives instead; a pair neither can clear is left; undone, every byte
 * of the charts is back and no face is shed. */
static int ala_selftest_free_trim(void)
{
    enum { NC = 7 };
    Arena_T arena = Arena_new(), keep = Arena_new(); int fails = 0; AsmChart c[NC]; AlaShed *sheds = NULL; size_t n_sheds = 0, cap = 0;
    static const double at[NC][3] = {{0, 0, 30}, {25, 0, 28}, {0, 100, 30}, {25, 100, 28}, {0, 200, 30}, {6, 200, 30}, {0, 300, 30}};
    for (int k = 0; k < NC; k++) {
        ala_test_patch(arena, c+k, at[k][0], at[k][1], at[k][2], (int)at[k][2], 0, 0, NULL); c[k].id = k; c[k].placed = 1; c[k].placement_state = ASM_PLACE_ROOT;
        c[k].boundary = ARENA_CALLOC(arena, c[k].nv, 1);
    }
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = c; run.n_charts = NC; AlaTouch touch; ala_touch_build(arena, &run, &touch);
    uint8_t join[1] = {0}, certified[NC] = {1, 1, 1, 1, 1, 1, 1}, left[4] = {9, 9, 9, 9}; AlaTrimSave saves[8]; size_t n_saves = 0; AlaFreeTrim st; memset(&st, 0, sizeof st);
    int32_t *was[NC]; size_t nf[NC];
    for (int k = 0; k < NC; k++) { nf[k] = c[k].nf; was[k] = ARENA_ALLOC(arena, 3*nf[k]*sizeof **was); memcpy(was[k], c[k].faces, 3*nf[k]*sizeof **was); }
    int64_t key[4] = {ala_pair_key(0, 1), ala_pair_key(2, 3), ala_pair_key(4, 5), ala_pair_key(6, 6)}; double area[4] = {140, 140, 720, 1};
    uint32_t flags = c[3].flags; c[3].flags |= 1u << ASM_CHART_REFINED_SHIFT;   /* 3 is refined: 2 gives its faces instead */
    if (AsmRefine_level(c+3) != 1) fails++;
    if (ala_free_trim(arena, keep, &run, &touch, join, certified, key, area, 4, 4, left, saves, &n_saves, &sheds, &n_sheds, &cap, &st) != 2) fails++;
    if (left[0] || left[1] || !left[2] || !left[3]) fails++;
    if (c[0].nf != nf[0] || c[1].nf != nf[1]-2*5*28 || c[3].nf != nf[3] || c[2].nf != nf[2]-2*5*28 || c[4].nf != nf[4] || c[5].nf != nf[5]) fails++;
    if (n_sheds != 2 || sheds[0].chart != 1 || sheds[1].chart != 2 || sheds[0].nf != 2*5*28 || st.cleared != 2 || st.charts != 2 || st.faces != 4*5*28 || st.back) fails++;
    if (ala_free_trim_undo(arena, &run, saves, n_saves, NULL, sheds, &n_sheds, 0) || n_sheds) fails++;
    for (int k = 0; k < NC; k++) fails += c[k].nf != nf[k] || memcmp(c[k].faces, was[k], 3*nf[k]*sizeof **was) || fabs(c[k].area3d-at[k][2]*at[k][2]) > 1e-9;
    c[3].flags = flags; certified[0] = 0;   /* the uncertified chart gives first, though it is the larger */
    if (ala_free_trim(arena, keep, &run, &touch, join, certified, key, area, 1, 1, left, saves, &n_saves, &sheds, &n_sheds, &cap, &st) || c[0].nf != nf[0]-2*5*28 || c[1].nf != nf[1]) fails++;
    n_sheds = 0; if (ala_free_trim(arena, keep, &run, &touch, join, certified, key, area, 0, 1, left, saves, &n_saves, &sheds, &n_sheds, &cap, &st) || n_saves || n_sheds) fails++;
    fprintf(stderr, "  layer assembly free pieces trimmed before they are cut, the partner instead, undone bit for bit (FREE_TRIM): %s\n", fails ? "FAIL" : "ok");
    free(sheds); Arena_dispose(&keep); Arena_dispose(&arena); return fails;
}

/* A seam between a column of chart a and one of chart b (0 the left, 1 the right), a witness each vox from v0 to v1. */
static void ala_test_seam(AsmRun *run, size_t rel, int a, int col_a, int b, int col_b, int v0, int v1, uint32_t flags)
{
    AsmRelation *r = run->rels+rel; memset(r, 0, sizeof *r); r->a = a; r->b = b; r->corr_first = (int32_t)run->n_corr; r->corr_count = v1-v0+1;
    r->rms = .5f; r->continuity = ASM_CONT_SOURCE; r->flags = flags; r->seam_len = (float)(v1-v0);
    for (int v = v0; v <= v1; v++) {
        AsmCorr *w = run->corr+run->n_corr++; memset(w, 0, sizeof *w);
        for (int s = 0; s < 2; s++) {
            const AsmChart *c = run->charts+(s ? b : a); int row = 0; while ((size_t)(row*row) < c->nv) row++;
            int at = (v-(int)lround(c->placed_uv[1]))*row+((s ? col_b : col_a) ? row-1 : 0); if (s) w->vb = at; else w->va = at;
        }
    }
}

/* (FREE_TRIM) A solved piece of five charts in a chain of joins with their witnesses: 1 and 3 lie 5 deep in each other (a trim clears it), 0 and 4
 * for two thirds (it cannot).  What a trim clears costs no join; what it cannot costs the cheapest join between the two, the cross-wrap one,
 * and the trims stay; a pair already in two parts is left alone; a chart on itself, or a pair no cut can part, puts every face, seam
 * side and shed back. */
static int ala_selftest_free_clear(void)
{
    enum { NC = 5, NR = 4, NW = 128 };
    Arena_T arena = Arena_new(), keep = Arena_new(); int fails = 0; AlaShed *sheds = NULL; size_t n_sheds = 0, cap = 0;
    static const double at[NC][3] = {{0, 0, 30}, {30, 0, 30}, {60, 0, 60}, {30, 25, 30}, {0, 10, 30}}; const size_t less = 2*5*30;
    AsmChart c[NC]; AsmRelation rel[NR]; AsmCorr *corr = ARENA_CALLOC(arena, NW, sizeof *corr), *was = ARENA_ALLOC(arena, NW*sizeof *was);
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = c; run.n_charts = NC; run.rels = rel; run.n_rels = NR; run.corr = corr;
    size_t nf[NC], piece[NC] = {0, 1, 2, 3, 4}, sp = 0, sr = 0, sides = 0; int32_t *faces[NC];
    for (int k = 0; k < NC; k++) {
        AsmChart *C = c+k; int n = (int)at[k][2]; ala_test_patch(arena, C, at[k][0], at[k][1], at[k][2], n, 0, 0, NULL); C->id = k; C->placed = 1; C->placement_state = ASM_PLACE_ROOT;
        C->boundary = ARENA_CALLOC(arena, C->nv, 1); C->nrm = ARENA_CALLOC(arena, 3*C->nv, sizeof *C->nrm);
        for (int y = 0; y <= n; y++) for (int x = 0; x <= n; x++) { size_t v = (size_t)(y*(n+1)+x); C->nrm[3*v] = 1; C->boundary[v] = (uint8_t)(!x || !y || x == n || y == n); }
        nf[k] = C->nf; faces[k] = ARENA_ALLOC(arena, 3*C->nf*sizeof **faces); memcpy(faces[k], C->faces, 3*C->nf*sizeof **faces);
    }
    ala_test_seam(&run, 0, 0, 1, 1, 0, 0, 24, 0); ala_test_seam(&run, 1, 1, 1, 2, 0, 0, 24, 0); ala_test_seam(&run, 2, 2, 0, 3, 1, 31, 55, 0);
    ala_test_seam(&run, 3, 3, 0, 4, 1, 26, 39, ASM_REL_CROSSWRAP);
    AlaTouch touch; ala_touch_build(arena, &run, &touch); uint8_t join[NR] = {1, 1, 1, 1}, all[NC] = {1, 1, 1, 1, 1}, play[NC] = {1, 1, 1, 1, 1};
    if (AsmContinuity_retrim(arena, &run, all, &sides) || sides != 2*run.n_corr) fails++;
    for (size_t w = 0; w < run.n_corr; w++) fails += corr[w].valid != 3;
    for (int k = 0; k < NC; k++) fails += ala_trim_breaks_seams(arena, &run, &touch, join, (size_t)k) != 0 || arc_lone_check(arena, &run, &touch, (size_t)k) != 1;   /* the fixture is sound */
    memcpy(was, corr, run.n_corr*sizeof *was); AlaFreeTrim st; memset(&st, 0, sizeof st);
    int64_t both[2] = {ala_pair_key(1, 3), ala_pair_key(0, 4)}, self[2] = {ala_pair_key(1, 3), ala_pair_key(2, 2)}; double area[2] = {150, 600};
    #define ALA_TEST_CLEAR(key, share, n) ala_free_clear(arena, keep, &run, &touch, play, join, all, key, share, n, piece, NC, 2, &sheds, &n_sheds, &cap, &sp, &sr, &st)
    #define ALA_TEST_WHOLE() do { for (int k = 0; k < NC; k++) fails += c[k].nf != nf[k] || memcmp(c[k].faces, faces[k], 3*nf[k]*sizeof **faces); \
                                  fails += n_sheds != 0 || memcmp(was, corr, run.n_corr*sizeof *was); } while (0)
    if (ALA_TEST_CLEAR(self, area, 2) || st.tried) fails++;
    ALA_TEST_WHOLE();
    play[0] = 0;   /* 0 makes no cannot-link: 0 and 4 stay in one part */
    if (ALA_TEST_CLEAR(both, area, 2) || sr || st.tried != 1) fails++;
    ALA_TEST_WHOLE();
    play[0] = 1; for (int i = 0; i < NR; i++) fails += !join[i];
    if (ALA_TEST_CLEAR(both, area, 1) != 1 || c[1].nf != nf[1]-less || c[3].nf != nf[3] || n_sheds != 1 || sheds[0].nf != less || sr || st.spared != 1 || st.back) fails++;
    for (int i = 0; i < NR; i++) fails += !join[i];
    if (ALA_TEST_CLEAR(both, area, 2) != 1 || n_sheds != 1 || join[3] || !join[0] || !join[1] || !join[2] || sr != 1 || sp != 1) fails++;   /* 1 and 3 are clear by now */
    if (ALA_TEST_CLEAR(both+1, area+1, 1) != 1 || sr != 1 || c[0].nf != nf[0] || c[4].nf != nf[4] || n_sheds != 1) fails++;                 /* and 0 and 4 in two parts */
    #undef ALA_TEST_WHOLE
    #undef ALA_TEST_CLEAR
    fprintf(stderr, "  layer assembly free pieces: joins cut only for what the trims leave, all put back when that fails (FREE_TRIM): %s\n", fails ? "FAIL" : "ok");
    free(sheds); Arena_dispose(&keep); Arena_dispose(&arena); return fails;
}

/* (JOIN_LEDGER) Each cut and each join made is charged once, to the stage that asks next; nothing while it is off. */
static int ala_selftest_join_trace(void)
{
    Arena_T arena = Arena_new(); int fails = 0; uint8_t join[4] = {1, 0, 1, 7}; AlaJoinTrace t; memset(&t, 0, sizeof t);
    if (ala_join_trace(&t, join, "off", 1) || t.n) fails++;
    t.nr = 4; t.seen = ARENA_CALLOC(arena, 4, 1); if (ala_join_trace(&t, join, NULL, 0) || t.n) fails++;
    join[3] = 1; if (ala_join_trace(&t, join, "same", 1) || t.n) fails++;   /* any value but 0 is a join */
    join[0] = 0; join[1] = 1; if (ala_join_trace(&t, join, "round", 2) || t.n != 2) fails++;
    else if (t.row[0].rel != 0 || t.row[0].now || t.row[1].rel != 1 || !t.row[1].now || t.row[0].round != 2 || strcmp(t.row[1].stage, "round")) fails++;
    if (ala_join_trace(&t, join, "again", 3) || t.n != 2) fails++;
    join[0] = 1; if (ala_join_trace(&t, join, "late", 4) || t.n != 3 || t.row[2].rel != 0 || !t.row[2].now) fails++;
    fprintf(stderr, "  layer assembly ledger of joins cut and made, by stage (JOIN_LEDGER): %s\n", fails ? "FAIL" : "ok");
    free(t.row); Arena_dispose(&arena); return fails;
}

/* (FOLLOW_TRIM) Which charts the follow-up pass may put out.  Four charts of 100, 10, 40 and 5 vox^2: 1 lies on 0 a little, 2 on 0 grossly, 3 has a
 * tenth of its area outside the band, 1 also lies on itself; 0 is just inside the band.  By the old rule 1, 2 and 3 may go, by the new one only 3.
 * Off by default, and "1" alone switches it on. */
static int ala_selftest_follow_candidates(void)
{
    AsmChart ch[4]; memset(ch, 0, sizeof ch); AsmRun run; memset(&run, 0, sizeof run); run.charts = ch; run.n_charts = 4; int fails = 0;
    static const double area[4] = {100, 10, 40, 5}; for (int c = 0; c < 4; c++) { ch[c].id = c; ch[c].parent = -1; ch[c].area3d = area[c]; }
    static const int64_t contact[3] = {((int64_t)0 << 32) | 1, ((int64_t)0 << 32) | 2, ((int64_t)1 << 32) | 1};
    static const double bad[10] = {0, 100, 100, .97, .995, 3, 5, 5, .5, .9}; uint8_t old_rule[4] = {0, 0, 0, 0}, new_rule[4] = {0, 0, 0, 0}, none[4] = {0, 0, 0, 0};
    ala_follow_candidates(&run, contact, 3, bad, 2, 1, old_rule); ala_follow_candidates(&run, contact, 3, bad, 2, 0, new_rule); ala_follow_candidates(&run, NULL, 0, NULL, 0, 1, none);
    if (old_rule[0] || !old_rule[1] || !old_rule[2] || !old_rule[3] || new_rule[0] || new_rule[1] || new_rule[2] || !new_rule[3]) fails++;
    if (none[0] || none[1] || none[2] || none[3]) fails++;
    if (ASM_LAYER_FOLLOW_TRIM || ala_switch(NULL, ASM_LAYER_FOLLOW_TRIM) || !ala_switch("1", ASM_LAYER_FOLLOW_TRIM) || ala_switch("0", 1)) fails++;
    fprintf(stderr, "  layer assembly follow-up pass, small charts put out for their metric only (FOLLOW_TRIM), off by default: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* (CARRY_ON) what a group with open seams does, round by round, and which joins an unfinished fit keeps.  A chain 0-1-2-3 and 4-5 apart. */
static int ala_selftest_carry(void)
{
    enum { NC = 6, NR = 4 }; Arena_T arena = Arena_new(); int fails = 0, was = ala_carry_on, early = 0, last_early = ASM_LAYER_ROUNDS-ASM_LAYER_CARRY_LATE-1;
    static const int32_t end[NR][2] = {{0, 1}, {1, 2}, {2, 3}, {4, 5}}; AsmChart ch[NC]; AsmRelation rel[NR]; memset(ch, 0, sizeof ch); memset(rel, 0, sizeof rel);
    for (int i = 0; i < NR; i++) { rel[i].a = end[i][0]; rel[i].b = end[i][1]; }
    AsmRun run; memset(&run, 0, sizeof run); run.charts = ch; run.n_charts = NC; run.rels = rel; run.n_rels = NR;
    AlaTouch touch; ala_touch_build(arena, &run, &touch); size_t order[NC] = {0, 1, 2, 3, 4, 5}, last[NC] = {0}; uint8_t join[NR] = {1, 1, 1, 1}, drop[NR] = {1, 0, 1, 1};
    AlaJob j; memset(&j, 0, sizeof j); j.count = 4; j.solved = 1; j.seams = 1000; j.failing_seams = 100; j.slim.cap_stopped = 1;
    ala_carry_on = 0; fails += ala_carry_plan(&j, early, 0) != 0;
    ala_carry_on = 1; fails += ala_carry_plan(&j, early, 0) != 1 || ala_carry_plan(&j, last_early, 0) != 1 || ala_carry_plan(&j, last_early+1, 0) != 2 || ala_carry_plan(&j, ASM_LAYER_ROUNDS-1, 0) != 2;
    j.ok = 1; fails += ala_carry_plan(&j, early, 0) != 0; j.ok = 0; j.failed_solve = 1; fails += ala_carry_plan(&j, early, 0) != 0;
    j.failed_solve = 0; j.solved = 0; fails += ala_carry_plan(&j, early, 0) != 0; j.solved = 1;
    j.failing_seams = 0; fails += ala_carry_plan(&j, early, 0) != 0; j.unseated = 1; fails += ala_carry_plan(&j, early, 0) != 1; j.unseated = 0;
    j.failing_seams = 20; fails += ala_carry_plan(&j, early, 0) != 1 || ala_carry_plan(&j, early, 21) != 2 || ala_carry_plan(&j, early, 23) != 1;   /* few open: judged once the fit is done */
    j.slim.converged = 1; fails += ala_carry_plan(&j, early, 0) != 2; j.unseated = 1; fails += ala_carry_plan(&j, early, 0) != 1; j.unseated = 0;
    j.failing_seams = 21; fails += ala_carry_plan(&j, early, 0) != 1; j.failing_seams = 100;
    /* a finished fit: its open seams go */
    fails += ala_carry_keep(&run, &touch, join, order, &j, 0, last, drop) != 0 || !drop[0] || !drop[2] || !drop[3] || last[0] != 100 || last[3] != 100 || last[4] || ala_carry_before(order, &j, last) != 100;
    j.slim.converged = 0; j.failing_seams = 90;                        /* out of steps, a tenth closed: they stay; another group's do not change */
    fails += ala_carry_keep(&run, &touch, join, order, &j, 100, last, drop) != 2 || drop[0] || drop[1] || drop[2] || !drop[3] || last[1] != 90;
    drop[0] = 1; j.failing_seams = 82;                                 /* too little closed since: they go */
    fails += ala_carry_keep(&run, &touch, join, order, &j, ala_carry_before(order, &j, last), last, drop) != 0 || !drop[0] || last[2] != 82;
    drop[2] = 1; join[2] = 0;                                          /* a seam that is not joined is none of its business */
    fails += ala_carry_keep(&run, &touch, join, order, &j, 0, last, drop) != 1 || drop[0] || !drop[2];
    ala_carry_on = was; Arena_dispose(&arena);
    fprintf(stderr, "  layer assembly open seams wait, an unfinished fit keeps them, the last rounds keep the layout (CARRY_ON): %s\n", fails ? "FAIL" : "ok");
    return fails != 0;
}

static int ala_selftest_ordinary(void)
{ return ala_selftest_trim_band()+ala_selftest_carry()+ala_selftest_follow_candidates()+ala_selftest_join_trace()+ala_selftest_free_clear()+ala_selftest_free_trim()+ala_selftest_two_contact()+ala_selftest_ov_clear()+ala_selftest_class_max()+ala_selftest_chart_gap()+ala_selftest_aside_cover()+ala_selftest_aside_group(); }
