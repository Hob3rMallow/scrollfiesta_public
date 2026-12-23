/* (2026-10-27, vesuvius-c-ae) join_fast_v1 selftests: the member index lists a group's charts as the scan does; a rigid
 * join's local contact transaction gives the full transaction's verdict, an overlap far from the seam included; a clean
 * seam joins rigidly before any non-rigid solve. */

/* the contact transaction of group a (as it lies) and group b (moved by t) -- full, or over the local charts (local), walking
 * only the pairs with a face of b (moving), on `threads` workers: refused, new pairs, worsened, and the charts it held */
static int agj_fast_contact_pair(const AsmRun *run, const size_t *a, size_t na, const size_t *b, size_t nb, const AgjMotion *t,
                                 const double *box, int local, int moving, int threads, int *refused, size_t *new_pairs,
                                 size_t *worsened, size_t *held)
{
    Arena_T arena = Arena_new(); size_t ma[16], mb[16], ka = na, kb = nb;
    if (na > 16 || nb > 16) { Arena_dispose(&arena); return -1; }
    memcpy(ma, a, na*sizeof *ma); memcpy(mb, b, nb*sizeof *mb);
    if (local) agj_local_charts(arena, box, ma, na, mb, nb, t, &ka, &kb);
    AgjContactTransfer contact; AgjContactStats s; AgjContactOpt opt = {moving, threads, NULL, NULL};
    if (agj_contact_new_opt(arena, run, ma, ka, mb, kb, &opt, &contact)) { Arena_dispose(&arena); return -1; }
    agj_contact_group(&contact, run, ma, ka, 0, 0, NULL, NULL);
    agj_contact_group(&contact, run, mb, kb, 0, 0, t, NULL);
    *refused = agj_contact_check(&contact, &s); *new_pairs = s.new_pairs; *worsened = s.worsened; *held = ka+kb;
    Arena_dispose(&arena);
    return 0;
}

static int agj_selftest_join_fast(void)
{
    int fails = 0;
    {   /* the member index: piece 0 = charts 0 1, piece 1 = chart 2, piece 2 = charts 3 4 (4 unplaced), chart 5 no piece;
         * group 0 = pieces 0 1, group 2 = piece 2 */
        Arena_T arena = Arena_new(); AsmChart ch[6]; AsmRun run; memset(&run, 0, sizeof run);
        for (int c = 0; c < 6; c++) agj_test_grid(arena, ch+c, 3, (float)c, 0, 0, 0, 1, 1, 10.0*c, 0);
        ch[4].placed = 0;
        run.arena = arena; run.charts = ch; run.n_charts = 6;
        int32_t piece_of[6] = {0, 0, 1, 2, 2, -1}; size_t group[3] = {0, 0, 2}, gnext[3] = {1, SIZE_MAX, SIZE_MAX};
        size_t pc_start[4] = {0, 2, 3, 5}, pc_list[5] = {0, 1, 2, 3, 4}, scan[6], fast[6];
        for (size_t g = 0; g < 3; g += 2) {
            size_t n1 = agj_members(&run, piece_of, group, g, scan);
            agj_member_index.gnext = gnext; agj_member_index.start = pc_start; agj_member_index.list = pc_list;
            size_t n2 = agj_members(&run, piece_of, group, g, fast);
            memset(&agj_member_index, 0, sizeof agj_member_index);
            if (n2 > 1) qsort(fast, n2, sizeof *fast, agj_size_order);   /* the same set (ASM_GJ_MEMBERS_SORTED may keep piece order) */
            if (n1 != n2 || memcmp(scan, fast, n1*sizeof *scan)) fails++;
            if (g == 0 && n1 != 3) fails++;
            if (g == 2 && (n1 != 1 || scan[0] != 3)) fails++;
        }
        fprintf(stderr, "  join_fast member index: the scan's lists (unplaced and unassigned charts left out): %s\n", fails ? "FAIL" : "ok");
        Arena_dispose(&arena);
    }
    {   /* records moved by a group's own pieces' lists == the scan over every record: pieces 0 1 2 3, groups 0 = {0, 2} and
         * 1 = {1, 3}; records between every piece pair, one with both sides in group 0 and one on a single piece */
        int f0 = fails;
        ApgFronts fa, fb; memset(&fa, 0, sizeof fa); memset(&fb, 0, sizeof fb);
        const int32_t pa[7] = {0, 0, 0, 1, 1, 2, 3}, pb[7] = {1, 2, 3, 2, 3, 3, 3};
        for (int i = 0; i < 7; i++) {
            if (apg_front_push(&fa, pa[i], pb[i], 1.0f+(float)i, 2.0f*(float)i, -3.0f+(float)i, 0.5f*(float)i)) fails++;
            if (apg_front_push(&fb, pa[i], pb[i], 1.0f+(float)i, 2.0f*(float)i, -3.0f+(float)i, 0.5f*(float)i)) fails++;
        }
        size_t group[4] = {0, 1, 0, 1}, gnext[4] = {2, 3, SIZE_MAX, SIZE_MAX}, pr_start[5] = {0};
        uint32_t pr_list[14];
        for (size_t i = 0; i < fa.n; i++) {
            pr_start[fa.f[i].a+1]++; if (fa.f[i].b != fa.f[i].a) pr_start[fa.f[i].b+1]++;
        }
        for (int q = 0; q < 4; q++) pr_start[q+1] += pr_start[q];
        size_t cur[4]; memcpy(cur, pr_start, sizeof cur);
        for (size_t i = 0; i < fa.n; i++) {
            pr_list[cur[fa.f[i].a]++] = (uint32_t)i; if (fa.f[i].b != fa.f[i].a) pr_list[cur[fa.f[i].b]++] = (uint32_t)i;
        }
        AgjMotion t = {cos(0.4), sin(0.4), 7.5, -2.25, 0};
        for (size_t g = 0; g < 2; g++) {
            agj_records_move(&fa, group, g, &t, NULL);
            agj_records_move_group(&fb, gnext, pr_start, pr_list, g, &t, NULL);
        }
        for (size_t i = 0; i < fa.n; i++)
            if (memcmp(fa.f+i, fb.f+i, sizeof *fa.f)) fails++;
        fprintf(stderr, "  join_fast records moved by the group's piece lists == the scan: %s\n", fails > f0 ? "FAIL" : "ok");
        apg_fronts_free(&fa); apg_fronts_free(&fb);
    }
    {   /* the local contact transaction: a = charts 0..2 at u 0, 100, 200; b = charts 3..5 moved by t = (+1, +2).  Arms: clear
         * (b 30 vox above), the seam only (b0 2 vox above a0, the rest far), a far overlap (b2 laid on a2), and each group
         * overlapping itself (a1 on a0, b1 on b0) with the seam clear.  Each arm four ways, all to agree: the full transaction,
         * the local charts, the local charts walking b's pairs only (ASM_GJ_CONTACT_MOVING), and that on a team of 4. */
        int f0 = fails;
        for (int arm = 0; arm < 4; arm++) {
            Arena_T arena = Arena_new(); AsmChart ch[6]; AsmRun run; memset(&run, 0, sizeof run);
            double au[3] = {0, arm == 3 ? 5 : 100, 200};
            for (int c = 0; c < 3; c++) agj_test_grid(arena, ch+c, 11, 0, 0, (float)(100*c), 0, 1, 1, au[c], 0);
            double bu[3] = {-1, arm == 3 ? 3 : 99, 199}, bv[3];
            if (arm == 0) { bv[0] = bv[1] = bv[2] = 28; }
            else if (arm == 1) { bv[0] = 10; bv[1] = 300; bv[2] = 400; }
            else if (arm == 2) { bv[0] = 10; bv[1] = 300; bv[2] = -2; }
            else { bv[0] = bv[1] = 10; bv[2] = 400; }
            for (int c = 0; c < 3; c++) agj_test_grid(arena, ch+3+c, 11, 40, 0, (float)(100*c), 0, 1, 1, bu[c], bv[c]);
            run.arena = arena; run.charts = ch; run.n_charts = 6;
            double box[24]; for (int c = 0; c < 6; c++) agj_chart_box(ch+c, box+4*c);
            AgjMotion t = agj_identity(); t.tx = 1; t.ty = 2;
            size_t a[3] = {0, 1, 2}, b[3] = {3, 4, 5}, np[4] = {0}, wr[4] = {0}, held[4] = {0}; int rf[4] = {0};
            const int local[4] = {0, 1, 1, 1}, moving[4] = {0, 0, 1, 1}, threads[4] = {1, 1, 1, 4};
            for (int m = 0; m < 4; m++)
                if (agj_fast_contact_pair(&run, a, 3, b, 3, &t, box, local[m], moving[m], threads[m], rf+m, np+m, wr+m, held+m)) fails++;
            int want = arm == 2;
            if (rf[0] != want) fails++;
            for (int m = 1; m < 4; m++) if (rf[m] != rf[0] || np[m] != np[0] || wr[m] != wr[0]) fails++;
            if (arm == 0 && held[1] != 0) fails++;                     /* nothing within reach */
            if (arm == 1 && held[1] != 2) fails++;                     /* a0 and b0 only */
            if (arm == 2 && held[1] != 4) fails++;                     /* a0 b0, and a2 b2 far from the seam */
            if (arm == 3 && held[1] != 4) fails++;                     /* a0 a1 b0 b1 */
            fprintf(stderr, "  join_fast local contact, %s: full %s (%zu new, %zu worsened), local %s (%zu new, %zu worsened) over %zu of 6 "
                            "charts, moving side only %s (%zu new), on a team %s (%zu new)\n",
                    arm == 0 ? "clear" : arm == 1 ? "seam only" : arm == 2 ? "far overlap" : "groups overlapping themselves",
                    rf[0] ? "refused" : "clear", np[0], wr[0], rf[1] ? "refused" : "clear", np[1], wr[1], held[1],
                    rf[2] ? "refused" : "clear", np[2], rf[3] ? "refused" : "clear", np[3]);
            Arena_dispose(&arena);
        }
        fprintf(stderr, "  join_fast local contact == moving side only == on a team == full transaction: %s\n", fails > f0 ? "FAIL" : "ok");
    }
    {   /* the material map from a per-chart cut index == the scan of every relation: one chart cut along a seam (the
         * canonical-cut fixture of agj_selftest_contact_transfer: vertices 4 and 5 aliases of 0 and 2), the cut relation
         * listed among others; and the transaction built either way */
        int f0 = fails;
        Arena_T arena = Arena_new(); AsmRun run; memset(&run, 0, sizeof run); run.arena = arena;
        float xyz[] = {0,0,0, 12,0,0, 12,12,0, 0,12,0, 0,0,0, 12,12,0}, uvl[] = {0,0, 12,0, 12,12, 1,11, 1,-1, 13,11};
        double uv[12]; for (int k = 0; k < 12; k++) uv[k] = uvl[k];
        int32_t faces[] = {0,1,2, 4,5,3}, vid[] = {0,1,2,3,0,2};
        AsmChart ch[2]; memset(ch, 0, sizeof ch);
        ch[0].id = 0; ch[0].parent = -1; ch[0].nv = 6; ch[0].nf = 2; ch[0].xyz = xyz; ch[0].uv = uvl; ch[0].placed_uv = uv;
        ch[0].vid = vid; ch[0].faces = faces; ch[0].placed = 1; ch[0].placement_state = ASM_PLACE_ROOT;
        agj_test_grid(arena, ch+1, 5, 50, 0, 0, 0, 1, 1, 100, 100); ch[1].id = 1;
        AsmRelation rel[3]; memset(rel, 0, sizeof rel);
        rel[0].a = 0; rel[0].b = 1; rel[0].continuity = ASM_CONT_SOURCE;                /* not a cut: never read */
        rel[1].flags = ASM_REL_WEAK; rel[1].corr_count = 2; rel[1].n_corr = 2; rel[1].corr_first = 0;
        rel[1].continuity = ASM_CONT_SOURCE|ASM_CONT_CUT|ASM_CONT_REQUIRED|ASM_CONT_INTRACHART_CUT;
        rel[2].a = 1; rel[2].b = 0; rel[2].continuity = ASM_CONT_SOURCE;
        AsmCorr corr[2]; memset(corr, 0, sizeof corr);
        for (int k = 0; k < 2; k++) {
            corr[k].va = k ? 2 : 0; corr[k].vb = k ? 5 : 4; corr[k].valid = 3;
            corr[k].trim_a.valid = corr[k].trim_b.valid = 1; corr[k].trim_b.face = 1;
        }
        run.charts = ch; run.n_charts = 2; run.rels = rel; run.n_rels = 3; run.corr = corr; run.n_corr = 2;
        size_t *cs = NULL, *cl = NULL;
        if (agj_cut_index_build(&run, &cs, &cl) || cs[0] != 0 || cs[1] != 1 || cs[2] != 1 || cl[0] != 1) fails++;
        size_t offset[2] = {0, SIZE_MAX}; int32_t *m1 = NULL, *m2 = NULL;
        if (AsmField_material_map(arena, &run, offset, 6, &m1) || !m1) fails++;
        if (cs && cl && (AsmField_material_map_rels(arena, &run, offset, 6, cl+cs[0], cs[1]-cs[0], &m2) || !m2)) fails++;
        if (m1 && m2 && memcmp(m1, m2, 6*sizeof *m1)) fails++;
        if (m1 && (m1[3] != 3 || m1[4] != 0 || m1[5] != 2)) fails++;    /* the aliases rooted at their least vertex */
        offset[0] = SIZE_MAX; offset[1] = 0; m1 = m2 = NULL;            /* only the uncut chart: no map either way */
        if (AsmField_material_map(arena, &run, offset, 25, &m1) || m1) fails++;
        if (cs && cl && (AsmField_material_map_rels(arena, &run, offset, 25, cl+cs[1], cs[2]-cs[1], &m2) || m2)) fails++;
        size_t one = 0, two = 1; AgjContactTransfer c1, c2; AgjContactStats s1, s2;
        AgjContactOpt opt = {0, 1, cs, cl};
        if (agj_contact_new(arena, &run, &one, 1, &two, 1, &c1) || agj_contact_new_opt(arena, &run, &one, 1, &two, 1, &opt, &c2)) fails++;
        else if (c1.baseline.pairs != 1 || c2.baseline.pairs != c1.baseline.pairs ||
                 agj_contact_check(&c1, &s1) != 0 || agj_contact_check(&c2, &s2) != 0) fails++;
        rel[2].continuity = ASM_CONT_INTRACHART_CUT;                    /* a "cut" between two charts: refused either way */
        free(cs); free(cl); cs = cl = NULL;
        if (agj_cut_index_build(&run, &cs, &cl) == 0) fails++;
        offset[0] = 0; offset[1] = SIZE_MAX;
        if (AsmField_material_map(arena, &run, offset, 6, &m1) == 0) fails++;
        free(cs); free(cl);
        fprintf(stderr, "  join_fast material map by the cut index == the scan (the cut's aliases, an uncut chart, a bad cut): %s\n",
                fails > f0 ? "FAIL" : "ok");
        Arena_dispose(&arena);
    }
    {   /* a join round four ways -- transactions one each on the team or one at a time with the team (agj_tx_team_max 0 / 64),
         * walking every pair or the moved side's only -- the same groups, motions and layouts, bit for bit: four 31 x 31 sheets
         * in a row along x (each its own layout frame, turned), so the first wave holds two transactions and the last one */
        int f0 = fails, team_was = agj_tx_team_max, moving_was = agj_gj_contact_moving;
        enum { NP = 4, K = 31 };
        size_t group_ref[NP], joined_ref = 0; AgjMotion motion_ref[NP]; double *uv_ref[NP]; memset(uv_ref, 0, sizeof uv_ref);
        const int team[4] = {0, 64, 0, 64}, mov[4] = {0, 0, 1, 1};
        for (int arm = 0; arm < 4; arm++) {
            agj_tx_team_max = team[arm]; agj_gj_contact_moving = mov[arm];
            Arena_T arena = Arena_new(); AsmChart charts[NP]; AsmRun g; memset(&g, 0, sizeof g);
            g.arena = arena; g.charts = charts; g.n_charts = NP;
            for (int c = 0; c < NP; c++) {
                agj_test_grid(arena, charts+c, K, 20, 0, (float)((K-1)*c), 0.3*c, 1, 1, 500.0*c, 300.0*c);
                AsmChart *s = charts+c; s->id = c; s->cube = -1; s->area3d = (double)((K-1)*(K-1));
                s->boundary = ARENA_CALLOC(arena, s->nv, 1); s->nrm = ARENA_CALLOC(arena, 3*s->nv, sizeof *s->nrm);
                for (int j = 0; j < K; j++) for (int i = 0; i < K; i++) {
                    size_t v = (size_t)(j*K+i); s->boundary[v] = !i || !j || i == K-1 || j == K-1; s->nrm[3*v] = 1;
                }
            }
            int32_t piece_of[NP]; size_t group[NP]; AgjMotion motion[NP]; uint32_t gver[NP];
            for (int p = 0; p < NP; p++) { piece_of[p] = p; group[p] = (size_t)p; motion[p] = agj_identity(); gver[p] = 0; }
            ApgHash hash; ApgFronts fr; AgjStats js; AgjMemo memo; size_t nv = 0, nh = 0;
            memset(&hash, 0, sizeof hash); memset(&fr, 0, sizeof fr); memset(&js, 0, sizeof js); memset(&memo, 0, sizeof memo);
            int bad = agj_hash_build(&g, piece_of, group, NP, &hash, 1) != 0;
            if (!bad) bad = agj_boundary_fronts(&g, piece_of, group, NP, &hash, &fr, &nv, &nh, NULL) != 0;
            if (!bad && fr.n) bad = agj_join_round(arena, &g, piece_of, NP, NP, group, motion, &fr, 0, NULL, &js, &memo, gver, &hash, NULL, NULL) != 0;
            if (bad || js.joined < 2) fails++;
            if (arm == 0) {
                memcpy(group_ref, group, sizeof group); memcpy(motion_ref, motion, sizeof motion); joined_ref = js.joined;
                for (int c = 0; c < NP; c++) {
                    uv_ref[c] = malloc(2*charts[c].nv*sizeof *uv_ref[c]);
                    if (uv_ref[c]) memcpy(uv_ref[c], charts[c].placed_uv, 2*charts[c].nv*sizeof *uv_ref[c]);
                }
            } else {
                if (js.joined != joined_ref || memcmp(group, group_ref, sizeof group) || memcmp(motion, motion_ref, sizeof motion)) fails++;
                for (int c = 0; c < NP; c++)
                    if (!uv_ref[c] || memcmp(uv_ref[c], charts[c].placed_uv, 2*charts[c].nv*sizeof *uv_ref[c])) fails++;
            }
            fprintf(stderr, "  join_fast round, transactions %s, %s: %zu joined, groups %zu %zu %zu %zu\n",
                    team[arm] ? "one at a time on the team" : "one each on the team", mov[arm] ? "moving side only" : "every pair",
                    js.joined, group[0], group[1], group[2], group[3]);
            free(memo.row); apg_fronts_free(&fr); apg_hash_free(&hash); Arena_dispose(&arena);
        }
        for (int c = 0; c < NP; c++) free(uv_ref[c]);
        agj_tx_team_max = team_was; agj_gj_contact_moving = moving_was;
        fprintf(stderr, "  join_fast round == under every transaction mode, bit for bit: %s\n", fails > f0 ? "FAIL" : "ok");
    }
    {   /* rigid first: two flat sheets meeting along x = 60, b's layout turned 20 deg (no stretch): the proper fit closes the
         * seam, so the pair joins rigidly before any non-rigid try, its contact transaction local */
        enum { K = 31 };
        int f0 = fails;
        Arena_T arena = Arena_new(); AsmChart ch[2];
        agj_test_grid(arena, ch+0, K, 20, 0, 0, 0, 1, 1, 0, 0);
        agj_test_grid(arena, ch+1, K, 20, 0, (float)(K-1), 20*AGJ_PI/180, 1, 1, 500, 300);
        /* (the second arm below stretches b across the seam: the rigid fit misses by more than the seam bound) */
        AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 2;
        ApgFronts fr; memset(&fr, 0, sizeof fr);
        for (int j = 0; j < K; j++) {
            const double *pa = ch[0].placed_uv+2*(size_t)(j*K+K-1), *pb = ch[1].placed_uv+2*(size_t)(j*K);
            if (apg_front_push(&fr, 0, 1, pa[0], pa[1], pb[0], pb[1])) fails++;
        }
        int32_t piece_of[2] = {0, 1}; size_t group[2] = {0, 1}, start[2] = {0, fr.n};
        AgjCells cells[2]; memset(cells, 0, sizeof cells);
        double box[8]; agj_chart_box(ch+0, box); agj_chart_box(ch+1, box+4);
        for (int c = 0; c < 2; c++) { if (agj_chart_cells(ch+c, cells+c)) fails++; agj_cells_unique(cells+c); }
        AgjWorker w; memset(&w, 0, sizeof w); w.arena = arena;
        w.mem_a = malloc(2*sizeof *w.mem_a); w.mem_b = malloc(2*sizeof *w.mem_b);
        w.qa = malloc(2*ASM_JOIN_MAX_CORR*sizeof *w.qa); w.qb = malloc(2*ASM_JOIN_MAX_CORR*sizeof *w.qb);
        w.scratch = malloc(8*ASM_JOIN_MAX_CORR*sizeof *w.scratch);
        w.za = malloc(2*ASM_JOIN_MAX_CORR*sizeof *w.za); w.zb = malloc(2*ASM_JOIN_MAX_CORR*sizeof *w.zb); w.zone = malloc(ASM_JOIN_MAX_CORR*sizeof *w.zone);
        AgjEval e; memset(&e, 0, sizeof e); e.k = 0;
        if (!w.mem_a || !w.mem_b || !w.qa || !w.qb || !w.scratch || !w.za || !w.zb || !w.zone) fails++;
        else { AgjTrimCtx tc0; tc0.src = cells; tc0.pts = NULL;
               if (agj_pair_eval(&w, &run, piece_of, 0, group, &fr, start, cells, &tc0, box, &e)) fails++; }
        if (ASM_GJ_RIGID_FIRST && (e.action != 2 || !e.rigid_first || e.tried_flex || !e.checked || e.contact_charts > e.all_charts)) fails++;
        if (!(e.rms < 0.01)) fails++;
        fprintf(stderr, "  join_fast rigid first: rms %.4f, verdict %s, action %d, rigid first %d, non-rigid tried %d, contact charts %zu of %zu: %s\n",
                e.rms, e.verdict, e.action, e.rigid_first, e.tried_flex, e.contact_charts, e.all_charts, fails > f0 ? "FAIL" : "ok");
        agj_eval_free(&e);
        /* no non-rigid tries (ASM_GJ_FLEX 0): b stretched 40% along the seam, its thirds no longer agree -- refused by the rigid
         * gates without a solve; with the tries on, the same pair reaches the non-rigid join */
        {
            int f1 = fails, flex_was = agj_gj_flex;
            agj_test_grid(arena, ch+1, K, 20, 0, (float)(K-1), 20*AGJ_PI/180, 1, 1.4, 500, 300);
            fr.n = 0;
            for (int j = 0; j < K; j++) {
                const double *pa = ch[0].placed_uv+2*(size_t)(j*K+K-1), *pb = ch[1].placed_uv+2*(size_t)(j*K);
                if (apg_front_push(&fr, 0, 1, pa[0], pa[1], pb[0], pb[1])) fails++;
            }
            start[1] = fr.n; agj_chart_box(ch+1, box+4); cells[1].n = 0;
            if (agj_chart_cells(ch+1, cells+1)) fails++; agj_cells_unique(cells+1);
            int tried[2] = {0, 0}; const char *verdict[2] = {"", ""}; double rms = 0;
            for (int on = 0; on < 2; on++) {
                agj_gj_flex = on;
                AgjEval e2; memset(&e2, 0, sizeof e2); e2.k = 0;
                AgjTrimCtx tc0; tc0.src = cells; tc0.pts = NULL;
                if (agj_pair_eval(&w, &run, piece_of, 0, group, &fr, start, cells, &tc0, box, &e2)) fails++;
                tried[on] = e2.tried_flex; verdict[on] = e2.verdict; rms = e2.rms;
                if (!on && (e2.action || e2.tried_flex)) fails++;
                if (on && (!e2.tried_flex || e2.action != 1)) fails++;
                agj_eval_free(&e2);
            }
            agj_gj_flex = flex_was;
            fprintf(stderr, "  join_fast no non-rigid tries: rigid rms %.2f, off: %s (tried %d), on: %s (tried %d): %s\n", rms, verdict[0],
                    tried[0], verdict[1], tried[1], fails > f1 ? "FAIL" : "ok");
        }
        /* the overlap test from the smaller side: b a wider sheet (more cells) laid partly over a, beyond the seam -- moved either
         * way the overlap is seen and the gate decides alike; the clean seam above counts none either way */
        {
            int f1 = fails;
            AsmChart big[1]; agj_test_grid(arena, big, 2*K, 20, 0, 0, 0, 1, 1, 0, 0);    /* covers a and beyond */
            AgjCells cbig = {0}; if (agj_chart_cells(big, &cbig)) fails++; agj_cells_unique(&cbig);
            for (size_t i = 0; i < (size_t)K; i++) {                      /* records along a's right edge onto big's column K-1 */
                w.qa[2*i] = ch[0].placed_uv[2*(i*K+K-1)]; w.qa[2*i+1] = ch[0].placed_uv[2*(i*K+K-1)+1];
                w.qb[2*i] = big->placed_uv[2*(i*2*K+K-1)]; w.qb[2*i+1] = big->placed_uv[2*(i*2*K+K-1)+1];
            }
            AgjMotion id = agj_identity(); size_t o_small = 0, o_plain = 0;
            if (agj_overlap_small(&w, cells+0, &cbig, &id, (size_t)K, &o_small)) fails++;
            if (agj_seam_band(w.qa, (size_t)K, &w.seam)) fails++;
            o_plain = agj_overlap(cells+0, &cbig, &id, &w.seam);
            size_t sm = cells[0].n < cbig.n ? cells[0].n : cbig.n;
            if (!(o_small > 0 && o_plain > 0)) fails++;
            if (((double)o_small <= ASM_JOIN_OVERLAP_FRAC*(double)sm) != ((double)o_plain <= ASM_JOIN_OVERLAP_FRAC*(double)sm)) fails++;
            fprintf(stderr, "  join_fast overlap from the smaller side: %zu cells (a moved onto the larger b) vs %zu (b moved), the gate "
                            "alike: %s\n", o_small, o_plain, fails > f1 ? "FAIL" : "ok");
            free(cbig.k);
        }
        free(w.mem_a); free(w.mem_b); free(w.qa); free(w.qb); free(w.scratch); free(w.za); free(w.zb); free(w.zone); free(w.seam.k); free(w.zseam.k);
        free(w.seam_b.k);
        for (int c = 0; c < 2; c++) free(cells[c].k);
        apg_fronts_free(&fr); Arena_dispose(&arena);
    }
    fprintf(stderr, "  join_fast selftests: %d failures\n", fails);
    return fails;
}
