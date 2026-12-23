/* Interleaved chart IDs, cross-component wall probes, successful ejections and
 * rolled-back detachments. The inputs span several batch boundaries. Compare
 * every decision, root (including its identity), mirror bit and statistic. */
static int ala_selftest_parallel_group(void)
{
    enum { COPIES = 131, NC = 7*COPIES, NR = 6*COPIES };
    Arena_T arena = Arena_new();
    AsmRun run = {0};
    run.arena = arena;
    run.n_charts = NC;
    run.charts = ARENA_CALLOC(arena, NC, sizeof *run.charts);
    run.n_rels = NR;
    run.rels = ARENA_CALLOC(arena, NR, sizeof *run.rels);
    AsmCorr corr[6] = {0};
    run.n_corr = 6; run.corr = corr;
    run.layers = ARENA_CALLOC(arena, 2*COPIES, sizeof *run.layers);
    run.n_layers = 2*COPIES;
    float uv[2] = {0};
    uint8_t leaf[NC];
    memset(leaf, 1, sizeof leaf);
    const int ends[6][2] = {{0,1},{1,2},{3,4},{1,3},{2,6},{2,5}};
    const double area[7] = {100,100,10,100,100,100,50};
    for (int i = 0; i < COPIES; i++) {
        for (int k = 0; k < 7; k++) {
            int c = k*COPIES+i;
            run.charts[c].id = c; run.charts[c].uv = uv;
            run.charts[c].nv = 1; run.charts[c].area3d = area[k];
        }
        for (int k = 0; k < 6; k++) {
            AsmRelation *r = run.rels+k*COPIES+i;
            r->a = ends[k][0]*COPIES+i; r->b = ends[k][1]*COPIES+i;
            r->corr_count = 6; r->rms = 0.5; r->continuity = ASM_CONT_SOURCE;
            if (k == 3) r->flags = ASM_REL_SHORT;
            if (k == 4) r->flags = ASM_REL_WEAK;
            if (k == 5 && i%2 == 0) r->corr_count = 0;
            if (k == 0 && i%3 == 0) r->flags |= ASM_REL_PARITY;
        }
        for (int k = 0; k < 2; k++) {
            AsmLayerPair *p = run.layers+2*i+k;
            p->a = 2*COPIES+i;
            p->b = 4*COPIES+(k ? (i+1)%COPIES : i);
            p->count = ASM_LAYER_STACK_HITS; p->d_median = 2*ASM_LAYER_STACK_VOX;
        }
    }
    uint8_t join[2][NR] = {{0}}, decision[2][NR] = {{0}}, mirror[2][NC] = {{0}};
    size_t root[2][NC] = {{0}};
    AlaGroupStats stats[2];
    for (int mode = 0; mode < 2; mode++) {
        Arena_Mark mark = Arena_save(arena);
        ala_group(arena, &run, leaf, NULL, NULL, 0, join[mode], mirror[mode], root[mode],
                  stats+mode, decision[mode], NULL, NULL, 4, mode ? 4 : 1);
        Arena_restore(arena, mark);
    }
    int failed = !stats[0].hier_ejected || !stats[0].hier_rollbacks || stats[0].hier_passes < 2 ||
                 memcmp(join[0], join[1], sizeof join[0]) || memcmp(decision[0], decision[1], sizeof decision[0]) ||
                 memcmp(mirror[0], mirror[1], sizeof mirror[0]) || memcmp(root[0], root[1], sizeof root[0]) ||
                 memcmp(stats, stats+1, sizeof *stats);
    fprintf(stderr, "  layer grouping serial/parallel decisions, roots, mirrors, ordered area, eject/rollback: %s\n",
            failed ? "FAIL" : "ok");
    /* Repeat with measured winding. Cases include a true separator on
     * either side of the proposed bridge, a third chart bypassed by a
     * direct path and an intermediate owned by another parallel batch. */
    AsmWinding w = {0};
    w.n_charts = NC; w.n_rels = NR; w.n_pairs = run.n_layers;
    w.cross = ARENA_CALLOC(arena,NR,sizeof *w.cross);
    w.pair = ARENA_CALLOC(arena,w.n_pairs,sizeof *w.pair);
    w.pair_first = ARENA_CALLOC(arena,NC+1,sizeof *w.pair_first);
    w.pair_list = ARENA_ALLOC(arena,2*w.n_pairs*sizeof *w.pair_list);
    for (size_t k = 0; k < NR; ++k) w.cross[k].valid = 1;
    for (size_t k = 0; k < w.n_pairs; ++k) {
        AsmWindingPair *p = w.pair+k;
        p->a = run.layers[k].a; p->b = run.layers[k].b;
        p->wall = p->valid = 1;
        ++w.pair_first[p->a+1]; ++w.pair_first[p->b+1];
    }
    size_t fill[NC];
    for (size_t c = 0; c < NC; ++c) {
        w.pair_first[c+1] += w.pair_first[c];
        fill[c] = w.pair_first[c];
    }
    for (size_t k = 0; k < w.n_pairs; ++k) {
        w.pair_list[fill[w.pair[k].a]++] = k;
        w.pair_list[fill[w.pair[k].b]++] = k;
    }
    size_t ejected = 0, rolled = 0, folds = 0, fused = 0;
    for (int test = 0; test < 6; ++test) {
        for (int k = 0; k < 2*COPIES; ++k) {
            int i = k/2;
            AsmWindingPair *p = w.pair+k;
            p->via = test == 1 ? COPIES+i : test == 2 ? 3*COPIES+i : test == 3 ? i : (i+1)%COPIES;
            p->via_valid = test != 0;
            p->lift_via = 3.14159265f;
            if (test == 5 && k%3 == 0) w.cross[i].valid = 0;
        }
        for (int variant = 0; variant < 3; ++variant) {
            const char *mode[] = {"0","check","1"};
            int k = variant != 0;
            memset(join[k],0,sizeof join[k]); memset(decision[k],0,sizeof decision[k]);
            memset(mirror[k],0,sizeof mirror[k]); memset(root[k],0,sizeof root[k]);
            Arena_Mark m = Arena_save(arena);
            ala_group_mode(arena,&run,leaf,NULL,NULL,0,join[k],mirror[k],root[k],
                           stats+k,decision[k],&w,NULL,4,k ? 4 : 1,mode[variant]);
            Arena_restore(arena,m);
            if (k) failed |= !!(memcmp(join[0],join[1],sizeof join[0]) || memcmp(decision[0],decision[1],sizeof decision[0]) ||
                               memcmp(mirror[0],mirror[1],sizeof mirror[0]) || memcmp(root[0],root[1],sizeof root[0]) ||
                               memcmp(stats,stats+1,sizeof *stats));
        }
        ejected += stats[1].hier_ejected;
        rolled += stats[1].hier_rollbacks;
        folds += stats[1].certified_folds;
        fused += stats[1].certified_fused;
    }
    failed |= !ejected || !rolled || !folds || !fused;
    /* Repeated pairs, equal costs, and the exact capacity boundary. */
    AlaCert cert = {0};
    ala_cert_scratch(arena,NC,&cert);
    cert.side = ARENA_CALLOC(arena,NC,sizeof *cert.side); cert.check_side = 1;
    int32_t pairs[2*ASM_WINDING_FUSED_CAP];
    size_t chosen[2*ASM_WINDING_FUSED_CAP], count;
    double weights[NC]; uint8_t none[NC] = {0};
    for (int k = 0; k < NC; ++k) weights[k] = k%4;
    for (size_t i = 0; i < ASM_WINDING_FUSED_CAP; ++i) {
        pairs[2*i] = (int32_t)(31-i%32);
        pairs[2*i+1] = (int32_t)(32+i%27);
    }
    for (size_t n = 1; n <= ASM_WINDING_FUSED_CAP; n *= 2)
        ala_side_cover(&cert,weights,pairs,n,none,chosen,&count);
    fprintf(stderr,"  measured grouping: %zu ejections, %zu rollbacks, %zu folds, %zu fused, tied covers: %s\n",
            ejected,rolled,folds,fused,failed ? "FAIL" : "ok");
    Arena_dispose(&arena);
    return failed;
}
