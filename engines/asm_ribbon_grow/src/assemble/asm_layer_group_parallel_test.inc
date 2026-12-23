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
    Arena_dispose(&arena);
    return failed;
}
