static int agj_proxy_exact(const AgjProxy *a, const AgjProxy *b)
{
    if (a->nv != b->nv || a->nf != b->nf || a->W != b->W || a->H != b->H || a->u0 != b->u0 || a->v0 != b->v0 || a->c != b->c) return 0;
    if (a->nv && (memcmp(a->xyz, b->xyz, 3*a->nv*sizeof *a->xyz) || memcmp(a->fixed, b->fixed, a->nv) ||
                 memcmp(a->uv0, b->uv0, 2*a->nv*sizeof *a->uv0) || memcmp(a->uvn, b->uvn, 2*a->nv*sizeof *a->uvn))) return 0;
    if (a->nf && memcmp(a->faces, b->faces, 3*a->nf*sizeof *a->faces)) return 0;
    if (a->W && memcmp(a->vid, b->vid, a->W*a->H*sizeof *a->vid)) return 0;
    return 1;
}

static int agj_selftest_tri_windows(void)
{
    Arena_T arena = Arena_new(); AsmRun run; AsmChart ch[2]; memset(&run, 0, sizeof run);
    AgjTriIndex index[2] = {{0}}; size_t charts[2] = {0,1}; int fails = 0;
    agj_test_grid(arena, ch, 129, 0, 0, 0, 0.3, 1, 1, -1000000.125, 2000000.375);
    agj_test_grid(arena, ch+1, 129, 3, 0, 0, 0.3, 1, 1, -1000000.125, 2000000.375);
    run.charts = ch; run.n_charts = 2;
    for (int trial = 0; trial < 20; trial++) {
        if (trial == 8) { /* changed UVs invalidate the spatial cache */
            for (int c = 0; c < 2; c++) {
                for (size_t v = 0; v < ch[c].nv; v++) ch[c].placed_uv[2*v] += 7.75;
                agj_tri_forget(index+c);
            }
        }
        if (trial == 12) ch[1].nf -= 1000; /* trimming also rebuilds the index */
        double u = -1000000.125+(trial%5)*16.3, v = 2000000.375+(trial/5)*19.7;
        double win[4] = {u-0.5,u+27.5,v-4.25,v+28.75};
        AgjProxy a, b; size_t ca = 0, cb = 0, count = trial%2 ? 2 : 1;
        int bad = agj_proxy_build(&run, charts, count, 1, 2, win, NULL, NULL, &a, &ca, 1);
        bad |= agj_proxy_build(&run, charts, count, 1, 2, win, NULL, index, &b, &cb, 1);
        if (bad || ca != cb || !agj_proxy_exact(&a, &b)) fails++;
        agj_proxy_free(&a); agj_proxy_free(&b);
    }
    if (!index[0].skipped_faces || index[0].builds != 2 || index[1].builds < 3) fails++;
    fprintf(stderr, "[grow join] triangle windows selftest: 20 exact proxy cases (padding, conflicts, moved UVs, trimmed faces), %d failures\n", fails);
    for (int c = 0; c < 2; c++) agj_tri_forget(index+c);
    Arena_dispose(&arena); return fails;
}

/* Components of the faces, ignoring unused vertices. Research diagnostics only. */
static size_t agj_bench_components(size_t nv, size_t nf, const int32_t *faces)
{
    size_t *parent = malloc((nv ? nv : 1)*sizeof *parent); if (!parent) return SIZE_MAX;
    for (size_t v = 0; v < nv; v++) parent[v] = SIZE_MAX;
    for (size_t t = 0; t < nf; t++) {
        for (int k = 0; k < 3; k++) { size_t v = (size_t)faces[3*t+(size_t)k]; if (parent[v] == SIZE_MAX) parent[v] = v; }
        for (int k = 1; k < 3; k++) {
            size_t a = (size_t)faces[3*t], b = (size_t)faces[3*t+(size_t)k];
            while (a != parent[a]) { parent[a] = parent[parent[a]]; a = parent[a]; }
            while (b != parent[b]) { parent[b] = parent[parent[b]]; b = parent[b]; }
            parent[b] = a;
        }
    }
    size_t count = 0; for (size_t v = 0; v < nv; v++) count += parent[v] == v;
    free(parent); return count;
}

/* Explicit research benchmark, separate from the aggregate selftest. The same local windows are processed with
 * and without triangle-block bounds; every proxy array must match. Timing is evidence, never a pass threshold. */
int AsmRepair_growjoin_speed_bench(const char *report)
{
    Arena_T arena = Arena_new(); AsmRun run; AsmChart ch; memset(&run, 0, sizeof run);
    agj_test_grid(arena, &ch, 1025, 0, 0, 0, 0, 1, 1, 0, 0);
    run.charts = &ch; run.n_charts = 1;
    AgjTriIndex index = {0}; size_t chart = 0; int fails = 0;
    double dense = 0, indexed = 0;
    for (int trial = 0; trial < 64; trial++) {
        double u = 4+(trial*137)%960, v = 4+(trial*193)%960, win[4] = {u,u+48,v,v+48};
        AgjProxy a, b; int bad = 0;
        /* Alternate ordering so neither arm always gets the other arm's warmed source data. */
        for (int arm = 0; arm < 2; arm++) {
            int use_index = (trial+arm)%2; double start = ves_clock_sec();
            bad |= agj_proxy_build(&run, &chart, 1, 1, 2, win, NULL, use_index ? &index : NULL, use_index ? &b : &a, NULL, 1);
            if (use_index) indexed += ves_clock_sec()-start; else dense += ves_clock_sec()-start;
        }
        if (bad || !agj_proxy_exact(&a, &b)) fails++;
        agj_proxy_free(&a); agj_proxy_free(&b);
    }
    size_t faces = ch.nf, cache_bytes = 4*index.blocks*sizeof(double);
    /* Quality probe: a perfectly flat, 100 x 3 voxel strip exists as two source triangles. A 4-voxel grid has only
     * one covered row and forms no proxy faces. This records a limitation, not a test that blesses material loss. */
    AsmChart strip; agj_test_grid(arena, &strip, 2, 0, 0, 0, 0, 100, 3, 0, 0);
    for (size_t v = 0; v < strip.nv; v++) { strip.xyz[3*v+1] = (float)strip.placed_uv[2*v+1]; strip.xyz[3*v+2] = (float)strip.placed_uv[2*v]; }
    run.charts = &strip;
    AgjProxy thin; int bad = agj_proxy_build(&run, &chart, 1, 1, 4, NULL, NULL, NULL, &thin, NULL, 1);
    /* Two 20 x 20 pads connected by a 40 x 3 neck. The source triangulation is connected, but only one proxy
     * node row crosses the neck at h=4: the coarse proxy can silently change topology without being empty. */
    AsmChart bridge; agj_test_grid(arena, &bridge, 81, 0, 0, 0, 0, 1, 1, 0, 0);
    size_t kept = 0;
    for (size_t t = 0; t < bridge.nf; t++) {
        int in = 1;
        for (int k = 0; k < 3; k++) {
            size_t v = (size_t)bridge.faces[3*t+(size_t)k]; double x = bridge.placed_uv[2*v], y = bridge.placed_uv[2*v+1];
            if (y > 20 || !(x <= 20 || x >= 60 || (y >= 9 && y <= 12))) in = 0;
        }
        if (in) { if (kept != t) memcpy(bridge.faces+3*kept, bridge.faces+3*t, 3*sizeof *bridge.faces); kept++; }
    }
    bridge.nf = kept; bridge.nv = 81*21; run.charts = &bridge;
    AgjProxy neck; bad |= agj_proxy_build(&run, &chart, 1, 1, 4, NULL, NULL, NULL, &neck, NULL, 1);
    size_t source_components = agj_bench_components(bridge.nv, bridge.nf, bridge.faces);
    size_t proxy_components = agj_bench_components(neck.nv, neck.nf, neck.faces);
    if (source_components == SIZE_MAX || proxy_components == SIZE_MAX) bad = 1;
    FILE *fp = fopen(report, "wb"); int rc = -1;
    if (fp) {
        int okay = fprintf(fp, "{\"schema\":\"growjoin-triangle-window-benchmark-v1\",\"source_faces\":%zu,\"queries\":64,"
            "\"dense_seconds\":%.9g,\"indexed_seconds_including_build\":%.9g,\"cache_bytes\":%zu,\"index_builds\":%zu,"
            "\"skipped_face_visits\":%zu,\"examined_face_visits\":%zu,\"proxy_mismatches\":%d,"
            "\"thin_strip\":{\"source_faces\":%zu,\"source_area\":300,\"grid_proxy_faces\":%zu,"
            "\"interpretation\":\"grid loses a real narrow feature; triangle selection retains the original two faces; not fixed by the broad phase\"},"
            "\"narrow_bridge\":{\"source_faces\":%zu,\"grid_proxy_faces\":%zu,\"source_components\":%zu,\"grid_proxy_components\":%zu,"
            "\"interpretation\":\"proxy topology can differ from the original connected mesh; source mesh itself is retained\"}}\n",
            faces,dense,indexed,cache_bytes,index.builds,index.skipped_faces,index.visited_faces,fails,strip.nf,thin.nf,
            bridge.nf,neck.nf,source_components,proxy_components) >= 0;
        if (fclose(fp)) okay = 0;
        if (okay && !fails && !bad) rc = 0;
    }
    fprintf(stderr, "[grow join] triangle window benchmark: %zu faces, 64 queries, %.3f s full scans / %.3f s indexed incl build, %d mismatches\n",
            faces,dense,indexed,fails);
    agj_proxy_free(&neck); agj_proxy_free(&thin); agj_tri_forget(&index); Arena_dispose(&arena); return rc;
}
