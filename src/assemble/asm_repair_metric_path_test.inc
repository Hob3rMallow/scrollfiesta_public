static int amp_selftest(void)
{
    enum {N=9, NV=N*N, NF=2*(N-1)*(N-1)}; int failures = 0;
    for (int test = 0; test < 9; test++) {
        Arena_T arena = Arena_new(); AsmRun run = {0}; run.arena = arena;
        AsmChart charts[4] = {{0}}; AsmRelation relations[2] = {{0}}; AsmCorr corr[2*N] = {{0}};
        float xyz[4][3*NV], uv[4][2*NV]; int32_t faces[3*NF];
        double common = test == 1 ? 1e9 : 0, sign = test == 1 ? -1 : 1;
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int v = y*N+x;
            for (int c = 0; c < 4; c++) {
                xyz[c][3*v] = (float)(10*c+x); xyz[c][3*v+1] = (float)y; xyz[c][3*v+2] = (float)(c == 3 ? 100 : 0);
                uv[c][2*v] = (float)x; uv[c][2*v+1] = (float)(test == 6 && c == 1 ? .5*y : y);
            }
            if (x+1 < N && y+1 < N) { int32_t tri[] = {v,v+1,v+N+1,v,v+N+1,v+N}; memcpy(faces+6*(y*(N-1)+x),tri,sizeof tri); }
        }
        for (int c = 0; c < 4; c++) {
            AsmChart *ch = charts+c; ch->id = c; ch->nv = NV; ch->nf = NF; ch->parent = -1;
            ch->xyz = xyz[c]; ch->uv = uv[c]; ch->faces = faces; ch->area3d = 64;
            ch->placed = c != 1; ch->placement_state = c == 1 ? ASM_PLACE_NONE : ASM_PLACE_ROOT;
            ch->pose_x = common+sign*(c == 0 ? 1000 : c == 3 ? (test == 2 ? 0 : 10000) : 10*c); ch->pose_y = common;
            if (test == 1) ch->flags = ASM_CHART_MIRROR;
        }
        if (test == 1) charts[1].flags = 0; /* Missing charts take path parity. */
        if (test == 4) charts[0].flags ^= ASM_CHART_MIRROR;
        for (int i = 0; i < 2; i++) {
            AsmRelation *r = relations+i; r->a = i; r->b = i+1; r->flags = ASM_REL_WEAK;
            r->continuity = ASM_CONT_SOURCE; r->corr_first = i*N; r->corr_count = r->n_corr = N;
            for (int y = 0; y < N; y++) {
                AsmCorr *w = corr+i*N+y; w->va = y*N+N-1; w->vb = y*N; w->valid = 3;
                w->gap_a[0] = w->gap_b[0] = 2; w->trim_a = apr_test_trim(charts+i,w->va); w->trim_b = apr_test_trim(charts+i+1,w->vb);
            }
        }
        if (test == 3) corr[0].trim_a.valid = 0;
        if (test == 5) relations[0].flags |= ASM_REL_CROSSWRAP;
        run.charts = charts; run.n_charts = 4; run.rels = relations; run.n_rels = 2; run.corr = corr; run.n_corr = 2*N;
        if(test==2)apr_test_scale(&run,8);
        AsmField *f = AsmField_new(arena,&run); int okay = f && !AsmContacts_refit(f->contacts,f->uv);
        if (okay) {
            double *saved = ARENA_ALLOC(arena,2*f->nv*sizeof(double)); memcpy(saved,f->uv,2*f->nv*sizeof(double));
            AsmChart old_charts[4]; AsmRelation old_relations[2]; AsmCorr old_corr[2*N];
            memcpy(old_charts,charts,sizeof charts); memcpy(old_relations,relations,sizeof relations); memcpy(old_corr,corr,sizeof corr);
            size_t path[5] = {0,1,2}, edges[4] = {0,1}; AmpResult result;
            amp_attempt(f,f,path,edges,test == 8 ? 5 : 2,ves_clock_sec()+(test == 7 ? -1 : 5),NULL,NULL,0,&result,0);
            const char *reason = test == 2 ? "path_contacts_failed" : test == 3 ? "source_path_fit_failed" :
                test == 4 ? "target_parity_conflict" : test == 5 || test == 8 ? "invalid_path" : test == 6 ? "path_metric_failed" :
                test == 7 ? "path_deadline" : "path_locally_qualified";
            okay = !strcmp(result.reason,reason) && !memcmp(saved,f->uv,2*f->nv*sizeof(double)) &&
                !memcmp(old_charts,charts,sizeof charts) && !memcmp(old_relations,relations,sizeof relations) && !memcmp(old_corr,corr,sizeof corr);
            okay = okay && fabs(amp_source_normals(&run,0)-1) < 1e-12;
            if (test < 3) okay = okay && result.fitted && !result.bad && !result.failed_seams && result.contacts_checked &&
                result.max_rms < 1e-5 && fabs(result.displacement-(test==2?8000:1000)) < 1e-5 && !result.local_pairs &&
                (test == 2 ? result.exterior_pairs > 0 : result.exterior_pairs == 0);
            fprintf(stderr,"  native bounded source path %d: %s, %s\n",test,result.reason,okay ? "ok" : "FAIL");
        }
        failures += !okay; Arena_dispose(&arena);
    }
    return failures;
}
