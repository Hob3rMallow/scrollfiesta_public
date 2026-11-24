static int amj_selftest(void)
{
    enum {N=9, NV=N*N, NF=2*(N-1)*(N-1)}; int failures = 0;
    for (int method = 0; method < 2; method++) for (int test = 0; test < 3; test++) {
        Arena_T arena = Arena_new(); AsmRun run = {0}; run.arena = arena;
        AsmChart charts[3] = {{0}}; float xyz[3][3*NV], uv[3][2*NV]; int32_t faces[3*NF];
        AsmRelation relation = {0}; AsmCorr corr[N] = {{0}};
        double common = test == 1 ? 1e9 : 0, sign = test == 1 ? -1 : 1;
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int v = y*N+x;
            for (int c = 0; c < 3; c++) {
                xyz[c][3*v] = (float)(9*c+x); xyz[c][3*v+1] = (float)y; xyz[c][3*v+2] = 0;
                uv[c][2*v] = (float)x; uv[c][2*v+1] = (float)y;
            }
            if (x+1 < N && y+1 < N) { int32_t tri[] = {v,v+1,v+N+1,v,v+N+1,v+N}; memcpy(faces+6*(y*(N-1)+x),tri,sizeof tri); }
        }
        for (int c = 0; c < 3; c++) {
            AsmChart *ch = charts+c; ch->id = c; ch->nv = NV; ch->nf = NF; ch->parent = -1;
            ch->xyz = xyz[c]; ch->uv = uv[c]; ch->faces = faces; ch->area3d = 64;
            ch->placed = 1; ch->placement_state = ASM_PLACE_ROOT; if (test == 1) ch->flags = ASM_CHART_MIRROR;
            ch->pose_x = common+sign*(c == 1 ? 7.9 : c == 2 ? 100 : 0); ch->pose_y = common;
        }
        relation.a = 0; relation.b = 1; relation.flags = ASM_REL_WEAK; relation.continuity = ASM_CONT_SOURCE;
        relation.corr_count = relation.n_corr = N;
        for (int y = 0; y < N; y++) {
            AsmCorr *w = corr+y; w->va = y*N+N-1; w->vb = y*N; w->valid = 3; w->gap_a[0] = w->gap_b[0] = 1;
            w->trim_a = apr_test_trim(charts,w->va); w->trim_b = apr_test_trim(charts+1,w->vb);
        }
        run.charts = charts; run.n_charts = 3; run.rels = &relation; run.n_rels = 1; run.corr = corr; run.n_corr = N;
        apr_test_scale(&run,64);
        AsmField *f = AsmField_new(arena,&run); int okay = f && !AsmContacts_refit(f->contacts,f->uv);
        if (okay) {
            double *saved = ARENA_ALLOC(arena,2*f->nv*sizeof(double)); memcpy(saved,f->uv,2*f->nv*sizeof(double));
            AsmChart old_charts[3]; AsmRelation old_relation = relation; AsmCorr old_corr[N];
            memcpy(old_charts,charts,sizeof charts); memcpy(old_corr,corr,sizeof corr);
            size_t moving[] = {0,1}; AmjResult result;
            amj_attempt(f,f,moving,2,method,ves_clock_sec()+(test == 2 ? -1 : 5),NULL,&result);
            okay = !memcmp(saved,f->uv,2*f->nv*sizeof(double)) && !memcmp(charts,old_charts,sizeof charts) &&
                !memcmp(&relation,&old_relation,sizeof relation) && !memcmp(corr,old_corr,sizeof corr);
            if (test == 2) okay = okay && !strcmp(result.reason,"region_deadline") && !result.measured;
            else okay = okay && result.pairs_before && result.measured && result.locally_qualified && result.exterior_checked &&
                !result.exterior_pairs && result.steps && result.fixed_unchanged && !result.lost_seams;
            fprintf(stderr,"  native joint source region %d/%d: %zu -> %zu pairs, %zu bad, %zu lost seams, %zu steps, %s\n",
                method,test,result.pairs_before,result.pairs_after,result.bad_after,result.lost_seams,result.steps,okay?"ok":"FAIL");
            if (method == 1 && test == 0) {
                int32_t *index = ARENA_ALLOC(arena,f->nv*sizeof(int32_t)); double *scale = ARENA_ALLOC(arena,f->nv*sizeof(double));
                double *gradient = ARENA_CALLOC(arena,2*f->nv,sizeof(double)), *scratch = ARENA_ALLOC(arena,2*f->nv*sizeof(double));
                uint8_t selected[] = {1};
                for (size_t v = 0; v < f->nv; v++) { index[v] = (int32_t)v; scale[v] = 1; }
                for (size_t v = f->vertex_offset[1]; v < f->vertex_offset[1]+NV; v++) f->uv[2*v] += 4;
                AmrBand band = {0}; band.field = f; band.index = index; band.scale = scale; band.seams = selected; band.seam_weight = 100;
                double loss = amb_seam_loss(&band,gradient); int derivative = loss > 0;
                for (size_t k = 0; k < 2*f->nv; k++) {
                    double original = f->uv[k]; memset(scratch,0,2*f->nv*sizeof(double)); f->uv[k] = original+1e-6;
                    double a = amb_seam_loss(&band,scratch); memset(scratch,0,2*f->nv*sizeof(double)); f->uv[k] = original-1e-6;
                    double b = amb_seam_loss(&band,scratch); f->uv[k] = original;
                    derivative = derivative && fabs((a-b)/2e-6-gradient[k]) < 1e-5*fmax(1,fabs(gradient[k]));
                }
                memcpy(f->uv,saved,2*f->nv*sizeof(double));
                fprintf(stderr,"  native joint source seam penalty gradient: %s\n",derivative?"ok":"FAIL"); okay = okay && derivative;
            }
        }
        failures += !okay; Arena_dispose(&arena);
    }
    return failures;
}
