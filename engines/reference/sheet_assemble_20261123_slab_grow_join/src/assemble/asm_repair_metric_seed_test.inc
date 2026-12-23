static int amb_surface_selftest(void)
{
    enum {N=65,NV=N*N,NF=2*(N-1)*(N-1)};int failures=0;
    for(int test=0;test<5;test++){
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
        AsmChart chart={0};chart.id=0;chart.parent=-1;chart.nv=NV;chart.nf=NF;
        chart.xyz=ARENA_ALLOC(arena,3*NV*sizeof(float));chart.uv=ARENA_ALLOC(arena,2*NV*sizeof(float));
        chart.faces=ARENA_ALLOC(arena,3*NF*sizeof(int32_t));chart.placed=1;chart.placement_state=ASM_PLACE_ROOT;
        run.charts=&chart;run.n_charts=1;
        for(int y=0;y<N;y++)for(int x=0;x<N;x++){
            int v=y*N+x;double radius=100;
            chart.xyz[3*v]=(float)(test==1?radius*sin(x/radius):x);
            chart.xyz[3*v+1]=(float)y;chart.xyz[3*v+2]=(float)(test==1?radius*(1-cos(x/radius)):0);
            chart.uv[2*v]=.6f*x;chart.uv[2*v+1]=(float)y;
            if(x+1<N && y+1<N){int32_t tri[]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(chart.faces+6*(y*(N-1)+x),tri,sizeof tri);}
        }
        AsmField *f=AsmField_new_local(arena,&run,NULL,NULL);
        if(!f){failures++;Arena_dispose(&arena);continue;}
        if(test==2)for(size_t i=0;i<2*NV;i++)f->uv[i]+=1e9;
        if(test==4)for(size_t i=0;i<2*NV;i++)f->uv[i]*=10000;
        double *saved=ARENA_ALLOC(arena,2*NV*sizeof(double));memcpy(saved,f->uv,2*NV*sizeof(double));
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.deadline=ves_clock_sec()+(test==3?-1:20);
        int result=amb_surface_seed_legacy(f,&opts,opts.deadline);AmrMetric after=amr_metric(f,0,f->uv);
        int okay=test<3?result==2 && amr_qualified(&after):!result && !memcmp(saved,f->uv,2*NV*sizeof(double));
        fprintf(stderr,"  close-up intrinsic proposal %d: result %d, %zu bad, %.5f within10, %s\n",test,result,
            after.bad,after.within10/after.area,okay?"ok":"FAIL");failures+=!okay;Arena_dispose(&arena);
    }
    return failures;
}

static int amb_selftest(void)
{
    int failures = amb_surface_selftest();
    double jacobians[][4] = {{1,0,0,1},{2.2,.4,-.3,.2},{-.3,.4,.2,1.4},{0,-1.5,.4,0},{1,0,0,-1}};
    for (size_t n = 0; n < sizeof jacobians/sizeof jacobians[0]; n++) {
        double residual[4], value = amb_project(jacobians[n], residual), p[4];
        for (int k = 0; k < 4; k++) p[k] = jacobians[n][k]-residual[k];
        double hi = .5*(hypot(p[0]+p[3],p[2]-p[1])+hypot(p[0]-p[3],p[2]+p[1]));
        double det = p[0]*p[3]-p[1]*p[2], lo = det/hi;
        int okay = isfinite(value) && det > 0 && lo >= .9002-1e-12 && hi <= 1.0998+1e-12;
        /* Equal singular values under a reflection have nonunique projections. */
        if (n != 4) for (int k = 0; k < 4; k++) {
            double a[4], b[4], scratch[4]; memcpy(a,jacobians[n],sizeof a); memcpy(b,a,sizeof b);
            a[k] += 1e-6; b[k] -= 1e-6;
            double numeric = (amb_project(a,scratch)-amb_project(b,scratch))/2e-6;
            okay = okay && fabs(numeric-2*residual[k]) < 1e-6*fmax(1,fabs(numeric));
        }
        fprintf(stderr,"  native signed metric projection %zu: %s\n",n,okay?"ok":"FAIL"); failures += !okay;
    }
    for (int variant = 0; variant < 3; variant++) for (int test = 0; test < 5; test++) {
        int n = test == 4 ? 93 : 9; size_t nv = (size_t)n*n, nf = 2*(size_t)(n-1)*(n-1);
        Arena_T arena = Arena_new(); AsmRun run = {0}; run.arena = arena;
        float *xyz = ARENA_ALLOC(arena,3*nv*sizeof(float)), *uv = ARENA_ALLOC(arena,2*nv*sizeof(float));
        int32_t *faces = ARENA_ALLOC(arena,3*nf*sizeof(int32_t));
        for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) {
            int v = y*n+x; xyz[3*v] = uv[2*v] = (float)x; xyz[3*v+1] = uv[2*v+1] = (float)y; xyz[3*v+2] = 0;
            if (x+1 < n && y+1 < n) { int32_t tri[] = {v,v+1,v+n+1,v,v+n+1,v+n}; memcpy(faces+6*(y*(n-1)+x),tri,sizeof tri); }
        }
        AsmChart chart = {0}; chart.id = 0; chart.parent = -1; chart.nv = nv; chart.nf = nf;
        chart.xyz = xyz; chart.uv = uv; chart.faces = faces; chart.placed = 1; chart.placement_state = ASM_PLACE_ROOT;
        run.charts = &chart; run.n_charts = 1;
        AsmField *f = AsmField_new_local(arena,&run,NULL,NULL);
        if (!f) { failures++; Arena_dispose(&arena); continue; }
        size_t v = (size_t)(n/2)*n+n/2; f->uv[2*v] += test == 1 ? 1 : 1.8; f->uv[2*v+1] += .7;
        if (test == 2) for (size_t k = 0; k < 2*nv; k++) f->uv[k] += 1e9;
        if (test == 4) for (size_t k = 0; k < nv; k++) f->uv[2*k] *= .5;
        double *saved = ARENA_ALLOC(arena,2*nv*sizeof(double)); memcpy(saved,f->uv,2*nv*sizeof(double));
        AmrMetric before = amr_metric(f,0,f->uv); AmrResult result = {0};
        /* (2026-11-05) 120 s, not 5: only a hang may trip the wall here (the 93x93 case failed twice under box load);
         * test 3 keeps its expired deadline */
        int kept = amb_refine(f,0,ves_clock_sec()+(test == 3 ? -1 : 120),variant,&result);
        AmrMetric after = amr_metric(f,0,f->uv);
        int okay = before.bad && (test != 3 ? kept && amr_qualified(&after) :
            !kept && !memcmp(saved,f->uv,2*nv*sizeof(double)) &&
            !strcmp(result.reason,"local_metric_deadline"));
        if(test == 4) okay = okay && result.free_vertices > 8192;
        fprintf(stderr,"  native local metric correction %d/%d: %zu -> %zu bad, %zu steps, %s\n",variant,test,before.bad,after.bad,result.refine_steps,okay?"ok":"FAIL");
        failures += !okay; Arena_dispose(&arena);
    }
    /* (2026-11-05) Under a work budget an expired WALL deadline does not refuse the refinement (amb_work_deadline,
     * ASM_REPAIR_RECOVERY_NO_WALL): the displaced-vertex 9x9 case with a deadline already past still qualifies; without the
     * budget the same deadline refuses it as local_metric_deadline, the map untouched. */
    {
        const char *e = getenv("VES_ASSEMBLY_RECOVERY_NO_WALL"); int on = e && *e ? *e != '0' : ASM_REPAIR_RECOVERY_NO_WALL;
        int wall_fails = 0;
        for (int budget = 0; budget < 2; budget++) {
            int n = 9; size_t nv = (size_t)n*n, nf = 2*(size_t)(n-1)*(n-1);
            Arena_T arena = Arena_new(); AsmRun run = {0}; run.arena = arena;
            float *xyz = ARENA_ALLOC(arena,3*nv*sizeof(float)), *uv = ARENA_ALLOC(arena,2*nv*sizeof(float));
            int32_t *faces = ARENA_ALLOC(arena,3*nf*sizeof(int32_t));
            for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) {
                int v = y*n+x; xyz[3*v] = uv[2*v] = (float)x; xyz[3*v+1] = uv[2*v+1] = (float)y; xyz[3*v+2] = 0;
                if (x+1 < n && y+1 < n) { int32_t tri[] = {v,v+1,v+n+1,v,v+n+1,v+n}; memcpy(faces+6*(y*(n-1)+x),tri,sizeof tri); }
            }
            AsmChart chart = {0}; chart.id = 0; chart.parent = -1; chart.nv = nv; chart.nf = nf;
            chart.xyz = xyz; chart.uv = uv; chart.faces = faces; chart.placed = 1; chart.placement_state = ASM_PLACE_ROOT;
            run.charts = &chart; run.n_charts = 1;
            AsmField *f = AsmField_new_local(arena,&run,NULL,NULL);
            if (!f) { wall_fails++; Arena_dispose(&arena); continue; }
            size_t v = (size_t)(n/2)*n+n/2; f->uv[2*v] += 1.8; f->uv[2*v+1] += .7;
            double *saved = ARENA_ALLOC(arena,2*nv*sizeof(double)); memcpy(saved,f->uv,2*nv*sizeof(double));
            AsmRepairOpts opts; AsmRepair_defaults(&opts); opts.compact = 1; opts.work_budget = budget;
            AprWorkspace work = {0}; work.measured = apr_process_bytes(&work.entry); opts.workspace = &work;
            AmrResult result = {0}; double past = ves_clock_sec()-1;
            int kept = amb_refine_region_budget(f,0,NULL,NULL,past,0,&result,&opts,0);
            AmrMetric after = amr_metric(f,0,f->uv);
            int expect_run = budget && on;
            int okay = expect_run ? kept && amr_qualified(&after) :
                !kept && !memcmp(saved,f->uv,2*nv*sizeof(double)) && !strcmp(result.reason,"local_metric_deadline");
            okay = okay && amb_work_deadline(&opts,past) == (expect_run ? DBL_MAX : past);
            wall_fails += !okay; Arena_dispose(&arena);
        }
        fprintf(stderr,"  metric refinement under a work budget ignores the wall (expired deadline: budget runs, no budget refused): %s (%d failures)\n",
                wall_fails?"FAIL":"ok",wall_fails);
        failures += wall_fails;
    }
    return failures;
}

static int amr_selftest(void)
{
    enum {N=9, NV=N*N, NF=2*(N-1)*(N-1)}; int failures = amb_selftest();
    for (int test = 0; test < 16; test++) {
        Arena_T arena = Arena_new(); AsmRun run = {0}; run.arena = arena; run.continuity_ready = 1;
        AsmChart charts[2] = {{0}}; float xyz[2][3*NV], uv[2][2*NV]; int32_t faces[3*NF];
        double placed[2*NV], common = test == 8 ? 1e9 : 0;
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int v = y*N+x;
            for (int c = 0; c < 2; c++) {
                xyz[c][3*v] = (float)(10*c+x); xyz[c][3*v+1] = (float)y; xyz[c][3*v+2] = 0;
                uv[c][2*v] = (float)x; uv[c][2*v+1] = (float)y;
            }
            if (test == 1) uv[0][2*v] *= .5f;
            if (test == 9) { xyz[0][3*v] = (float)(sin(.7*x)/.7); xyz[0][3*v+2] = (float)((1-cos(.7*x))/.7); }
            placed[2*v] = common + (test == 7 ? -1 : 1)*(test == 11 ? x : .5*x+2);
            placed[2*v+1] = common+y;
            if (x+1 < N && y+1 < N) { int32_t tri[] = {v,v+1,v+N+1,v,v+N+1,v+N}; memcpy(faces+6*(y*(N-1)+x), tri, sizeof tri); }
        }
        run.charts = charts; run.n_charts = 2;
        for (int c = 0; c < 2; c++) {
            charts[c].id = c; charts[c].parent = -1; charts[c].nv = NV; charts[c].nf = NF;
            charts[c].xyz = xyz[c]; charts[c].uv = uv[c]; charts[c].faces = faces;
            charts[c].placed = 1; charts[c].placement_state = ASM_PLACE_ROOT;
            charts[c].pose_x = common + (c ? (test == 2 || test == 10 ? 6.5 : test >= 12 ? 5.5 : 100) : 0);
            charts[c].pose_y = common;
        }
        charts[0].placed_uv = placed;
        if (test == 7) charts[0].flags |= ASM_CHART_MIRROR;
        if (test == 6) uv[0][0] = NAN;
        AsmRelation relation = {0}; AsmCorr corr[N] = {{0}};
        if (test >= 12) {
            relation.a = 0; relation.b = 1; relation.corr_count = N; relation.n_corr = N;
            relation.continuity = ASM_CONT_SOURCE | (test == 14 ? 0 : ASM_CONT_REQUIRED);
            relation.flags = ASM_REL_WEAK;
            run.rels = &relation; run.n_rels = 1; run.corr = corr; run.n_corr = N;
            for (int y = 0; y < N; y++) {
                corr[y].va = y*N+N-1; corr[y].vb = y*N; corr[y].valid = 3;
                corr[y].gap_a[0] = corr[y].gap_b[0] = 2;
                corr[y].trim_a = apr_test_trim(charts, corr[y].va);
                corr[y].trim_b = apr_test_trim(charts+1, corr[y].vb);
            }
            if (test == 15) { charts[1].placed = 0; charts[1].placement_state = ASM_PLACE_NONE; }
        }
        if(test==2)apr_test_scale(&run,16);
        AsmChart saved_charts[2]; memcpy(saved_charts, charts, sizeof charts);
        AsmRelation saved_relation = relation; float saved_xyz[2][3*NV], saved_uv[2][2*NV];
        memcpy(saved_xyz, xyz, sizeof xyz); memcpy(saved_uv, uv, sizeof uv);
        AsmField *f = AsmField_new(arena, &run);
        if (!f || AsmContacts_refit(f->contacts, f->uv)) { failures++; Arena_dispose(&arena); continue; }
        double saved[4*NV]; memcpy(saved, f->uv, 2*f->nv*sizeof(double));
        AsmRepairOpts opts; AsmRepair_defaults(&opts); opts.patch_faces = NF; opts.patch_field_faces = 2*NF;
        if (test == 3) opts.deadline = ves_clock_sec()-1;
        if (test == 4) opts.patch_faces = NF-1;
        if (test == 5) opts.patch_field_faces = NF-1;
        if (test == 10) AsmContacts_leaf_pair_budget(f->contacts, 1);
        AmrResult r; int accepted = amr_attempt(f, 0, test == 1 || test == 9, test == 13, &opts, &r);
        int expected = test == 0 || test == 1 || test == 7 || test == 8 || test == 13 || test == 15;
        const char *reason = test == 2 ? "external_contact_regression" : test == 3 ? "deadline" :
            test == 4 ? "moving_resource_cap" : test == 5 ? "halo_resource_cap" : test == 6 ? "seed_failed" :
            test == 9 ? "original_metric" : test == 10 ? "external_walk_incomplete" : test == 11 ? "already_qualified" :
            test == 12 || test == 14 ? "passing_seam_regression" : "kept";
        int okay = accepted == expected && !strcmp(r.reason, reason) &&
            !memcmp(saved_charts, charts, sizeof charts) && !memcmp(&saved_relation, &relation, sizeof relation) &&
            !memcmp(saved_xyz, xyz, sizeof xyz) && !memcmp(saved_uv, uv, sizeof uv) &&
            !memcmp(saved+2*NV, f->uv+2*NV, 2*(f->nv-NV)*sizeof(double));
        if (!accepted) okay = okay && !memcmp(saved, f->uv, 2*f->nv*sizeof(double));
        else { AmrMetric after = amr_metric(f, 0, f->uv); okay = okay && amr_qualified(&after) && r.before.bad == NF; }
        fprintf(stderr, "  native metric seed %d: %s, %zu -> %zu bad faces, %s\n", test, r.reason, r.before.bad, r.after.bad, okay ? "ok" : "FAIL");
        failures += !okay; Arena_dispose(&arena);
    }
    return failures;
}
