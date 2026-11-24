static int arl_fixture(Arena_T arena,AsmRun *run)
{
    enum {N=9,NV=N*N,NF=2*(N-1)*(N-1),NC=9};
    memset(run,0,sizeof *run);run->arena=arena;run->n_charts=NC;
    run->charts=ARENA_CALLOC(arena,NC,sizeof *run->charts);
    const double shift[NC]={-4,0,4,-8,0,8,-4,0,4};
    for(int c=0;c<NC;c++){
        AsmChart *ch=run->charts+c;ch->id=c;ch->parent=-1;ch->nv=NV;ch->nf=NF;ch->area3d=400;
        ch->xyz=ARENA_ALLOC(arena,3*NV*sizeof(float));ch->uv=ARENA_ALLOC(arena,2*NV*sizeof(float));
        ch->vid=ARENA_ALLOC(arena,NV*sizeof(int32_t));ch->faces=ARENA_ALLOC(arena,3*NF*sizeof(int32_t));
        ch->boundary=ARENA_ALLOC(arena,NV);ch->placed=c!=4;ch->placement_state=c==4?ASM_PLACE_NONE:ASM_PLACE_ROOT;
        ch->pose_x=20*(c%3)+shift[c];ch->pose_y=20*(c/3);
        for(int y=0;y<N;y++)for(int x=0;x<N;x++){
            int v=y*N+x;ch->vid[v]=v;ch->boundary[v]=(uint8_t)(!x || !y || x==N-1 || y==N-1);
            ch->xyz[3*v]=(float)(20*(c%3)+2.5*x);ch->xyz[3*v+1]=(float)(20*(c/3)+2.5*y);ch->xyz[3*v+2]=0;
            ch->uv[2*v]=(float)(2.5*x);ch->uv[2*v+1]=(float)(2.5*y);
            if(x+1<N && y+1<N){int32_t t[]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(ch->faces+6*(y*(N-1)+x),t,sizeof t);}
        }
    }
    for(int c=0;c<NC;c++)for(int d=0;d<2;d++)if(d?c<6:c%3<2){
        AsmRelation r={0};r.a=c;r.b=c+(d?3:1);r.corr_first=(int32_t)run->n_corr;r.corr_count=N;r.n_corr=N;
        r.flags=ASM_REL_WEAK;r.continuity=ASM_CONT_SOURCE|ASM_CONT_REQUIRED;
        for(int k=0;k<N;k++){
            AsmCorr w={0};w.va=d?(N-1)*N+k:k*N+N-1;w.vb=d?k:k*N;w.valid=3;
            w.trim_a=apr_test_trim(run->charts+r.a,w.va);w.trim_b=apr_test_trim(run->charts+r.b,w.vb);
            AsmRun_push_corr(run,&w);
        }
        AsmRun_push_rel(run,&r);
    }
    run->continuity_ready=1;
    return 0;
}

static int arl_obstacle_context_control(void)
{
    Arena_T arena=Arena_new();AsmRun run={0};int failures=0;
    if(ags_fixture(arena,&run)){Arena_dispose(&arena);return 1;}
    run.charts[4].flags|=ASM_CHART_EXTRAS;apr_test_scale(&run,32);
    AsmField *incumbent=AsmField_new(arena,&run);ApaBox boxes[5];apa_chart_boxes(&run,boxes);
    if(!incumbent || AsmContacts_refit(incumbent->contacts,incumbent->uv)){Arena_dispose(&arena);return 1;}
    uint8_t core[5]={0,1,0,0,0},moving[5]={0},context[5]={0},fixed[5]={0};
    double contact[5]={0},seam[5]={0};ApaFeedback feedback={5,contact,seam,context,ves_clock_sec()+10,0};
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.compact=1;
    opts.iterations=opts.clearance_iterations=opts.closure_iterations=0;opts.admission_rounds=1;
    opts.deadline=feedback.deadline;opts.admission_feedback=&feedback;
    AsmChart before[5];memcpy(before,run.charts,sizeof before);
    AsmRepairStats stats={0};ApaReport report={0};size_t anchors=0;const char *reason="";
    if(apa_attempt_anchor(&run,&opts,core,&anchors,&stats,&reason,NULL,boxes,incumbent,NULL,&report,4,SIZE_MAX) ||
       !feedback.complete || !(contact[2]>0))failures++;
    /* Chart 2 is a measured collider, but no source ring can reach it in
     * this fixture. A fixed gauge and a caller-fixed collider remain fixed. */
    if(arl_expand(arena,&run,1,0,&opts,moving) || moving[2])failures++;
    if(arl_expand_measured(arena,&run,1,0,&opts,moving,&feedback,0,NULL)!=1 || !moving[2] || moving[0])failures++;
    memset(moving,0,sizeof moving);fixed[2]=1;opts.fixed_charts=fixed;
    if(arl_expand_measured(arena,&run,1,0,&opts,moving,&feedback,0,NULL) || moving[2])failures++;
    opts.fixed_charts=NULL;
    if(arl_expand_measured(arena,&run,1,2,&opts,moving,&feedback,0,NULL) || moving[2])failures++;
    opts.patch_bytes=1;
    if(arl_expand_measured(arena,&run,1,0,&opts,moving,&feedback,0,NULL) || moving[2])failures++;
    opts.patch_bytes=ASM_REPAIR_PATCH_BYTES;feedback.complete=0;
    if(arl_expand_measured(arena,&run,1,0,&opts,moving,&feedback,0,NULL))failures++;
    uint8_t pending[5]={0,0,1,0,0};size_t count=0;
    if(!arl_restore_context(arena,&run,1,0,&opts,pending,moving,&count) || count!=1 || !moving[2] || moving[0])failures++;
    uint8_t saved[5];memcpy(saved,moving,sizeof saved);pending[0]=1;
    if(arl_restore_context(arena,&run,1,0,&opts,pending,moving,&count) || memcmp(saved,moving,sizeof saved))failures++;
    pending[0]=0;opts.fixed_charts=fixed;
    if(arl_restore_context(arena,&run,1,0,&opts,pending,moving,&count) || memcmp(saved,moving,sizeof saved))failures++;
    opts.fixed_charts=NULL;opts.patch_bytes=1;
    if(arl_restore_context(arena,&run,1,0,&opts,pending,moving,&count) || memcmp(saved,moving,sizeof saved) ||
       memcmp(before,run.charts,sizeof before))failures++;
    fprintf(stderr,"  loop measured blocker, fixed gauge/exterior, exact resume and workspace controls: %s (%d failures)\n",
            failures?"FAIL":"ok",failures);
    Arena_dispose(&arena);return failures;
}

static int arl_selftest(void)
{
    int failures=arl_obstacle_context_control();Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};
    if(!arl_widen_by_rate(26,24.6,120,600) || arl_widen_by_rate(26,2,120,600) ||
       arl_widen_by_rate(26,0,120,600) || arl_widen_by_rate(INFINITY,24.6,120,600) ||
       arl_widen_by_rate(26,24.6,120,0) || arl_widen_by_rate(24,26,120,600))failures++;
    if(arl_fixture(arena,&run)){Arena_dispose(&scratch);Arena_dispose(&arena);return 1;}
    { AsmRun empty={0};empty.arena=arena;ArlStats none={0};
      if(arl_work(&empty,"unused_empty_loop",1,-1,&none) || none.attempts || none.admitted)failures++; }
    AsmRepairOpts opts;AsmRepair_defaults(&opts);uint8_t moving[9]={0};ArlPath path={0};
    AsmChart original[9];memcpy(original,run.charts,sizeof original);
    AsmRelation relations[12];memcpy(relations,run.rels,sizeof relations);
    float source[9][243];for(size_t c=0;c<9;c++)memcpy(source[c],run.charts[c].xyz,sizeof source[c]);
    if(!arl_context(scratch,&run,4,&opts,moving,&path) || path.anchors!=4 || path.longest<3 ||
       path.charts<4 || moving[4] || moving[path.gauge] || memcmp(original,run.charts,sizeof original) ||
       memcmp(relations,run.rels,sizeof relations))failures++;
    uint8_t frozen[9]={0};frozen[3]=1;opts.fixed_charts=frozen;
    if(!arl_context(scratch,&run,4,&opts,moving,&path) || moving[3])failures++;
    opts.fixed_charts=NULL;opts.patch_bytes=1;
    if(arl_context(scratch,&run,4,&opts,moving,&path) || strcmp(path.reason,"loop_workspace_budget"))failures++;
    opts.patch_bytes=ASM_REPAIR_PATCH_BYTES;
    /* Explicit single-anchor repair must reach measured-context expansion.
     * It starts with no incumbent motion and still requires a real source
     * anchor; automatic long-loop target ranking remains unchanged. */
    size_t kept=SIZE_MAX;
    for(size_t i=0;i<run.n_rels;i++)if(run.rels[i].a==4 || run.rels[i].b==4){
        if(kept==SIZE_MAX)kept=i;
        else run.rels[i].continuity&=~ASM_CONT_REQUIRED;
    }
    if(!arl_context(scratch,&run,4,&opts,moving,&path) || path.anchors!=1 ||
       path.charts || path.longest || path.gauge>=run.n_charts || moving[path.gauge] ||
       strcmp(path.reason,"anchored_contact_probe") || memcmp(original,run.charts,sizeof original))failures++;
    run.rels[kept].continuity&=~ASM_CONT_REQUIRED;
    if(arl_context(scratch,&run,4,&opts,moving,&path) || strcmp(path.reason,"no_source_anchor"))failures++;
    memcpy(run.rels,relations,sizeof relations);
    for(size_t i=0;i<run.n_rels;i++)if(run.rels[i].a!=4 && run.rels[i].b!=4)run.rels[i].flags|=ASM_REL_CROSSWRAP;
    if(arl_context(scratch,&run,4,&opts,moving,&path) || strcmp(path.reason,"anchors_in_different_pieces"))failures++;
    memcpy(run.rels,relations,sizeof relations);
    char dir[256];snprintf(dir,sizeof dir,VES_SELFTEST_DIR "/asm_loop_%d",ves_getpid());ves_mkdir(VES_SELFTEST_DIR);
    ArlStats stats={0};
    if(arl_work(&run,dir,15,4,&stats) || stats.admitted!=1 || !AsmChart_registered(run.charts+4))failures++;
    AsmField *field=AsmField_new(arena,&run);
    if(!field)failures++;
    else{
        AsmSeamMeasure certificate[12];
        if(AsmField_measure_source_seams(&run,certificate))failures++;
        for(size_t c=0;c<9;c++)if(memcmp(source[c],run.charts[c].xyz,sizeof source[c]) ||
            (AsmChart_registered(run.charts+c) && !apa_chart_metric(field,c)))failures++;
        for(size_t i=0;i<field->n_seams;i++){
            AsmSeamMeasure m;AsmField_seam(field,i,field->uv,&m);if(field->seams[i].required && !m.pass)failures++;
            if(memcmp(&m,certificate+field->seams[i].relation,sizeof m))failures++;
        }
        AsmContactStats contacts={0};
        if(AsmContacts_measure(field->contacts,field->uv,NULL,NULL,NULL,&contacts) || contacts.pairs)failures++;
    }
    fprintf(stderr,"  source-path loop closure, gauge, fixed collar, workspace and cross-wrap controls: %s (%d failures, %zu admitted)\n",
            failures?"FAIL":"ok",failures,stats.admitted);
    if(!failures)ves_selftest_clean(dir);
    Arena_dispose(&scratch);Arena_dispose(&arena);return failures;
}
