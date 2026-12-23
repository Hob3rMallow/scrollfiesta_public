static int ass_selftest(void)
{
    int failures=asi_selftest();Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0},other={0};
    if(arl_fixture(arena,&run) || arl_fixture(arena,&other)){Arena_dispose(&scratch);Arena_dispose(&arena);return 1;}
    AsmChart *charts=ARENA_ALLOC(arena,18*sizeof *charts);
    memcpy(charts,run.charts,9*sizeof *charts);memcpy(charts+9,other.charts,9*sizeof *charts);
    run.charts=charts;run.n_charts=18;
    for(size_t c=0;c<18;c++){
        AsmChart *ch=charts+c;ch->id=(int)c;ch->pose_x=20*(c%9%3)+(c>=9?200:0);ch->pose_y=20*(c%9/3);
        if(c>=9)for(size_t v=0;v<ch->nv;v++)ch->xyz[3*v]+=200;
    }
    for(size_t i=0;i<other.n_rels;i++){
        AsmRelation r=other.rels[i];r.a+=9;r.b+=9;r.corr_first=(int32_t)run.n_corr;
        for(int k=0;k<r.corr_count;k++)AsmRun_push_corr(&run,other.corr+other.rels[i].corr_first+k);
        AsmRun_push_rel(&run,&r);
    }
    uint8_t targets[18]={0},fixed[18]={0},tried[18]={0};AssScope scope={0};double potential=0;
    if(!ass_scope(scratch,&run,-1,targets,fixed,&scope) || scope.anchor!=0 || scope.root!=0 ||
       scope.charts!=9 || scope.represented!=8 || !targets[4] || targets[13] || fixed[4] || !fixed[13])failures++;
    if(arl_next_scoped(scratch,&run,tried,NULL,&potential,targets)!=4)failures++;
    uint8_t none[18]={0};
    if(arl_next_scoped(scratch,&run,tried,NULL,&potential,none)!=SIZE_MAX)failures++;
    if(!ass_scope(scratch,&run,13,targets,fixed,&scope) || scope.root!=9 || targets[4] || !targets[13])failures++;
    if(ass_scope(scratch,&run,18,targets,fixed,&scope))failures++;
    if(!ass_scope(scratch,&run,4,targets,fixed,&scope))failures++;
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.admission_targets=targets;opts.fixed_charts=fixed;
    size_t groups[18],anchors[18];double area[18];uint8_t moving[18];
    if(arr_next(&run,tried,groups,anchors,area,DBL_MIN,&potential,&opts,moving,NULL,NULL,NULL,NULL,NULL,0,0)!=4)failures++;
    opts.admission_targets=none;
    if(arr_next(&run,tried,groups,anchors,area,DBL_MIN,&potential,&opts,moving,NULL,NULL,NULL,NULL,NULL,0,0)!=SIZE_MAX)failures++;
    /* Both pieces belong to one source component through an unrepresented
     * branch. The remote missing center must not borrow its local anchors
     * to consume the main sheet's budget. This graph-only edge is removed
     * before the geometric admission fixture below. */
    AsmRelation branch={0};branch.a=4;branch.b=13;branch.continuity=ASM_CONT_SOURCE|ASM_CONT_REQUIRED;
    AsmRun_push_rel(&run,&branch);
    if(!ass_scope(scratch,&run,-1,targets,fixed,&scope) || !targets[4] || !targets[13] ||
       targets[9] || !fixed[9] || scope.represented!=8)failures++;
    uint8_t support[18];apf_scope_support(&run,targets,support);
    if(!support[4] || support[13])failures++;
    tried[4]=1;opts.admission_targets=targets;
    if(arl_next_scoped(scratch,&run,tried,NULL,&potential,targets)!=SIZE_MAX ||
       arr_next(&run,tried,groups,anchors,area,DBL_MIN,&potential,&opts,moving,NULL,NULL,NULL,NULL,NULL,0,0)!=SIZE_MAX)failures++;
    tried[4]=0;run.n_rels--;
    if(!ass_scope(scratch,&run,4,targets,fixed,&scope))failures++;
    char key[65],changed[65];ass_exterior_key(&run,targets,key);
    charts[9].pose_x+=1;ass_exterior_key(&run,targets,changed);
    if(!strcmp(key,changed))failures++;charts[9].pose_x-=1;
    ass_exterior_key(&run,targets,changed);if(strcmp(key,changed))failures++;

    char dir[256];snprintf(dir,sizeof dir,VES_SELFTEST_DIR "/asm_sheet_scope_%d",ves_getpid());ves_mkdir(VES_SELFTEST_DIR);ves_mkdir(dir);
    /* An exterior chart covering the missing square must still veto growth. */
    charts[9].pose_x=20;charts[9].pose_y=20;
    char trial[320];snprintf(trial,sizeof trial,"%s/blocked",dir);
    if(apf_run_scoped(NULL,trial,10,0,-1,8,0,0,0,&run,0,NULL,0,1,targets) || AsmChart_registered(run.charts+4))failures++;
    charts[9].pose_x=200;charts[9].pose_y=0;
    snprintf(trial,sizeof trial,"%s/clear",dir);ass_exterior_key(&run,targets,key);
    if(apf_run_scoped(NULL,trial,10,0,-1,8,0,0,0,&run,0,NULL,0,1,targets) ||
       !AsmChart_registered(run.charts+4) || AsmChart_registered(run.charts+13))failures++;
    ass_exterior_key(&run,targets,changed);if(strcmp(key,changed))failures++;
    fprintf(stderr,"  sheet scope: automatic/explicit selection, target masks, exterior collision veto and preservation: %s (%d failures)\n",
            failures?"FAIL":"ok",failures);
    if(!failures)ves_selftest_clean(dir);
    Arena_dispose(&scratch);Arena_dispose(&arena);return failures;
}
