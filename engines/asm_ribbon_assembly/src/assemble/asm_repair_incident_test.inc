static int asi_boundary_selftest(void)
{
    int fail=0;
    for(int conflict=0;conflict<2;conflict++){
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};
        if(arl_fixture(arena,&run)){fail++;Arena_dispose(&scratch);Arena_dispose(&arena);continue;}
        uint8_t tried[9]={0},targets[9],fixed[9]={0},moving[9]={0};memset(targets,1,sizeof targets);fixed[0]=1;
        size_t incident[4],ni=0;
        for(size_t c=0;c<9;c++){run.charts[c].pose_x=20*(double)(c%3);run.charts[c].pose_y=20*(double)(c/3);}
        for(size_t i=0;i<run.n_rels;i++)if(run.rels[i].a==4 || run.rels[i].b==4){
            run.rels[i].continuity&=~ASM_CONT_REQUIRED;
            if(ni<4)incident[ni++]=i;
        }
        if(ni!=4){fail++;Arena_dispose(&scratch);Arena_dispose(&arena);continue;}
        if(asi_next(scratch,&run,tried,targets)!=SIZE_MAX || asi_next_mode(scratch,&run,tried,targets,1)!=4)fail++;
        /* Vetoed links and out-of-scope represented neighbors cannot provide
         * the second independent boundary. */
        for(size_t k=1;k<ni;k++)run.rels[incident[k]].flags|=ASM_REL_CROSSWRAP;
        if(asi_next_mode(scratch,&run,tried,targets,1)!=SIZE_MAX)fail++;
        for(size_t k=1;k<ni;k++)run.rels[incident[k]].flags&=~ASM_REL_CROSSWRAP;
        uint8_t scoped[9]={0};scoped[4]=1;const AsmRelation *one=run.rels+incident[0];scoped[one->a==4?one->b:one->a]=1;
        if(asi_next_mode(scratch,&run,tried,scoped,1)!=SIZE_MAX)fail++;
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.fixed_charts=fixed;size_t count=0;
        if(asi_context(scratch,&run,4,&opts,moving,&count) || !asi_context_mode(scratch,&run,4,&opts,moving,&count,1) || moving[0])fail++;
        if(conflict)run.rels[incident[1]].flags^=ASM_REL_PARITY;
        AsmRelation *saved=ARENA_ALLOC(arena,run.n_rels*sizeof *saved);memcpy(saved,run.rels,run.n_rels*sizeof *saved);
        char dir[256];snprintf(dir,sizeof dir,VES_SELFTEST_DIR "/asm_boundary_cavity_%d_%d",ves_getpid(),conflict);ves_mkdir(VES_SELFTEST_DIR);ves_mkdir(dir);
        ArlStats stats={0};
        if(asi_work_scoped_mode(&run,dir,10,&stats,targets,fixed,1) || stats.targets!=1 || stats.admitted!=(size_t)!conflict ||
           AsmChart_registered(run.charts+4)==conflict)fail++;
        for(size_t i=0;i<run.n_rels;i++){
            AsmRelation r=run.rels[i];r.continuity=saved[i].continuity;if(memcmp(&r,saved+i,sizeof r))fail++;
            if(conflict && run.rels[i].continuity!=saved[i].continuity)fail++;
        }
        AsmField *field=AsmField_new(arena,&run);AsmContactStats contacts={0};
        if(!field || AsmContacts_measure(field->contacts,field->uv,NULL,NULL,NULL,&contacts) || !contacts.complete || contacts.pairs)fail++;
        else{
            for(size_t c=0;c<9;c++)if(AsmChart_registered(run.charts+c) && !apa_chart_metric(field,c))fail++;
            for(size_t i=0;i<field->n_seams;i++)if(field->seams[i].required && apa_present(&run,field->seams[i].a,field->seams[i].b)){
                AsmSeamMeasure seam;AsmField_seam(field,i,field->uv,&seam);if(!seam.pass)fail++;
            }
        }
        fprintf(stderr,"  deferred boundary cavity %d: %zu admitted, cumulative failures %d\n",conflict,stats.admitted,fail);
        if(!fail)ves_selftest_clean(dir);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    return fail;
}

static int asi_selftest(void)
{
    int failures=asi_boundary_selftest();
    for(int scenario=0;scenario<3;scenario++){
        int conflict=scenario==2;
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0},other={0};
        if(arl_fixture(arena,&run) || arl_fixture(arena,&other)){failures++;Arena_dispose(&scratch);Arena_dispose(&arena);continue;}
        AsmChart *charts=ARENA_ALLOC(arena,18*sizeof *charts);
        memcpy(charts,run.charts,9*sizeof *charts);memcpy(charts+9,other.charts,9*sizeof *charts);
        run.charts=charts;run.n_charts=18;
        for(size_t c=0;c<18;c++){
            AsmChart *ch=charts+c;ch->id=(int)c;ch->pose_x=20*(double)(c%9%3)+(c>=9?200:0);ch->pose_y=20*(double)(c%9/3);
            if(c>=9)for(size_t v=0;v<ch->nv;v++)ch->xyz[3*v]+=200;
        }
        for(size_t i=0;i<other.n_rels;i++){
            AsmRelation r=other.rels[i];r.a+=9;r.b+=9;r.corr_first=(int32_t)run.n_corr;
            for(int k=0;k<r.corr_count;k++)AsmRun_push_corr(&run,other.corr+other.rels[i].corr_first+k);
            AsmRun_push_rel(&run,&r);
        }
        uint8_t tried[18]={0},targets[18]={0},fixed[18]={0},moving[18]={0};
        for(size_t c=0;c<9;c++)targets[c]=1;
        /* Both holes have only required boundaries initially. They must
         * reach joint repair even without a deferred source observation. */
        if(asi_next(scratch,&run,tried,NULL)!=4)failures++;
        size_t first[2]={SIZE_MAX,SIZE_MAX},optional=SIZE_MAX;
        for(size_t i=0;i<run.n_rels;i++){
            AsmRelation *r=run.rels+i;int cavity=r->a==4 || r->b==4?0:r->a==13 || r->b==13?1:-1;
            if(cavity<0)continue;
            if(first[cavity]==SIZE_MAX)first[cavity]=i;
            else if(scenario){r->continuity&=~ASM_CONT_REQUIRED;if(cavity==1)optional=i;}
        }
        if(asi_next(scratch,&run,tried,targets)!=4)failures++;
        tried[4]=1;
        if(asi_next(scratch,&run,tried,targets)!=SIZE_MAX || asi_next(scratch,&run,tried,NULL)!=13)failures++;
        tried[4]=0;
        AsmRepairOpts opts;AsmRepair_defaults(&opts);fixed[0]=fixed[9]=1;opts.fixed_charts=fixed;
        size_t count=0;
        if(!asi_context(scratch,&run,4,&opts,moving,&count) || !count || moving[0] || moving[4] || moving[9] || moving[13])failures++;
        opts.patch_bytes=1;if(asi_context(scratch,&run,4,&opts,moving,&count))failures++;
        if(conflict && optional!=SIZE_MAX)run.rels[optional].flags|=ASM_REL_PARITY;
        AsmRelation *relations=ARENA_ALLOC(arena,run.n_rels*sizeof *relations);memcpy(relations,run.rels,run.n_rels*sizeof *relations);
        float *source[18];
        for(size_t c=0;c<18;c++){size_t bytes=3*charts[c].nv*sizeof(float);source[c]=ARENA_ALLOC(arena,bytes);memcpy(source[c],charts[c].xyz,bytes);}
        char dir[256];snprintf(dir,sizeof dir,VES_SELFTEST_DIR "/asm_source_joint_%d_%d",ves_getpid(),scenario);ves_mkdir(VES_SELFTEST_DIR);ves_mkdir(dir);
        ArlStats stats={0};
        if(asi_work_scoped(&run,dir,10,&stats,NULL,fixed) || stats.targets!=2 || stats.admitted!=(size_t)(2-conflict) ||
           !AsmChart_registered(run.charts+4) || AsmChart_registered(run.charts+13)==conflict)failures++;
        if(run.charts[0].pose_x!=0 || run.charts[0].pose_y!=0 || run.charts[9].pose_x!=200 || run.charts[9].pose_y!=0)failures++;
        for(size_t c=0;c<18;c++)if(memcmp(source[c],run.charts[c].xyz,3*run.charts[c].nv*sizeof(float)))failures++;
        for(size_t i=0;i<run.n_rels;i++){
            AsmRelation r=run.rels[i];r.continuity=relations[i].continuity;
            if(memcmp(&r,relations+i,sizeof r))failures++;
            if(conflict && (r.a==13 || r.b==13) && run.rels[i].continuity!=relations[i].continuity)failures++;
        }
        AsmField *field=AsmField_new(arena,&run);AsmContactStats contacts={0};
        if(!field || AsmContacts_measure(field->contacts,field->uv,NULL,NULL,NULL,&contacts) || !contacts.complete || contacts.pairs)failures++;
        else{
            for(size_t c=0;c<18;c++)if(AsmChart_registered(run.charts+c) && !apa_chart_metric(field,c))failures++;
            for(size_t i=0;i<field->n_seams;i++){
                const AsmFieldSeam *seam=field->seams+i;AsmSeamMeasure m;
                if(seam->required && apa_present(&run,seam->a,seam->b)){AsmField_seam(field,i,field->uv,&m);if(!m.pass)failures++;}
            }
        }
        fprintf(stderr,"  automatic incident-source cavities %s: %zu targets, %zu admitted, cumulative failures %d\n",
                !scenario?"required only":conflict?"parity refusal":"required and deferred",stats.targets,stats.admitted,failures);
        if(!failures)ves_selftest_clean(dir);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    return failures;
}
