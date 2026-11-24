static int acf_selftest(void)
{
    enum {N=9,NV=N*N,NF=2*(N-1)*(N-1),NC=3};int failures=0;
    /* Setup exceeding the integrated reserve cannot consume a dedicated
     * continuation's work allowance; legacy total budgets remain unchanged. */
    if(fabs(acf_case_deadline(100,450,60,1)-510)>1e-9 ||
       fabs(acf_case_deadline(100,450,600,0)-(700-ASM_REPAIR_SEQUENCE_FINALIZE_SEC))>1e-9 ||
       !(acf_case_deadline(100,800,600,0)<800))failures++;
    for(int test=0;test<7;test++){
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;run.continuity_ready=1;
        AsmChart charts[NC]={{0}};AsmRelation rels[2]={{0}};AsmCorr corr[2*N]={{0}};
        float xyz[NC][3*NV],uv[NC][2*NV];int32_t faces[3*NF];
        for(int y=0;y<N;y++)for(int x=0;x<N;x++){
            int v=y*N+x;
            for(int c=0;c<NC;c++){
                xyz[c][3*v]=(float)(10*c+x);xyz[c][3*v+1]=(float)y;xyz[c][3*v+2]=0;
                uv[c][2*v]=(float)x;uv[c][2*v+1]=(float)y;
            }
            if(x+1<N && y+1<N){int32_t tri[]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(faces+6*(y*(N-1)+x),tri,sizeof tri);}
        }
        for(int c=0;c<NC;c++){
            AsmChart *ch=charts+c;ch->id=c;ch->parent=-1;ch->nv=NV;ch->nf=NF;
            ch->xyz=xyz[c];ch->uv=uv[c];ch->faces=faces;ch->area3d=64;
            ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;ch->pose_x=100+1000*c;ch->pose_y=200;
            if(test==6)ch->pose_x=100; /* Arbitrarily stacked atlas origins. */
        }
        for(int i=0;i<2;i++){
            AsmRelation *r=rels+i;r->a=test==1?0:i;r->b=i+1;
            r->flags=ASM_REL_WEAK;r->continuity=ASM_CONT_SOURCE;
            if(test==4)r->flags|=ASM_REL_CROSSWRAP;
            if(test==5 && !i)r->flags|=ASM_REL_DROPPED;
            r->corr_first=i*N;r->corr_count=r->n_corr=N;
            for(int y=0;y<N;y++){
                AsmCorr *w=corr+i*N+y;w->va=y*N+N-1;w->vb=y*N;w->valid=3;
                w->gap_a[0]=w->gap_b[0]=2;
                w->trim_a=apr_test_trim(charts+r->a,w->va);w->trim_b=apr_test_trim(charts+r->b,w->vb);
            }
        }
        run.charts=charts;run.n_charts=NC;run.rels=rels;run.n_rels=2;run.corr=corr;run.n_corr=2*N;
        apr_test_scale(&run,16);AsmField_threads(1);AsmField *field=AsmField_new_local(arena,&run,NULL,NULL);
        if(test==6 && field){
            AnpStats separated;
            if(!anp_pack(&run,field,65536,0,&separated,NULL) || separated.regions!=3)failures++;
        }
        if(field && AsmField_build_contacts(field))field=NULL;
        if(!field || AsmContacts_refit(field->contacts,field->uv)){failures++;Arena_dispose(&arena);continue;}
        if(!test){
            /* The scheduler must survey a dense original piece too. Only
             * diagnostic counts change here; no fabricated faces are read. */
            size_t saved[NC];for(int c=0;c<NC;c++){saved[c]=charts[c].nf;charts[c].nf=1000001;}
            uint8_t tried[2]={0};double cost[2]={0};size_t count=0;
            AcfCandidate *queue=acf_queue(arena,field,tried,cost,0,ASM_REPAIR_COMPONENT_PATCH_FACES,&count);
            if(count!=2 || queue[0].faces!=1000001)failures++;
            for(int c=0;c<NC;c++)charts[c].nf=saved[c];
        }
        double before[2*NC*NV];memcpy(before,field->uv,sizeof before);
        float old_xyz[NC][3*NV],old_uv[NC][2*NV];AsmCorr old_corr[2*N];
        memcpy(old_xyz,xyz,sizeof xyz);memcpy(old_uv,uv,sizeof uv);memcpy(old_corr,corr,sizeof corr);
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.patch_faces=test==2?NF-1:NC*NF;
        opts.patch_field_faces=NC*NF;opts.patch_seconds=.25;opts.deadline=ves_clock_sec()+(test==3?-1:5);
        AcfStats stats;int rc=acf_solve(&run,field,&opts,&stats,NULL);
        size_t expected=test==0 || test==6?2:test==1 || test==5?1:0;
        int okay=!rc && stats.joined==expected && stats.refits==expected &&
            !memcmp(old_xyz,xyz,sizeof xyz) && !memcmp(old_uv,uv,sizeof uv) && !memcmp(old_corr,corr,sizeof corr);
        size_t required=0;
        for(size_t i=0;i<field->n_seams;i++){
            AsmFieldSeam *s=field->seams+i;AsmSeamMeasure m;AsmField_seam(field,i,field->uv,&m);
            required+=s->required!=0;
            if(s->required && (!m.pass || !(rels[s->relation].continuity&ASM_CONT_REQUIRED)))okay=0;
            for(size_t k=0;k<s->count;k++)if(field->witness[s->first+k].valid && field->witness[s->first+k].required!=s->required)okay=0;
        }
        okay=okay && required==expected;
        if(!expected)okay=okay && !memcmp(before,field->uv,sizeof before);
        if(test==3)okay=okay && stats.expired && !stats.attempts;
        if(test==1)okay=okay && stats.attempts==3 && stats.rigid_attempts==2 && stats.repair_attempts==1 &&
            rels[1].continuity==ASM_CONT_SOURCE && !field->seams[1].required &&
            !memcmp(before+4*NV,field->uv+4*NV,2*NV*sizeof(double));
        AsmContactStats contacts={0};
        if(AsmContacts_measure(field->contacts,field->uv,NULL,NULL,NULL,&contacts) || contacts.pairs)okay=0;
        fprintf(stderr,"  native component frontier %d: %zu candidates, %zu trials, %zu joins, %zu refits, %s\n",
            test,stats.initial_candidates,stats.attempts,stats.joined,stats.refits,okay?"ok":"FAIL");
        failures+=!okay;Arena_dispose(&arena);
    }
    return failures;
}
