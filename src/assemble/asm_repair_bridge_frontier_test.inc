static int abf_selftest(void)
{
    enum {N=9,NV=N*N,NF=2*(N-1)*(N-1),NC=5};int failures=0;
    for(int test=0;test<8;test++){
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;run.continuity_ready=1;
        AsmChart charts[NC]={{0}};AsmRelation rels[5]={{0}};AsmCorr corr[5*N]={{0}};
        float xyz[NC][3*NV],uv[NC][2*NV];int32_t faces[3*NF];uint8_t boundary[NV];
        for(int y=0;y<N;y++)for(int x=0;x<N;x++){
            int v=y*N+x;boundary[v]=(uint8_t)(!x || !y || x==N-1 || y==N-1);
            for(int c=0;c<NC;c++){
                xyz[c][3*v]=(float)(10*c+x);xyz[c][3*v+1]=(float)y;xyz[c][3*v+2]=0;
                uv[c][2*v]=(float)x;uv[c][2*v+1]=(float)y;
            }
            if(x+1<N && y+1<N){int32_t tri[]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(faces+6*(y*(N-1)+x),tri,sizeof tri);}
        }
        if(test==5)for(int v=0;v<NV;v++){uv[1][2*v]*=.5f;uv[3][2*v]*=.5f;}
        for(int c=0;c<NC;c++){
            AsmChart *ch=charts+c;ch->id=c;ch->parent=-1;ch->nv=NV;ch->nf=NF;
            ch->xyz=xyz[c];ch->uv=uv[c];ch->faces=faces;ch->boundary=boundary;ch->area3d=64;
            if(c%2==0 || test==2){ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;}
            ch->pose_x=100+1010*c;ch->pose_y=200;
        }
        if(test==7)charts[2].pose_x=120;
        size_t nr=test==1 || test==7?5:4;
        for(size_t i=0;i<nr;i++){
            AsmRelation *r=rels+i;r->a=i<4?(int32_t)i:0;r->b=i<4?(int32_t)i+1:test==7?2:1;r->continuity=ASM_CONT_SOURCE;
            r->corr_first=(int32_t)(i*N);r->corr_count=N;r->n_corr=N;
            if((test==6 && i==2) || (test==7 && i==4))r->flags=ASM_REL_WEAK;
            for(int y=0;y<N;y++){
                AsmCorr *w=corr+i*N+y;w->va=y*N+N-1;w->vb=y*N;w->valid=3;
                w->gap_a[0]=w->gap_b[0]=test==7 && i==4?12:2;
                w->trim_a=apr_test_trim(charts+r->a,w->va);w->trim_b=apr_test_trim(charts+r->b,w->vb);
            }
        }
        run.charts=charts;run.n_charts=NC;run.rels=rels;run.n_rels=nr;run.corr=corr;run.n_corr=nr*N;
        AsmChart old_charts[NC];float old_xyz[NC][3*NV],old_uv[NC][2*NV];
        AsmRelation old_rels[5];AsmCorr old_corr[5*N];int32_t old_faces[3*NF];
        memcpy(old_charts,charts,sizeof charts);memcpy(old_xyz,xyz,sizeof xyz);memcpy(old_uv,uv,sizeof uv);
        memcpy(old_rels,rels,sizeof rels);memcpy(old_corr,corr,sizeof corr);memcpy(old_faces,faces,sizeof faces);
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.patch_faces=test==3?2*NF-1:NC*NF;
        opts.patch_field_faces=NC*NF;opts.patch_seconds=1;opts.deadline=ves_clock_sec()+(test==4?-1:10);
        AsmField_threads(1);AbfStats stats;int rc=abf_solve(&run,&opts,&stats,NULL,NULL);
        size_t expected=test==0 || test==1 || test==5?2:test==6 || test==7?1:0;
        int okay=!rc && stats.admitted==expected && !memcmp(old_xyz,xyz,sizeof xyz) && !memcmp(old_uv,uv,sizeof uv) &&
            !memcmp(old_rels,rels,sizeof rels) && !memcmp(old_corr,corr,sizeof corr) && !memcmp(old_faces,faces,sizeof faces);
        if(!expected)okay=okay && !memcmp(old_charts,charts,sizeof charts);
        if(test==0 || test==1)okay=okay && stats.initial_candidates==4 && stats.fields==3 && stats.attempts==2;
        if(test==2 || test==3)okay=okay && stats.initial_candidates==0;
        if(test==4)okay=okay && stats.expired && !stats.fields && !stats.attempts;
        if(test==5)okay=okay && stats.initial_candidates==4 && stats.attempts==2 && stats.fields==3;
        if(test==7)okay=okay && stats.initial_candidates==2 && !AsmChart_registered(charts+1);
        if(expected){
            AsmField *after=AsmField_new(arena,&run);AsmContactStats contact={0};
            if(!after || AsmContacts_measure(after->contacts,after->uv,NULL,NULL,NULL,&contact) || contact.pairs)okay=0;
            else{
                for(size_t c=0;c<NC;c++)if(AsmChart_registered(charts+c))okay=okay && apa_chart_metric(after,c);
                for(size_t i=0;i<after->n_seams;i++){
                    const AsmFieldSeam *s=after->seams+i;
                    if(after->vertex_offset[s->a]!=SIZE_MAX && after->vertex_offset[s->b]!=SIZE_MAX){
                        AsmSeamMeasure m;AsmField_seam(after,i,after->uv,&m);okay=okay && m.pass;
                    }
                }
            }
        }
        fprintf(stderr,"  native bridge frontier %d: %zu candidates, %zu attempts, %zu admitted, %zu fields, %s\n",
            test,stats.initial_candidates,stats.attempts,stats.admitted,stats.fields,okay?"ok":"FAIL");
        failures+=!okay;Arena_dispose(&arena);
    }
    return failures;
}
