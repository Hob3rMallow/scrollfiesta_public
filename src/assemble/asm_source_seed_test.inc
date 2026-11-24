static int ans_selftest(void)
{
    enum {N=9,NV=N*N,NF=2*(N-1)*(N-1),NC=6};int failures=0;
    for(int test=0;test<30;test++){
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;run.continuity_ready=1;
        AsmChart charts[NC]={{0}};AsmRelation rels[4]={{0}};AsmCorr corr[4*N]={{0}};
        float xyz[NC][6*NV],uv[NC][4*NV];int32_t faces[6*NF];uint8_t boundary[2*NV];
        for(int y=0;y<N;y++)for(int x=0;x<N;x++)for(int side=0;side<2;side++){
            int v=side*NV+y*N+x;boundary[v]=(uint8_t)(!x || !y || x==N-1 || y==N-1);
            for(int c=0;c<NC;c++){
                xyz[c][3*v]=(float)(10*c+x);xyz[c][3*v+1]=(float)y;xyz[c][3*v+2]=(float)(20*side);
                uv[c][2*v]=(float)x;uv[c][2*v+1]=(float)y;
            }
            if(x+1<N && y+1<N){int32_t tri[]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(faces+3*side*NF+6*(y*(N-1)+x),tri,sizeof tri);}
        }
        if(test==3 || test==4)for(int v=0;v<NV;v++)uv[1][2*v]*=.5f;
        if(test==4)for(int v=0;v<NV;v++)uv[2][2*v]*=.5f;
        for(int c=0;c<NC;c++){
            AsmChart *ch=charts+c;ch->id=c;ch->parent=-1;ch->nv=NV;ch->nf=NF;
            ch->xyz=xyz[c];ch->uv=uv[c];ch->faces=faces;ch->boundary=boundary;ch->area3d=64;
            if(!c || test==13){ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;}
            if(test==6)ch->flags|=ASM_CHART_MIRROR;
            ch->pose_x=test==7?1e9:100;ch->pose_y=200;
        }
        charts[5].flags|=ASM_CHART_EXTRAS;
        if(test==12){charts[1].nv=2*NV;charts[1].nf=2*NF;charts[1].area3d=128;}
        int pair[][2]={{1,2},{3,4},{0,5},{5,1}};size_t nr=test==1 || test==18?4:2;
        if(test==18){pair[2][0]=2;pair[3][1]=3;}
        /* Compare optional evidence with a required frame, including a
         * mandatory path through chart 5, which is excluded from layout. */
        if((test>=19 && test<=21) || test==29){nr=3;pair[2][1]=1;}
        if(test==22 || test==25)nr=4;
        if(test==23 || test==24){nr=3;pair[2][0]=2;pair[2][1]=3;}
        for(size_t i=0;i<nr;i++){
            AsmRelation *r=rels+i;r->a=pair[i][0];r->b=pair[i][1];r->continuity=ASM_CONT_SOURCE;
            r->corr_first=(int32_t)(i*N);r->corr_count=N;r->n_corr=N;
            if((test==8 || test==9) && !i)r->flags|=ASM_REL_DROPPED;
            if(test==9 && !i)r->continuity|=ASM_CONT_REQUIRED;
            if(test==10 && !i)r->corr_count=0;
            if((test>=19 && test<=21 && i==2) || ((test==23 || test==24) && i==2) || (test==25 && i==3))r->flags|=ASM_REL_WEAK;
            if((test==21 || test==29) && i==2){r->flags|=ASM_REL_WEAK;r->continuity|=ASM_CONT_REQUIRED;}
            for(int y=0;y<N;y++){
                AsmCorr *w=corr+i*N+y;w->va=y*N+N-1;w->vb=y*N;w->valid=3;w->gap_a[0]=w->gap_b[0]=2;
                w->trim_a=apr_test_trim(charts+r->a,w->va);w->trim_b=apr_test_trim(charts+r->b,w->vb);
            }
        }
        run.charts=charts;run.n_charts=NC;run.rels=rels;run.n_rels=nr;run.corr=corr;run.n_corr=nr*N;
        if(test==12)apr_test_scale(&run,8);
        AsmChart old_charts[NC];float old_xyz[NC][6*NV],old_uv[NC][4*NV];
        AsmRelation old_rels[4];AsmCorr old_corr[4*N];int32_t old_faces[6*NF];
        memcpy(old_charts,charts,sizeof charts);memcpy(old_xyz,xyz,sizeof xyz);memcpy(old_uv,uv,sizeof uv);
        memcpy(old_rels,rels,sizeof rels);memcpy(old_corr,corr,sizeof corr);memcpy(old_faces,faces,sizeof faces);
        AnsStats stats;double minimum=test==2?129:test==11?NAN:128;
        double gap=test==14?16384:test==15?NAN:test==16?-1:test==17?0:20;
        int required_only=test>=20 && test!=24;
        if(test==27)required_only=-1;if(test==28)required_only=2;
        double deadline=ves_clock_sec()+(test==5 || test==26?-1:5);
        /* test 29: the frame of test 21, re-seeded -- the unplaced {1,2} behind the
         * required path from the placed chart 0 gets one seed, and only one */
        int rc=test==29?ans_reseed(&run,minimum,gap,deadline,&stats,NULL):test<19?ans_seed(&run,minimum,gap,deadline,&stats,NULL):
            ans_seed_mode(&run,minimum,gap,deadline,required_only,&stats,NULL);
        int invalid=test==11 || (test>=15 && test<=17) || test==27 || test==28;
        size_t expected=test==2 || test==5 || invalid || test==13?0:test==1 || test==4 || test==8 || test==10 || test==18?1:2;
        if(test>=19)expected=test==29?1:test>=26?0:test==19 || test==21 || test==22 || test==24?1:2;
        int reseed_ok=test!=29 || (AsmChart_registered(charts+1) && !AsmChart_registered(charts+2) &&
                                   !AsmChart_registered(charts+3) && !AsmChart_registered(charts+4));
        int okay=(invalid?rc==-1:rc==0) && stats.seeds==expected &&
            !memcmp(old_xyz,xyz,sizeof xyz) && !memcmp(old_uv,uv,sizeof uv) && !memcmp(old_rels,rels,sizeof rels) &&
            !memcmp(old_corr,corr,sizeof corr) && !memcmp(old_faces,faces,sizeof faces) && !memcmp(old_charts,charts,sizeof(AsmChart));
        okay=okay && reseed_ok;
        if(!expected)okay=okay && !memcmp(old_charts,charts,sizeof charts);
        if(test==3 || test==12)okay=okay && !AsmChart_registered(charts+1) && AsmChart_registered(charts+2);
        if(test==1 || test==4 || test==8 || test==10)okay=okay && !AsmChart_registered(charts+1) && !AsmChart_registered(charts+2);
        if(test==5 || test==26)okay=okay && stats.expired;
        if(test==19 || test==21 || test==22)okay=okay && !AsmChart_registered(charts+1) && !AsmChart_registered(charts+2);
        if(test==20 || test==23 || test==25)okay=okay && AsmChart_registered(charts+1) && AsmChart_registered(charts+3);
        if(test==18)okay=okay && stats.deferred_regions==1 && AsmChart_registered(charts+1) && !AsmChart_registered(charts+3);
        if(test==14){double a[2],b[2],c[2];AsmChart_point(charts,0,a);AsmChart_point(charts+1,0,b);AsmChart_point(charts+3,0,c);
            okay=okay && b[0]-a[0]>=gap && c[0]-b[0]>=gap;}
        if(expected){
            AsmField *field=AsmField_new(arena,&run);AsmContactStats contacts={0};
            if(!field || AsmContacts_measure(field->contacts,field->uv,NULL,NULL,NULL,&contacts) || contacts.pairs)okay=0;
            else for(size_t c=0;c<NC;c++)if(AsmChart_registered(charts+c))okay=okay && apa_chart_metric(field,c);
        }
        fprintf(stderr,"  native independent source seeds %d: %zu regions, %zu attempts, %zu seeds, %s\n",
            test,stats.regions,stats.attempts,stats.seeds,okay?"ok":"FAIL");
        failures+=!okay;Arena_dispose(&arena);
    }
    return failures;
}
