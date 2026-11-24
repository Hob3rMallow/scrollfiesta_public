static int abr_selftest(void)
{
    enum {N=9,NV=N*N,NF=2*(N-1)*(N-1),NC=5};int failures=0;
    for(int test=0;test<18;test++){
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;run.continuity_ready=1;
        AsmChart charts[NC]={{0}};AsmRelation rels[4]={{0}};AsmCorr corr[4*N]={{0}};
        float xyz[NC][3*NV],uv[NC][2*NV];int32_t faces[3*NF];uint8_t boundary[NV];
        double common=test==3?1e9:0,angle=.3,sign=test==16?-1:1;
        for(int y=0;y<N;y++)for(int x=0;x<N;x++){
            int v=y*N+x;boundary[v]=(uint8_t)(!x || !y || x==N-1 || y==N-1);
            for(int c=0;c<NC;c++){
                xyz[c][3*v]=(float)(10*c+x);xyz[c][3*v+1]=(float)y;xyz[c][3*v+2]=(float)(c==4?20:0);
                uv[c][2*v]=(float)x;uv[c][2*v+1]=(float)y;
            }
            if(x+1<N && y+1<N){int32_t tri[]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(faces+6*(y*(N-1)+x),tri,sizeof tri);}
        }
        if(test==12)for(int v=0;v<NV;v++)uv[1][2*v]*=.5f;
        if(test==14)uv[2][2*(4*N+4)]+=2;
        for(int c=0;c<NC;c++){
            AsmChart *ch=charts+c;ch->id=c;ch->parent=-1;ch->nv=NV;ch->nf=NF;
            ch->xyz=xyz[c];ch->uv=uv[c];ch->faces=faces;ch->boundary=boundary;ch->area3d=64;
            if(sign<0)ch->flags|=ASM_CHART_MIRROR;
            if(c!=1 || test==15){ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;}
            ch->pose_x=common+(c==4?((test==1 || test==2 || test==10)?110:10000):100+sign*10*c);ch->pose_y=common+200;
            if(c==2 || c==3 || (c==4 && test==17)){
                ch->pose_x=common+1000+cos(angle)*sign*10*c+(c==4?5:0);
                ch->pose_y=common+3000+sin(angle)*sign*10*c;ch->pose_theta=angle;
            }
        }
        int nr=test==2 || test==17?4:3;
        for(int i=0;i<nr;i++){
            AsmRelation *r=rels+i;r->a=i;r->b=i+1;r->continuity=ASM_CONT_SOURCE;
            r->corr_first=i*N;r->corr_count=N;r->n_corr=N;
            if((test==4 && i==2) || (test==8 && !i) || (test==2 && i==3))r->flags=ASM_REL_WEAK;
            if(test==9 && i==1)r->flags|=ASM_REL_PARITY;
            for(int y=0;y<N;y++){
                AsmCorr *w=corr+i*N+y;w->va=y*N+N-1;w->vb=y*N;w->valid=3;
                w->gap_a[0]=w->gap_b[0]=2;
                w->trim_a=apr_test_trim(charts+r->a,w->va);w->trim_b=apr_test_trim(charts+r->b,w->vb);
            }
        }
        if(test==13)corr[0].valid=0;
        run.charts=charts;run.n_charts=NC;run.rels=rels;run.n_rels=(size_t)nr;run.corr=corr;run.n_corr=(size_t)(nr*N);
        double fixture_scale=(test==1 || test==2)?8:1;apr_test_scale(&run,fixture_scale);
        AsmField *parent=AsmField_new(arena,&run);
        if(!parent || AsmContacts_refit(parent->contacts,parent->uv)){Arena_dispose(&arena);failures++;continue;}
        double *saved=ARENA_ALLOC(arena,2*parent->nv*sizeof(double));memcpy(saved,parent->uv,2*parent->nv*sizeof(double));
        AsmChart old_charts[NC];AsmRelation old_rels[4];AsmCorr old_corr[4*N];
        float old_xyz[NC][3*NV],old_uv[NC][2*NV];int32_t old_faces[3*NF];
        memcpy(old_charts,charts,sizeof charts);memcpy(old_rels,rels,sizeof rels);memcpy(old_corr,corr,sizeof corr);
        memcpy(old_xyz,xyz,sizeof xyz);memcpy(old_uv,uv,sizeof uv);memcpy(old_faces,faces,sizeof faces);
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.patch_faces=3*NF;opts.patch_field_faces=NC*NF;
        opts.deadline=ves_clock_sec()+5;
        if(test==5)opts.patch_faces=3*NF-1;
        if(test==6)opts.patch_field_faces=4*NF-1;
        if(test==7)opts.deadline=ves_clock_sec()-1;
        if(test==10)AsmContacts_leaf_pair_budget(parent->contacts,1);
        AbrResult result;int kept=abr_attempt(&run,parent,1,test==11?4:2,&opts,&result,NULL,NULL,NULL);
        int expect=test==0 || test==3 || test==4 || test==12 || test==16;
        int okay=kept==expect && !memcmp(saved,parent->uv,2*parent->nv*sizeof(double)) &&
            !memcmp(old_rels,rels,sizeof rels) && !memcmp(old_corr,corr,sizeof corr) &&
            !memcmp(old_xyz,xyz,sizeof xyz) && !memcmp(old_uv,uv,sizeof uv) && !memcmp(old_faces,faces,sizeof faces);
        if(expect){
            okay=okay && result.moving_charts==2 && result.bridge_seams==2 && result.bridge_passing==2 &&
                !result.contact_regressions && result.passing_before==result.passing_after &&
                !memcmp(old_charts,charts,sizeof(AsmChart)) && !memcmp(old_charts+4,charts+4,sizeof(AsmChart));
            for(int c=1;c<4 && test!=12;c++)for(int y=0;y<N;y++)for(int x=0;x<N;x++){
                double p[2],tol=test==3?2e-6:1e-8;AsmChart_point(charts+c,(size_t)(y*N+x),p);
                okay=okay && fabs(p[0]-(common+100+sign*(10*c+x)))<tol && fabs(p[1]-(common+200+y))<tol;
            }
            AsmField *after=AsmField_new(arena,&run);
            if(!after)okay=0;
            else {
                for(size_t i=0;i<after->n_seams;i++){AsmSeamMeasure m;AsmField_seam(after,i,after->uv,&m);okay=okay && m.pass;}
                for(int c=1;c<4;c++)okay=okay && apa_chart_metric(after,(size_t)c);
                if(test==12){
                    AsmChart intrinsic=charts[1];intrinsic.id=0;intrinsic.placed_uv=NULL;
                    intrinsic.pose_x=intrinsic.pose_y=intrinsic.pose_theta=0;
                    AsmRun one={0};one.arena=arena;one.charts=&intrinsic;one.n_charts=1;
                    AsmField *seed=AsmField_new_local(arena,&one,NULL,NULL);
                    okay=okay && charts[1].uv!=old_charts[1].uv && seed && apa_chart_metric(seed,0);
                }
            }
        }else okay=okay && !memcmp(old_charts,charts,sizeof charts);
        const char *reason=test==1 || test==2?"contact_regression":test==5?"moving_resource_cap":test==6?"halo_resource_cap":
            test==7?"deadline":test==8 || test==11?"needs_separate_required_anchors":test==9?"contradictory_bridge_parity":
            test==10?"exterior_walk_incomplete":test==13?"bridge_fit_failed":
            test==14?"original_metric_failed":test==15?"invalid_bridge":test==17?"incumbent_seam_regression":"kept";
        okay=okay && !strcmp(result.reason,reason);
        fprintf(stderr,"  native missing-bridge piece pose %d: %s (%zu charts, bridge %zu/%zu, %zu contacts), %s\n",
            test,result.reason,result.moving_charts,result.bridge_passing,result.bridge_seams,result.contact_regressions,okay?"ok":"FAIL");
        failures+=!okay;Arena_dispose(&arena);
    }
    return failures;
}
