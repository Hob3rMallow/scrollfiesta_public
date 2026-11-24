static int agp_selftest(void)
{
    enum {N=9,NV=N*N,NF=2*(N-1)*(N-1)};int failures=0;
    for(int test=0;test<33;test++){
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;run.continuity_ready=1;
        AsmChart charts[4]={{0}};AsmRelation relations[3]={{0}};AsmCorr corr[3*N]={{0}};
        float xyz[4][3*NV],uv[4][2*NV];int32_t faces[3*NF],source_vertex[4][NV];
        for(int y=0;y<N;y++)for(int x=0;x<N;x++){
            int v=y*N+x;
            for(int c=0;c<4;c++){
                source_vertex[c][v]=c*NV+v;
                xyz[c][3*v]=(float)(10*c+x);xyz[c][3*v+1]=(float)y;xyz[c][3*v+2]=(float)(c==3?20:0);
                uv[c][2*v]=(float)x;uv[c][2*v+1]=(float)y;
            }
            if(x+1<N && y+1<N){int32_t tri[]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(faces+6*(y*(N-1)+x),tri,sizeof tri);}
        }
        double common=test==3?1e9:0,angle=.3;
        int obstructed=test==1 || test==2 || test==10 || (test>=15 && test<=17) || test==26 || test==27 || test==29;
        for(int c=0;c<4;c++){
            AsmChart *ch=charts+c;ch->id=c;ch->parent=-1;ch->nv=NV;ch->nf=NF;
            ch->xyz=xyz[c];ch->uv=uv[c];ch->faces=faces;ch->vid=source_vertex[c];ch->area3d=64;
            ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;
            ch->pose_x=common+(c==3?(obstructed?110:10000):100+10*c);ch->pose_y=common+200;
            if(test>=30 && c==3){ch->pose_x=common+130;ch->area3d=65;}
            if((c==1 || c==2) && test!=9 && test!=12){
                ch->pose_x=common+1000+cos(angle)*10*c;
                ch->pose_y=common+3000+sin(angle)*10*c;ch->pose_theta=angle;
            }
        }
        int nr=(test==2 || test==9 || test==15 || test==20 || test>=23)?3:2;
        for(int i=0;i<nr;i++){
            AsmRelation *r=relations+i;r->a=i;r->b=i+1;
            if(test==9 && i==2){r->a=0;r->b=2;}
            r->corr_first=i*N;r->corr_count=r->n_corr=N;r->continuity=ASM_CONT_SOURCE;
            if((test==4 && i==1) || (test==8 && !i) || ((test==2 || test==15) && i==2))r->flags=ASM_REL_WEAK;
            if(test==13 && !i){r->flags=ASM_REL_WEAK;r->continuity|=ASM_CONT_REQUIRED;}
            if(test>=19 && test<=22 && !i)r->flags=ASM_REL_WEAK;
            if(test==20 && i==2){r->a=0;r->b=2;r->flags=ASM_REL_WEAK|ASM_REL_PARITY;}
            if(test==21 && !i)r->continuity|=ASM_CONT_REQUIRED;
            if(test==22 && !i)r->flags|=ASM_REL_DROPPED;
            if(test>=23 && i==2){r->a=0;r->b=2;r->flags=ASM_REL_WEAK;
                if(test==24)r->flags|=ASM_REL_DROPPED;
                if(test==25)r->flags|=ASM_REL_CROSSWRAP;
                if(test==27)r->flags|=ASM_REL_CROSSWRAP;
            }
            if(test>=30 && i==2){r->a=0;r->b=3;r->flags=0;}
            for(int y=0;y<N;y++){
                AsmCorr *w=corr+i*N+y;w->va=y*N+N-1;w->vb=y*N;w->valid=3;
                w->gap_a[0]=w->gap_b[0]=(float)(test==9?(!i?7:i==2?12:2):2);
                if(test>=23 && i==2)w->gap_a[0]=w->gap_b[0]=12;
                if(test>=30 && i==2)w->gap_a[0]=w->gap_b[0]=22;
                w->trim_a=apr_test_trim(charts+r->a,w->va);w->trim_b=apr_test_trim(charts+r->b,w->vb);
            }
        }
        run.charts=charts;run.n_charts=4;run.rels=relations;run.n_rels=(size_t)nr;
        run.corr=corr;run.n_corr=(size_t)(nr*N);
        if(test>=19 && test<=22){
            float original_xyz[4][3*NV],original_uv[4][2*NV];int32_t original_faces[3*NF];
            AsmRelation original_relations[3];AsmCorr original_corr[3*N];
            memcpy(original_xyz,xyz,sizeof xyz);memcpy(original_uv,uv,sizeof uv);memcpy(original_faces,faces,sizeof faces);
            memcpy(original_relations,relations,sizeof relations);memcpy(original_corr,corr,sizeof corr);
            for(int c=1;c<=2;c++){
                double *placed=ARENA_ALLOC(arena,2*NV*sizeof *placed);
                for(int v=0;v<NV;v++){double p[2];AsmChart_point(charts+c,(size_t)v,p);placed[2*v]=-p[0];placed[2*v+1]=p[1];}
                charts[c].placed_uv=placed;charts[c].flags^=ASM_CHART_MIRROR;
            }
            AsmChart entry[4];memcpy(entry,charts,sizeof charts);AgpParity parity;
            int reframed=agp_component_parity(&run,0,1,&parity);
            int okay=reframed==(test==19) && !memcmp(original_xyz,xyz,sizeof xyz) && !memcmp(original_uv,uv,sizeof uv) &&
                !memcmp(original_faces,faces,sizeof faces) && !memcmp(original_relations,relations,sizeof relations) && !memcmp(original_corr,corr,sizeof corr);
            if(test==19)okay=okay && parity.represented==2 && !(charts[1].flags&ASM_CHART_MIRROR) && !(charts[2].flags&ASM_CHART_MIRROR) &&
                !memcmp(entry,charts,sizeof *charts) && !memcmp(entry+3,charts+3,sizeof *charts);
            else okay=okay && !memcmp(entry,charts,sizeof charts) &&
                !strcmp(parity.reason,test==20?"contradictory_component_parity":test==21?"parity_inside_protected_component":"parity_source_veto");
            fprintf(stderr,"  native protected component parity %d: %s, %s\n",test,parity.reason,okay?"ok":"FAIL");
            failures+=!okay;
            if(test!=19 || !reframed){Arena_dispose(&arena);continue;}
            relations[0].continuity|=ASM_CONT_REQUIRED;
        }
        double fixture_scale=obstructed?8:1;apr_test_scale(&run,fixture_scale);
        AsmField *f=AsmField_new(arena,&run);
        if(!f || AsmContacts_refit(f->contacts,f->uv)){failures++;Arena_dispose(&arena);continue;}
        if(test==4){
            AsmField *protected=AsmField_new_local(arena,&run,NULL,f);
            agp_protect_passing(protected,protected->uv);
            int okay=protected->seams[1].required && !f->seams[1].required;
            for(size_t k=0;k<protected->seams[1].count;k++)okay=okay && protected->witness[protected->seams[1].first+k].required;
            failures+=!okay;fprintf(stderr,"  native deferred component seam protection: %s\n",okay?"ok":"FAIL");
        }
        double before[8*NV];memcpy(before,f->uv,sizeof before);
        AsmChart old_charts[4];AsmRelation old_relations[3];AsmCorr old_corr[3*N];
        float old_xyz[4][3*NV],old_uv[4][2*NV];int32_t old_faces[3*NF];
        memcpy(old_charts,charts,sizeof charts);memcpy(old_relations,relations,sizeof relations);memcpy(old_corr,corr,sizeof corr);
        memcpy(old_xyz,xyz,sizeof xyz);memcpy(old_uv,uv,sizeof uv);memcpy(old_faces,faces,sizeof faces);
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.patch_faces=2*NF;opts.patch_field_faces=4*NF;
        uint8_t fixed_context[4]={1,0,0,0};
        if(test==30 || test==32)opts.patch_faces=3*NF;
        if(test==32)opts.fixed_charts=fixed_context;
        if(test==28){ves_mkdir("component_pair_selftest");opts.admission_trace_dir="component_pair_selftest/endpoints";}
        if(test==5)opts.patch_faces=2*NF-1;
        if(test==6)opts.patch_field_faces=3*NF-1;
        if(test==7)opts.deadline=ves_clock_sec()-1;
        if(test==10)AsmContacts_leaf_pair_budget(f->contacts,1);
        if(test>=15)opts.deadline=ves_clock_sec()+.2;
        if(test==17)opts.patch_field_faces=3*NF;
        if(test==18)opts.patch_bytes=1;
        AgpResult result;AgpPairStats pair={0};
        int kept=test>=26 && test<=28?agp_pair_attempt(&run,f,0,1,&opts,&result,&pair,NULL,0):
            agp_attempt_repair(f,0,test==11?3:1,&opts,&result,NULL,test>=29?2:test>=14,NULL);
        if(test==28)old_relations[0].continuity|=ASM_CONT_REQUIRED;
        int expected=test==0 || test==3 || test==4 || test==13 || test==14 || test==19 || (test>=23 && test<=25) || test==28 || test==30 || test==32;
        int okay=kept==expected && !memcmp(old_charts,charts,sizeof charts) &&
            !memcmp(old_relations,relations,sizeof relations) && !memcmp(old_corr,corr,sizeof corr) &&
            !memcmp(old_xyz,xyz,sizeof xyz) && !memcmp(old_uv,uv,sizeof uv) && !memcmp(old_faces,faces,sizeof faces);
        if(expected){
            AsmSeamMeasure join,internal;AsmField_seam(f,0,f->uv,&join);AsmField_seam(f,1,f->uv,&internal);
            okay=okay && result.charts==(size_t)(test==30?3:2) && result.faces==(size_t)(test==30?3*NF:2*NF) && join.pass && internal.pass &&
                !memcmp(before,f->uv,2*NV*sizeof(double)) && !memcmp(before+6*NV,f->uv+6*NV,2*NV*sizeof(double));
            for(int c=1;c<3;c++)for(int y=0;y<N;y++)for(int x=0;x<N;x++){
                size_t v=(size_t)(c*NV+y*N+x);double tolerance=test==3?1e-6:1e-9;
                okay=okay && fabs(f->uv[2*v]-(common+100+10*c+x))<tolerance && fabs(f->uv[2*v+1]-(common+200+y))<tolerance;
            }
        }else okay=okay && !memcmp(before,f->uv,sizeof before);
        const char *reason=test==1?"external_contact_regression":test==2?"local_contact_regression":
            test==5?"moving_resource_cap":test==6?"halo_resource_cap":test==7?"deadline":
            test==8?"unusable_required_seam":test==9?"same_passing_component":test==10?"external_walk_incomplete":
            test==11?"moving_component_not_incident":test==12?"already_passing":"kept";
        okay=okay && (test>=15 || !strcmp(result.reason,reason));
        if(test>=16 && test<=17)okay=okay && result.halo_charts==1;
        if(test==17)okay=okay && !strcmp(result.reason,"collision_halo_failed");
        if(test==18)okay=okay && !strcmp(result.reason,"workspace_memory_budget") &&
            result.workspace_estimate>result.workspace_budget && result.workspace_budget==1;
        if(test>=23)okay=okay && result.fit_rows==2*N;
        if(test>=26 && test<=28)okay=okay && pair.candidates==(size_t)(test==27?1:2) &&
            pair.rigid==(size_t)(test==26?2:1) && !pair.repairs && pair.kept==expected;
        if(test==28){
            FILE *fp=fopen("component_pair_selftest/endpoints/rigid_0/candidate_contacts.csv","rb");
            char header[128]={0};okay=okay && fp!=NULL;
            if(fp){okay=okay && fgets(header,sizeof header,fp)!=NULL && strstr(header,"candidate_area")!=NULL;fclose(fp);}
        }
        if(test>=30){
            okay=okay && result.context_charts==(size_t)(test==30?1:0);
            if(test==31)okay=okay && !strcmp(result.reason,"joint_context_failed");
            AsmSeamMeasure outer;AsmField_seam(f,2,f->uv,&outer);okay=okay && outer.pass;
        }
        fprintf(stderr,"  native passing-component pose %d: %s (%zu charts, rms %.9g -> %.9g), %s\n",
            test,result.reason,result.charts,result.initial_rms,result.final_rms,okay?"ok":"FAIL");
        failures+=!okay;Arena_dispose(&arena);
    }
    return failures;
}
