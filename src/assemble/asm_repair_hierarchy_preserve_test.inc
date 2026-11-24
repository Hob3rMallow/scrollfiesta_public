static int ahb_preserve_roots_selftest(void)
{
    int failures=0;
    {
        AsmRelation r={0};r.a=0;r.b=1;r.flags=ASM_REL_TORN;r.continuity=ASM_CONT_SOURCE;r.corr_count=2;
        int bad=!ahb_rejoinable_torn_source(&r);
        r.flags|=ASM_REL_CONTACT;bad|=ahb_rejoinable_torn_source(&r);r.flags&=~(uint32_t)ASM_REL_CONTACT;
        r.continuity|=ASM_CONT_CUT;bad|=ahb_rejoinable_torn_source(&r);r.continuity&=~(uint32_t)ASM_CONT_CUT;
        r.continuity|=ASM_CONT_INTRACHART_CUT;bad|=ahb_rejoinable_torn_source(&r);r.continuity&=~(uint32_t)ASM_CONT_INTRACHART_CUT;
        r.corr_count=0;bad|=ahb_rejoinable_torn_source(&r);
        failures+=bad;fprintf(stderr,"  torn source proposal guards (contact, original cut, missing evidence): %s\n",bad?"FAIL":"ok");
    }
    for(int torn=0;torn<2;torn++)for(int fused=0;fused<2;fused++){
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState original={0},state={0};
        int bad=arl_fixture(arena,&run)!=0;size_t before=0,after=0;
        if(!bad){
            for(size_t c=0;c<run.n_charts;c++){run.charts[c].placed=0;run.charts[c].placement_state=ASM_PLACE_NONE;}
            for(size_t i=0;i<run.n_rels;i++)if(run.rels[i].b==run.rels[i].a+3){
                if(torn && (i&1))run.rels[i].continuity|=ASM_CONT_REQUIRED;
                else run.rels[i].continuity&=~(uint32_t)ASM_CONT_REQUIRED;
                run.rels[i].flags|=torn?ASM_REL_TORN:ASM_REL_CROSSWRAP;
            }
            bad=ahb_init(&original,&run,arena)!=0;
            ahb_test_tune(&original,3);
            if(!bad)bad=ahb_test_leaves(&original,scratch)!=0 || ahb_reduce(&original,ves_clock_sec()+30)!=0;
            bad|=original.roots!=3;
        }
        if(!bad){
            bad=ahb_init(&state,&run,arena)!=0;state.preserve_roots=1;state.connection_metric_ratio=ASM_CONNECTION_METRIC_RATIO;ahb_test_tune(&state,3);
            for(size_t c=0;c<run.n_charts;c++){
                state.incumbent[c]=(uint8_t)AsmChart_registered(run.charts+c);
                double *uv=ARENA_ALLOC(arena,2*run.charts[c].nv*sizeof *uv);
                for(size_t v=0;v<run.charts[c].nv;v++)AsmChart_point(run.charts+c,v,uv+2*v);
                ahb_leaf_register(&state,c,uv);
            }
            bad|=ahb_seed_incumbent_roots(&state,scratch)!=0;before=state.roots;
            bad|=before!=3 || state.owner[0]!=state.owner[1] || state.owner[1]!=state.owner[2] || state.owner[0]==state.owner[3];
            AhbState restored={0};
            bad|=ahb_save(&state)!=0 || ahb_init(&restored,&run,arena)!=0 || ahb_load(&restored)!=1;
            bad|=!restored.preserve_roots || restored.connection_metric_ratio!=ASM_CONNECTION_METRIC_RATIO;
            if(!bad)for(size_t c=0;c<run.n_charts;c++)bad|=restored.owner[c]!=state.owner[c] || !restored.incumbent[c];
        }
        if(!bad){
            /* A correction that claims success while moving an interior chart
             * away from its old neighbors must fail the independent seam audit. */
            AhbPlan p={0};p.x=p.anchor=state.owner[0];p.y=p.core=state.owner[3];p.status=1;
            AhbFix f={0};f.computed=1;f.out.best.complete=1;f.out.best.components=1;
            size_t charts[6]={0,1,2,3,4,5};double *uv[6]={0};f.U.chart=charts;f.U.charts=6;f.uv=uv;
            uv[1]=ARENA_ALLOC(arena,2*run.charts[1].nv*sizeof **uv);
            memcpy(uv[1],run.charts[1].placed_uv,2*run.charts[1].nv*sizeof **uv);
            for(size_t v=0;v<run.charts[1].nv;v++)uv[1][2*v]+=20;
            AhbPublish pub=ahb_publish_scratch(arena,run.n_charts);size_t *lock=NULL,locks=0;
            bad|=ahb_preserve_proposal(&state,&p,&f,&pub,&lock,&locks)!=0;
            uv[1]=NULL;f.out.best.removed=1;
            bad|=ahb_preserve_proposal(&state,&p,&f,&pub,&lock,&locks)!=0;
            Arena_dispose(&pub.scratch);
        }
        if(!bad){
            AsmRelation *base=ARENA_ALLOC(arena,run.n_rels*sizeof *base);memcpy(base,run.rels,run.n_rels*sizeof *base);
            state.winding=ahb_test_winding(arena,&run,0,3,fused?0:(float)(2*3.141592653589793));
            size_t sole=0;ahb_join_proposals(&state,&sole,1,0);state.no_eject=1;ahb_index(&state);
            if(torn)for(size_t i=0;i<run.n_rels;i++)if(base[i].flags&ASM_REL_TORN)
                bad|=!(state.join_marked[i]&AHB_JOIN_TORN) || (run.rels[i].flags&ASM_REL_TORN) ||
                     !AsmField_relation_required(run.rels+i);
            double old_eject=ahb_join_eject_fraction;ahb_join_eject_fraction=0;
            bad|=ahb_reduce(&state,ves_clock_sec()+30)!=0;ahb_join_eject_fraction=old_eject;after=state.roots;
            bad|=state.ejected!=0 || (fused?after<2:after!=1) || ahb_test_certified(&state,scratch)!=0;
            for(size_t c=0;c<9;c+=3)bad|=state.owner[c]!=state.owner[c+1] || state.owner[c]!=state.owner[c+2];
            ahb_release_join_proposals(&state,&run);
            if(torn)for(size_t i=0;i<run.n_rels;i++)if(base[i].flags&ASM_REL_TORN){
                if(state.join_marked[i])bad|=!(run.rels[i].flags&ASM_REL_TORN) ||
                    ((run.rels[i].continuity^base[i].continuity)&ASM_CONT_REQUIRED);
                else bad|=(run.rels[i].flags&ASM_REL_TORN) || !AsmField_relation_required(run.rels+i);
            }
            AhbFinish finish={0};uint8_t mirror[9]={0};
            bad|=ahb_select(scratch,&run,base,10000,mirror,state.incumbent,state.owner,1,&finish)!=0;
            bad|=finish.torn_seams!=0 || finish.kept_charts!=9;
            if(!fused)for(size_t i=0;i<run.n_rels;i++)bad|=state.join_marked && state.join_marked[i];
            /* Saving after joins preserves accepted links, releases deferred
             * proposals, and restores the policy without environment flags. */
            bad|=ahb_save(&state)!=0;
            for(size_t i=0;i<run.n_rels;i++)if(state.join_marked && state.join_marked[i])
                bad|=AsmField_relation_required(run.rels+i);
            AhbState resumed={0};
            bad|=ahb_init(&resumed,&run,arena)!=0 || ahb_load(&resumed)!=1;
            bad|=!resumed.preserve_roots || resumed.connection_metric_ratio!=ASM_CONNECTION_METRIC_RATIO;
            if(!bad)bad=ahb_test_certified(&resumed,scratch)!=0;
        }
        failures+=bad;
        fprintf(stderr,"  preserve connected incumbent roots, %s %s: %zu -> %zu, broken interior seam and ejection refused: %s\n",
                torn?"recorded tear":"cross-wrap",fused?"physical fusion veto":"source recovery",before,after,bad?"FAIL":"ok");
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    return failures;
}
