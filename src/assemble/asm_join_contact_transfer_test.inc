static int agj_selftest_contact_transfer(void)
{
    int failures=0;
    for(int test=0;test<7;test++){
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
        float xyz[24]={0,0,0,20,0,0,20,20,0,0,20,0, 0,0,10,20,0,10,20,20,10,0,20,10};
        double uv[16]={0,0,20,0,20,20,0,20, 0,0,20,0,20,20,0,20},saved[16];
        float local[8]={0,0,20,0,20,20,0,20};
        int32_t f[6]={0,1,2,0,2,3};AsmChart chart[2]={{0}};
        for(int k=0;k<2;k++){
            chart[k].id=k;chart[k].nv=4;chart[k].nf=2;chart[k].xyz=xyz+12*k;
            chart[k].faces=f;chart[k].uv=local;chart[k].placed_uv=uv+8*k;chart[k].placed=1;chart[k].placement_state=ASM_PLACE_ROOT;
        }
        if(test==4 || test==5)for(int v=4;v<8;v++)uv[2*v]+=14;
        memcpy(saved,uv,sizeof saved);run.charts=chart;run.n_charts=2;
        size_t a=0,b=1,both[2]={0,1};AgjContactTransfer contact;AgjContactStats stats;
        int same=test>=4;
        int bad=agj_contact_new(arena,&run,same?both:&a,same?2:1,same?NULL:&b,same?0:1,&contact);
        if(!bad){
            if(test==1 || test==2 || test==3){
                double shift=test==1?30:test==2?17:15;
                for(int v=4;v<8;v++)contact.trial[2*v]+=shift;
            }else if(test==4){
                for(int v=0;v<8;v++){contact.trial[2*v]+=75000;contact.trial[2*v+1]-=55000;}
            }else if(test==5)for(int v=4;v<8;v++)contact.trial[2*v]-=1;
            else if(test==6)contact.trial[0]=NAN;
            int refused=agj_contact_check(&contact,&stats);
            int expected=test==0 || test==3 || test==5 || test==6;
            bad=refused!=expected || memcmp(uv,saved,sizeof uv)!=0;
            if(test==0 || test==3)bad|=!stats.new_pairs;
            if(test==5)bad|=!(stats.new_pairs || stats.worsened);
            if(test==6)bad|=!stats.invalid;
            if(test==3){
                /* The old source metric/orientation gate admits this exact
                 * rigid overlap. The material predicate must still refuse. */
                AgjFineStats old={0};
                bad|=agj_fine_check(chart+1,contact.trial+8,0,&old)!=0;
            }
        }
        fprintf(stderr,"  fine contact transaction %d: %s\n",test,bad?"FAIL":"ok");
        failures+=bad!=0;Arena_dispose(&arena);
    }
    {
        /* A canonical intra-chart cut is not a new material boundary. Its
         * current overlap is ledgered, unchanged UV passes, invalid alias
         * evidence fails. A raw split-mesh test would incorrectly say clear. */
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
        float xyz[]={0,0,0,12,0,0,12,12,0,0,12,0,0,0,0,12,12,0};
        float local[]={0,0,12,0,12,12,1,11,1,-1,13,11};
        double uv[12];for(int k=0;k<12;k++)uv[k]=local[k];
        int32_t faces[]={0,1,2,4,5,3},vid[]={0,1,2,3,0,2};
        AsmChart ch={0};ch.id=0;ch.parent=-1;ch.nv=6;ch.nf=2;ch.xyz=xyz;ch.uv=local;ch.placed_uv=uv;
        ch.vid=vid;ch.faces=faces;ch.placed=1;ch.placement_state=ASM_PLACE_ROOT;
        AsmRelation relation={0};relation.flags=ASM_REL_WEAK;relation.corr_count=relation.n_corr=2;
        relation.continuity=ASM_CONT_SOURCE|ASM_CONT_CUT|ASM_CONT_REQUIRED|ASM_CONT_INTRACHART_CUT;
        AsmCorr corr[2]={{0}};
        for(int k=0;k<2;k++){corr[k].va=k?2:0;corr[k].vb=k?5:4;corr[k].valid=3;
            corr[k].trim_a.valid=corr[k].trim_b.valid=1;corr[k].trim_b.face=1;}
        run.charts=&ch;run.n_charts=1;run.rels=&relation;run.n_rels=1;run.corr=corr;run.n_corr=2;
        size_t id=0;AgjContactTransfer contact;AgjContactStats stats;
        int bad=agj_contact_new(arena,&run,&id,1,NULL,0,&contact);
        if(!bad)bad=contact.baseline.pairs!=1 || agj_contact_check(&contact,&stats)!=0;
        vid[4]=3;AgjContactTransfer invalid;
        bad|=agj_contact_new(arena,&run,&id,1,NULL,0,&invalid)==0;
        fprintf(stderr,"  fine contact canonical-cut boundary and invalid evidence: %s\n",bad?"FAIL":"ok");
        failures+=bad!=0;Arena_dispose(&arena);
    }
    fprintf(stderr,"  Fine material contact transactions: %d failures\n",failures);
    return failures;
}
