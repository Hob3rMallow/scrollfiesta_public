/* Two private owners cut opposite ends of one optional source observation.
 * Publication and real worker-file import must keep both remaps, even after
 * the proposal arenas disappear. No source geometry is synthesized in Python. */
static int agr_delta_cut_control(void)
{
    enum {N=8}; Arena_T arena=Arena_new(),retained=Arena_new(); int okay=1;
    AsmRun source={0}; source.arena=arena; source.n_charts=2;
    source.charts=ARENA_CALLOC(arena,2,sizeof(AsmChart));
    for(int c=0;c<2;c++) {
        AsmChart *ch=source.charts+c; ch->id=c; ch->cube=c; ch->parent=-1; ch->nv=N+1; ch->nf=N; ch->area3d=16;
        ch->xyz=ARENA_CALLOC(arena,3*(N+1),sizeof(float)); ch->uv=ARENA_CALLOC(arena,2*(N+1),sizeof(float));
        ch->vid=ARENA_ALLOC(arena,(N+1)*sizeof(int32_t)); ch->faces=ARENA_ALLOC(arena,3*N*sizeof(int32_t));
        ch->xyz[2]=1;
        for(int v=0;v<=N;v++) ch->vid[v]=v;
        for(int k=0;k<N;k++) {
            double angle=2*acos(-1.)*k/N;
            /* A unique nearest boundary makes the source witness explicit,
             * independent of floating-point ties between radial edges. */
            double radius=k?.25:.1;
            ch->xyz[3*(k+1)]=ch->uv[2*(k+1)]=(float)(radius*cos(angle));
            ch->xyz[3*(k+1)+1]=ch->uv[2*(k+1)+1]=(float)(radius*sin(angle));
            ch->faces[3*k]=0; ch->faces[3*k+1]=k+1; ch->faces[3*k+2]=(k+1)%N+1;
        }
        for(int v=0;v<=N;v++) ch->xyz[3*v]+=20*c;
    }
    AsmRelation relation={0}; relation.b=1; relation.flags=ASM_REL_WEAK; relation.corr_count=1; relation.n_corr=1;
    AsmCorr observation={0}; observation.va=observation.vb=1; observation.valid=3;
    observation.trim_a.valid=observation.trim_b.valid=1; observation.trim_a.face=observation.trim_b.face=N-1;
    source.rels=&relation; source.n_rels=1; source.corr=&observation; source.n_corr=1;
    AgpPlan plan={0}; okay=!agp_plan(&source,1,2,&plan);
    AsmChart placed[2],received[2]; memcpy(placed,source.charts,sizeof placed); memcpy(received,source.charts,sizeof received);
    uint32_t continuity[1]={0},after[1]={0}; AgrResult result[2]={{0}},got[2]={{0}};
    for(int c=0;c<2 && okay;c++) {
        Arena_T temporary=Arena_new(); AsmRun trial=source; trial.arena=temporary;
        trial.charts=api_copy(temporary,source.charts,2*sizeof(AsmChart));
        trial.charts[c].placed=1; trial.charts[c].placement_state=ASM_PLACE_ROOT;
        uint8_t core[2]={0}; core[c]=1; const char *reason=NULL;
        AsmRepairOpts opts; AsmRepair_defaults(&opts); opts.compact=1; opts.deadline=ves_clock_sec()+3;
        size_t k=plan.index[plan.group[c]]; result[k].root=plan.group[c]; result[k].area=16; result[k].seeds=1;
        okay=apa_intrinsic(&trial,core,NULL,&opts,&reason,NULL) &&
            !agr_publish(&source,&trial,plan.group,plan.group[c],retained,placed,continuity,result+k);
        if(okay) okay=result[k].delta && result[k].delta->cuts==1 && result[k].delta->remaps==1;
        if(!okay) fprintf(stderr,"  region delta private owner %d: %s\n",c,reason?reason:"publish failed");
        Arena_dispose(&temporary);
    }
    AsmRun merged;
    if(okay) okay=agr_merge(&source,arena,placed,continuity,plan.group,result,plan.count,NULL,&merged) &&
        merged.n_rels==3 && merged.n_corr==5 && merged.corr[0].va==9 && merged.corr[0].vb==9 &&
        observation.va==1 && observation.vb==1 && !AsmChart_registered(source.charts);
    if(okay) for(int c=0;c<2;c++) okay=okay && apr_cut_preserved(arena,source.charts+c,&merged,c);
    char path[256],hash[65]={0}; memset(hash,'d',64); snprintf(path,sizeof path,"asm_region_delta_%d.uvbin",ves_getpid());
    for(int worker=0;worker<2 && okay;worker++) {
        AsmChart owned[2]; memcpy(owned,source.charts,sizeof owned); size_t owner=SIZE_MAX;
        for(size_t c=0;c<2;c++) if(plan.owner[plan.index[plan.group[c]]]==worker) { owned[c]=placed[c]; owner=c; }
        if(owner==SIZE_MAX) {okay=0;break;}
        size_t k=plan.index[plan.group[owner]]; AgrDelta *d=result[k].delta;
        AsmChart before[2]; memcpy(before,received,sizeof before); AgrResult before_result[2]; memcpy(before_result,got,sizeof got);
        for(int damage=0;damage<4 && okay;damage++) {
            float xyz=owned[owner].xyz[3*source.charts[owner].nv];
            uint32_t flags=d->rels[0].continuity; int32_t vertex=d->map[0].vertex,chart=d->rels[0].a;
            if(damage==0) owned[owner].xyz[3*source.charts[owner].nv]+=.01f;
            if(damage==1) d->rels[0].continuity&=~ASM_CONT_INTRACHART_CUT;
            if(damage==2) d->map[0].vertex=1;
            if(damage==3) d->rels[0].a=d->rels[0].b=1-chart;
            int wrote=agp_write(path,&source,&plan,worker,hash,owned,continuity,result);
            owned[owner].xyz[3*source.charts[owner].nv]=xyz; d->rels[0].continuity=flags;
            d->map[0].vertex=vertex; d->rels[0].a=d->rels[0].b=chart;
            okay=!wrote && agp_read(path,&source,&plan,worker,hash,received,after,got)!=0 &&
                !memcmp(before,received,sizeof before) && !memcmp(before_result,got,sizeof got) && !after[0];
            if(!okay) fprintf(stderr,"  region delta import damage %d owner %d was not atomic\n",damage,worker);
        }
        if(okay) okay=!agp_write(path,&source,&plan,worker,hash,owned,continuity,result) &&
            !agp_read(path,&source,&plan,worker,hash,received,after,got);
    }
    remove(path);
    if(okay) {
        Arena_dispose(&retained);
        okay=agr_merge(&source,arena,received,after,plan.group,got,plan.count,NULL,&merged) &&
            merged.n_rels==3 && merged.corr[0].va==9 && merged.corr[0].vb==9;
        for(int c=0;c<2 && okay;c++) okay=apr_cut_preserved(arena,source.charts+c,&merged,c);
        /* A later regional continuation must reconstruct its earlier cut
         * obligations from the original immutable graph. */
        if(okay) {
            size_t k=plan.index[plan.group[0]]; AsmChart one[2]; memcpy(one,source.charts,sizeof one); one[0]=received[0];
            okay=agr_merge(&source,arena,one,after,plan.group,got+k,1,NULL,&merged) &&
                merged.n_rels==2 && merged.corr[0].va==9 && merged.corr[0].vb==1 &&
                apr_cut_preserved(arena,source.charts,&merged,0);
        }
    }
    fprintf(stderr,"  native regional cut ownership, opposite endpoint merge and atomic worker import: %s\n",okay?"ok":"FAIL");
    if(retained) Arena_dispose(&retained); Arena_dispose(&arena); return !okay;
}

static int agr_delta_intrinsic_control(void)
{
    Arena_T arena=Arena_new(),temporary=Arena_new(),retained=Arena_new(); AsmRun source={0}; source.arena=arena;
    float xyz[]={0,0,0,8,0,0,8,8,0,0,8,0},old_uv[]={0,0,16,0,16,16,0,16},uv[]={0,0,8,0,8,8,0,8};
    int32_t faces[]={0,1,2,0,2,3}; AsmChart chart={0}; chart.parent=-1; chart.nv=4; chart.nf=2;
    chart.area3d=64; chart.xyz=xyz; chart.uv=old_uv; chart.faces=faces; source.charts=&chart; source.n_charts=1;
    AgpPlan plan={0}; int okay=!agp_plan(&source,1,1,&plan);
    AsmRun trial=source; trial.arena=temporary; trial.charts=api_copy(temporary,&chart,sizeof chart);
    trial.charts->uv=api_copy(temporary,uv,sizeof uv); trial.charts->placed=1; trial.charts->placement_state=ASM_PLACE_ROOT;
    AgrResult result={0},got={0}; result.root=0; result.seeds=1; result.area=64;
    AsmChart placed=chart,received=chart;
    okay=okay && !agr_publish(&source,&trial,plan.group,0,retained,&placed,NULL,&result) &&
        placed.uv!=trial.charts->uv && !result.delta && !memcmp(placed.uv,uv,sizeof uv);
    Arena_dispose(&temporary);
    char path[256],hash[65]={0}; memset(hash,'i',64); snprintf(path,sizeof path,"asm_region_intrinsic_%d.uvbin",ves_getpid());
    if(okay) okay=!agp_write(path,&source,&plan,0,hash,&placed,NULL,&result) &&
        !agp_read(path,&source,&plan,0,hash,&received,NULL,&got) &&
        received.uv!=placed.uv && !memcmp(received.uv,uv,sizeof uv) && received.xyz==xyz &&
        received.faces==faces && chart.uv==old_uv && !AsmChart_registered(&chart);
    remove(path); Arena_dispose(&retained);
    if(okay) { AsmRun after=source; after.charts=&received; AsmField *field=AsmField_new(arena,&after);
        okay=field && apa_chart_metric(field,0); }
    fprintf(stderr,"  native recovered intrinsic map survives regional and process ownership: %s\n",okay?"ok":"FAIL");
    Arena_dispose(&arena); return !okay;
}

static int agr_delta_selftest(void)
{ return agr_delta_cut_control()+agr_delta_intrinsic_control(); }
