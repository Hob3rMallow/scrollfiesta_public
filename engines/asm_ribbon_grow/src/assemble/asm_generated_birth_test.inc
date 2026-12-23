/* Exercise the real birth/fine-fill path with a CT-backed ring. Independent
 * groups share immutable source storage, never proposal or reader state. */
static int agj_birth_test_proposals(AlfOut *out,size_t n,const float *xyz,const double *uv)
{
    const int32_t faces[]={0,1,2,0,2,3};
    for(size_t p=0;p<n;p++){
        if(p%6==2 || p%6==5)continue;
        AlfOut *o=out+p;if(alf_reserve(o,4,2))return -1;
        o->nv=4;o->nf=2;
        memcpy(o->xyz,xyz,12*sizeof(float));memcpy(o->faces,faces,sizeof faces);
        for(size_t v=0;v<4;v++){
            o->uv[2*v]=uv[2*v]+(p%6==0?30:0);o->uv[2*v+1]=uv[2*v+1];o->chart[v]=(int32_t)p;
        }
    }
    return 0;
}

static int agj_birth_test_equal(const AlfOut *a,const AlfOut *b)
{
    return a->nv==b->nv && a->nf==b->nf &&
        (!a->nv || (!memcmp(a->xyz,b->xyz,3*a->nv*sizeof(float)) &&
                    !memcmp(a->uv,b->uv,2*a->nv*sizeof(double)) &&
                    !memcmp(a->chart,b->chart,a->nv*sizeof(int32_t)))) &&
        (!a->nf || !memcmp(a->faces,b->faces,3*a->nf*sizeof(int32_t)));
}

/* A cut on chart 2 becomes a cut on compact chart 0. A broken alias on an
 * unrelated chart is outside this transaction, one on chart 2 must refuse it. */
static int agj_birth_cut_view_selftest(void)
{
    float xyz[]={0,0,0,12,0,0,12,12,0,0,12,0,0,0,0,12,12,0};
    float local[]={0,0,12,0,12,12,1,11,1,-1,13,11};
    double uv[12],far_uv[]={32,0,44,0,44,12};
    for(int v=0;v<12;v++)uv[v]=local[v];
    int32_t faces[]={0,1,2,4,5,3},vid[]={0,1,2,3,0,2};
    AsmChart charts[3]={{0}},*ch=charts+2;
    ch->id=2;ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;ch->parent=-1;
    ch->nv=6;ch->nf=2;ch->faces=faces;ch->vid=vid;ch->xyz=xyz;ch->uv=local;ch->placed_uv=uv;
    AsmRelation rel[2]={{0}};AsmCorr corr[2]={{0}};
    rel[0].continuity=rel[1].continuity=ASM_CONT_SOURCE|ASM_CONT_CUT|ASM_CONT_REQUIRED|ASM_CONT_INTRACHART_CUT;
    rel[1].a=rel[1].b=2;rel[1].n_corr=rel[1].corr_count=2;
    for(int k=0;k<2;k++){corr[k].va=k?2:0;corr[k].vb=k?5:4;corr[k].valid=3;
        corr[k].trim_a.valid=corr[k].trim_b.valid=1;corr[k].trim_b.face=1;}
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;run.charts=charts;run.n_charts=3;
    run.rels=rel;run.n_rels=2;run.corr=corr;run.n_corr=2;
    size_t id=2,*start=NULL,*list=NULL;int bad=agj_cut_index_build(&run,&start,&list);
    AgjCutIndex cuts={start,list};AlfOut birth={xyz,far_uv,faces,NULL,3,1,3,1};
    for(int broken=0;!bad && broken<2;broken++){
        if(broken)vid[4]=3;
        AgjContactStats full,compact;size_t a,b;
        int before=agj_birth_check(arena,&run,&id,1,&birth,&full,&a,NULL);
        int after=agj_birth_check(arena,&run,&id,1,&birth,&compact,&b,&cuts);
        bad=before!=(broken?-1:0) || after!=before || a!=b ||
            full.before!=compact.before || full.after!=compact.after || full.area_before!=compact.area_before ||
            full.area_after!=compact.area_after || full.new_pairs!=compact.new_pairs || full.worsened!=compact.worsened;
    }
    free(start);free(list);Arena_dispose(&arena);
    fprintf(stderr,"  generated birth local cut aliases and refusal: %s\n",bad?"FAIL":"ok");
    return bad!=0;
}

static int agj_birth_groups_selftest(void)
{
    enum{N=24};int fails=agj_birth_cut_view_selftest();char dir[512],root[700];
    if(ves_selftest_dir(dir,sizeof dir,"agj_birth_groups"))return 1;
    Arena_T arena=Arena_new();ZarrU8 ct={0};ApgHash hash={0};
    uint8_t *vol=malloc((size_t)128*128*128);
    AsmChart charts[N]={0},saved[N];AlfOut serial[N]={0},parallel[N]={0};
    size_t members[N],first[N],count[N];uint8_t incomplete[N],active[N];
    double uv[]={0,0,20,0,20,20,0,20,8,8,12,8,12,12,8,12};float xyz[24],local[16];
    int32_t faces[]={0,1,5,0,5,4,1,2,6,1,6,5,2,3,7,2,7,6,3,0,4,3,4,7};
    AsmRun run={0};run.arena=arena;run.charts=charts;run.n_charts=N;
    ApgEvidence ev={0};ev.ct=&ct;
    if(!vol){fails++;goto done;}
    for(int z=0;z<128;z++){
        uint8_t value=(uint8_t)lrint(60+80*exp(-(double)(z-40)*(z-40)/(2*1.5*1.5)));
        memset(vol+(size_t)z*128*128,value,128*128);
    }
    snprintf(root,sizeof root,"%s/ct.zarr",dir);
    if(apg_test_zarr(root,vol) || ZarrU8_open(&ct,root) || apg_hash_init(&hash,1,ASM_GROW_HASH_CELL)){
        fails++;goto done;
    }
    for(int v=0;v<8;v++){
        xyz[3*v]=40;xyz[3*v+1]=(float)(30+uv[2*v+1]);xyz[3*v+2]=(float)(30+uv[2*v]);
        local[2*v]=(float)uv[2*v];local[2*v+1]=(float)uv[2*v+1];
    }
    for(size_t p=0;p<N;p++){
        AsmChart *ch=charts+p;ch->id=(int32_t)p;ch->parent=-1;ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;
        ch->nv=8;ch->nf=8;ch->xyz=xyz;ch->uv=local;ch->placed_uv=uv;ch->faces=faces;
        members[p]=p;first[p]=p;count[p]=p%6!=4;active[p]=(uint8_t)(p%6!=3);incomplete[p]=(uint8_t)(p%6==2);
    }
    memcpy(saved,charts,sizeof charts);
    if(agj_birth_test_proposals(serial,N,xyz,uv)){fails++;goto done;}
    for(size_t p=0;p<N;p++)if(p%6<3){
        if(agj_birth_fine_fallback(arena,&run,members+p,1,(int32_t)p,&ev,&hash,serial+p,incomplete[p],NULL)){
            fails++;goto done;
        }
        alf_arena_renew(&arena);run.arena=arena;
        /* Both the rejected coarse membrane and an incomplete empty proposal
         * must actually produce fine faces, rather than vacuously matching. */
        if(!serial[p].nf || (p%6==0 && serial[p].nf!=2)){fails++;goto done;}
    }
    for(int pass=0;pass<2;pass++){
        if(agj_birth_test_proposals(parallel,N,xyz,uv)){fails++;goto done;}
        size_t loads=ct.loads,hits=ct.hits,misses=ct.misses;AsmProgress progress;
        int threads=1;
#ifdef _OPENMP
        int previous=omp_get_max_threads();
        omp_set_num_threads(pass?previous:1);threads=alf_threads();
#endif
        AsmProgress_begin(&progress,"birth groups selftest",N/2);
        int rc=agj_birth_groups(&run,N,members,first,count,&ev,&hash,parallel,incomplete,active,&progress);
        AsmProgress_end(&progress);
#ifdef _OPENMP
        omp_set_num_threads(previous);
#endif
        int bad=rc || progress.done!=N/2 || memcmp(charts,saved,sizeof charts) ||
                ct.loads!=loads || ct.hits!=hits || ct.misses!=misses;
        ZarrU8CacheStats cache;ZarrU8_cache_stats(&ct,&cache);bad|=cache.handles!=1;
        for(size_t p=0;p<N;p++)bad|=!agj_birth_test_equal(serial+p,parallel+p);
        fprintf(stderr,"  generated birth groups: %d threads, exact serial output, CT clone lifetime, skips and progress: %s\n",
                threads,bad?"FAIL":"ok");
        fails+=bad;
        if(pass){
            /* Every eligible contact transaction fails before changing its
             * proposal. Failure must survive reduction and count no success. */
            for(size_t p=0;p<N;p++)members[p]=N;
            AsmProgress_begin(&progress,"birth groups failure selftest",N/2);
            bad=agj_birth_groups(&run,N,members,first,count,NULL,&hash,parallel,incomplete,NULL,&progress)!=-1;
            bad|=progress.done!=0;
            for(size_t p=0;p<N;p++)bad|=!agj_birth_test_equal(serial+p,parallel+p);
            fprintf(stderr,"  generated birth groups: worker failure propagated, proposals retained: %s\n",bad?"FAIL":"ok");
            fails+=bad;
        }
        for(size_t p=0;p<N;p++)agj_birth_out_free(parallel+p);
    }
done:
    for(size_t p=0;p<N;p++){agj_birth_out_free(serial+p);agj_birth_out_free(parallel+p);}
    free(vol);ZarrU8_close(&ct);apg_hash_free(&hash);Arena_dispose(&arena);
    if(!fails)(void)ves_selftest_clean(dir);
    return fails;
}
