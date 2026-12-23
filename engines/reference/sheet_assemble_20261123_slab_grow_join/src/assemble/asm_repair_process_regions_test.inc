static int agp_executable(char *path,size_t size)
{
#ifdef _WIN32
    DWORD n=GetModuleFileNameA(NULL,path,(DWORD)size);return n>0 && (size_t)n<size?0:-1;
#else
    ssize_t n=readlink("/proc/self/exe",path,size-1);if(n<=0 || (size_t)n>=size-1)return -1;path[n]=0;return 0;
#endif
}

/* Round-trip actual solved coordinates, including the deformation fixtures.
 * Refused transports must not modify any previously accepted output owner. */
static int agp_transfer_control(const AsmRun *solved,const char *dir)
{
    Arena_T arena=Arena_new();AsmRun source=*solved;source.arena=arena;int failures=0;
    source.charts=ARENA_ALLOC(arena,source.n_charts*sizeof *source.charts);
    memcpy(source.charts,solved->charts,source.n_charts*sizeof *source.charts);apf_clear_placement(&source);
    AgpPlan plan={0};if(agp_plan(&source,1,2,&plan)){Arena_dispose(&arena);return 1;}
    AsmChart *placed=ARENA_ALLOC(arena,source.n_charts*sizeof *placed),*received=ARENA_ALLOC(arena,source.n_charts*sizeof *received);
    memcpy(received,source.charts,source.n_charts*sizeof *received);
    uint32_t *continuity=ARENA_ALLOC(arena,source.n_rels*sizeof *continuity),*after=ARENA_ALLOC(arena,source.n_rels*sizeof *after);
    for(size_t i=0;i<source.n_rels;i++)after[i]=continuity[i]=source.rels[i].continuity;
    AgrResult *result=ARENA_CALLOC(arena,plan.count,sizeof *result),*got=ARENA_CALLOC(arena,plan.count,sizeof *got);
    char hash[65]={0},bad_hash[65]={0},path[1024];memset(hash,'a',64);memset(bad_hash,'b',64);
    for(size_t k=0;k<plan.count;k++){
        AgrResult *r=result+k;r->root=plan.order[k].root;r->area=plan.order[k].area;r->seeds=1;
        for(int d=0;d<2;d++){r->lo[d]=DBL_MAX;r->hi[d]=-DBL_MAX;}
        for(size_t c=0;c<source.n_charts;c++)if(plan.group[c]==r->root && AsmChart_registered(solved->charts+c)){
            const AsmChart *ch=solved->charts+c;r->charts++;r->represented_area+=ch->area3d;
            for(size_t v=0;v<ch->nv;v++){double uv[2];AsmChart_point(ch,v,uv);for(int d=0;d<2;d++){r->lo[d]=fmin(r->lo[d],uv[d]);r->hi[d]=fmax(r->hi[d],uv[d]);}}
        }
        if(!r->charts){r->status=3;r->seeds=0;}
    }
    for(int worker=0;worker<2;worker++){
        memcpy(placed,source.charts,source.n_charts*sizeof *placed);
        for(size_t c=0;c<source.n_charts;c++)if(plan.owner[plan.index[plan.group[c]]]==worker && AsmChart_registered(solved->charts+c)){
            placed[c]=solved->charts[c];placed[c].placed_uv=ARENA_ALLOC(arena,2*placed[c].nv*sizeof(double));
            for(size_t v=0;v<placed[c].nv;v++)AsmChart_point(solved->charts+c,v,placed[c].placed_uv+2*v);
        }
        snprintf(path,sizeof path,"%s/transfer_%d.uvbin",dir,worker);
        if(agp_write(path,&source,&plan,worker,hash,placed,continuity,result)){failures++;continue;}
        AsmChart *before=ARENA_ALLOC(arena,source.n_charts*sizeof *before);memcpy(before,received,source.n_charts*sizeof *before);
        if(!agp_read(path,&source,&plan,worker,bad_hash,received,after,got) || memcmp(before,received,source.n_charts*sizeof *before))failures++;
        if(!agp_read(path,&source,&plan,1-worker,hash,received,after,got) || memcmp(before,received,source.n_charts*sizeof *before))failures++;
        /* Extra bytes, wrong source dimensions and NaN coordinates are
         * separately refused before publication. */
        FILE *file=fopen(path,"ab");if(!file)failures++;else{fputc(1,file);fclose(file);}
        if(!agp_read(path,&source,&plan,worker,hash,received,after,got) || memcmp(before,received,source.n_charts*sizeof *before))failures++;
        for(size_t c=0;c<source.n_charts;c++)if(AsmChart_registered(placed+c)){
            double saved=placed[c].placed_uv[0];placed[c].placed_uv[0]=NAN;
            if(agp_write(path,&source,&plan,worker,hash,placed,continuity,result))failures++;
            placed[c].placed_uv[0]=saved;
            if(!agp_read(path,&source,&plan,worker,hash,received,after,got) || memcmp(before,received,source.n_charts*sizeof *before))failures++;
            placed[c].nf++;
            if(agp_write(path,&source,&plan,worker,hash,placed,continuity,result))failures++;
            placed[c].nf--;
            if(!agp_read(path,&source,&plan,worker,hash,received,after,got) || memcmp(before,received,source.n_charts*sizeof *before))failures++;
            break;
        }
        file=fopen(path,"wb");if(!file)failures++;else{fputc(0,file);fclose(file);}
        if(!agp_read(path,&source,&plan,worker,hash,received,after,got) || memcmp(before,received,source.n_charts*sizeof *before))failures++;
        if(agp_write(path,&source,&plan,worker,hash,placed,continuity,result) ||
           agp_read(path,&source,&plan,worker,hash,received,after,got))failures++;
        if(!agp_read(path,&source,&plan,worker,hash,received,after,got))failures++;
    }
    for(size_t c=0;c<source.n_charts;c++){
        if(AsmChart_registered(received+c)!=AsmChart_registered(solved->charts+c)){failures++;continue;}
        if(AsmChart_registered(received+c))for(size_t v=0;v<received[c].nv;v++){
            double uv[2];AsmChart_point(solved->charts+c,v,uv);if(memcmp(uv,received[c].placed_uv+2*v,sizeof uv))failures++;
        }
    }
    if(memcmp(continuity,after,source.n_rels*sizeof *after))failures++;
    Arena_dispose(&arena);return failures;
}

static int agp_selection_control(const char *dir)
{
    Arena_T arena=Arena_new();AsmRun source={0};int failures=0;
    if(ags_fixture(arena,&source)){Arena_dispose(&arena);return 1;}
    AsmChart before[5],placed[5],original[5];memcpy(before,source.charts,sizeof before);memcpy(placed,before,sizeof placed);
    apf_clear_placement(&source);memcpy(original,source.charts,sizeof original);AgpPlan plan={0};
    if(agp_plan(&source,128,1,&plan)){Arena_dispose(&arena);return 1;}
    AgrResult *result=ARENA_CALLOC(arena,plan.count,sizeof *result);uint8_t keep[5]={0};
    for(size_t k=0;k<plan.count;k++){
        AgrResult *r=result+k;r->root=plan.order[k].root;r->area=plan.order[k].area;r->seeds=1;
        for(size_t c=0;c<source.n_charts;c++)if(plan.group[c]==r->root && AsmChart_registered(placed+c)){
            r->charts++;r->represented_area+=placed[c].area3d;
        }
    }
    if(agp_select_regions(&source,&plan,result,placed,dir,NAN,keep)!=-1 || memcmp(placed,before,sizeof placed))failures++;
    if(agp_select_regions(&source,&plan,result,placed,dir,128,keep) ||
       AsmChart_registered(placed) || keep[plan.index[0]] || !keep[plan.index[2]] ||
       memcmp(placed+2,before+2,2*sizeof *placed) || memcmp(source.charts,original,sizeof original))failures++;
    for(size_t c=0;c<5;c++)if(!agr_inventory_same(source.charts+c,placed+c))failures++;
    memcpy(placed,before,sizeof placed);
    if(agp_select_regions(&source,&plan,result,placed,dir,64,keep) ||
       !keep[plan.index[0]] || !keep[plan.index[2]] || memcmp(placed,before,sizeof placed))failures++;
    /* Corrupt recovered counts cannot publish a partial final selection. */
    result[0].charts++;
    if(!agp_select_regions(&source,&plan,result,placed,dir,128,keep) || memcmp(placed,before,sizeof placed))failures++;
    Arena_dispose(&arena);return failures;
}

static int agp_process_selftest(void)
{
    Arena_T arena=Arena_new();AsmRun source={0};char root[256],input[512],one[512],many[512],path[1024],exe[2048];int failures=0;
    snprintf(root,sizeof root,VES_SELFTEST_DIR "/asm region processes %d",ves_getpid());ves_mkdir(VES_SELFTEST_DIR);ves_mkdir(root);
    failures+=agp_selection_control(root);
    if(agp_executable(exe,sizeof exe) || ags_fixture(arena,&source)){failures++;goto done;}
    source.n_cubes=source.n_charts;source.pile=ARENA_CALLOC(arena,source.n_cubes,sizeof *source.pile);
    for(size_t c=0;c<source.n_charts;c++){
        AsmChart *ch=source.charts+c;ch->cube=(int32_t)c;
        snprintf(source.pile[c].path,sizeof source.pile[c].path,"%s/cube_%zu.vmesh",root,c);
        if(MeshBin_write(source.pile[c].path,ch->xyz,ch->nv,ch->faces,ch->nf,NULL)){failures++;goto done;}
    }
    snprintf(input,sizeof input,"%s/source.asr",root);snprintf(one,sizeof one,"%s/threads",root);snprintf(many,sizeof many,"%s/processes",root);
    if(AsmStore_write_run(input,&source) || AsmRepair_required_regions_case(input,one,180,128,1) ||
       AsmRepair_required_processes_case(exe,input,many,180,128,4)){failures++;goto done;}
    {
        const char *names[]={"proposal.asr","stage7_audit.json","stage7_charts.csv","stage7_seams.csv","stage7_contacts.csv","proposal.png"};
        for(size_t i=0;i<sizeof names/sizeof *names;i++){
            char other[1024];snprintf(path,sizeof path,"%s/%s",one,names[i]);snprintf(other,sizeof other,"%s/%s",many,names[i]);
            if(!ags_same_file(path,other))failures++;
        }
    }
    snprintf(many,sizeof many,"%s/refined_processes",root);
    if(AsmRepair_required_processes_refine_case(exe,input,many,180,128,4)){failures++;goto done;}
    {
        const char *names[]={"proposal.asr","stage7_audit.json","stage7_charts.csv","stage7_seams.csv","stage7_contacts.csv","proposal.png"};
        for(size_t i=0;i<sizeof names/sizeof *names;i++){
            char other[1024];snprintf(path,sizeof path,"%s/%s",one,names[i]);snprintf(other,sizeof other,"%s/%s",many,names[i]);
            if(!ags_same_file(path,other))failures++;
        }
    }
    snprintf(path,sizeof path,"%s/source_after.asr",root);if(AsmStore_write_run(path,&source) || !ags_same_file(input,path))failures++;
    snprintf(path,sizeof path,"%s/failed_launch",root);
    if(AsmRepair_required_processes_case("missing_region_worker.exe",input,path,180,128,2)!=-1)failures++;
    snprintf(path,sizeof path,"%s/failed_launch/proposal.asr",root);FILE *file=fopen(path,"rb");if(file){fclose(file);failures++;}
    if(AsmRepair_required_processes_case(exe,input,many,170,128,4)!=-1 ||
       AsmRepair_required_processes_case(exe,input,many,180,NAN,4)!=-1 ||
       AsmRepair_region_worker(input,many,ves_clock_sec()+1,128,2,2)!=-1)failures++;
done:
    if(!failures)ves_selftest_clean(root);
    Arena_dispose(&arena);fprintf(stderr,"  native isolated region processes: %s (%d failures)\n",failures?"FAIL":"ok",failures);return failures;
}
