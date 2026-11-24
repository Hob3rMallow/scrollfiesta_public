/* Durable map/reduce boundaries for assembly. A map owns one source chart;
 * only the reducer changes global chart ids, witnesses or hierarchy roots. */
#define HBM_VERSION 1u
typedef struct HbmLeaf {
    uint64_t version,chart,nv,nf,kept,opened,torn,relations,corr,split,pieces;
    double cut_seconds,split_seconds,certified_area,area;
    char input[65],cut_sha[65],reason[96];
} HbmLeaf;
typedef struct HbmFile { FILE *fp; VesSha256 sha,record; uint64_t remaining,written; int record_active; } HbmFile;
static int hbm_open_read(const char *path,HbmFile *f);

static int hbm_path(char path[2048],const char *dir,const char *name)
{return snprintf(path,2048,"%s/%s",dir,name)>=2048?-1:0;}

static int hbm_tail(const char *path,char digest[65])
{
    FILE *f=fopen(path,"rb");if(!f)return -1;int okay=1;
#ifdef _WIN32
    okay=!_fseeki64(f,-64,SEEK_END);
#else
    okay=!fseeko(f,-64,SEEK_END);
#endif
    if(okay)okay=fread(digest,1,64,f)==64;digest[64]=0;
    for(int i=0;i<64 && okay;i++)okay=(digest[i]>='0' && digest[i]<='9') || (digest[i]>='a' && digest[i]<='f');
    if(fclose(f))okay=0;return okay?0:-1;
}

static int hbm_commit_file(FILE *fp,int okay,const char *tmp,const char *path)
{
    if(okay && fflush(fp))okay=0;
#ifdef _WIN32
    if(okay && _commit(_fileno(fp)))okay=0;
#else
    if(okay && fsync(fileno(fp)))okay=0;
#endif
    if(fclose(fp))okay=0;
    if(okay){
#ifdef _WIN32
        okay=MoveFileExA(tmp,path,MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)!=0;
#else
        okay=rename(tmp,path)==0;
#endif
    }
    if(!okay)remove(tmp);return okay?0:-1;
}

static int hbm_put(HbmFile *f,const void *data,size_t bytes)
{if(bytes && (!data || fwrite(data,1,bytes,f->fp)!=bytes))return -1;VesSha256_update(&f->sha,data,bytes);
 if(f->record_active)VesSha256_update(&f->record,data,bytes);f->written+=bytes;return 0;}
static int hbm_get(HbmFile *f,void *data,size_t bytes)
{if(bytes>f->remaining || (bytes && fread(data,1,bytes,f->fp)!=bytes))return -1;f->remaining-=bytes;VesSha256_update(&f->sha,data,bytes);return 0;}

static int hbm_input_key(const char *dir,char key[65])
{
    char path[2048],a[65],b[65],c[65];
    if(hbm_path(path,dir,"source.asri") || hbm_tail(path,a) || hbm_path(path,dir,"graph.asr") || hbm_tail(path,b) ||
       hbm_path(path,dir,"stars.idx") || hbm_tail(path,c))return -1;
    VesSha256 sha;VesSha256_init(&sha);VesSha256_update(&sha,a,64);VesSha256_update(&sha,b,64);
    VesSha256_update(&sha,c,64);
    uint64_t version=HBM_VERSION;VesSha256_update(&sha,&version,sizeof version);
    /* the tile cut (2026-10-12) maps other split leaves than the rescue: its leaf maps never mix with
     * the rescue's (the rescue's keys are unchanged) */
    if(ahb_split_tiles()){static const char method[]="split=tile_cut_v2";VesSha256_update(&sha,method,sizeof method-1);}
    VesSha256_hex(&sha,key);return 0;
}

static int hbm_leaf_write(const char *path,const HbmLeaf *h,const double *uv,const AhbSplit *split)
{
    char tmp[2048];if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=2048)return -1;
    ves_ensure_parent_dir(path);HbmFile f={0};f.fp=fopen(tmp,"wb");if(!f.fp)return -1;VesSha256_init(&f.sha);
    int okay=!hbm_put(&f,"AHBLEAF1",8) && !hbm_put(&f,h,sizeof *h);
    if(okay && h->kept)okay=!hbm_put(&f,uv,2*(size_t)h->nv*sizeof(double));
    /* split 1: per-vertex maps (the rescue); split 2: per-corner maps (the tile cut, pieces share vertices) */
    if(okay && h->split==1)okay=!hbm_put(&f,split->piece,(size_t)h->nf*sizeof(int32_t)) &&
        !hbm_put(&f,split->uv,2*(size_t)h->nv*sizeof(float));
    if(okay && h->split==2)okay=split->corner_uv && !hbm_put(&f,split->piece,(size_t)h->nf*sizeof(int32_t)) &&
        !hbm_put(&f,split->corner_uv,6*(size_t)h->nf*sizeof(float));
    char digest[65];VesSha256_hex(&f.sha,digest);if(okay && fwrite(digest,1,64,f.fp)!=64)okay=0;
    return hbm_commit_file(f.fp,okay,tmp,path);
}

static int hbm_leaf_read_digest(const char *path,const char *key,size_t chart,Arena_T arena,HbmLeaf *h,double **uv,AhbSplit *split,char *actual)
{
    HbmFile f={0};f.fp=fopen(path,"rb");if(!f.fp)return -1;int rc=-1;uint64_t length=0;
#ifdef _WIN32
    if(_fseeki64(f.fp,0,SEEK_END))goto done;__int64 n=_ftelli64(f.fp);if(n<0 || _fseeki64(f.fp,0,SEEK_SET))goto done;length=(uint64_t)n;
#else
    if(fseeko(f.fp,0,SEEK_END))goto done;off_t n=ftello(f.fp);if(n<0 || fseeko(f.fp,0,SEEK_SET))goto done;length=(uint64_t)n;
#endif
    if(length<8+sizeof *h+64)goto done;f.remaining=length-64;VesSha256_init(&f.sha);char magic[8],stored[64],digest[65];
    if(hbm_get(&f,magic,8) || memcmp(magic,"AHBLEAF1",8) || hbm_get(&f,h,sizeof *h) || h->version!=HBM_VERSION ||
       h->chart!=chart || memcmp(h->input,key,65) || h->nv>INT32_MAX || h->nf>INT32_MAX ||
       h->kept>1 || h->opened>1 || h->torn>1 || h->split>2 || (h->kept && h->split) || h->pieces>h->nf ||
       !memchr(h->reason,0,sizeof h->reason))goto done;
    memset(split,0,sizeof *split);*uv=NULL;
    if(h->kept){
        if(h->nv>f.remaining/(2*sizeof(double)))goto done;
        *uv=ARENA_ALLOC(arena,2*(size_t)h->nv*sizeof(double));if(hbm_get(&f,*uv,2*(size_t)h->nv*sizeof(double)))goto done;
    }
    if(h->split){
        if(h->nf>f.remaining/sizeof(int32_t))goto done;
        split->piece=ARENA_ALLOC(arena,(size_t)h->nf*sizeof(int32_t));if(hbm_get(&f,split->piece,(size_t)h->nf*sizeof(int32_t)))goto done;
        if(h->split==1){
            if(h->nv>f.remaining/(2*sizeof(float)))goto done;
            split->uv=ARENA_ALLOC(arena,2*(size_t)h->nv*sizeof(float));if(hbm_get(&f,split->uv,2*(size_t)h->nv*sizeof(float)))goto done;
        }else{
            if(h->nf>f.remaining/(6*sizeof(float)))goto done;
            split->corner_uv=ARENA_ALLOC(arena,6*(size_t)h->nf*sizeof(float));
            if(hbm_get(&f,split->corner_uv,6*(size_t)h->nf*sizeof(float)))goto done;
        }
        for(size_t i=0;i<h->nf;i++)if(split->piece[i]<-1 || (split->piece[i]>=0 && (uint64_t)split->piece[i]>=h->pieces))goto done;
        split->ok=1;split->pieces=(size_t)h->pieces;split->seconds=h->split_seconds;split->certified_area=h->certified_area;split->area=h->area;
    }
    if(f.remaining || fread(stored,1,64,f.fp)!=64 || fgetc(f.fp)!=EOF)goto done;
    VesSha256_hex(&f.sha,digest);if(memcmp(stored,digest,64))goto done;
    if(actual)memcpy(actual,digest,65);rc=0;
done:
    if(fclose(f.fp))rc=-1;return rc;
}

static int hbm_leaf_read(const char *path,const char *key,size_t chart,Arena_T arena,HbmLeaf *h,double **uv,AhbSplit *split)
{return hbm_leaf_read_digest(path,key,chart,arena,h,uv,split,NULL);}

static void hbm_clear_arrays(AsmChart *ch)
{
    ch->nv=ch->nf=0;ch->vid=NULL;ch->xyz=ch->nrm=ch->uv=NULL;ch->placed_uv=NULL;ch->faces=NULL;ch->boundary=ch->repaired=NULL;
}

#include "asm_repair_batch_graph.inc"

/* Source preparation needs only a pair of charts at once. Recertification
 * calls the same geometry code in the same relation order as a full load. */
typedef struct HbmChartReader {
    const AsmStoreIndex *source;
    Arena_T arena[2];AsmChart chart[2];size_t id[2],stamp[2],clock;
} HbmChartReader;

static int hbm_read_chart(void *context,size_t chart,const AsmChart **out)
{
    HbmChartReader *r=context;size_t slot=0;
    for(slot=0;slot<2;slot++)if(r->id[slot]==chart)break;
    if(slot==2){
        slot=r->stamp[0]<=r->stamp[1]?0:1;Arena_free(r->arena[slot]);r->id[slot]=SIZE_MAX;
        if(AsmStore_index_chart(r->source,chart,r->arena[slot],r->chart+slot))return -1;
        r->id[slot]=chart;
    }
    r->stamp[slot]=++r->clock;*out=r->chart+slot;return 0;
}

static int hbm_recertify(const char *input,const char *dir,Arena_T scratch,AsmRun *run,AsmRecertStats *stats)
{
    char path[2048];hbm_path(path,dir,"source.asri");Arena_T arena=Arena_new();
    HbmChartReader r={0};r.source=AsmStore_open_index(arena,input,path);
    r.id[0]=r.id[1]=SIZE_MAX;r.arena[0]=Arena_new();r.arena[1]=Arena_new();
    int rc=r.source?AsmBoundary_recertify_sources_reader(scratch,run,ASM_SWITCH_OFF,stats,hbm_read_chart,&r):-1;
    Arena_dispose(r.arena);Arena_dispose(r.arena+1);Arena_dispose(&arena);return rc;
}

static int hbm_plan_metadata(AsmRun *run,const char *dir,const uint8_t *has_uv)
{
    Arena_T arena=Arena_new();AsmRun graph=*run;graph.arena=arena;int rc=-1;char path[2048],tmp[2048];
    graph.charts=ARENA_ALLOC(arena,run->n_charts*sizeof *graph.charts);memcpy(graph.charts,run->charts,run->n_charts*sizeof *graph.charts);
    graph.repair_resume=NULL;graph.repair_resume_size=0;
    uint8_t *candidate=ARENA_CALLOC(arena,run->n_charts,1);
    hbm_path(path,dir,"tasks.csv");snprintf(tmp,sizeof tmp,"%s.tmp",path);FILE *fp=fopen(tmp,"wb");if(!fp)goto done;
    int okay=fputs("chart,vertices,faces,eligible,admitted_extra\n",fp)>=0;size_t eligible=0;
    for(size_t c=0;c<run->n_charts;c++){
        AsmChart *ch=graph.charts+c;int uv=has_uv?has_uv[c]:ch->uv!=NULL;
        int admitted=ASM_REPAIR_HIERARCHY_ADMIT_EXTRAS &&
            (ch->flags&(ASM_CHART_EXCLUDED_MASK|ASM_CHART_HANDLE))==ASM_CHART_EXTRAS && uv;
        if(admitted)ch->flags&=~(uint32_t)ASM_CHART_EXTRAS;
        int keep=(ch->flags&ASM_CHART_EXCLUDED_MASK)==0 && uv;eligible+=(size_t)keep;candidate[c]=(uint8_t)keep;
        if(fprintf(fp,"%zu,%zu,%zu,%d,%d\n",c,ch->nv,ch->nf,keep,admitted)<0)okay=0;
        ahb_unregister(ch);ch->pose_x=ch->pose_y=ch->pose_theta=0;hbm_clear_arrays(ch);
    }
    if(hbm_commit_file(fp,okay,tmp,path))goto done;
    hbm_path(path,dir,"graph.asr");if(AsmStore_write_run(path,&graph))goto done;
    if(hbm_stars_write(&graph,candidate,dir,arena))goto done;
    hbm_path(path,dir,"plan.json");snprintf(tmp,sizeof tmp,"%s.tmp",path);fp=fopen(tmp,"wb");if(!fp)goto done;
    char key[65];okay=!hbm_input_key(dir,key);
    if(okay)okay=fprintf(fp,"{\"schema\":\"assembly-batches-v1\",\"charts\":%zu,\"eligible\":%zu,\"input_key\":\"%s\"}\n",run->n_charts,eligible,key)>0;
    rc=hbm_commit_file(fp,okay,tmp,path);
done:
    Arena_dispose(&arena);return rc;
}

static int hbm_plan(AsmRun *run,const char *dir)
{return hbm_plan_metadata(run,dir,NULL);}

static int hbm_cached_plan(const char *input,const char *dir)
{
    char path[2048],saved[65]={0},actual[65];hbm_path(path,dir,"plan.json");FILE *fp=fopen(path,"rb");if(!fp)return 0;
    size_t charts=0,eligible=0;int okay=fscanf(fp,"{\"schema\":\"assembly-batches-v1\",\"charts\":%zu,\"eligible\":%zu,\"input_key\":\"%64[0-9a-f]\"}\n",
        &charts,&eligible,saved)==3 && fgetc(fp)==EOF;if(fclose(fp))okay=0;
    if(!okay || hbm_input_key(dir,actual) || strcmp(saved,actual))return -1;
    Arena_T arena=Arena_new();AsmRun graph={0};graph.arena=arena;HbmStars stars={0};
    hbm_path(path,dir,"source.asri");okay=AsmStore_open_index(arena,input,path)!=NULL && !hbm_stars_open(dir,arena,&stars);
    hbm_path(path,dir,"graph.asr");if(okay)okay=!AsmStore_read_run(path,&graph) && graph.n_charts==charts && stars.charts==charts && eligible<=charts;
    Arena_dispose(&arena);return okay?1:-1;
}

static int hbm_leaf_identity(const char *dir,const char *key)
{
    char path[2048],tmp[2048],saved[65]={0};hbm_path(path,dir,"leaf_state.key");FILE *fp=fopen(path,"rb");
    if(fp){int okay=fread(saved,1,64,fp)==64 && fgetc(fp)==EOF && !strcmp(saved,key);if(fclose(fp))okay=0;return okay?0:-1;}
    snprintf(tmp,sizeof tmp,"%s.tmp",path);fp=fopen(tmp,"wb");if(!fp)return -1;
    int okay=fwrite(key,1,64,fp)==64;return hbm_commit_file(fp,okay,tmp,path);
}

static int hbm_map_one(const HbmStars *stars,const AsmStoreIndex *source,const char *dir,const char *key,size_t c)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();int rc=-1;char path[2048],name[96];
    snprintf(name,sizeof name,"leaves/%09zu.leaf",c);hbm_path(path,dir,name);
    HbmLeaf header={0};double *uv=NULL;AhbSplit split={0};
    if(!hbm_leaf_read(path,key,c,arena,&header,&uv,&split)){
        int valid=1;
        if(header.opened){char actual[65];AsmRun checked={0};checked.arena=scratch;
            snprintf(name,sizeof name,"leaves/%09zu.cut.asr",c);hbm_path(path,dir,name);
            valid=!hbm_tail(path,actual) && !memcmp(actual,header.cut_sha,65) && !AsmStore_read_run(path,&checked);}
        if(valid){rc=0;goto done;}
    }
    AsmRun local={0};size_t *global=NULL;
    if(hbm_stars_read(stars,c,arena,&local,&global) || hbm_star_geometry(source,global,0,1,&local))goto done;
    size_t nr=local.n_rels;
    AhbState state={0};if(ahb_init(&state,&local,arena))goto done;
    memset(&header,0,sizeof header);header.version=HBM_VERSION;header.chart=c;memcpy(header.input,key,65);
    const char *why="excluded_source_chart";uv=ARENA_ALLOC(arena,2*(local.charts[0].nv?local.charts[0].nv:1)*sizeof *uv);
    int kept=ahb_leaf_certify(&state,scratch,0,uv,&why);Arena_dispose(&scratch);scratch=Arena_new();
    if(!kept && !strcmp(why,"leaf_needs_cut")){
        if(hbm_star_geometry(source,global,1,local.n_charts,&local))goto done;
        size_t *incident=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *incident);for(size_t i=0;i<nr;i++)incident[i]=i;
        AhbCut cut={0};ahb_cut_local(&local,0,incident,nr,arena,ves_clock_sec()+2*ASM_REPAIR_HIERARCHY_CUT_SEC,&cut);
        header.cut_seconds=cut.seconds;header.opened=(uint64_t)cut.opened;header.torn=(uint64_t)cut.torn;
        if(cut.opened){
            header.relations=cut.relations;header.corr=cut.corr;local=cut.local;ahb_unregister(local.charts);
            AsmRun saved=local;saved.charts=ARENA_ALLOC(arena,local.n_charts*sizeof *saved.charts);
            memcpy(saved.charts,local.charts,local.n_charts*sizeof *saved.charts);
            for(size_t i=1;i<saved.n_charts;i++)hbm_clear_arrays(saved.charts+i);
            snprintf(name,sizeof name,"leaves/%09zu.cut.asr",c);hbm_path(path,dir,name);
            if(AsmStore_write_run(path,&saved) || hbm_tail(path,header.cut_sha) || ahb_init(&state,&local,arena))goto done;
            uv=ARENA_ALLOC(arena,2*(local.charts[0].nv?local.charts[0].nv:1)*sizeof *uv);
            kept=ahb_leaf_certify(&state,scratch,0,uv,&why);Arena_dispose(&scratch);scratch=Arena_new();if(kept)why="certified_cut_leaf";
        }
    }
    if(!kept && ASM_REPAIR_HIERARCHY_SPLIT_LEAVES &&
       (!strcmp(why,"leaf_needs_cut") || !strcmp(why,"leaf_original_metric"))){
        ahb_split_one_for(local.charts,arena,ASM_REPAIR_HIERARCHY_SPLIT_SEC,&split);
        header.split=split.ok?(split.corner_uv?2u:1u):0u;header.pieces=split.pieces;header.split_seconds=split.seconds;
        header.certified_area=split.certified_area;header.area=split.area;
    }
    header.kept=(uint64_t)kept;header.nv=local.charts[0].nv;header.nf=local.charts[0].nf;
    snprintf(header.reason,sizeof header.reason,"%s",why);
    snprintf(name,sizeof name,"leaves/%09zu.leaf",c);hbm_path(path,dir,name);
    rc=hbm_leaf_write(path,&header,uv,&split);
    if(!rc)fprintf(stderr,"[assembly map] chart %zu: kept %d, cut %llu, split %llu (%llu pieces)\n",c,kept,
        (unsigned long long)header.opened,(unsigned long long)header.split,(unsigned long long)header.pieces);
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

int AsmRepair_leaf_map_case(const char *input,const char *dir,const char *batch,int workers)
{
    if(workers<1 || workers>64)return -1;
    Arena_T arena=Arena_new();int rc=-1;char path[2048],key[65];HbmStars stars={0};
    hbm_path(path,dir,"source.asri");AsmStoreIndex *source=AsmStore_open_index(arena,input,path);if(!source)goto done;
    if(hbm_stars_open(dir,arena,&stars) || hbm_input_key(dir,key))goto done;
    uint8_t *candidate=ARENA_CALLOC(arena,stars.charts,1);size_t *list=ARENA_ALLOC(arena,stars.charts*sizeof *list),count=0;
    FILE *fp=fopen(batch,"rb");if(!fp)goto done;unsigned long long c=0;int got;
    while((got=fscanf(fp,"%llu",&c))==1){if(c>=stars.charts || candidate[c]){fclose(fp);goto done;}candidate[c]=1;list[count++]=(size_t)c;}
    int okay=got==EOF && !ferror(fp);if(fclose(fp))okay=0;if(!okay || !count || count>INT32_MAX)goto done;
    int failed=0,total=(int)count,i=0;
#pragma omp parallel for schedule(dynamic,1) num_threads(workers) reduction(+:failed)
    for(i=0;i<total;i++)failed+=hbm_map_one(&stars,source,dir,key,list[i])!=0;
    rc=failed?-1:0;
done:
    Arena_dispose(&arena);return rc;
}

static int hbm_winding(AhbState *state,const char *dir,AsmWinding *winding)
{
    if(!ASM_REPAIR_HIERARCHY_STACKED_LAYERS)return 0;
    char probe[2048],path[2048];AsmWindingStats stats={0};hbm_path(probe,dir,"source.asri");
    /* (2026-11-05) the work folder's hits, or the plan's stage2_layer_hits.path record; neither refuses */
    int found=AsmWinding_hits_resolve(probe,path,sizeof path);
    if(found!=0)return AsmWinding_hits_missing_allowed("assembly",dir)?0:-1;
    int status=AsmWinding_build(state->arena,state->run,path,winding,&stats);
    if(status<0)return -1;if(!status && stats.pairs_valid)state->winding=winding;
    return 0;
}

#include "asm_repair_reference_base.inc"

/* All map outputs are required. Completion order cannot change global ids or
 * the two independently remapped ends of a relation between cut charts. */
int AsmRepair_leaf_reduce_case(const char *input,const char *dir)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();int rc=-1;char path[2048],name[96],key[65];
    AsmRun run={0},graph={0};run.arena=graph.arena=arena;
    hbm_path(path,dir,"source.asri");if(!AsmStore_open_index(arena,input,path))goto done;
    if(hbm_input_key(dir,key))goto done;
    hbm_path(path,dir,"leaf_state.asr");FILE *existing=fopen(path,"rb");
    if(existing){
        fclose(existing);char identity_path[2048];hbm_path(identity_path,dir,"leaf_state.key");
        FILE *identity=fopen(identity_path,"rb");if(!identity)goto done;fclose(identity);
        AhbState saved={0};
        if(hbm_leaf_identity(dir,key) || AsmStore_read_run(path,&run) || ahb_init(&saved,&run,arena) || ahb_load(&saved)!=1)goto done;
        char index_path[2048];hbm_path(index_path,dir,"leaf_state.asri");
        AsmStoreIndex *indexed=AsmStore_open_index(arena,path,index_path);HbrBase cached={0};
        if(!indexed || hbr_base_read(dir,&run,NULL,scratch,&cached)){
            if(!indexed){AsmRun metadata={0};metadata.arena=scratch;if(AsmStore_index_only(path,index_path,&metadata,NULL))goto done;}
            AsmWinding restored_winding={0};
            if(hbm_winding(&saved,dir,&restored_winding) || hbr_base_write(&saved,dir))goto done;
        }
        rc=0;goto done;
    }
    if(AsmStore_read_run(input,&run))goto done;
    hbm_path(path,dir,"graph.asr");if(AsmStore_read_run(path,&graph) || graph.n_charts!=run.n_charts)goto done;
    size_t nc=run.n_charts;uint8_t *candidate=ARENA_CALLOC(arena,nc,1),*admit=ARENA_CALLOC(arena,nc,1),*splitted=ARENA_CALLOC(arena,nc,1);
    size_t *list=ARENA_ALLOC(arena,nc*sizeof *list),count=0;
    for(size_t c=0;c<nc;c++){
        AsmChart *ch=run.charts+c;admit[c]=(ch->flags&ASM_CHART_EXTRAS) && !(graph.charts[c].flags&ASM_CHART_EXTRAS);
        ch->flags=graph.charts[c].flags;ahb_unregister(ch);ch->pose_x=ch->pose_y=ch->pose_theta=0;
        if(AsmChart_in_layout(ch)){candidate[c]=1;list[count++]=c;}
    }
    run.rels=graph.rels;run.n_rels=run.cap_rels=graph.n_rels;run.corr=graph.corr;run.n_corr=run.cap_corr=graph.n_corr;
    size_t *first=NULL,*index=NULL;ahb_cut_index(&run,candidate,arena,&first,&index);
    HbmLeaf *leaf=ARENA_CALLOC(arena,count,sizeof *leaf);AhbCut *cut=ARENA_CALLOC(arena,count,sizeof *cut);
    AhbSplit *split=ARENA_CALLOC(arena,count,sizeof *split);double **uv=ARENA_CALLOC(arena,nc,sizeof *uv);
    for(size_t k=0;k<count;k++){
        size_t c=list[k];snprintf(name,sizeof name,"leaves/%09zu.leaf",c);hbm_path(path,dir,name);
        if(hbm_leaf_read(path,key,c,arena,leaf+k,uv+c,split+k)){fprintf(stderr,"[assembly reduce] missing, corrupt or stale leaf %zu\n",c);goto done;}
        if(leaf[k].opened){
            char actual[65];snprintf(name,sizeof name,"leaves/%09zu.cut.asr",c);hbm_path(path,dir,name);
            cut[k].local.arena=arena;
            if(hbm_tail(path,actual) || memcmp(actual,leaf[k].cut_sha,65) || AsmStore_read_run(path,&cut[k].local) ||
               leaf[k].relations!=first[c+1]-first[c] || leaf[k].relations>cut[k].local.n_rels || leaf[k].corr>cut[k].local.n_corr)goto done;
            cut[k].opened=1;cut[k].torn=(int)leaf[k].torn;cut[k].relations=(size_t)leaf[k].relations;cut[k].corr=(size_t)leaf[k].corr;
        }
    }
    if(ahb_cut_splice(&run,arena,list,count,cut,first,index)==SIZE_MAX)goto done;
    for(size_t k=0;k<count;k++){
        size_t c=list[k];if(run.charts[c].nv!=leaf[k].nv || run.charts[c].nf!=leaf[k].nf)goto done;
    }
    ahb_split_apply_all(&run,list,count,split,arena,splitted);
    AhbState state={0};if(ahb_init(&state,&run,arena))goto done;
    for(size_t k=0;k<count;k++){
        size_t c=list[k];if(!leaf[k].kept)continue;
        if(!uv[c] || splitted[c])goto done;ahb_leaf_register(&state,c,uv[c]);
    }
    for(size_t c=0;c<run.n_charts;c++){
        if((c<nc && !splitted[c]) || !AsmChart_in_layout(run.charts+c))continue;
        const char *why=NULL;Arena_Mark mark=Arena_save(scratch);
        double *placed=ARENA_ALLOC(arena,2*run.charts[c].nv*sizeof *placed);
        if(ahb_leaf_certify(&state,scratch,c,placed,&why))ahb_leaf_register(&state,c,placed);
        else ahb_unregister(run.charts+c);Arena_restore(scratch,mark);
    }
    for(size_t c=0;c<nc;c++)if(admit[c] && !AsmChart_registered(run.charts+c))run.charts[c].flags|=ASM_CHART_EXTRAS;
    AsmWinding winding={0};if(hbm_winding(&state,dir,&winding))goto done;
    if((ASM_REPAIR_HIERARCHY_LAYER_CUT_REJOIN_START || ASM_REPAIR_HIERARCHY_CROSSWRAP_REJOIN_START) && state.winding && ASM_WINDING_EJECT){
        size_t cross=0;ahb_rejoin_start(&run,ASM_REPAIR_HIERARCHY_LAYER_CUT_REJOIN_START,ASM_REPAIR_HIERARCHY_CROSSWRAP_REJOIN_START,&cross);ahb_index(&state);
    }
    ahb_hold_distortion_start(&state,&run,0,NULL);   /* (2026-11-04) as the bottom-up case */
    state.no_escalate=ASM_REPAIR_HIERARCHY_JOIN_PHASE;
    if(ahb_save(&state) || hbm_leaf_identity(dir,key))goto done;
    char leaf_index[2048];hbm_path(path,dir,"leaf_state.asr");hbm_path(leaf_index,dir,"leaf_state.asri");
    if(AsmStore_write_run_indexed(path,leaf_index,&run,NULL,NULL) || hbr_base_write(&state,dir))goto done;
    fprintf(stderr,"[assembly reduce] %zu map results committed in chart order; %zu certified leaves in %zu charts\n",count,state.leaves,run.n_charts);
    rc=0;
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

/* The source/cut/split geometry is immutable after leaf_state.asr. Each reduce
 * slice writes only placement changes and small hierarchy/graph records. The
 * checksum chain binds every delta to that base and to its exact predecessor.
 * Runtime refusal frames and budget levels are part of the checkpoint too. */
#define HBM_COUNTS(X) \
    X(stamp) X(first_attempt) X(budget_level) X(rounds) X(waves) X(corrections) X(widest) \
    X(limited) X(stalled) X(deferred) X(news_skipped) X(onto) X(resurveys) X(refits) X(refit_rigid) \
    X(refused_stacked_layers) X(refused_winding_cycles) X(refused_layer_loss) X(stacked_layer_plans) X(layer_cut_withheld)
typedef struct HbmRuntime {
    uint64_t version,sequence,charts,relations,nodes,resume_bytes,chart_size,relation_size;
    uint64_t phase,done,no_escalate,no_eject,duplicates,has_join_marked;
    uint64_t roots,merges,attempts,step_plans,step_waves,step_workers;
#define HBM_MEMBER(name) uint64_t name;
    HBM_COUNTS(HBM_MEMBER)
#undef HBM_MEMBER
    double work_seconds[2],min_seconds,seconds_per_mface,accepted_work,refused_work,discarded_work;
    double step_seconds,step_work,step_wall;
    char base[65],parent[65];
} HbmRuntime;
typedef struct HbmResume {
    HbmRuntime h;
    size_t *frame,*refused_frame,*refused_stamp,*refused_level,*stamp_of,*source_group;
    double *refused_box;
    uint8_t *join_marked;
    AsmRelation *base_rels;
} HbmResume;

static int hbm_open_read(const char *path,HbmFile *f)
{
    memset(f,0,sizeof *f);f->fp=fopen(path,"rb");if(!f->fp)return -1;uint64_t length=0;
#ifdef _WIN32
    if(_fseeki64(f->fp,0,SEEK_END))goto fail;__int64 n=_ftelli64(f->fp);
    if(n<64 || _fseeki64(f->fp,0,SEEK_SET))goto fail;length=(uint64_t)n;
#else
    if(fseeko(f->fp,0,SEEK_END))goto fail;off_t n=ftello(f->fp);
    if(n<64 || fseeko(f->fp,0,SEEK_SET))goto fail;length=(uint64_t)n;
#endif
    setvbuf(f->fp,NULL,_IOFBF,ASM_STORE_IO_BUFFER);f->remaining=length-64;VesSha256_init(&f->sha);return 0;
fail:
    fclose(f->fp);f->fp=NULL;return -1;
}

static void hbm_chart_pointers(AsmChart *ch)
{ch->vid=NULL;ch->xyz=ch->nrm=ch->uv=NULL;ch->placed_uv=NULL;ch->faces=NULL;ch->boundary=ch->repaired=NULL;}

static int hbm_runtime_save(AhbState *s,HbmResume *resume,const char *parent,uint64_t version)
{
    HbmRuntime *h=&resume->h;AsmRun *run=s->run;
    if(ahb_save_key(s,h->base))return -1;
    h->version=version;h->sequence++;h->charts=run->n_charts;h->relations=run->n_rels;
    h->nodes=s->nodes;h->resume_bytes=run->repair_resume_size;h->chart_size=sizeof(AsmChart);h->relation_size=sizeof(AsmRelation);
    h->roots=s->roots;h->merges=s->merges;h->attempts=s->attempts;
    h->done=(uint64_t)s->batch_done;h->no_escalate=(uint64_t)s->no_escalate;h->no_eject=(uint64_t)s->no_eject;
    h->duplicates=(uint64_t)s->duplicates;h->has_join_marked=s->join_marked!=NULL;memcpy(h->parent,parent,65);
#define HBM_SAVE_COUNT(name) h->name=s->name;
    HBM_COUNTS(HBM_SAVE_COUNT)
#undef HBM_SAVE_COUNT
    h->min_seconds=s->min_seconds;h->seconds_per_mface=s->seconds_per_mface;
    h->accepted_work=s->accepted_work;h->refused_work=s->refused_work;h->discarded_work=s->discarded_work;
    return 0;
}

static int hbm_runtime_write(HbmFile *f,const AhbState *s,const HbmResume *resume)
{
    const AsmRun *run=s->run;
#define HBM_RT_PUT(p,n) do{if(hbm_put(f,(p),(n)))return -1;}while(0)
    HBM_RT_PUT(run->rels,run->n_rels*sizeof *run->rels);
    HBM_RT_PUT(resume->base_rels,run->n_rels*sizeof *run->rels);
    HBM_RT_PUT(run->repair_resume,run->repair_resume_size);
#define HBM_RT_ARRAY(name,n) HBM_RT_PUT(s->name,(n)*sizeof *s->name)
    HBM_RT_ARRAY(frame,s->nodes);HBM_RT_ARRAY(refused_frame,s->nodes);HBM_RT_ARRAY(refused_stamp,s->nodes);
    HBM_RT_ARRAY(refused_level,s->nodes);HBM_RT_ARRAY(refused_box,4*s->nodes);
    HBM_RT_ARRAY(stamp_of,run->n_charts);HBM_RT_ARRAY(source_group,run->n_charts);
    if(s->join_marked)HBM_RT_ARRAY(join_marked,run->n_rels);
    return 0;
#undef HBM_RT_ARRAY
#undef HBM_RT_PUT
}

static int hbm_delta_write(const char *path,AhbState *s,HbmResume *resume,const char *parent,size_t entry_stamp)
{
    if(hbm_runtime_save(s,resume,parent,HBM_VERSION))return -1;
    HbmRuntime *h=&resume->h;AsmRun *run=s->run;
    char tmp[2048];if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=2048)return -1;
    ves_ensure_parent_dir(path);HbmFile f={0};f.fp=fopen(tmp,"wb");if(!f.fp)return -1;
    setvbuf(f.fp,NULL,_IOFBF,ASM_STORE_IO_BUFFER);VesSha256_init(&f.sha);int okay=1;
#define HBM_PUT(data,bytes) do{if(hbm_put(&f,(data),(bytes))){okay=0;goto finish;}}while(0)
    HBM_PUT("AHBDEL01",8);HBM_PUT(h,sizeof *h);
    for(size_t c=0;c<run->n_charts;c++){
        AsmChart row=run->charts[c];uint64_t bits=(row.placed_uv?1u:0u);
        if(row.placed_uv && s->stamp_of[c]>entry_stamp)bits|=2u;
        hbm_chart_pointers(&row);HBM_PUT(&row,sizeof row);HBM_PUT(&bits,sizeof bits);
        if(bits&2u)HBM_PUT(run->charts[c].placed_uv,2*row.nv*sizeof(double));
    }
    if(hbm_runtime_write(&f,s,resume))okay=0;
finish:
    {char digest[65];VesSha256_hex(&f.sha,digest);if(okay && fwrite(digest,1,64,f.fp)!=64)okay=0;}
    return hbm_commit_file(f.fp,okay,tmp,path);
#undef HBM_PUT
}

static int hbm_delta_read(const char *path,AsmRun *run,Arena_T aux,const char *base,const char *parent,
                          uint64_t sequence,HbmResume *resume,char digest[65])
{
    HbmFile f;int rc=-1;if(hbm_open_read(path,&f))return -1;
    HbmRuntime *h=&resume->h;char magic[8],stored[64];
    if(hbm_get(&f,magic,8) || memcmp(magic,"AHBDEL01",8) || hbm_get(&f,h,sizeof *h) ||
       h->version!=HBM_VERSION || h->sequence!=sequence || memcmp(h->base,base,65) || memcmp(h->parent,parent,65) ||
       h->charts!=run->n_charts || h->relations!=run->n_rels || h->nodes<run->n_charts || h->nodes>INT32_MAX ||
       h->chart_size!=sizeof(AsmChart) || h->relation_size!=sizeof(AsmRelation) ||
       h->phase>1 || h->done>1 || h->no_eject>1 || h->no_escalate>1 || h->duplicates>1 || h->has_join_marked>1 ||
       !isfinite(h->work_seconds[0]) || !isfinite(h->work_seconds[1]) || h->work_seconds[0]<0 || h->work_seconds[1]<0)goto done;
    for(size_t c=0;c<run->n_charts;c++){
        AsmChart row,*ch=run->charts+c;uint64_t bits;
        if(hbm_get(&f,&row,sizeof row) || hbm_get(&f,&bits,sizeof bits) || bits>3 || bits==2 ||
           row.id!=ch->id || row.nv!=ch->nv || row.nf!=ch->nf || row.vid || row.xyz || row.nrm || row.uv ||
           row.placed_uv || row.faces || row.boundary || row.repaired)goto done;
        row.vid=ch->vid;row.xyz=ch->xyz;row.nrm=ch->nrm;row.uv=ch->uv;row.faces=ch->faces;row.boundary=ch->boundary;row.repaired=ch->repaired;
        if(bits&1u){
            if(!(bits&2u) && !ch->placed_uv)goto done;
            row.placed_uv=ch->placed_uv?ch->placed_uv:ARENA_ALLOC(run->arena,2*row.nv*sizeof(double));
            if((bits&2u) && hbm_get(&f,row.placed_uv,2*row.nv*sizeof(double)))goto done;
        }
        *ch=row;
    }
    if(hbm_get(&f,run->rels,run->n_rels*sizeof *run->rels))goto done;
    for(size_t i=0;i<run->n_rels;i++){
        AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=run->n_charts || (size_t)r->b>=run->n_charts ||
           r->corr_first<0 || r->corr_count<0 || (size_t)r->corr_first>run->n_corr ||
           (size_t)r->corr_count>run->n_corr-(size_t)r->corr_first)goto done;
    }
#define HBM_GET_ARRAY(ptr,n) do{size_t count=(size_t)(n);if(count>f.remaining/sizeof *(ptr))goto done; \
    (ptr)=ARENA_ALLOC(aux,(count?count:1)*sizeof *(ptr));if(hbm_get(&f,(ptr),count*sizeof *(ptr)))goto done;}while(0)
    HBM_GET_ARRAY(resume->base_rels,run->n_rels);
    HBM_GET_ARRAY(run->repair_resume,h->resume_bytes);run->repair_resume_size=(size_t)h->resume_bytes;
    HBM_GET_ARRAY(resume->frame,h->nodes);HBM_GET_ARRAY(resume->refused_frame,h->nodes);HBM_GET_ARRAY(resume->refused_stamp,h->nodes);
    HBM_GET_ARRAY(resume->refused_level,h->nodes);HBM_GET_ARRAY(resume->refused_box,4*h->nodes);
    HBM_GET_ARRAY(resume->stamp_of,run->n_charts);HBM_GET_ARRAY(resume->source_group,run->n_charts);
    resume->join_marked=NULL;if(h->has_join_marked){HBM_GET_ARRAY(resume->join_marked,run->n_rels);}
#undef HBM_GET_ARRAY
    if(f.remaining || fread(stored,1,64,f.fp)!=64 || fgetc(f.fp)!=EOF)goto done;
    VesSha256_hex(&f.sha,digest);if(memcmp(stored,digest,64))goto done;rc=0;
done:
    if(fclose(f.fp))rc=-1;return rc;
}

static int hbm_runtime_restore(AhbState *s,const HbmResume *resume)
{
    AsmRun *run=s->run;const HbmRuntime *h=&resume->h;
    /* Attempts are cumulative across imported hierarchies; news stamps start
     * in this runtime epoch. Compare hierarchy counters to their saved tree,
     * and validate news timestamps against this epoch's stamp below. */
    if(h->nodes!=s->nodes || h->roots!=s->roots || h->merges!=s->merges || h->attempts!=s->attempts ||
       h->budget_level>ASM_REPAIR_HIERARCHY_BUDGET_LEVELS || h->first_attempt>s->attempts+1)return -1;
#define HBM_LOAD_COUNT(name) s->name=(size_t)h->name;
    HBM_COUNTS(HBM_LOAD_COUNT)
#undef HBM_LOAD_COUNT
    s->no_escalate=(int)h->no_escalate;s->no_eject=(int)h->no_eject;s->duplicates=(int)h->duplicates;s->batch_done=(int)h->done;
    s->min_seconds=h->min_seconds;s->seconds_per_mface=h->seconds_per_mface;
    s->accepted_work=h->accepted_work;s->refused_work=h->refused_work;s->discarded_work=h->discarded_work;
#define HBM_RESTORE_ARRAY(name,n) memcpy(s->name,resume->name,(n)*sizeof *s->name)
    HBM_RESTORE_ARRAY(frame,s->nodes);HBM_RESTORE_ARRAY(refused_frame,s->nodes);HBM_RESTORE_ARRAY(refused_stamp,s->nodes);
    HBM_RESTORE_ARRAY(refused_level,s->nodes);HBM_RESTORE_ARRAY(refused_box,4*s->nodes);
    HBM_RESTORE_ARRAY(stamp_of,run->n_charts);HBM_RESTORE_ARRAY(source_group,run->n_charts);
#undef HBM_RESTORE_ARRAY
    for(size_t n=0;n<s->nodes;n++)if(s->frame[n]>=s->nodes ||
        (s->refused_frame[n]!=SIZE_MAX && s->refused_frame[n]>=s->nodes) || s->refused_stamp[n]>s->stamp)return -1;
    for(size_t c=0;c<run->n_charts;c++)if(s->stamp_of[c]>s->stamp || s->source_group[c]>=run->n_charts)return -1;
    s->join_marked=resume->join_marked;return 0;
}

static int hbm_restore(const char *dir,const char *chain,Arena_T arena,Arena_T aux,AsmRun *run,
                        AhbState *s,HbmResume *resume,char parent[65])
{
    char path[2048],base[65];hbm_path(path,dir,"leaf_state.asr");run->arena=arena;
    if(AsmStore_read_run(path,run) || hbm_tail(path,base))return -1;
    memcpy(parent,base,65);uint64_t sequence=0;
    FILE *fp=fopen(chain,"rb");if(!fp)return -1;
    while(fgets(path,sizeof path,fp)){
        size_t n=strcspn(path,"\r\n");if(path[n]==0 && !feof(fp)){fclose(fp);return -1;}path[n]=0;
        if(!n)continue;Arena_free(aux);
        char next[65];if(hbm_delta_read(path,run,aux,base,parent,++sequence,resume,next)){fclose(fp);return -1;}
        memcpy(parent,next,65);
    }
    int okay=!ferror(fp);if(fclose(fp))okay=0;if(!okay)return -1;
    if(ahb_init(s,run,arena) || ahb_load_key(s,sequence?base:NULL)!=1)return -1;
    if(!sequence){
        memset(resume,0,sizeof *resume);memcpy(resume->h.base,base,65);
        resume->base_rels=ARENA_ALLOC(aux,(run->n_rels?run->n_rels:1)*sizeof *run->rels);
        memcpy(resume->base_rels,run->rels,run->n_rels*sizeof *run->rels);
        s->no_escalate=ASM_REPAIR_HIERARCHY_JOIN_PHASE;return 0;
    }
    return hbm_runtime_restore(s,resume);
}

/* A chain is finished when its last slice exhausted the final phase's
 * frontier: the join phase converged (or phase 0, without a join phase). An
 * empty chain, a bounded yield, a stop or phase 0's hand-over is unfinished
 * work, which ASM_REPAIR_FINISH_REFUSED keeps away from the presentation
 * lane (2026-10-12: an 1,800 s budget-stopped PHerc1218 chain reached the
 * annotator as five lines). */
static int hbm_chain_converged(const HbmResume *resume)
{
    uint64_t last=ASM_REPAIR_HIERARCHY_JOIN_PHASE?1u:0u;
    return resume->h.sequence>0 && resume->h.done==1 && resume->h.phase==last;
}

static int hbm_finish_allowed(const HbmResume *resume,int allow_partial,const char *tool)
{
    if(hbm_chain_converged(resume))return 1;
    if(allow_partial){
        fprintf(stderr,"[%s] PARTIAL preview of an unfinished chain (%llu slices, last phase %llu, %s): not a finished assembly\n",
            tool,(unsigned long long)resume->h.sequence,(unsigned long long)resume->h.phase,resume->h.done?"handed over":"not converged");
        return 1;
    }
    fprintf(stderr,"[%s] refused: the chain has not converged (%llu slices, last phase %llu, %s); "
        "continue its slices, or pass --allow-partial for a labelled preview\n",
        tool,(unsigned long long)resume->h.sequence,(unsigned long long)resume->h.phase,resume->h.done?"handed over":"not converged");
    return 0;
}

static int hbm_step_receipt(const char *delta,const AhbState *s,const HbmResume *resume,double work,double wall)
{
    char path[2048],tmp[2048],digest[65];
    if(snprintf(path,sizeof path,"%s.json",delta)>=2048 || snprintf(tmp,sizeof tmp,"%s.tmp",path)>=2048 || hbm_tail(delta,digest))return -1;
    FILE *fp=fopen(tmp,"wb");if(!fp)return -1;
    double root_area=0,largest=0,area40k=0,area250k=0;size_t roots40k=0,roots250k=0;
    for(size_t n=0;n<s->nodes;n++)if(ahb_active(s,n)){
        double area=s->node[n].area;root_area+=area;if(area>largest)largest=area;
        if(area>=40000){area40k+=area;roots40k++;}
        if(area>=STRIP_KIBBLE_AREA_VOX2){area250k+=area;roots250k++;}
    }
    int okay=fprintf(fp,"{\"schema\":\"assembly-step-v1\",\"sequence\":%llu,\"phase\":%llu,\"converged\":%s,\"end_reason\":\"%s\","
        "\"chain_finished\":%s,"
        "\"delta_sha256\":\"%s\",\"parent_sha256\":\"%s\",\"base_sha256\":\"%s\","
        "\"work_seconds\":%.17g,\"wall_seconds\":%.17g,\"phase_work_seconds\":[%.17g,%.17g],"
        "\"roots\":%zu,\"merges\":%zu,\"attempts\":%zu,\"budget_level\":%zu,\"waves\":%zu,"
        "\"root_area3d_vox2\":%.17g,\"largest_root_area3d_vox2\":%.17g,"
        "\"roots_ge_40000\":%zu,\"area3d_ge_40000\":%.17g,\"roots_ge_250000\":%zu,\"area3d_ge_250000\":%.17g,"
        "\"accepted_attempt_seconds\":%.17g,\"refused_attempt_seconds\":%.17g,\"discarded_attempt_seconds\":%.17g}\n",
        (unsigned long long)resume->h.sequence,(unsigned long long)resume->h.phase,s->batch_done?"true":"false",
        s->end_reason!=AHB_END_NONE?ahb_end_name(s->end_reason):(s->batch_done?"converged_or_handover":"bounded"),
        s->batch_done && resume->h.phase==(ASM_REPAIR_HIERARCHY_JOIN_PHASE?1u:0u)?"true":"false",
        digest,resume->h.parent,resume->h.base,work,wall,resume->h.work_seconds[0],resume->h.work_seconds[1],
        s->roots,s->merges,s->attempts,s->budget_level,s->waves,root_area,largest,roots40k,area40k,roots250k,area250k,
        s->accepted_work,s->refused_work,s->discarded_work)>0;
    return hbm_commit_file(fp,okay,tmp,path);
}

/* A power loss after the atomic delta rename but before job completion must
 * not repeat the slice or replace a checkpoint a later job already consumed.
 * Verify the complete payload, then recover its receipt without doing work. */
static int hbm_reuse_delta_kind(const char *delta,const HbmResume *prior,const char *parent,double seconds,int plans,int waves,int workers,int phase,const char *kind,uint64_t version)
{
    FILE *exists=fopen(delta,"rb");if(!exists)return 0;fclose(exists);
    HbmFile f;if(hbm_open_read(delta,&f))return -1;HbmResume saved={0};HbmRuntime *h=&saved.h;
    char magic[8],stored[64],digest[65];int rc=-1;unsigned char buffer[65536];
    if(hbm_get(&f,magic,8) || memcmp(magic,kind,8) || hbm_get(&f,h,sizeof *h) ||
       h->version!=version || h->sequence!=prior->h.sequence+1 || memcmp(h->base,prior->h.base,65) ||
       memcmp(h->parent,parent,65) || h->phase!=(uint64_t)phase || h->step_seconds!=seconds ||
       h->step_plans!=(uint64_t)plans || h->step_waves!=(uint64_t)waves || h->step_workers!=(uint64_t)workers ||
       h->chart_size!=sizeof(AsmChart) || h->relation_size!=sizeof(AsmRelation))goto done;
    while(f.remaining){size_t bytes=f.remaining<sizeof buffer?(size_t)f.remaining:sizeof buffer;if(hbm_get(&f,buffer,bytes))goto done;}
    if(fread(stored,1,64,f.fp)!=64 || fgetc(f.fp)!=EOF)goto done;
    VesSha256_hex(&f.sha,digest);if(memcmp(digest,stored,64))goto done;
    AhbState state={0};state.roots=(size_t)h->roots;state.merges=(size_t)h->merges;state.attempts=(size_t)h->attempts;
    state.batch_done=(int)h->done;state.budget_level=(size_t)h->budget_level;state.waves=(size_t)h->waves;
    if(!hbm_step_receipt(delta,&state,&saved,h->step_work,h->step_wall))rc=1;
done:
    if(fclose(f.fp))rc=-1;return rc;
}

static int hbm_reuse_delta(const char *delta,const HbmResume *prior,const char *parent,double seconds,int plans,int waves,int workers,int phase)
{return hbm_reuse_delta_kind(delta,prior,parent,seconds,plans,waves,workers,phase,"AHBDEL01",HBM_VERSION);}

#include "asm_repair_references.inc"

int AsmRepair_batch_step_case(const char *dir,const char *chain,const char *delta,double seconds,
                              int plans,int waves,int workers,int phase)
{
    if(!(seconds>0) || !isfinite(seconds) || plans<1 || plans>4096 || waves<0 || workers<1 || workers>64 || phase<0 || phase>1)return -1;
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun run={0};AhbState state={0};HbmResume resume={0};
    int rc=-1;char parent[65];double started=ves_clock_sec();ahb_stop_arm(dir);
    if(hbm_restore(dir,chain,arena,aux,&run,&state,&resume,parent) || (uint64_t)phase<resume.h.phase)goto done;
    int cached=hbm_reuse_delta(delta,&resume,parent,seconds,plans,waves,workers,phase);
    if(cached){rc=cached>0?0:-1;goto done;}
    AsmWinding winding={0};if(hbm_winding(&state,dir,&winding))goto done;
    if(phase && !resume.h.phase){
        memcpy(resume.base_rels,run.rels,run.n_rels*sizeof *run.rels);size_t sole=0;ahb_join_prepare(&state,&sole);
    }
    resume.h.phase=(uint64_t)phase;state.batch_plans=(size_t)plans;state.batch_waves=(size_t)waves;state.workers=(size_t)workers;
    size_t entry_stamp=state.stamp;double work_started=ves_clock_sec();
    if(ahb_reduce(&state,work_started+seconds))goto done;
    double work=ves_clock_sec()-work_started;resume.h.work_seconds[phase]+=work;
    resume.h.step_seconds=seconds;resume.h.step_plans=(uint64_t)plans;resume.h.step_waves=(uint64_t)waves;
    resume.h.step_workers=(uint64_t)workers;resume.h.step_work=work;resume.h.step_wall=ves_clock_sec()-started;
    if(hbm_delta_write(delta,&state,&resume,parent,entry_stamp) || hbm_step_receipt(delta,&state,&resume,work,ves_clock_sec()-started))goto done;
    fprintf(stderr,"[assembly slice] phase %d: %zu roots, %zu merges, %.1f s work; checkpoint committed\n",phase,state.roots,state.merges,work);rc=0;
done:
    ahb_stop_disarm();Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}

int AsmRepair_batch_finish_case(const char *dir,const char *chain,const char *out,double minimum,int allow_partial)
{
    if(!(minimum>0) || !isfinite(minimum))return -1;
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun run={0};AhbState state={0};HbmResume resume={0};
    int rc=-1;char parent[65],path[2048],tmp[2048];AhbFinish finish={0};
    if(hbm_restore(dir,chain,arena,aux,&run,&state,&resume,parent))goto done;
    if(!hbm_finish_allowed(&resume,allow_partial,"assembly finish")){rc=ASM_REPAIR_FINISH_REFUSED;goto done;}
    int converged=hbm_chain_converged(&resume);
    ves_mkdir(out);
    if(ahb_write_ledgers(&state,out) || ahb_finish(&state,out,ves_clock_sec(),resume.base_rels,0,minimum,1,&finish))goto done;
    hbm_path(path,out,"bottom_up.json");snprintf(tmp,sizeof tmp,"%s.tmp",path);FILE *fp=fopen(tmp,"wb");if(!fp)goto done;
    int okay=fprintf(fp,"{\"schema\":\"assembly-batches-v1\",\"converged\":%s,\"partial\":%s,\"checkpoint_only\":true,\"base_sha256\":\"%s\","
        "\"last_delta_sha256\":\"%s\",\"slices\":%llu,\"leaves\":%zu,\"active_roots\":%zu,\"merges\":%zu,"
        "\"attempts\":%zu,\"candidate_charts\":%zu,\"candidate_components\":%zu,\"candidate_area\":%.17g,"
        "\"phase_work_seconds\":[%.17g,%.17g],\"finalize_seconds\":%.17g}\n",converged?"true":"false",converged?"false":"true",
        resume.h.base,parent,
        (unsigned long long)resume.h.sequence,state.leaves,state.roots,state.merges,state.attempts,finish.kept_charts,
        finish.kept_components,finish.kept_area,resume.h.work_seconds[0],resume.h.work_seconds[1],finish.finalize_seconds)>0;
    rc=hbm_commit_file(fp,okay,tmp,path);
done:
    Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}
#undef HBM_COUNTS
