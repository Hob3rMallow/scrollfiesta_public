/* A native checkpoint, not a replacement clean cache. Pointer values are
 * cleared before serialization; every optional array has an explicit bit. */
typedef struct AsRunIo {
    FILE *fp; VesSha256 sha,graph,chart; uint64_t remaining,written;
    int graph_active,chart_active;
} AsRunIo;
typedef struct AsrChartIndex { uint64_t offset,bytes; char sha[64]; } AsrChartIndex;
typedef struct AsrSourceCatalog AsrSourceCatalog;
struct AsmStoreIndex {
    char *path; uint64_t bytes,charts; char source_sha[64],graph_sha[64];
    AsrChartIndex *chart;
    int source_kind; /* 0 dense ASR, 1 hierarchy metadata, 2 source references */
    AsrSourceCatalog *sources;
    uint64_t catalog_offset,catalog_bytes;
    char catalog_sha[64];
};
static int asri_write_index(const char *path,const AsmStoreIndex *index);
static int asr_put(AsRunIo *io,const void *p,size_t n)
{
    if(n && (!p || fwrite(p,1,n,io->fp)!=n))return -1;
    VesSha256_update(&io->sha,p,n);io->written+=n;
    if(io->graph_active)VesSha256_update(&io->graph,p,n);
    if(io->chart_active)VesSha256_update(&io->chart,p,n);
    return 0;
}
static int asr_get(AsRunIo *io,void *p,size_t n)
{
    if(n>io->remaining || (n && fread(p,1,n,io->fp)!=n))return -1;
    io->remaining-=n;VesSha256_update(&io->sha,p,n);
    if(io->graph_active)VesSha256_update(&io->graph,p,n);
    if(io->chart_active)VesSha256_update(&io->chart,p,n);
    return 0;
}
static void asr_abi(uint64_t sizes[6])
{
    sizes[0]=sizeof(AsmChart);sizes[1]=sizeof(AsmRelation);sizes[2]=sizeof(AsmCorr);
    sizes[3]=sizeof(AsmLayerPair);sizes[4]=sizeof(AsmLayerHit);sizes[5]=sizeof(MeshPileEntry);
}
/* Keep the native ABI and every field bit, but never publish stack/arena
 * padding. Explicit byte copies also preserve float payloads and signed zero;
 * a C struct assignment is not required to preserve its padding bytes. */
static void asr_layer_pair_bytes(unsigned char *out,const AsmLayerPair *row)
{
    memset(out,0,sizeof *row);
#define ASR_FIELD(name) memcpy(out+offsetof(AsmLayerPair,name),&row->name,sizeof row->name)
    ASR_FIELD(a);ASR_FIELD(b);ASR_FIELD(count);ASR_FIELD(side);ASR_FIELD(d_median);
    ASR_FIELD(hit_first);ASR_FIELD(hit_count);ASR_FIELD(k);ASR_FIELD(nsign);
#undef ASR_FIELD
}
static void asr_layer_hit_bytes(unsigned char *out,const AsmLayerHit *row)
{
    memset(out,0,sizeof *row);
#define ASR_FIELD(name) memcpy(out+offsetof(AsmLayerHit,name),&row->name,sizeof row->name)
    ASR_FIELD(a);ASR_FIELD(va);ASR_FIELD(b);ASR_FIELD(fb);ASR_FIELD(l0);ASR_FIELD(l1);
    ASR_FIELD(dist);ASR_FIELD(side);ASR_FIELD(order);ASR_FIELD(nsign);
#undef ASR_FIELD
}
static int asr_put_layer_pairs(AsRunIo *io,const AsmLayerPair *rows,size_t n)
{
    unsigned char bytes[256*sizeof(AsmLayerPair)];
    if(n && !rows)return -1;
    while(n){size_t k=n<256?n:256;
        for(size_t i=0;i<k;i++)asr_layer_pair_bytes(bytes+i*sizeof *rows,rows+i);
        if(asr_put(io,bytes,k*sizeof *rows))return -1;rows+=k;n-=k;
    }
    return 0;
}
static int asr_put_layer_hits(AsRunIo *io,const AsmLayerHit *rows,size_t n)
{
    unsigned char bytes[256*sizeof(AsmLayerHit)];
    if(n && !rows)return -1;
    while(n){size_t k=n<256?n:256;
        for(size_t i=0;i<k;i++)asr_layer_hit_bytes(bytes+i*sizeof *rows,rows+i);
        if(asr_put(io,bytes,k*sizeof *rows))return -1;rows+=k;n-=k;
    }
    return 0;
}
static void asr_clean_layer_padding(AsmRun *run)
{
    unsigned char pair[sizeof(AsmLayerPair)],hit[sizeof(AsmLayerHit)];
    /* Hash/read legacy bytes first. In-memory records must be canonical too:
     * reference composition compares rows from parents and rewritten children. */
    for(size_t i=0;i<run->n_layers;i++){
        asr_layer_pair_bytes(pair,run->layers+i);memcpy(run->layers+i,pair,sizeof pair);
    }
    for(size_t i=0;i<run->n_layer_hits;i++){
        asr_layer_hit_bytes(hit,run->layer_hits+i);memcpy(run->layer_hits+i,hit,sizeof hit);
    }
}
static int asr_write(const char *path,const char *index_path,const AsmRun *run,AsmStoreChartReader reader,void *context,int graph_only)
{
    if(!path || !run || !run->n_charts)return -1;
    if(graph_only && (reader || !index_path || !run->repair_resume_size))return -1;
    if(index_path && (!strcmp(path,index_path) || run->n_charts>INT32_MAX))return -1;
    char tmp[2048];if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return -1;
    ves_ensure_parent_dir(path);AsRunIo io={0};io.fp=fopen(tmp,"wb");if(!io.fp)return -1;
    AsmStoreIndex index={0};
    if(index_path){index.charts=run->n_charts;index.chart=calloc(run->n_charts,sizeof *index.chart);
        if(!index.chart){fclose(io.fp);remove(tmp);return -1;}}
    /* A run checkpoint is hundreds of MB of mostly small per-chart arrays; with the CRT's
     * 4 KB buffer every few charts cost a WriteFile (6% of a bottom-up's busy samples,
     * 2026-10-06).  The bytes written are unchanged. */
    setvbuf(io.fp,NULL,_IOFBF,ASM_STORE_IO_BUFFER);
    VesSha256_init(&io.sha);int rc=-1;uint64_t abi[6];asr_abi(abi);
    VesSha256_init(&io.graph);io.graph_active=index_path!=NULL;
    uint64_t counts[7]={run->n_cubes,run->n_charts,run->n_rels,run->n_corr,run->n_layers,run->n_layer_hits,run->chart_layer_d!=NULL};
    double scalar[2]={run->cube_size,run->layer_d_global};int32_t ready=run->continuity_ready;
#define ASR_PUT(p,n) do{if(asr_put(&io,(p),(n)))goto done;}while(0)
    ASR_PUT(graph_only==2?"ASMSRC01":graph_only?"ASMGPH01":run->repair_resume_size?"ASMRUN02":"ASMRUN01",8);ASR_PUT(abi,sizeof abi);ASR_PUT(counts,sizeof counts);ASR_PUT(scalar,sizeof scalar);ASR_PUT(&ready,sizeof ready);
    ASR_PUT(run->pile,run->n_cubes*sizeof(MeshPileEntry));
    for(size_t c=0;c<run->n_charts;c++){
        if(index_path){index.chart[c].offset=io.written;VesSha256_init(&io.chart);io.chart_active=1;}
        const AsmChart *source=run->charts+c;
        if(reader && (reader(context,c,&source) || !source))goto done;
        AsmChart row=*source,metadata=run->charts[c];uint32_t present=0;
#define ASR_PTR(name,bit) do{if(row.name)present|=1u<<(bit);row.name=NULL;}while(0)
        ASR_PTR(vid,0);ASR_PTR(xyz,1);ASR_PTR(nrm,2);ASR_PTR(uv,3);
        ASR_PTR(placed_uv,4);ASR_PTR(faces,5);ASR_PTR(boundary,6);ASR_PTR(repaired,7);
#undef ASR_PTR
        if(graph_only && present)goto done;
        if(reader){
            metadata.vid=NULL;metadata.xyz=NULL;metadata.nrm=NULL;metadata.uv=NULL;metadata.placed_uv=NULL;
            metadata.faces=NULL;metadata.boundary=NULL;metadata.repaired=NULL;
            if(memcmp(&row,&metadata,sizeof row))goto done;
        }
        ASR_PUT(&row,sizeof row);ASR_PUT(&present,sizeof present);
        io.graph_active=0;
#define ASR_ARRAY(name,count) do{if(source->name)ASR_PUT(source->name,(count)*sizeof *source->name);}while(0)
        ASR_ARRAY(vid,row.nv);ASR_ARRAY(xyz,3*row.nv);ASR_ARRAY(nrm,3*row.nv);ASR_ARRAY(uv,2*row.nv);
        ASR_ARRAY(placed_uv,2*row.nv);ASR_ARRAY(faces,3*row.nf);ASR_ARRAY(boundary,row.nv);ASR_ARRAY(repaired,row.nv);
#undef ASR_ARRAY
        io.graph_active=index_path!=NULL;
        if(index_path){char digest[65];VesSha256_hex(&io.chart,digest);io.chart_active=0;
            index.chart[c].bytes=io.written-index.chart[c].offset;memcpy(index.chart[c].sha,digest,64);}
    }
    ASR_PUT(run->rels,run->n_rels*sizeof(AsmRelation));ASR_PUT(run->corr,run->n_corr*sizeof(AsmCorr));
    if(asr_put_layer_pairs(&io,run->layers,run->n_layers) || asr_put_layer_hits(&io,run->layer_hits,run->n_layer_hits))goto done;
    if(run->chart_layer_d)ASR_PUT(run->chart_layer_d,run->n_charts*sizeof(double));
    if(run->repair_resume_size){
        if(index_path && graph_only==2){
            index.catalog_offset=io.written+sizeof(uint64_t);index.catalog_bytes=run->repair_resume_size;
            VesSha256 catalog;char digest[65];VesSha256_init(&catalog);
            VesSha256_update(&catalog,run->repair_resume,run->repair_resume_size);VesSha256_hex(&catalog,digest);
            memcpy(index.catalog_sha,digest,64);
        }
        uint64_t bytes=run->repair_resume_size;ASR_PUT(&bytes,sizeof bytes);ASR_PUT(run->repair_resume,run->repair_resume_size);
    }
    {char digest[65];VesSha256_hex(&io.sha,digest);if(fwrite(digest,1,64,io.fp)!=64)goto done;
        if(index_path){index.bytes=io.written+64;memcpy(index.source_sha,digest,64);
            VesSha256_hex(&io.graph,digest);memcpy(index.graph_sha,digest,64);}}
    rc=0;
done:
    if(!rc && fflush(io.fp))rc=-1;
#ifdef _WIN32
    if(!rc && _commit(_fileno(io.fp)))rc=-1;
#else
    if(!rc && fsync(fileno(io.fp)))rc=-1;
#endif
    if(fclose(io.fp))rc=-1;
    if(!rc){
#ifdef _WIN32
        if(!MoveFileExA(tmp,path,MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))rc=-1;
#else
        if(rename(tmp,path))rc=-1;
#endif
    }
    if(rc)remove(tmp);
    if(!rc && index_path)rc=asri_write_index(index_path,&index);
    free(index.chart);return rc;
#undef ASR_PUT
}
int AsmStore_write_run(const char *path,const AsmRun *run)
{return asr_write(path,NULL,run,NULL,NULL,0);}
int AsmStore_write_run_reader(const char *path,const AsmRun *run,AsmStoreChartReader reader,void *context)
{return asr_write(path,NULL,run,reader,context,0);}
int AsmStore_write_run_indexed(const char *path,const char *index_path,const AsmRun *run,AsmStoreChartReader reader,void *context)
{return index_path?asr_write(path,index_path,run,reader,context,0):-1;}
int AsmStore_write_run_metadata(const char *path,const char *index_path,const AsmRun *run)
{return index_path?asr_write(path,index_path,run,NULL,NULL,1):-1;}
/* Skip n payload bytes. Hashed, and so still verified, unless `seek`, which
 * leaves the digest incomplete and is used only by the graph read. */
static int asr_skip(AsRunIo *io,size_t n,int seek)
{
    if(n>io->remaining)return -1;
    if(seek){
#ifdef _WIN32
        if(n && _fseeki64(io->fp,(__int64)n,SEEK_CUR))return -1;
#else
        if(n && fseeko(io->fp,(off_t)n,SEEK_CUR))return -1;
#endif
        io->remaining-=n;return 0;
    }
    unsigned char buffer[65536];
    while(n){size_t k=n<sizeof buffer?n:sizeof buffer;if(asr_get(io,buffer,k))return -1;n-=k;}
    return 0;
}

/* mode 0: everything; 1: no chart arrays, digest not verified; 2: chart
 * arrays only where keep[c] (NULL keeps all), digest verified. */
static int asr_read(const char *path,AsmRun *run,int mode,const uint8_t *keep,uint8_t **has_uv,AsmStoreIndex *index);
int AsmStore_read_run(const char *path,AsmRun *run){return asr_read(path,run,0,NULL,NULL,NULL);}
int AsmStore_read_run_graph(const char *path,AsmRun *run,uint8_t **has_uv){return asr_read(path,run,1,NULL,has_uv,NULL);}
int AsmStore_read_run_subset(const char *path,AsmRun *run,const uint8_t *keep){return asr_read(path,run,2,keep,NULL,NULL);}

/* (v11k2, 2026-10-24) The one legacy layout the reader tolerates.  MeshPileEntry's cube origin was `long` until 2026-10-14:
 * 4 bytes under MSVC, 8 under aarch64 gcc, so a layer assembler built on the worker from the layers workspaces wrote
 * 1080-byte pile entries (path, cube id, three int64 origins, has_id, padding) against the int32_t layout's 1064, and
 * the PHerc0358 32^3 contact-split assembly (v22c aarch64, 2026-10-24) could not be read by any grow-join engine.  Only
 * the pile record may differ, and only by that layout; the origins are converted, everything else is read as written. */
#define ASR_WIDE_PILE_SIZE (MESH_PILE_MAX_PATH+24+3*8+8)
static int asr_pile_from_wide(const uint8_t *w,MeshPileEntry *e)
{
    memset(e,0,sizeof *e);memcpy(e->path,w,MESH_PILE_MAX_PATH);memcpy(e->cube_id,w+MESH_PILE_MAX_PATH,24);
    int64_t o[3];memcpy(o,w+MESH_PILE_MAX_PATH+24,sizeof o);int32_t has_id;memcpy(&has_id,w+MESH_PILE_MAX_PATH+24+24,sizeof has_id);
    for(int k=0;k<3;k++)if(o[k]<INT32_MIN || o[k]>INT32_MAX)return -1;
    e->oz=(int32_t)o[0];e->oy=(int32_t)o[1];e->ox=(int32_t)o[2];e->has_id=has_id;return 0;
}
static int asr_wide_pile_selftest(void)
{
    int failures=0;uint8_t w[ASR_WIDE_PILE_SIZE];MeshPileEntry e;memset(w,0,sizeof w);
    memcpy(w,"some/dir/z00128_y00256_x00384.vmesh",36);memcpy(w+MESH_PILE_MAX_PATH,"z00128_y00256_x00384",21);
    int64_t o[3]={128,256,384};memcpy(w+MESH_PILE_MAX_PATH+24,o,sizeof o);int32_t one=1;memcpy(w+MESH_PILE_MAX_PATH+24+24,&one,sizeof one);
    int okay=sizeof w==1080 && !asr_pile_from_wide(w,&e) && e.oz==128 && e.oy==256 && e.ox==384 && e.has_id==1 &&
             !strcmp(e.path,"some/dir/z00128_y00256_x00384.vmesh") && !strcmp(e.cube_id,"z00128_y00256_x00384");
    fprintf(stderr,"  assembly store wide pile entry (8-byte longs, 1080 bytes) converted: %s\n",okay?"ok":"FAIL");failures+=!okay;
    o[1]=(int64_t)1<<40;memcpy(w+MESH_PILE_MAX_PATH+24,o,sizeof o);
    okay=asr_pile_from_wide(w,&e)==-1;
    fprintf(stderr,"  assembly store wide pile entry with an origin past int32 refused: %s\n",okay?"ok":"FAIL");failures+=!okay;
    return failures;
}

/* (2026-11-05, vesuvius-c-4c) The pile alone: the fixed header and the pile records at the head of a checkpoint (any of
 * the four kinds, the 8-byte-long legacy pile converted); nothing after the pile is read, so the payload digest is NOT
 * verified, as in AsmStore_read_run_graph. The cross-segment export turns a chart's pile index into its cube id. */
int AsmStore_read_pile(const char *path,Arena_T arena,MeshPileEntry **pile,size_t *n_cubes,double *cube_size)
{
    if(!path || !arena || !pile || !n_cubes)return -1;
    *pile=NULL;*n_cubes=0;if(cube_size)*cube_size=0;
    FILE *fp=fopen(path,"rb");if(!fp)return -1;
    int rc=-1;char magic[8];uint64_t abi[6],expected[6],counts[7];double scalar[2];int32_t ready;MeshPileEntry *p=NULL;
    asr_abi(expected);
    if(fread(magic,1,8,fp)!=8 || fread(abi,sizeof abi,1,fp)!=1 || fread(counts,sizeof counts,1,fp)!=1 ||
       fread(scalar,sizeof scalar,1,fp)!=1 || fread(&ready,sizeof ready,1,fp)!=1)goto done;
    if(memcmp(magic,"ASMRUN01",8) && memcmp(magic,"ASMRUN02",8) && memcmp(magic,"ASMGPH01",8) && memcmp(magic,"ASMSRC01",8))goto done;
    int wide=!memcmp(abi,expected,5*sizeof *abi) && abi[5]==ASR_WIDE_PILE_SIZE && expected[5]==sizeof(MeshPileEntry) && abi[5]!=expected[5];
    if(memcmp(abi,expected,sizeof abi) && !wide)goto done;
    if(!counts[0] || counts[0]>INT32_MAX || !isfinite(scalar[0]))goto done;
    size_t n=(size_t)counts[0];p=ARENA_ALLOC(arena,n*sizeof *p);
    for(size_t i=0;i<n;i++){
        if(wide){uint8_t w[ASR_WIDE_PILE_SIZE];if(fread(w,sizeof w,1,fp)!=1 || asr_pile_from_wide(w,p+i))goto done;}
        else if(fread(p+i,sizeof *p,1,fp)!=1)goto done;
        if(!memchr(p[i].path,0,sizeof p[i].path) || !memchr(p[i].cube_id,0,sizeof p[i].cube_id))goto done;
    }
    *pile=p;*n_cubes=n;if(cube_size)*cube_size=scalar[0];rc=0;
done:
    fclose(fp);return rc;
}

static int asr_read(const char *path,AsmRun *run,int mode,const uint8_t *keep,uint8_t **has_uv,AsmStoreIndex *index)
{
    if(!path || !run || !run->arena || run->n_charts || mode<0 || mode>3)return -1;
    if(has_uv)*has_uv=NULL;
    uint8_t *uv_present=NULL;
    AsRunIo io={0};io.fp=fopen(path,"rb");if(!io.fp)return -1;
    /* A metadata walk seeks past each chart's vertex arrays. A whole-run
     * buffer refills megabytes for every small header and discards almost
     * all of them at the next seek. Keep streaming/hash reads unchanged. */
    setvbuf(io.fp,NULL,_IOFBF,mode==1?65536u:ASM_STORE_IO_BUFFER);
    int rc=-1;AsmRun candidate={0};candidate.arena=run->arena;
#ifdef _WIN32
    if(_fseeki64(io.fp,0,SEEK_END))goto done;__int64 length=_ftelli64(io.fp);
    if(length<196 || _fseeki64(io.fp,0,SEEK_SET))goto done;
#else
    if(fseeko(io.fp,0,SEEK_END))goto done;off_t length=ftello(io.fp);
    if(length<196 || fseeko(io.fp,0,SEEK_SET))goto done;
#endif
    io.remaining=(uint64_t)length-64;VesSha256_init(&io.sha);
    VesSha256_init(&io.graph);io.graph_active=index!=NULL;
    if(index){index->bytes=(uint64_t)length;}
    char magic[8];uint64_t abi[6],expected[6],counts[7];double scalar[2];int32_t ready;
#define ASR_GET(p,n) do{if(asr_get(&io,(p),(n)))goto done;}while(0)
    ASR_GET(magic,8);ASR_GET(abi,sizeof abi);asr_abi(expected);
    int wide_pile=!memcmp(abi,expected,5*sizeof *abi) && abi[5]==ASR_WIDE_PILE_SIZE && expected[5]==sizeof(MeshPileEntry) && abi[5]!=expected[5];
    int reference=!memcmp(magic,"ASMSRC01",8),graph_only=reference || !memcmp(magic,"ASMGPH01",8);
    int resume=graph_only || !memcmp(magic,"ASMRUN02",8);
    if(index)index->source_kind=reference?2:graph_only?1:0;
    if(graph_only && mode!=1 && mode!=3){fprintf(stderr,"[assembly store] geometry references require the reference reader: %s\n",path);goto done;}
    if((resume || !memcmp(magic,"ASMRUN01",8)) && memcmp(abi,expected,sizeof abi) && !wide_pile)
        fprintf(stderr,"[assembly store] %s: record sizes %llu/%llu/%llu/%llu/%llu/%llu, this build reads "
            "%llu/%llu/%llu/%llu/%llu/%llu (chart/relation/corr/layer pair/layer hit/pile entry): written by an "
            "incompatible build\n",path,(unsigned long long)abi[0],(unsigned long long)abi[1],
            (unsigned long long)abi[2],(unsigned long long)abi[3],(unsigned long long)abi[4],(unsigned long long)abi[5],
            (unsigned long long)expected[0],(unsigned long long)expected[1],(unsigned long long)expected[2],
            (unsigned long long)expected[3],(unsigned long long)expected[4],(unsigned long long)expected[5]);
    if((!resume && memcmp(magic,"ASMRUN01",8)) || (memcmp(abi,expected,sizeof abi) && !wide_pile))goto done;
    ASR_GET(counts,sizeof counts);ASR_GET(scalar,sizeof scalar);ASR_GET(&ready,sizeof ready);
    if(!counts[1] || counts[6]>1 || ready<0 || ready>1 || !isfinite(scalar[0]) || !isfinite(scalar[1]))goto done;
    for(int i=0;i<6;i++)if(counts[i]>INT32_MAX)goto done;
    candidate.n_cubes=(size_t)counts[0];candidate.n_charts=candidate.cap_charts=(size_t)counts[1];
    candidate.n_rels=candidate.cap_rels=(size_t)counts[2];candidate.n_corr=candidate.cap_corr=(size_t)counts[3];
    candidate.n_layers=candidate.cap_layers=(size_t)counts[4];candidate.n_layer_hits=candidate.cap_layer_hits=(size_t)counts[5];
    candidate.cube_size=scalar[0];candidate.layer_d_global=scalar[1];candidate.continuity_ready=ready;
#define ASR_ALLOC(name,count) do{size_t n=(size_t)(count);if(n>io.remaining/sizeof *candidate.name)goto done;candidate.name=ARENA_ALLOC(run->arena,n*sizeof *candidate.name);ASR_GET(candidate.name,n*sizeof *candidate.name);}while(0)
    if(wide_pile){
        size_t n=candidate.n_cubes;if(n>io.remaining/ASR_WIDE_PILE_SIZE)goto done;
        candidate.pile=ARENA_ALLOC(run->arena,n*sizeof *candidate.pile);uint8_t wide[ASR_WIDE_PILE_SIZE];
        for(size_t i=0;i<n;i++){ASR_GET(wide,sizeof wide);if(asr_pile_from_wide(wide,candidate.pile+i))goto done;}
        fprintf(stderr,"[assembly store] %s: %zu pile entries read from the 8-byte-long layout (1080 bytes) and converted\n",path,n);
    }else ASR_ALLOC(pile,candidate.n_cubes);
    for(size_t i=0;i<candidate.n_cubes;i++)if(!memchr(candidate.pile[i].path,0,sizeof candidate.pile[i].path) || !memchr(candidate.pile[i].cube_id,0,sizeof candidate.pile[i].cube_id))goto done;
    if(candidate.n_charts>io.remaining/(sizeof(AsmChart)+4))goto done;
    candidate.charts=ARENA_CALLOC(run->arena,candidate.n_charts,sizeof(AsmChart));
    if(index){index->charts=candidate.n_charts;index->chart=ARENA_CALLOC(run->arena,candidate.n_charts,sizeof *index->chart);}
    if(has_uv)uv_present=ARENA_CALLOC(run->arena,candidate.n_charts,1);
    for(size_t c=0;c<candidate.n_charts;c++){
        uint64_t record_start=(uint64_t)length-64-io.remaining;
        if(index){VesSha256_init(&io.chart);io.chart_active=1;}
        AsmChart *row=candidate.charts+c;uint32_t present;ASR_GET(row,sizeof *row);ASR_GET(&present,sizeof present);
        if(row->id!=(int32_t)c || row->nv>INT32_MAX || row->nf>INT32_MAX || present>255 ||
            row->vid || row->xyz || row->nrm || row->uv || row->placed_uv || row->faces || row->boundary || row->repaired)goto done;
        int store=mode==0 || (mode==2 && (!keep || keep[c]));
        if(uv_present)uv_present[c]=(present&(1u<<3))!=0;
        io.graph_active=0;
#define ASR_ARRAY(name,count,bit) do{if(present&(1u<<(bit))){size_t n=(size_t)(count);if(n>io.remaining/sizeof *row->name)goto done; \
            if(store){row->name=ARENA_ALLOC(run->arena,n*sizeof *row->name);ASR_GET(row->name,n*sizeof *row->name);} \
            else if(asr_skip(&io,n*sizeof *row->name,mode==1))goto done;}}while(0)
        ASR_ARRAY(vid,row->nv,0);ASR_ARRAY(xyz,3*row->nv,1);ASR_ARRAY(nrm,3*row->nv,2);ASR_ARRAY(uv,2*row->nv,3);
        ASR_ARRAY(placed_uv,2*row->nv,4);ASR_ARRAY(faces,3*row->nf,5);ASR_ARRAY(boundary,row->nv,6);ASR_ARRAY(repaired,row->nv,7);
#undef ASR_ARRAY
        io.graph_active=index!=NULL;
        if(index){char digest[65];VesSha256_hex(&io.chart,digest);io.chart_active=0;
            index->chart[c].offset=record_start;index->chart[c].bytes=(uint64_t)length-64-io.remaining-record_start;
            memcpy(index->chart[c].sha,digest,64);}
        if(graph_only && present)goto done;
        if(!store){
            /* the record must still carry the geometry a stored chart would need */
            if(!graph_only && ((row->nv && !(present&(1u<<1))) || (row->nf && !(present&(1u<<5)))))goto done;
            continue;
        }
        if((row->nv && !row->xyz) || (row->nf && !row->faces))goto done;
        for(size_t k=0;k<3*row->nf;k++)if(row->faces[k]<0 || (size_t)row->faces[k]>=row->nv)goto done;
    }
    ASR_ALLOC(rels,candidate.n_rels);ASR_ALLOC(corr,candidate.n_corr);
    ASR_ALLOC(layers,candidate.n_layers);ASR_ALLOC(layer_hits,candidate.n_layer_hits);
    if(counts[6])ASR_ALLOC(chart_layer_d,candidate.n_charts);
    if(resume){
        uint64_t bytes=0;ASR_GET(&bytes,sizeof bytes);if(bytes>io.remaining || bytes>SIZE_MAX)goto done;
        if(index && reference){index->catalog_offset=(uint64_t)length-64-io.remaining;index->catalog_bytes=bytes;}
        candidate.repair_resume_size=(size_t)bytes;ASR_ALLOC(repair_resume,candidate.repair_resume_size);
        if(index && reference){
            VesSha256 catalog;char digest[65];VesSha256_init(&catalog);
            VesSha256_update(&catalog,candidate.repair_resume,candidate.repair_resume_size);VesSha256_hex(&catalog,digest);
            memcpy(index->catalog_sha,digest,64);
        }
    }
    {char stored[64],digest[65];if(io.remaining || fread(stored,1,64,io.fp)!=64 || fgetc(io.fp)!=EOF || ferror(io.fp))goto done;
        VesSha256_hex(&io.sha,digest);if(mode!=1 && memcmp(stored,digest,64))goto done;
        if(index){memcpy(index->source_sha,stored,64);VesSha256_hex(&io.graph,digest);memcpy(index->graph_sha,digest,64);}}
    for(size_t i=0;i<candidate.n_rels;i++){
        const AsmRelation *r=candidate.rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=candidate.n_charts || (size_t)r->b>=candidate.n_charts || r->corr_count<0 ||
           (r->corr_count && (r->corr_first<0 || (size_t)r->corr_first>candidate.n_corr || (size_t)r->corr_count>candidate.n_corr-(size_t)r->corr_first)))goto done;
    }
    asr_clean_layer_padding(&candidate);
    *run=candidate;if(has_uv)*has_uv=uv_present;rc=0;
done:
    if(fclose(io.fp))rc=-1;return rc;
#undef ASR_GET
#undef ASR_ALLOC
}

#include "asm_store_index.inc"
