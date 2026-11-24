/* Chart-addressable view of a verified ASR. Source geometry is never copied
 * into per-job packets, and a mapper never scans an entire 21^3 checkpoint. */
static int asrc_setup(AsmStoreIndex *index,const AsmRun *graph,Arena_T arena,unsigned depth);
static int asrc_graph(const AsmStoreIndex *index,AsmRun *graph,uint8_t **has_uv);
static int asrc_chart(const AsmStoreIndex *index,size_t chart,Arena_T arena,AsmChart *out);
static AsmStoreIndex *asri_open(Arena_T arena,const char *path,const char *index_path,unsigned depth);
static int asri_seek(FILE *fp,uint64_t offset)
{
#ifdef _WIN32
    return offset>INT64_MAX?-1:_fseeki64(fp,(__int64)offset,SEEK_SET);
#else
    return offset>INT64_MAX?-1:fseeko(fp,(off_t)offset,SEEK_SET);
#endif
}

static int asri_length(FILE *fp,uint64_t *length)
{
#ifdef _WIN32
    if(_fseeki64(fp,0,SEEK_END))return -1;__int64 n=_ftelli64(fp);
#else
    if(fseeko(fp,0,SEEK_END))return -1;off_t n=ftello(fp);
#endif
    if(n<0)return -1;*length=(uint64_t)n;return 0;
}

static int asri_publish(FILE *fp,int okay,const char *tmp,const char *path)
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

static int asri_write_index(const char *index_path,const AsmStoreIndex *index)
{
    char tmp[2048];if(snprintf(tmp,sizeof tmp,"%s.tmp",index_path)>=(int)sizeof tmp)return -1;
    ves_ensure_parent_dir(index_path);AsRunIo io={0};io.fp=fopen(tmp,"wb");if(!io.fp)return -1;
    VesSha256_init(&io.sha);uint64_t sizes[]={sizeof(AsmChart),sizeof(AsrChartIndex),index->bytes,index->charts};
    int okay=!asr_put(&io,index->catalog_bytes?"ASRIDX02":"ASRIDX01",8) && !asr_put(&io,sizes,sizeof sizes) &&
        !asr_put(&io,index->source_sha,64) && !asr_put(&io,index->graph_sha,64) &&
        !asr_put(&io,index->chart,(size_t)index->charts*sizeof *index->chart);
    if(okay && index->catalog_bytes)okay=!asr_put(&io,&index->catalog_offset,sizeof index->catalog_offset) &&
        !asr_put(&io,&index->catalog_bytes,sizeof index->catalog_bytes) && !asr_put(&io,index->catalog_sha,64);
    char digest[65];VesSha256_hex(&io.sha,digest);
    if(okay && fwrite(digest,1,64,io.fp)!=64)okay=0;
    return asri_publish(io.fp,okay,tmp,index_path);
}

static int asri_create(const char *path,const char *index_path,AsmRun *run,int geometry,uint8_t **has_uv)
{
    AsmStoreIndex index={0};
    /* Mode 3 hashes all source geometry while retaining metadata only. */
    if(!index_path || asr_read(path,run,geometry?0:3,NULL,has_uv,&index))return -1;
    if(index.source_kind==2){
        index.path=(char *)path;
        if(asrc_setup(&index,run,run->arena,0) || asrc_graph(&index,run,has_uv))return -1;
    }
    return asri_write_index(index_path,&index);
}

int AsmStore_read_and_index(const char *path,const char *index_path,AsmRun *run)
{return asri_create(path,index_path,run,1,NULL);}

int AsmStore_index_only(const char *path,const char *index_path,AsmRun *run,uint8_t **has_uv)
{return asri_create(path,index_path,run,0,has_uv);}

static AsmStoreIndex *asri_open(Arena_T arena,const char *path,const char *index_path,unsigned depth)
{
    if(!arena || !path || !index_path || depth>64)return NULL;
    AsRunIo io={0};io.fp=fopen(index_path,"rb");if(!io.fp)return NULL;
    AsmStoreIndex *out=NULL;uint64_t length=0,sizes[4];char magic[8],stored[64],digest[65];
    if(asri_length(io.fp,&length) || length<232 || asri_seek(io.fp,0))goto done;
    io.remaining=length-64;VesSha256_init(&io.sha);
    if(asr_get(&io,magic,8))goto done;int catalog_index=!memcmp(magic,"ASRIDX02",8);
    if((!catalog_index && memcmp(magic,"ASRIDX01",8)) || asr_get(&io,sizes,sizeof sizes) ||
       sizes[0]!=sizeof(AsmChart) || sizes[1]!=sizeof(AsrChartIndex) || sizes[2]<196 || !sizes[3] || sizes[3]>INT32_MAX ||
       sizes[3]>(io.remaining-128)/sizeof(AsrChartIndex))goto done;
    AsmStoreIndex *index=ARENA_CALLOC(arena,1,sizeof *index);index->bytes=sizes[2];index->charts=sizes[3];
    index->path=ARENA_ALLOC(arena,strlen(path)+1);strcpy(index->path,path);
    index->chart=ARENA_ALLOC(arena,(size_t)index->charts*sizeof *index->chart);
    if(asr_get(&io,index->source_sha,64) || asr_get(&io,index->graph_sha,64) ||
       asr_get(&io,index->chart,(size_t)index->charts*sizeof *index->chart))goto done;
    if(catalog_index && (asr_get(&io,&index->catalog_offset,sizeof index->catalog_offset) ||
        asr_get(&io,&index->catalog_bytes,sizeof index->catalog_bytes) || asr_get(&io,index->catalog_sha,64) ||
        !index->catalog_bytes || index->catalog_offset<sizeof(uint64_t) || index->catalog_offset>index->bytes-64 ||
        index->catalog_bytes!=index->bytes-64-index->catalog_offset))goto done;
    if(io.remaining || fread(stored,1,64,io.fp)!=64 || fgetc(io.fp)!=EOF)goto done;
    VesSha256_hex(&io.sha,digest);if(memcmp(stored,digest,64))goto done;
    for(size_t c=0;c<index->charts;c++){
        const AsrChartIndex *e=index->chart+c;
        if(e->offset>index->bytes-64 || e->bytes>index->bytes-64-e->offset || e->bytes<sizeof(AsmChart)+4 ||
           (c && e->offset!=index->chart[c-1].offset+index->chart[c-1].bytes))goto done;
    }
    FILE *source=fopen(path,"rb");if(!source)goto done;
    int valid=!asri_length(source,&length) && length==index->bytes && !asri_seek(source,length-64) &&
        fread(stored,1,64,source)==64 && !memcmp(stored,index->source_sha,64);
    if(valid){
        valid=!asri_seek(source,0) && fread(magic,1,8,source)==8;
        index->source_kind=!memcmp(magic,"ASMSRC01",8)?2:!memcmp(magic,"ASMGPH01",8)?1:0;
    }
    if(fclose(source))valid=0;
    if(catalog_index && index->source_kind!=2)valid=0;
    if(valid && index->source_kind==2){
        Arena_T scratch=Arena_new();AsmRun graph={0};graph.arena=scratch;AsmStoreIndex actual={0};
        if(catalog_index){
            /* A mapper needs the chart directory, not every relation/layer
             * record in the parent. The separately hashed catalog is read
             * directly; index_graph independently checks the complete graph
             * when the planner or reducer actually needs it. */
            FILE *f=fopen(path,"rb");valid=f!=NULL;uint64_t bytes=0;
            if(valid)valid=!asri_seek(f,index->catalog_offset-sizeof bytes) && fread(&bytes,sizeof bytes,1,f)==1 &&
                bytes==index->catalog_bytes && bytes<=SIZE_MAX;
            if(valid){
                graph.repair_resume_size=(size_t)bytes;graph.repair_resume=ARENA_ALLOC(scratch,(size_t)bytes);
                valid=fread(graph.repair_resume,1,(size_t)bytes,f)==(size_t)bytes;
                if(valid){VesSha256 sha;VesSha256_init(&sha);VesSha256_update(&sha,graph.repair_resume,(size_t)bytes);
                    VesSha256_hex(&sha,digest);valid=!memcmp(digest,index->catalog_sha,64);}
            }
            if(f && fclose(f))valid=0;
        }else{
            /* Read early prototype catalogs once through the original
             * checked path. Reindexing them upgrades the index without
             * modifying the source artifact or touching child geometry. */
            valid=!asr_read(path,&graph,3,NULL,NULL,&actual) && actual.bytes==index->bytes && actual.charts==index->charts &&
                !memcmp(actual.source_sha,index->source_sha,64) && !memcmp(actual.graph_sha,index->graph_sha,64);
        }
        if(valid)valid=!asrc_setup(index,&graph,arena,depth);
        Arena_dispose(&scratch);
    }
    if(valid)out=index;
done:
    if(fclose(io.fp))out=NULL;return out;
}

AsmStoreIndex *AsmStore_open_index(Arena_T arena,const char *path,const char *index_path)
{return asri_open(arena,path,index_path,0);}

int AsmStore_index_graph(const AsmStoreIndex *index,AsmRun *run,uint8_t **has_uv)
{
    if(!index || !run)return -1;
    AsmStoreIndex actual={0};AsmRun candidate={0};candidate.arena=run->arena;
    if(asr_read(index->path,&candidate,1,NULL,has_uv,&actual) || actual.bytes!=index->bytes || actual.charts!=index->charts ||
       memcmp(actual.source_sha,index->source_sha,64) || memcmp(actual.graph_sha,index->graph_sha,64))return -1;
    if(index->source_kind==2 && asrc_graph(index,&candidate,has_uv))return -1;
    *run=candidate;return 0;
}

static int asri_chart(const AsmStoreIndex *index,size_t chart,Arena_T arena,AsmChart *out,int metadata)
{
    if(!index || chart>=index->charts || !arena || !out)return -1;
    const AsrChartIndex *entry=index->chart+chart;
    AsRunIo io={0};io.fp=fopen(index->path,"rb");if(!io.fp)return -1;
    /* The 16 MiB whole-run write buffer is disastrous for chart-addressed
     * reads: fetching a small header reads that entire buffer, then closing
     * the file discards almost all of it. Thousands of sub-MiB charts caused
     * tens of GiB of redundant read-ahead in one bounded finalizer. Bulk array
     * reads still go directly through fread; bound only its small-read cache. */
    size_t read_buffer=entry->bytes<65536?(size_t)entry->bytes:65536;
    setvbuf(io.fp,NULL,_IOFBF,read_buffer);
    int rc=-1;AsmChart row={0};uint32_t present=0;char digest[65];
    if(asri_seek(io.fp,entry->offset))goto done;
    io.remaining=entry->bytes;VesSha256_init(&io.sha);
    if(asr_get(&io,&row,sizeof row) || asr_get(&io,&present,sizeof present) || row.id!=(int32_t)chart ||
       row.nv>INT32_MAX || row.nf>INT32_MAX || present>255 || row.vid || row.xyz || row.nrm || row.uv ||
       row.placed_uv || row.faces || row.boundary || row.repaired)goto done;
#define ASRI_ARRAY(name,count,bit) do{if(present&(1u<<(bit))){size_t n=(size_t)(count); \
    if(n>io.remaining/sizeof *row.name)goto done;row.name=ARENA_ALLOC(arena,n*sizeof *row.name); \
    if(asr_get(&io,row.name,n*sizeof *row.name))goto done;}}while(0)
    ASRI_ARRAY(vid,row.nv,0);ASRI_ARRAY(xyz,3*row.nv,1);ASRI_ARRAY(nrm,3*row.nv,2);ASRI_ARRAY(uv,2*row.nv,3);
    ASRI_ARRAY(placed_uv,2*row.nv,4);ASRI_ARRAY(faces,3*row.nf,5);ASRI_ARRAY(boundary,row.nv,6);ASRI_ARRAY(repaired,row.nv,7);
#undef ASRI_ARRAY
    VesSha256_hex(&io.sha,digest);
    if(io.remaining || memcmp(digest,entry->sha,64) || (metadata && present) ||
       (!metadata && ((row.nv && !row.xyz) || (row.nf && !row.faces))))goto done;
    if(!metadata)for(size_t k=0;k<3*row.nf;k++)if(row.faces[k]<0 || (size_t)row.faces[k]>=row.nv)goto done;
    *out=row;rc=0;
done:
    if(fclose(io.fp))rc=-1;return rc;
}

int AsmStore_index_chart(const AsmStoreIndex *index,size_t chart,Arena_T arena,AsmChart *out)
{
    if(!index || chart>=index->charts || !arena || !out)return -1;
    return index->source_kind==2?asrc_chart(index,chart,arena,out):asri_chart(index,chart,arena,out,0);
}

static int asri_subset(const AsmStoreIndex *index,const AsmRun *graph,const uint8_t *keep,AsmRun *out,size_t **global,int geometry)
{
    if(!graph || !keep || !out || !out->arena || out->n_charts ||
        (index && graph->n_charts!=index->charts) || (geometry && !index))return -1;
    Arena_T arena=out->arena;AsmRun r={0};r.arena=arena;r.cube_size=graph->cube_size;
    r.layer_d_global=graph->layer_d_global;r.continuity_ready=graph->continuity_ready;
    int32_t *map=ARENA_ALLOC(arena,graph->n_charts*sizeof *map);
    for(size_t c=0;c<graph->n_charts;c++)map[c]=keep[c]?(int32_t)r.n_charts++:-1;
    if(!r.n_charts)return -1;r.cap_charts=r.n_charts;
    size_t *ids=ARENA_ALLOC(arena,r.n_charts*sizeof *ids);
    r.charts=ARENA_CALLOC(arena,r.n_charts,sizeof *r.charts);
    int32_t *cubes=ARENA_ALLOC(arena,(graph->n_cubes?graph->n_cubes:1)*sizeof *cubes);
    for(size_t c=0;c<graph->n_cubes;c++)cubes[c]=-1;
    for(size_t c=0;c<graph->n_charts;c++)if(keep[c]){
        size_t k=(size_t)map[c];ids[k]=c;
        if(geometry){if(AsmStore_index_chart(index,c,arena,r.charts+k))return -1;}
        else{
            AsmChart *ch=r.charts+k;*ch=graph->charts[c];
            ch->vid=NULL;ch->xyz=NULL;ch->nrm=NULL;ch->uv=NULL;ch->placed_uv=NULL;
            ch->faces=NULL;ch->boundary=NULL;ch->repaired=NULL;
        }
        AsmChart *ch=r.charts+k;ch->id=(int32_t)k;
        ch->parent=ch->parent>=0 && (size_t)ch->parent<graph->n_charts?map[ch->parent]:-1;
        ch->placement_parent=ch->placement_parent>=0 && (size_t)ch->placement_parent<graph->n_charts?map[ch->placement_parent]:-1;
        if(!graph->n_cubes)ch->cube=-1;
        if(ch->cube>=0){
            if((size_t)ch->cube>=graph->n_cubes)return -1;
            if(cubes[ch->cube]<0)cubes[ch->cube]=(int32_t)r.n_cubes++;
        }
    }
    r.pile=ARENA_ALLOC(arena,(r.n_cubes?r.n_cubes:1)*sizeof *r.pile);
    for(size_t c=0;c<graph->n_cubes;c++)if(cubes[c]>=0)r.pile[cubes[c]]=graph->pile[c];
    for(size_t c=0;c<r.n_charts;c++)if(r.charts[c].cube>=0)r.charts[c].cube=cubes[r.charts[c].cube];
    if(graph->chart_layer_d){r.chart_layer_d=ARENA_ALLOC(arena,r.n_charts*sizeof *r.chart_layer_d);
        for(size_t c=0;c<r.n_charts;c++)r.chart_layer_d[c]=graph->chart_layer_d[ids[c]];}
    for(size_t i=0;i<graph->n_rels;i++){
        const AsmRelation *a=graph->rels+i;
        if(a->a<0 || a->b<0 || (size_t)a->a>=graph->n_charts || (size_t)a->b>=graph->n_charts)return -1;
        if(map[a->a]>=0 && map[a->b]>=0){r.n_rels++;r.n_corr+=(size_t)a->corr_count;}
    }
    if(r.n_corr>INT32_MAX)return -1;r.cap_rels=r.n_rels;r.cap_corr=r.n_corr;
    r.rels=ARENA_ALLOC(arena,(r.n_rels?r.n_rels:1)*sizeof *r.rels);
    r.corr=ARENA_ALLOC(arena,(r.n_corr?r.n_corr:1)*sizeof *r.corr);
    size_t nr=0,nw=0;
    for(size_t i=0;i<graph->n_rels;i++){
        const AsmRelation *a=graph->rels+i;if(map[a->a]<0 || map[a->b]<0)continue;
        AsmRelation b=*a;b.a=map[a->a];b.b=map[a->b];b.corr_first=(int32_t)nw;r.rels[nr++]=b;
        if(a->corr_count)memcpy(r.corr+nw,graph->corr+a->corr_first,(size_t)a->corr_count*sizeof *r.corr);
        nw+=(size_t)a->corr_count;
    }
    for(size_t i=0;i<graph->n_layers;i++){
        const AsmLayerPair *a=graph->layers+i;
        if(a->a<0 || a->b<0 || (size_t)a->a>=graph->n_charts || (size_t)a->b>=graph->n_charts || a->hit_count<0 ||
            (a->hit_count && (a->hit_first<0 || (size_t)a->hit_first>graph->n_layer_hits ||
             (size_t)a->hit_count>graph->n_layer_hits-(size_t)a->hit_first)))return -1;
        if(map[a->a]>=0 && map[a->b]>=0){r.n_layers++;r.n_layer_hits+=(size_t)a->hit_count;}
    }
    if(r.n_layer_hits>INT32_MAX)return -1;r.cap_layers=r.n_layers;r.cap_layer_hits=r.n_layer_hits;
    r.layers=ARENA_ALLOC(arena,(r.n_layers?r.n_layers:1)*sizeof *r.layers);
    r.layer_hits=ARENA_ALLOC(arena,(r.n_layer_hits?r.n_layer_hits:1)*sizeof *r.layer_hits);
    size_t nl=0,nh=0;
    for(size_t i=0;i<graph->n_layers;i++){
        const AsmLayerPair *a=graph->layers+i;if(map[a->a]<0 || map[a->b]<0)continue;
        AsmLayerPair b=*a;b.a=map[a->a];b.b=map[a->b];b.hit_first=(int32_t)nh;r.layers[nl++]=b;
        for(int32_t j=0;j<a->hit_count;j++){
            AsmLayerHit h=graph->layer_hits[(size_t)a->hit_first+(size_t)j];
            if(h.a<0 || h.b<0 || (size_t)h.a>=graph->n_charts || (size_t)h.b>=graph->n_charts || map[h.a]<0 || map[h.b]<0)return -1;
            h.a=map[h.a];h.b=map[h.b];r.layer_hits[nh++]=h;
        }
    }
    *out=r;if(global)*global=ids;return 0;
}

int AsmStore_index_subset(const AsmStoreIndex *index,const AsmRun *graph,const uint8_t *keep,AsmRun *out,size_t **global)
{return asri_subset(index,graph,keep,out,global,1);}

int AsmStore_graph_subset(const AsmRun *graph,const uint8_t *keep,AsmRun *out,size_t **global)
{return asri_subset(NULL,graph,keep,out,global,0);}

typedef struct AsriSubsetReader {
    const AsmStoreIndex *index;const AsmRun *metadata;const size_t *global;Arena_T arena;AsmChart chart;
} AsriSubsetReader;
static int asri_subset_chart(void *context,size_t c,const AsmChart **out)
{
    AsriSubsetReader *r=context;AsmChart source;Arena_free(r->arena);
    if(c>=r->metadata->n_charts || AsmStore_index_chart(r->index,r->global[c],r->arena,&source) ||
       source.nv!=r->metadata->charts[c].nv || source.nf!=r->metadata->charts[c].nf)return -1;
    r->chart=r->metadata->charts[c];
    r->chart.vid=source.vid;r->chart.xyz=source.xyz;r->chart.nrm=source.nrm;r->chart.uv=source.uv;
    r->chart.placed_uv=source.placed_uv;r->chart.faces=source.faces;r->chart.boundary=source.boundary;r->chart.repaired=source.repaired;
    *out=&r->chart;return 0;
}
int AsmStore_write_index_subset(const char *path,const AsmStoreIndex *index,const AsmRun *graph,
                                const uint8_t *keep,AsmRun *out,size_t **global)
{
    size_t *ids=NULL;if(asri_subset(index,graph,keep,out,&ids,0))return -1;
    AsriSubsetReader reader={0};reader.index=index;reader.metadata=out;reader.global=ids;reader.arena=Arena_new();
    int rc=AsmStore_write_run_reader(path,out,asri_subset_chart,&reader);Arena_dispose(&reader.arena);
    if(!rc && global)*global=ids;return rc;
}

#include "asm_store_sources.inc"
