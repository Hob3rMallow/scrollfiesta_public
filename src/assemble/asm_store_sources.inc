/* Geometry catalogs for spatial parents. The parent owns graph state and
 * witness numbering, while immutable child indices own the actual arrays.
 * This is intentionally a source format, not an assembly certificate. */
typedef struct AsrSourceHeader {
    char magic[8];uint64_t version,source_size,ref_size,sources,charts;
} AsrSourceHeader;
typedef struct AsrSourceRow {
    uint64_t charts;
    char path[2048],index[2048],payload[64],index_sha[64];
} AsrSourceRow;
typedef struct AsrSourceRef {uint64_t source,chart,has_uv;} AsrSourceRef;
struct AsrSourceCatalog {
    size_t count;
    AsrSourceRow *row;
    AsrSourceRef *ref;
    AsmStoreIndex **child;
};

#ifndef _WIN32
/* aarch64/POSIX portability: _fullpath() makes an absolute path whether or not it exists; realpath() needs it to
   exist (hbp_partition canonicalises its output directory before creating it, so the leaf partition failed on Linux).
   An existing path resolves exactly as before (realpath); a missing one = its parent's absolute path + its last
   component. */
static int asrc_posix_fullpath(const char *path,char *out,size_t size)
{
    char *a=realpath(path,NULL);
    if(a){int rc=snprintf(out,size,"%s",a)>=(int)size?-1:0;free(a);return rc;}
    char tmp[4096],parent[4096],pabs[4096];size_t n=strlen(path);
    if(!n || n>=sizeof tmp)return -1;
    memcpy(tmp,path,n+1);while(n>1 && tmp[n-1]=='/')tmp[--n]=0;
    char *slash=strrchr(tmp,'/');const char *leaf;
    if(slash){leaf=slash+1;if(slash==tmp)strcpy(parent,"/");else{*slash=0;strcpy(parent,tmp);}}
    else{leaf=tmp;strcpy(parent,".");}
    if(!*leaf || !strcmp(leaf,".") || !strcmp(leaf,".."))return -1;
    if(asrc_posix_fullpath(parent,pabs,sizeof pabs))return -1;
    return snprintf(out,size,"%s%s%s",pabs,strcmp(pabs,"/")?"/":"",leaf)>=(int)size?-1:0;
}
#endif
static int asrc_absolute(const char *path,char out[2048])
{
#ifdef _WIN32
    return _fullpath(out,path,2048)?0:-1;
#else
    return asrc_posix_fullpath(path,out,2048);
#endif
}

static int asrc_target(const char *path,char out[2048])
{
#ifdef _WIN32
    return asrc_absolute(path,out);
#else
    if(!asrc_absolute(path,out))return 0;
    char parent[2048],absolute[2048];if(snprintf(parent,sizeof parent,"%s",path)>=(int)sizeof parent)return -1;
    char *slash=strrchr(parent,'/');const char *name=path;
    if(slash){*slash=0;name=slash+1;}else strcpy(parent,".");
    if(asrc_absolute(*parent?parent:"/",absolute))return -1;
    return snprintf(out,2048,"%s/%s",absolute,name)>=2048?-1:0;
#endif
}

static int asrc_same(const char *a,const char *b)
{
#ifdef _WIN32
    return !_stricmp(a,b);
#else
    return !strcmp(a,b);
#endif
}

static int asrc_digest(const char *path,char digest[64])
{
    FILE *fp=fopen(path,"rb");if(!fp)return -1;uint64_t bytes=0;
    int okay=!asri_length(fp,&bytes) && bytes>=64 && !asri_seek(fp,bytes-64) && fread(digest,1,64,fp)==64;
    for(int i=0;i<64 && okay;i++)okay=(digest[i]>='0' && digest[i]<='9') || (digest[i]>='a' && digest[i]<='f');
    if(fclose(fp))okay=0;return okay?0:-1;
}

static int asrc_physical(const AsmChart *a,const AsmChart *b)
{
    return a->nv==b->nv && a->nf==b->nf && a->comp==b->comp && a->n_flipped==b->n_flipped &&
        !memcmp(&a->area3d,&b->area3d,sizeof(double)) && !memcmp(&a->area_uv,&b->area_uv,sizeof(double)) &&
        !memcmp(&a->sigma_lo,&b->sigma_lo,sizeof(double)) && !memcmp(&a->sigma_hi,&b->sigma_hi,sizeof(double)) &&
        !memcmp(&a->stress_frac,&b->stress_frac,sizeof(double)) &&
        !memcmp(a->centroid,b->centroid,sizeof a->centroid) && !memcmp(a->bbox_lo,b->bbox_lo,sizeof a->bbox_lo) &&
        !memcmp(a->bbox_hi,b->bbox_hi,sizeof a->bbox_hi);
}

static int asrc_setup(AsmStoreIndex *index,const AsmRun *graph,Arena_T arena,unsigned depth)
{
    if(index->source_kind!=2 || graph->repair_resume_size<sizeof(AsrSourceHeader))return -1;
    AsrSourceHeader h;memcpy(&h,graph->repair_resume,sizeof h);
    size_t bytes=graph->repair_resume_size-sizeof h;
    if(memcmp(h.magic,"ASRCAT01",8) || h.version!=1 || h.source_size!=sizeof(AsrSourceRow) ||
        h.ref_size!=sizeof(AsrSourceRef) || !h.sources || h.sources>INT32_MAX || h.charts!=index->charts ||
        h.sources>bytes/sizeof(AsrSourceRow))return -1;
    bytes-=(size_t)h.sources*sizeof(AsrSourceRow);
    if(h.charts>bytes/sizeof(AsrSourceRef) || bytes!=(size_t)h.charts*sizeof(AsrSourceRef))return -1;
    AsrSourceCatalog *s=ARENA_CALLOC(arena,1,sizeof *s);s->count=(size_t)h.sources;
    s->row=ARENA_ALLOC(arena,s->count*sizeof *s->row);
    s->ref=ARENA_ALLOC(arena,(size_t)h.charts*sizeof *s->ref);
    s->child=ARENA_CALLOC(arena,s->count,sizeof *s->child);
    const uint8_t *at=graph->repair_resume+sizeof h;
    memcpy(s->row,at,s->count*sizeof *s->row);at+=s->count*sizeof *s->row;
    memcpy(s->ref,at,(size_t)h.charts*sizeof *s->ref);
    char parent[2048];if(asrc_absolute(index->path,parent))return -1;
    for(size_t i=0;i<s->count;i++){
        const AsrSourceRow *r=s->row+i;char digest[64],child[2048];
        if(!memchr(r->path,0,sizeof r->path) || !memchr(r->index,0,sizeof r->index) || !r->charts ||
            r->charts>INT32_MAX || asrc_absolute(r->path,child) || asrc_same(parent,child) ||
            asrc_digest(r->index,digest) || memcmp(digest,r->index_sha,64))return -1;
        AsmStoreIndex *src=asri_open(arena,r->path,r->index,depth+1);
        if(!src || src->source_kind==1 || src->charts!=r->charts || memcmp(src->source_sha,r->payload,64))return -1;
        s->child[i]=src;
    }
    for(size_t c=0;c<index->charts;c++){
        const AsrSourceRef *r=s->ref+c;
        if(r->source>=s->count || r->chart>=s->child[r->source]->charts || r->has_uv>1)return -1;
    }
    index->sources=s;return 0;
}

static int asrc_graph(const AsmStoreIndex *index,AsmRun *graph,uint8_t **has_uv)
{
    if(!index->sources || graph->n_charts!=index->charts)return -1;
    if(has_uv){
        if(!*has_uv)*has_uv=ARENA_ALLOC(graph->arena,graph->n_charts);
        for(size_t c=0;c<graph->n_charts;c++)(*has_uv)[c]=(uint8_t)index->sources->ref[c].has_uv;
    }
    /* A source catalog is not an inherited repair proposal. Its identity
     * already lives in the source/index checksums used by the map planner. */
    graph->repair_resume=NULL;graph->repair_resume_size=0;return 0;
}

static int asrc_chart(const AsmStoreIndex *index,size_t c,Arena_T arena,AsmChart *out)
{
    const AsrSourceCatalog *s=index->sources;if(!s)return -1;
    const AsrSourceRef *r=s->ref+c;AsmChart row,geometry;
    if(asri_chart(index,c,arena,&row,1) || AsmStore_index_chart(s->child[r->source],(size_t)r->chart,arena,&geometry) ||
        !asrc_physical(&row,&geometry) || (uint64_t)(geometry.uv!=NULL)!=r->has_uv)return -1;
    row.vid=geometry.vid;row.xyz=geometry.xyz;row.nrm=geometry.nrm;row.uv=geometry.uv;
    row.placed_uv=geometry.placed_uv;row.faces=geometry.faces;row.boundary=geometry.boundary;row.repaired=geometry.repaired;
    *out=row;return 0;
}

static int asrc_overwrites(const AsmStoreIndex *index,const char *index_path,const char *out,const char *out_index)
{
    char source[2048],idx[2048];
    if(asrc_absolute(index->path,source) || asrc_absolute(index_path,idx))return 1;
    if(asrc_same(source,out) || asrc_same(source,out_index) || asrc_same(idx,out) || asrc_same(idx,out_index))return 1;
    if(index->sources)for(size_t i=0;i<index->sources->count;i++)
        if(asrc_overwrites(index->sources->child[i],index->sources->row[i].index,out,out_index))return 1;
    return 0;
}

int AsmStore_write_reference_graph(const char *path,const char *index_path,const AsmRun *graph,
    const AsmStoreSource *sources,size_t source_count,const AsmStoreChartRef *refs)
{
    if(!path || !index_path || !graph || !sources || !refs || !source_count || source_count>INT32_MAX ||
        !graph->n_charts || graph->n_charts>INT32_MAX || graph->repair_resume_size ||
        source_count>SIZE_MAX/sizeof(AsrSourceRow) || graph->n_charts>SIZE_MAX/sizeof(AsrSourceRef))return -1;
    size_t source_bytes=source_count*sizeof(AsrSourceRow),ref_bytes=graph->n_charts*sizeof(AsrSourceRef);
    if(source_bytes>SIZE_MAX-sizeof(AsrSourceHeader) || ref_bytes>SIZE_MAX-sizeof(AsrSourceHeader)-source_bytes)return -1;
    for(size_t c=0;c<graph->n_charts;c++){
        const AsmChart *ch=graph->charts+c;
        if(ch->id!=(int32_t)c || ch->vid || ch->xyz || ch->nrm || ch->uv || ch->placed_uv || ch->faces || ch->boundary || ch->repaired ||
            refs[c].source>=source_count)return -1;
    }
    ves_ensure_parent_dir(path);ves_ensure_parent_dir(index_path);
    char absolute[2048],absolute_index[2048];
    if(asrc_target(path,absolute) || asrc_target(index_path,absolute_index) || asrc_same(absolute,absolute_index))return -1;
    Arena_T arena=Arena_new(),scratch=Arena_new();int rc=-1;
    size_t total=sizeof(AsrSourceHeader)+source_bytes+ref_bytes;uint8_t *blob=ARENA_CALLOC(arena,total,1);
    AsrSourceHeader h={0};memcpy(h.magic,"ASRCAT01",8);h.version=1;h.source_size=sizeof(AsrSourceRow);h.ref_size=sizeof(AsrSourceRef);
    h.sources=source_count;h.charts=graph->n_charts;memcpy(blob,&h,sizeof h);
    AsrSourceRow *row=(AsrSourceRow *)(blob+sizeof h);AsrSourceRef *ref=(AsrSourceRef *)(blob+sizeof h+source_bytes);
    size_t *first=ARENA_CALLOC(arena,source_count+1,sizeof *first),*cursor=ARENA_ALLOC(arena,source_count*sizeof *cursor);
    size_t *charts=ARENA_ALLOC(arena,graph->n_charts*sizeof *charts);
    for(size_t c=0;c<graph->n_charts;c++)first[refs[c].source+1]++;
    for(size_t i=0;i<source_count;i++)first[i+1]+=first[i];memcpy(cursor,first,source_count*sizeof *cursor);
    for(size_t c=0;c<graph->n_charts;c++)charts[cursor[refs[c].source]++]=c;
    for(size_t i=0;i<source_count;i++){
        if(!sources[i].path || !sources[i].index || asrc_absolute(sources[i].path,row[i].path) ||
            asrc_absolute(sources[i].index,row[i].index))goto done;
        AsmStoreIndex *source=AsmStore_open_index(scratch,row[i].path,row[i].index);AsmRun child={0};child.arena=scratch;
        uint8_t *has_uv=NULL;
        if(!source || source->source_kind==1 || asrc_overwrites(source,row[i].index,absolute,absolute_index) ||
            AsmStore_index_graph(source,&child,&has_uv) || child.cube_size!=graph->cube_size ||
            asrc_digest(row[i].index,row[i].index_sha))goto done;
        row[i].charts=source->charts;memcpy(row[i].payload,source->source_sha,64);
        for(size_t j=first[i];j<first[i+1];j++){
            size_t c=charts[j],sc=(size_t)refs[c].chart;
            if(refs[c].chart>=source->charts || !asrc_physical(graph->charts+c,child.charts+sc))goto done;
            ref[c].source=i;ref[c].chart=sc;ref[c].has_uv=has_uv[sc];
        }
        Arena_free(scratch);
    }
    AsmRun result=*graph;result.repair_resume=blob;result.repair_resume_size=total;
    rc=asr_write(path,index_path,&result,NULL,NULL,2);
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

#include "asm_store_sources_case.inc"
