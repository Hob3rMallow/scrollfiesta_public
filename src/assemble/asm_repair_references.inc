/* Reference reducers keep the certified base immutable. Checkpoints contain
 * the graph, tree, poses and references to UV corrections. A separate immutable
 * patch file is published before its manifest; rigid joins write no UV data.
 * Both base charts and correction records are verified when loaded by a local
 * field. Restoring a slice never reads or retains global vertex arrays. */
#define HBR_VERSION 2u
#include "asm_repair_leaf_sources.inc"
typedef struct HbrPatch {uint64_t sequence,offset,bytes;char digest[65];} HbrPatch;
typedef struct HbrDelta {
    uint64_t pose_size,patch_size;
    char cache[65],patches[65];
} HbrDelta;
typedef struct HbrFile {
    struct HbrFile *next;
    uint64_t sequence,bytes;
    char path[2048],digest[65];
} HbrFile;
/* Cache only immutable, verified source arrays. Callers receive private arena
 * copies; UV correction files and lazy poses are applied AFTER lookup. Nothing
 * in this cache is serialized or trusted across process boundaries.
 *
 * One entry per chart (direct by chart id) in a byte-bounded LRU list
 * (2026-10-12; it replaces 512 direct-mapped slots, which held at most 512
 * charts whatever the byte limit and copied every hit under one global lock).
 * A hit pins its entry, copies outside the lock and unpins; eviction skips
 * pinned entries. Without VES_ASSEMBLY_CHART_CACHE_MB the cache holds
 * HBR_CHART_CACHE_DEFAULT_MB (0 turns it off). */
#define HBR_CHART_CACHE_DEFAULT_MB 2048u
#define HBR_NONE UINT32_MAX
typedef struct HbrCachedChart {
    AsmChart chart;
    void *data;
    size_t bytes;
    uint32_t prev,next,pins;
} HbrCachedChart;
typedef struct HbrChartCache {
    HbrCachedChart *entry;       /* [n] one per chart */
    size_t n;
    uint32_t head,tail;          /* most and least recently used cached charts */
    size_t limit,bytes,peak,hits,loads,evictions,cached,bypassed;
} HbrChartCache;
typedef struct HbrReader {
    const AsmStoreIndex *base;
    HbrBase summary;
    HblSources sources;
    HbrPatch *patch;
    HbrFile *files,*last;
    uint8_t *has_uv,*has_placed;
    size_t reads,n_charts;
    HbrChartCache *charts;
    int failed;
    char cache[65];
} HbrReader;

static size_t hbr_chart_bytes(const AsmChart *ch)
{
    size_t bytes=0;
    if(ch->nv>SIZE_MAX/64 || ch->nf>SIZE_MAX/24)return SIZE_MAX;
#define HBR_SIZE(field,count) do{if(ch->field){size_t n=(count)*sizeof *ch->field; \
    n=(n+7)&~(size_t)7;if(n>SIZE_MAX-bytes)return SIZE_MAX;bytes+=n;}}while(0)
    HBR_SIZE(vid,ch->nv);HBR_SIZE(xyz,3*ch->nv);HBR_SIZE(nrm,3*ch->nv);
    HBR_SIZE(uv,2*ch->nv);HBR_SIZE(placed_uv,2*ch->nv);HBR_SIZE(faces,3*ch->nf);
    HBR_SIZE(boundary,ch->nv);HBR_SIZE(repaired,ch->nv);
#undef HBR_SIZE
    return bytes;
}

static void hbr_chart_copy(const AsmChart *ch,void *storage,AsmChart *out)
{
    unsigned char *next=storage;*out=*ch;
#define HBR_COPY(field,count) do{if(ch->field){size_t n=(count)*sizeof *ch->field; \
    out->field=(void *)next;memcpy(next,ch->field,n);next+=(n+7)&~(size_t)7;}}while(0)
    HBR_COPY(vid,ch->nv);HBR_COPY(xyz,3*ch->nv);HBR_COPY(nrm,3*ch->nv);
    HBR_COPY(uv,2*ch->nv);HBR_COPY(placed_uv,2*ch->nv);HBR_COPY(faces,3*ch->nf);
    HBR_COPY(boundary,ch->nv);HBR_COPY(repaired,ch->nv);
#undef HBR_COPY
}

static void hbr_cache_dispose(HbrReader *r)
{
    if(!r->charts)return;
    for(size_t i=0;i<r->charts->n;i++)free(r->charts->entry[i].data);
    free(r->charts->entry);free(r->charts);r->charts=NULL;
}

/* charts: the run's chart count (one entry each); bytes: the byte limit. */
static int hbr_cache_init_for(HbrReader *r,size_t charts,size_t bytes)
{
    if(r->charts)return -1;
    if(!bytes || !charts)return 0;
    if(charts>=HBR_NONE)return -1;
    r->charts=calloc(1,sizeof *r->charts);if(!r->charts)return -1;
    r->charts->entry=calloc(charts,sizeof *r->charts->entry);
    if(!r->charts->entry){free(r->charts);r->charts=NULL;return -1;}
    for(size_t c=0;c<charts;c++)r->charts->entry[c].prev=r->charts->entry[c].next=HBR_NONE;
    r->charts->n=charts;r->charts->head=r->charts->tail=HBR_NONE;r->charts->limit=bytes;return 0;
}

static int hbr_cache_init(HbrReader *r,size_t bytes)
{return hbr_cache_init_for(r,r->n_charts,bytes);}

static int hbr_cache_configure(HbrReader *r)
{
    const char *option=getenv("VES_ASSEMBLY_CHART_CACHE_MB");
    unsigned long mb=HBR_CHART_CACHE_DEFAULT_MB;
    if(option && *option){
        char *end;mb=strtoul(option,&end,10);
        if(*end || mb>65536 || mb>SIZE_MAX/1048576)return -1;
    }
    return hbr_cache_init(r,(size_t)mb*1048576);
}

/* LRU list operations; the caller holds the cache lock. */
static void hbr_lru_unlink(HbrChartCache *k,uint32_t c)
{
    HbrCachedChart *e=k->entry+c;
    if(e->prev!=HBR_NONE)k->entry[e->prev].next=e->next;else k->head=e->next;
    if(e->next!=HBR_NONE)k->entry[e->next].prev=e->prev;else k->tail=e->prev;
    e->prev=e->next=HBR_NONE;
}
static void hbr_lru_front(HbrChartCache *k,uint32_t c)
{
    HbrCachedChart *e=k->entry+c;e->prev=HBR_NONE;e->next=k->head;
    if(k->head!=HBR_NONE)k->entry[k->head].prev=c;else k->tail=c;
    k->head=c;
}

static int hbr_base_chart(HbrReader *r,size_t c,Arena_T arena,AsmChart *out)
{
    HbrChartCache *cache=r->charts;int hit=0;AsmChart pinned;size_t bytes=0;
    if(cache && c<cache->n){
#pragma omp critical(hbr_chart_cache)
        {
            HbrCachedChart *e=cache->entry+c;
            if(e->data){
                pinned=e->chart;bytes=e->bytes;e->pins++;hit=1;cache->hits++;
                hbr_lru_unlink(cache,(uint32_t)c);hbr_lru_front(cache,(uint32_t)c);
            }else cache->loads++;
        }
        if(hit){
            /* The pinned entry cannot be evicted, so its arrays stay valid
             * while they are copied outside the lock. */
            hbr_chart_copy(&pinned,ARENA_ALLOC(arena,bytes),out);
#pragma omp critical(hbr_chart_cache)
            cache->entry[c].pins--;
            return 0;
        }
    }
    int failed=r->sources.ref?hbl_read_chart(&r->sources,c,arena,out):AsmStore_index_chart(r->base,c,arena,out);
    if(failed || !cache || c>=cache->n)return failed;
    bytes=hbr_chart_bytes(out);
    if(!bytes || bytes==SIZE_MAX || bytes>cache->limit){
#pragma omp atomic
        cache->bypassed++;
        return 0;
    }
    /* Disk IO and verification happen outside the lock, and so do the copy
     * into the cache and the release of evicted arrays. A concurrent duplicate
     * miss may load twice, but only one verified copy consumes cache space. */
    void *data=malloc(bytes);if(!data)return 0;
    AsmChart copy;hbr_chart_copy(out,data,&copy);
    void *evicted[64];size_t n_evicted=0;int kept=0;
#pragma omp critical(hbr_chart_cache)
    {
        HbrCachedChart *e=cache->entry+c;
        if(!e->data){
            uint32_t victim=cache->tail;
            while(cache->bytes>cache->limit-bytes && victim!=HBR_NONE && n_evicted<64){
                uint32_t before=cache->entry[victim].prev;HbrCachedChart *old=cache->entry+victim;
                if(!old->pins){
                    evicted[n_evicted++]=old->data;cache->bytes-=old->bytes;cache->cached--;cache->evictions++;
                    hbr_lru_unlink(cache,victim);old->data=NULL;old->bytes=0;
                }
                victim=before;
            }
            if(cache->bytes<=cache->limit-bytes){
                e->chart=copy;e->data=data;e->bytes=bytes;e->pins=0;hbr_lru_front(cache,(uint32_t)c);
                cache->bytes+=bytes;cache->cached++;kept=1;
                if(cache->bytes>cache->peak)cache->peak=cache->bytes;
            }
        }
    }
    for(size_t i=0;i<n_evicted;i++)free(evicted[i]);
    if(!kept)free(data);
    return 0;
}

static int hbr_seek(FILE *fp,uint64_t offset)
{
    if(offset>INT64_MAX)return -1;
#ifdef _WIN32
    return _fseeki64(fp,(__int64)offset,SEEK_SET);
#else
    return fseeko(fp,(off_t)offset,SEEK_SET);
#endif
}

static HbrFile *hbr_file(const HbrReader *r,uint64_t sequence)
{for(HbrFile *p=r->files;p;p=p->next)if(p->sequence==sequence)return p;return NULL;}

static int hbr_patch_read(const HbrReader *r,size_t c,Arena_T arena,double **uv)
{
    const HbrPatch *p=r->patch+c;HbrFile *file=hbr_file(r,p->sequence);
    if(!file || p->offset>file->bytes || p->bytes>file->bytes-p->offset || p->bytes>SIZE_MAX)return -1;
    FILE *fp=fopen(file->path,"rb");if(!fp)return -1;int rc=-1;
    if(hbr_seek(fp,p->offset))goto done;
    double *buffer=ARENA_ALLOC(arena,(size_t)p->bytes);
    if(fread(buffer,1,(size_t)p->bytes,fp)!=(size_t)p->bytes)goto done;
    VesSha256 sha;char digest[65];VesSha256_init(&sha);VesSha256_update(&sha,buffer,(size_t)p->bytes);VesSha256_hex(&sha,digest);
    if(memcmp(p->digest,digest,65))goto done;
    for(size_t i=0;i<p->bytes/sizeof(double);i++)if(!isfinite(buffer[i]))goto done;
    *uv=buffer;rc=0;
done:
    if(fclose(fp))rc=-1;return rc;
}

static int hbr_read_chart(void *context,size_t c,Arena_T arena,AsmChart *out)
{
    HbrReader *r=context;
#pragma omp atomic
    r->reads++;
    int failed=hbr_base_chart(r,c,arena,out);
    if(failed || (r->patch[c].sequence && hbr_patch_read(r,c,arena,&out->placed_uv))){
#pragma omp atomic
        r->failed|=1;return -1;
    }
    return 0;
}

static int hbr_patch_header(const char *delta,const HbmRuntime *h,const char digest[65],Arena_T arena,HbrFile **out)
{
    HbrFile *entry=ARENA_CALLOC(arena,1,sizeof *entry);
    if(snprintf(entry->path,sizeof entry->path,"%s.uv",delta)>=(int)sizeof entry->path)return -1;
    char actual[65];if(hbm_tail(entry->path,actual) || memcmp(actual,digest,65))return -1;
    HbmFile f;if(hbm_open_read(entry->path,&f))return -1;int rc=-1;
    char magic[8],base[65],parent[65];uint64_t sequence;
    entry->bytes=f.remaining;
    if(hbm_get(&f,magic,8) || memcmp(magic,"AHBUVP02",8) || hbm_get(&f,base,65) || hbm_get(&f,parent,65) ||
        hbm_get(&f,&sequence,sizeof sequence) || memcmp(base,h->base,65) || memcmp(parent,h->parent,65) || sequence!=h->sequence)goto done;
    entry->sequence=sequence;memcpy(entry->digest,digest,65);*out=entry;rc=0;
done:
    if(fclose(f.fp))rc=-1;return rc;
}

static int hbr_write_patches(const char *delta,const AhbState *s,HbrReader *r,const HbmRuntime *h,char digest[65])
{
    char path[2048],tmp[2048];
    if(snprintf(path,sizeof path,"%s.uv",delta)>=(int)sizeof path || snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return -1;
    ves_ensure_parent_dir(path);HbmFile f={0};f.fp=fopen(tmp,"wb");if(!f.fp)return -1;
    setvbuf(f.fp,NULL,_IOFBF,ASM_STORE_IO_BUFFER);VesSha256_init(&f.sha);int okay=1;
#define HBR_PUT(p,n) do{if(hbm_put(&f,(p),(n))){okay=0;goto finish;}}while(0)
    HBR_PUT("AHBUVP02",8);HBR_PUT(h->base,65);HBR_PUT(h->parent,65);HBR_PUT(&h->sequence,sizeof h->sequence);
    for(size_t c=0;c<s->run->n_charts;c++){
        const AsmChart *ch=s->run->charts+c;if(!ch->placed_uv)continue;
        if(!r->has_placed[c]){okay=0;goto finish;}
        HbrPatch p={0};p.sequence=h->sequence;p.offset=f.written;p.bytes=2*ch->nv*sizeof(double);
        for(size_t v=0;v<2*ch->nv;v++)if(!isfinite(ch->placed_uv[v])){okay=0;goto finish;}
        VesSha256_init(&f.record);f.record_active=1;HBR_PUT(ch->placed_uv,(size_t)p.bytes);
        f.record_active=0;VesSha256_hex(&f.record,p.digest);r->patch[c]=p;
    }
finish:
    VesSha256_hex(&f.sha,digest);if(okay && fwrite(digest,1,64,f.fp)!=64)okay=0;
    return hbm_commit_file(f.fp,okay,tmp,path);
#undef HBR_PUT
}

static int hbr_delta_manifest(const char *path,AhbState *s,HbrReader *r,HbmResume *resume,const char patches[65])
{
    HbrDelta d={0};d.pose_size=sizeof(AhbLazyPose);d.patch_size=sizeof(HbrPatch);memcpy(d.cache,r->cache,65);
    memcpy(d.patches,patches,65);
    char tmp[2048];if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return -1;
    HbmFile f={0};f.fp=fopen(tmp,"wb");if(!f.fp)return -1;
    setvbuf(f.fp,NULL,_IOFBF,ASM_STORE_IO_BUFFER);VesSha256_init(&f.sha);int okay=1;
#define HBR_PUT(p,n) do{if(hbm_put(&f,(p),(n))){okay=0;goto finish;}}while(0)
    HBR_PUT("AHBREF02",8);HBR_PUT(&resume->h,sizeof resume->h);HBR_PUT(&d,sizeof d);
    for(size_t c=0;c<s->run->n_charts;c++){
        AsmChart row=s->run->charts[c];hbm_chart_pointers(&row);
        HBR_PUT(&row,sizeof row);HBR_PUT(s->lazy+c,sizeof *s->lazy);HBR_PUT(r->patch+c,sizeof *r->patch);
    }
    if(hbm_runtime_write(&f,s,resume))okay=0;
finish:
    {char digest[65];VesSha256_hex(&f.sha,digest);if(okay && fwrite(digest,1,64,f.fp)!=64)okay=0;}
    return hbm_commit_file(f.fp,okay,tmp,path);
#undef HBR_PUT
}

static int hbr_delta_write(const char *path,AhbState *s,HbrReader *r,HbmResume *resume,const char *parent)
{
    char patches[65];
    if(hbm_runtime_save(s,resume,parent,HBR_VERSION) || hbr_write_patches(path,s,r,&resume->h,patches))return -1;
    return hbr_delta_manifest(path,s,r,resume,patches);
}

static int hbr_pose_valid(const AhbLazyPose *p,int placed)
{
    if(p->pending<0 || p->pending>1 || (!placed && p->pending))return 0;
    if(!placed)return 1;
    for(int d=0;d<2;d++)if(!isfinite(p->origin[d]) || !isfinite(p->box[d]) || !isfinite(p->box[2+d]) ||
        p->box[d]>p->box[2+d] || p->origin[d]<p->box[d] || p->origin[d]>p->box[2+d])return 0;
    if(p->pending){
        for(int i=0;i<4;i++)if(!isfinite(p->matrix[i]))return 0;
        if(!isfinite(p->target[0]) || !isfinite(p->target[1]))return 0;
        const double *m=p->matrix;
        if(fabs(m[0]*m[0]+m[2]*m[2]-1)>1e-8 || fabs(m[1]*m[1]+m[3]*m[3]-1)>1e-8 ||
            fabs(m[0]*m[1]+m[2]*m[3])>1e-8)return 0;
    }
    return 1;
}

/* history: the previous delta of the chain was read in full, so correction
 * references older than this delta must equal its table (immutable patches).
 * A fast restore reads only the newest delta in full (hbr_restore_mode). */
static int hbr_delta_read_history(const char *path,AhbState *s,HbrReader *r,Arena_T aux,const char *parent,
                                  uint64_t sequence,HbmResume *resume,char digest[65],int history);
static int hbr_delta_read(const char *path,AhbState *s,HbrReader *r,Arena_T aux,const char *parent,
                          uint64_t sequence,HbmResume *resume,char digest[65])
{return hbr_delta_read_history(path,s,r,aux,parent,sequence,resume,digest,1);}

/* A superseded delta of a fast restore: its header, its chain link and its
 * correction file. Each delta is a complete snapshot, so the newest one alone
 * carries the state; this checks that the chain links base -> ... -> newest
 * and registers every correction file a later patch reference may name. The
 * superseded body is not read (its stored footer is the link), and correction
 * records are verified by their own digests whenever they are used. */
static int hbr_delta_header(const char *path,AhbState *s,HbrReader *r,const char *parent,uint64_t sequence,char digest[65])
{
    AsmRun *run=s->run;HbmRuntime h;HbrDelta d;char magic[8];HbrFile *file=NULL;int rc=-1;
    FILE *fp=fopen(path,"rb");if(!fp)return -1;
    if(fread(magic,1,8,fp)!=8 || memcmp(magic,"AHBREF02",8) || fread(&h,sizeof h,1,fp)!=1 || fread(&d,sizeof d,1,fp)!=1 ||
       h.version!=HBR_VERSION || h.sequence!=sequence || memcmp(h.base,r->summary.h.base,65) || memcmp(h.parent,parent,65) ||
       h.charts!=run->n_charts || h.relations!=run->n_rels || h.nodes<run->n_charts || h.nodes>INT32_MAX ||
       h.chart_size!=sizeof(AsmChart) || h.relation_size!=sizeof(AsmRelation) || d.pose_size!=sizeof(AhbLazyPose) ||
       d.patch_size!=sizeof(HbrPatch) || memcmp(d.cache,r->cache,65) || h.phase>1 || h.done>1)goto done;
    if(fclose(fp)){fp=NULL;goto done;}fp=NULL;
    if(hbr_patch_header(path,&h,d.patches,s->arena,&file) || hbm_tail(path,digest))goto done;
    if(r->last)r->last->next=file;else r->files=file;r->last=file;rc=0;
done:
    if(fp)fclose(fp);return rc;
}

static int hbr_delta_read_history(const char *path,AhbState *s,HbrReader *r,Arena_T aux,const char *parent,
                                  uint64_t sequence,HbmResume *resume,char digest[65],int history)
{
    HbmFile f;int rc=-1;if(hbm_open_read(path,&f))return -1;
    AsmRun *run=s->run;HbmRuntime *h=&resume->h;HbrDelta d;char magic[8];HbrFile *file=NULL;
    if(hbm_get(&f,magic,8) || memcmp(magic,"AHBREF02",8) || hbm_get(&f,h,sizeof *h) || hbm_get(&f,&d,sizeof d) ||
       h->version!=HBR_VERSION || h->sequence!=sequence || memcmp(h->base,r->summary.h.base,65) || memcmp(h->parent,parent,65) ||
       h->charts!=run->n_charts || h->relations!=run->n_rels || h->nodes<run->n_charts || h->nodes>INT32_MAX ||
       h->chart_size!=sizeof(AsmChart) || h->relation_size!=sizeof(AsmRelation) || d.pose_size!=sizeof(AhbLazyPose) ||
       d.patch_size!=sizeof(HbrPatch) || memcmp(d.cache,r->cache,65) ||
       h->phase>1 || h->done>1 || h->no_eject>1 || h->no_escalate>1 || h->duplicates>1 || h->has_join_marked>1 ||
       !isfinite(h->work_seconds[0]) || !isfinite(h->work_seconds[1]) || h->work_seconds[0]<0 || h->work_seconds[1]<0 ||
       hbr_patch_header(path,h,d.patches,s->arena,&file))goto done;
    if(r->last)r->last->next=file;else r->files=file;r->last=file;
    for(size_t c=0;c<run->n_charts;c++){
        AsmChart row,*ch=run->charts+c;AhbLazyPose pose;HbrPatch patch;
        if(hbm_get(&f,&row,sizeof row) || hbm_get(&f,&pose,sizeof pose) || hbm_get(&f,&patch,sizeof patch) ||
           row.id!=ch->id || row.nv!=ch->nv || row.nf!=ch->nf || row.vid || row.xyz || row.nrm || row.uv ||
           row.placed_uv || row.faces || row.boundary || row.repaired || !hbr_pose_valid(&pose,r->has_placed[c]))goto done;
        if(patch.sequence){
            HbrFile *owner=hbr_file(r,patch.sequence);
            if(!r->has_placed[c] || !owner || patch.sequence>sequence || patch.bytes!=2*row.nv*sizeof(double) ||
               patch.offset<8+65+65+sizeof(uint64_t) || patch.offset>owner->bytes || patch.bytes>owner->bytes-patch.offset ||
               !memchr(patch.digest,0,65))goto done;
            if(history && patch.sequence<sequence && memcmp(&patch,r->patch+c,sizeof patch))goto done;
        }else if(r->patch[c].sequence || patch.offset || patch.bytes)goto done;
        *ch=row;s->lazy[c]=pose;r->patch[c]=patch;
        memcpy(s->box+4*c,pose.box,sizeof pose.box);if(pose.pending)ahb_lazy_box(s,c);
    }
    /* A reducer changes relation state, never its immutable witness topology.
     * This also protects the cached source-layer certificate. */
    for(size_t i=0;i<run->n_rels;i++){
        AsmRelation row,*old=run->rels+i;if(hbm_get(&f,&row,sizeof row) || row.a!=old->a || row.b!=old->b ||
            row.corr_first!=old->corr_first || row.corr_count!=old->corr_count)goto done;*old=row;
    }
#define HBR_GET(p,n) do{size_t count=(size_t)(n);if(count>f.remaining/sizeof *(p))goto done; \
    (p)=ARENA_ALLOC(aux,(count?count:1)*sizeof *(p));if(hbm_get(&f,(p),count*sizeof *(p)))goto done;}while(0)
    HBR_GET(resume->base_rels,run->n_rels);
    for(size_t i=0;i<run->n_rels;i++)if(resume->base_rels[i].a!=run->rels[i].a || resume->base_rels[i].b!=run->rels[i].b ||
        resume->base_rels[i].corr_first!=run->rels[i].corr_first || resume->base_rels[i].corr_count!=run->rels[i].corr_count)goto done;
    HBR_GET(run->repair_resume,h->resume_bytes);run->repair_resume_size=(size_t)h->resume_bytes;
    HBR_GET(resume->frame,h->nodes);HBR_GET(resume->refused_frame,h->nodes);HBR_GET(resume->refused_stamp,h->nodes);
    HBR_GET(resume->refused_level,h->nodes);HBR_GET(resume->refused_box,4*h->nodes);
    HBR_GET(resume->stamp_of,run->n_charts);HBR_GET(resume->source_group,run->n_charts);
    resume->join_marked=NULL;if(h->has_join_marked){HBR_GET(resume->join_marked,run->n_rels);}
    if(hbm_verified_end(&f,digest))goto done;rc=0;
done:
    if(fclose(f.fp))rc=-1;return rc;
#undef HBR_GET
}

/* VES_ASSEMBLY_FULL_REPLAY=1 replays every delta in full (the restore before
 * 2026-10-12; an audit of the whole chain). Otherwise a restore reads the
 * newest delta in full and only the headers and chain links of the ones it
 * supersedes. Every slice re-read and re-hashed every earlier full snapshot
 * before (PHerc1218: 20 x 170 MB by slice 20, growing every slice). */
static int hbr_full_replay(void)
{const char *v=getenv("VES_ASSEMBLY_FULL_REPLAY");return v && !strcmp(v,"1");}

static int hbr_restore_mode(const char *dir,const char *chain,Arena_T arena,Arena_T aux,AsmRun *run,
                            AhbState *s,HbmResume *resume,HbrReader *r,char parent[65],int full);
static int hbr_restore(const char *dir,const char *chain,Arena_T arena,Arena_T aux,AsmRun *run,
                        AhbState *s,HbmResume *resume,HbrReader *r,char parent[65])
{return hbr_restore_mode(dir,chain,arena,aux,run,s,resume,r,parent,hbr_full_replay());}

static int hbr_restore_mode(const char *dir,const char *chain,Arena_T arena,Arena_T aux,AsmRun *run,
                            AhbState *s,HbmResume *resume,HbrReader *r,char parent[65],int full)
{
    char path[2048],index[2048];hbm_path(path,dir,"leaf_state.asr");hbm_path(index,dir,"leaf_state.asri");
    run->arena=arena;r->base=AsmStore_open_index(arena,path,index);
    char sources_path[2048];hbm_path(sources_path,dir,"leaf.sources");FILE *sources_file=fopen(sources_path,"rb");
    int referenced=sources_file!=NULL;if(sources_file)fclose(sources_file);
    if(!r->base || AsmStore_index_graph(r->base,run,&r->has_uv) || hbr_base_read(dir,run,referenced?NULL:r->has_uv,arena,&r->summary) ||
        ahb_init(s,run,arena))return -1;
    if(referenced){
        if(hbl_sources_read(dir,run,&r->summary,arena,&r->sources))return -1;
        for(size_t c=0;c<run->n_charts;c++)r->has_uv[c]=(uint8_t)r->summary.chart[c].has_uv;
    }
    hbm_path(path,dir,"leaf.references");if(hbm_tail(path,r->cache))return -1;
    r->patch=ARENA_CALLOC(arena,run->n_charts,sizeof *r->patch);r->has_placed=ARENA_CALLOC(arena,run->n_charts,1);
    r->n_charts=run->n_charts;
    s->geometry_reader=hbr_read_chart;s->geometry_context=r;s->has_uv=r->has_uv;s->has_placed=r->has_placed;ahb_lazy_enable(s);
    if(r->summary.h.winding)s->winding=&r->summary.winding;
    for(size_t c=0;c<run->n_charts;c++){
        const HbrChart *ch=r->summary.chart+c;r->has_placed[c]=(uint8_t)ch->has_placed;
        memcpy(s->box+4*c,ch->box,sizeof ch->box);memcpy(s->lazy[c].box,ch->box,sizeof ch->box);
        memcpy(s->lazy[c].origin,ch->origin,sizeof ch->origin);
    }
    memcpy(parent,r->summary.h.base,65);uint64_t sequence=0;FILE *fp=fopen(chain,"rb");if(!fp)return -1;
    /* The chain's delta paths, in order (a fast restore needs to know which is the newest). */
    size_t count=0,capacity=64;char (*list)[2048]=malloc(capacity*sizeof *list);if(!list){fclose(fp);return -1;}
    while(fgets(path,sizeof path,fp)){
        size_t n=strcspn(path,"\r\n");if(path[n]==0 && !feof(fp)){fclose(fp);free(list);return -1;}path[n]=0;
        if(!n)continue;
        if(count==capacity){
            char (*grown)[2048]=realloc(list,2*capacity*sizeof *list);if(!grown){fclose(fp);free(list);return -1;}
            list=grown;capacity*=2;
        }
        memcpy(list[count++],path,n+1);
    }
    int okay=!ferror(fp);if(fclose(fp))okay=0;if(!okay){free(list);return -1;}
    for(size_t i=0;i<count;i++){
        char next[65];int newest=i+1==count;
        if(!full && !newest){
            if(hbr_delta_header(list[i],s,r,parent,++sequence,next)){free(list);return -1;}
        }else{
            Arena_free(aux);
            if(hbr_delta_read_history(list[i],s,r,aux,parent,++sequence,resume,next,full)){free(list);return -1;}
        }
        memcpy(parent,next,65);
    }
    free(list);
    if(sequence)ahb_index(s); /* join-phase deltas may have promoted optional seams */
    if(ahb_load_key(s,sequence?r->summary.h.base:r->summary.h.dependency)!=1)return -1;
    if(sequence)return hbm_runtime_restore(s,resume);
    memset(resume,0,sizeof *resume);memcpy(resume->h.base,r->summary.h.base,65);
    resume->base_rels=ARENA_ALLOC(aux,(run->n_rels?run->n_rels:1)*sizeof *run->rels);
    memcpy(resume->base_rels,run->rels,run->n_rels*sizeof *run->rels);
    s->no_escalate=ASM_REPAIR_HIERARCHY_JOIN_PHASE;return 0;
}

int AsmRepair_reference_step_case(const char *dir,const char *chain,const char *delta,double seconds,
                                 int plans,int waves,int workers,int phase)
{
    if(!(seconds>0) || !isfinite(seconds) || plans<1 || plans>4096 || waves<0 || workers<1 || workers>64 || phase<0 || phase>1)return -1;
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun run={0};AhbState state={0};HbmResume resume={0};HbrReader reader={0};
    int rc=-1;char parent[65];double started=ves_clock_sec();ahb_stop_arm(dir);
    if(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent) || (uint64_t)phase<resume.h.phase)goto done;
    FILE *exists=fopen(delta,"rb");
    if(exists){
        fclose(exists);uint64_t sequence=resume.h.sequence+1;char digest[65];
        if(hbr_delta_read(delta,&state,&reader,aux,parent,sequence,&resume,digest))goto done;
        const HbmRuntime *h=&resume.h;
        if(h->phase!=(uint64_t)phase || h->step_seconds!=seconds || h->step_plans!=(uint64_t)plans ||
            h->step_waves!=(uint64_t)waves || h->step_workers!=(uint64_t)workers)goto done;
        /* The parent already populated the refusal hash. Re-loading the child
         * must replace it, otherwise every inherited refusal looks duplicated. */
        state.refusals=state.refusal_capacity=state.slots=0;state.refusal=NULL;state.slot=NULL;ahb_index(&state);
        if(ahb_load_key(&state,h->base)!=1 || hbm_runtime_restore(&state,&resume))goto done;
        Arena_T verify=Arena_new();int bad=0;
        for(size_t c=0;c<run.n_charts && !bad;c++)if(reader.patch[c].sequence==sequence){
            double *uv=NULL;bad=hbr_patch_read(&reader,c,verify,&uv);Arena_free(verify);
        }
        Arena_dispose(&verify);if(bad)goto done;
        rc=hbm_step_receipt(delta,&state,&resume,h->step_work,h->step_wall);goto done;
    }
    if(phase && !resume.h.phase){
        memcpy(resume.base_rels,run.rels,run.n_rels*sizeof *run.rels);size_t sole=0;ahb_join_prepare(&state,&sole);
    }
    if(hbr_cache_configure(&reader))goto done;
    resume.h.phase=(uint64_t)phase;state.batch_plans=(size_t)plans;state.batch_waves=(size_t)waves;state.workers=(size_t)workers;
    double work_started=ves_clock_sec();if(ahb_reduce(&state,work_started+seconds) || reader.failed)goto done;
    double work=ves_clock_sec()-work_started;resume.h.work_seconds[phase]+=work;
    resume.h.step_seconds=seconds;resume.h.step_plans=(uint64_t)plans;resume.h.step_waves=(uint64_t)waves;
    resume.h.step_workers=(uint64_t)workers;resume.h.step_work=work;resume.h.step_wall=ves_clock_sec()-started;
    if(hbr_delta_write(delta,&state,&reader,&resume,parent) || hbm_step_receipt(delta,&state,&resume,work,ves_clock_sec()-started))goto done;
    fprintf(stderr,"[assembly reference slice] phase %d: %zu roots, %zu merges, %.1f s work; %zu local chart reads; poses and patches committed\n",
        phase,state.roots,state.merges,work,reader.reads);rc=0;
    if(reader.charts)fprintf(stderr,"[assembly chart cache] %zu hits, %zu source loads, %zu evictions, %zu bypassed (larger than the "
        "limit), %zu charts cached; %zu peak bytes / %zu limit bytes\n",reader.charts->hits,reader.charts->loads,
        reader.charts->evictions,reader.charts->bypassed,reader.charts->cached,reader.charts->peak,reader.charts->limit);
done:
    hbr_cache_dispose(&reader);ahb_stop_disarm();Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}

typedef struct HbrExport {AhbState *state;Arena_T arena;AsmChart chart;VesSha256 dependency;} HbrExport;
static int hbr_export_chart(void *context,size_t c,const AsmChart **out)
{
    HbrExport *e=context;Arena_free(e->arena);
    if(ahb_read_current(e->arena,e->state,c,&e->chart))return -1;
    ahb_dependency_chart(&e->dependency,c,&e->chart);
    if(c+1==e->state->run->n_charts){
        AsmRun *run=e->state->run;char key[65];
        VesSha256_update(&e->dependency,run->rels,run->n_rels*sizeof *run->rels);
        VesSha256_update(&e->dependency,run->corr,run->n_corr*sizeof *run->corr);VesSha256_hex(&e->dependency,key);
        AhbHeader h;memcpy(&h,run->repair_resume,sizeof h);memset(h.dependency,0,sizeof h.dependency);memcpy(h.dependency,key,65);
        memcpy(run->repair_resume,&h,sizeof h);
    }
    *out=&e->chart;return 0;
}

/* Compatibility export: one chart in memory at a time, including its composed
 * pose. This is a resumable ASR, not a selected/packed final proposal. */
int AsmRepair_reference_export_case(const char *dir,const char *chain,const char *output)
{
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun run={0};AhbState state={0};HbmResume resume={0};HbrReader reader={0};
    HbrExport e={0};e.arena=Arena_new();e.state=&state;VesSha256_init(&e.dependency);
    int rc=-1;char parent[65],index[2048];
    if(snprintf(index,sizeof index,"%s.asri",output)>=(int)sizeof index ||
        hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent) || ahb_save_key(&state,resume.h.base))goto done;
    if(AsmStore_write_run_indexed(output,index,&run,hbr_export_chart,&e) || reader.failed)goto done;
    fprintf(stderr,"[assembly reference export] %zu charts streamed; resumable placement checkpoint\n",run.n_charts);rc=0;
done:
    Arena_dispose(&e.arena);Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}

/* Audit each active piece in its private frame, loading only that piece.
 * Selection and output packing remain separate; this is not a packed-output
 * certificate and does not invent obligations outside a diagnostic window. */
int AsmRepair_reference_check_case(const char *dir,const char *chain,const char *output)
{
    Arena_T arena=Arena_new(),aux=Arena_new();
    AsmRun run={0};AhbState state={0};HbmResume resume={0};HbrReader reader={0};
    int rc=-1;char parent[65],tmp[2048];double started=ves_clock_sec();size_t checked=0,violations=0,layers=0;
    if(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent))goto done;
    double restore_seconds=ves_clock_sec()-started;
    size_t *roots=ARENA_ALLOC(arena,state.nodes*sizeof *roots),count=0;
    for(size_t n=0;n<state.nodes;n++)if(ahb_active(&state,n))roots[count++]=n;
    if(count>INT32_MAX)goto done;
    int workers=1,failed=0;
#ifdef _OPENMP
    workers=omp_get_max_threads();if(workers>64)workers=64;
#endif
    /* Independent private frames share no mutable geometry. Give each worker
     * its own local field and scratch, preserving the same complete checks.
     * OMP_NUM_THREADS is the orchestrator's CPU claim, not the machine size. */
#pragma omp parallel num_threads(workers) reduction(+:checked,violations,layers,failed)
    {
        Arena_T local_arena=Arena_new(),scratch=Arena_new(),eval=Arena_new();
        size_t *local=ARENA_ALLOC(local_arena,run.n_charts*sizeof *local);
        for(size_t c=0;c<run.n_charts;c++)local[c]=SIZE_MAX;
        int total=(int)count,i;
#pragma omp for schedule(dynamic,1)
        for(i=0;i<total;i++){
            size_t n=roots[i],*chart=ARENA_ALLOC(scratch,state.node[n].charts*sizeof *chart);
            size_t charts=ahb_node_charts(&state,n,chart);qsort(chart,charts,sizeof *chart,ahb_index_order);
            AhbLocal field={0};AhbMeasure measure={0};
            int bad=ahb_local_build(scratch,&state,chart,charts,SIZE_MAX,NULL,NULL,local,1,0,&field) ||
                ahb_measure(eval,&field,&measure) || !measure.complete || measure.edges || measure.forced;
            ahb_local_clear(&field,local);checked++;violations+=(bad!=0);
            if(state.winding){
                AsmWindingVerdict verdict={0};
                if(AsmWinding_union(state.winding,&run,eval,chart,charts,state.owner,n,n,state.rel_first,state.rel_list,&verdict))failed++;
                layers+=verdict.fused;
                if(verdict.fused)fprintf(stderr,"[assembly reference check] fused root %zu (%zu charts): %zu wall pairs; first charts %d %d, turn %.17g rad\n",
                    n,charts,verdict.fused,verdict.fused_a,verdict.fused_b,verdict.fused_turn);
            }
            Arena_free(scratch);Arena_free(eval);
        }
        Arena_dispose(&eval);Arena_dispose(&scratch);Arena_dispose(&local_arena);
    }
    if(failed || reader.failed)goto done;
    if(snprintf(tmp,sizeof tmp,"%s.tmp",output)>=(int)sizeof tmp)goto done;
    ves_ensure_parent_dir(output);FILE *fp=fopen(tmp,"wb");if(!fp)goto done;
    int okay=fprintf(fp,"{\"schema\":\"assembly-reference-check-v1\",\"scope\":\"active-piece-private-frames\","
        "\"checkpoint_sha256\":\"%s\",\"roots_checked\":%zu,\"geometry_violations\":%zu,\"fused_layers\":%zu,"
        "\"charts_read\":%zu,\"workers\":%d,\"restore_seconds\":%.17g,\"wall_seconds\":%.17g,\"passed\":%s}\n",
        parent,checked,violations,layers,reader.reads,workers,restore_seconds,ves_clock_sec()-started,
        !violations && !layers?"true":"false")>0;
    if(hbm_commit_file(fp,okay,tmp,output))goto done;
    fprintf(stderr,"[assembly reference check] %zu pieces; %zu geometry violations, %zu fused layers; %zu chart reads\n",
        checked,violations,layers,reader.reads);rc=(violations || layers)?-1:0;
done:
    Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}

#include "asm_repair_reference_winding.inc"
#include "asm_repair_reference_remeasure.inc"
#include "asm_repair_reference_rigid.inc"
#include "asm_repair_connection_review.inc"
#include "asm_repair_gate_review.inc"
#include "asm_repair_reference_regate.inc"
#include "asm_repair_leaf_references.inc"
#include "asm_repair_reference_finish.inc"
#include "asm_repair_reference_import.inc"
#include "asm_repair_reference_adopt.inc"
#include "asm_repair_reference_partition.inc"
#include "asm_repair_reference_compose.inc"
