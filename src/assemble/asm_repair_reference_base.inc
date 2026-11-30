/* Immutable summaries of the certified leaf base. Geometry remains in the
 * indexed ASR. These summaries bind to that complete source and index, retain
 * the source-layer certificate, and let later reducers restore metadata
 * without visiting every vertex. */
typedef struct HbrChart {
    uint64_t has_uv,has_placed;
    double box[4],origin[2];
} HbrChart;
typedef struct HbrBaseHeader {
    uint64_t version,chart_size,cross_size,pair_size,charts,relations,pairs,list,winding;
    double policy[2],basis[9];
    char base[65],index[65],dependency[65];
} HbrBaseHeader;
typedef struct HbrBase {HbrBaseHeader h;HbrChart *chart;AsmWinding winding;} HbrBase;

static int hbm_verified_end(HbmFile *f,char digest[65])
{
    char actual[65],stored[64];
    if(f->remaining || fread(stored,1,64,f->fp)!=64 || fgetc(f->fp)!=EOF || ferror(f->fp))return -1;
    VesSha256_hex(&f->sha,actual);if(memcmp(actual,stored,64))return -1;
    if(digest)memcpy(digest,actual,65);return 0;
}

static int hbr_base_write_summaries(const AhbState *s,const char *dir,const HbrChart *summaries)
{
    const AsmRun *run=s->run;const AsmWinding *w=s->winding;
    if(run->repair_resume_size<sizeof(AhbHeader))return -1;
    AhbHeader hierarchy;memcpy(&hierarchy,run->repair_resume,sizeof hierarchy);
    HbrBaseHeader h={0};h.version=1;h.chart_size=sizeof(HbrChart);
    h.cross_size=sizeof(AsmWindingCross);h.pair_size=sizeof(AsmWindingPair);
    h.charts=run->n_charts;h.relations=run->n_rels;
    h.policy[0]=ASM_WINDING_AXIS_DOT;h.policy[1]=ASM_WINDING_WALL_PITCH;
    memcpy(h.dependency,hierarchy.dependency,65);
    if(w){
        if(w->n_charts!=run->n_charts || w->n_rels!=run->n_rels)return -1;
        h.winding=1;h.pairs=w->n_pairs;h.list=w->pair_first[w->n_charts];
        memcpy(h.basis,w->axis,3*sizeof(double));memcpy(h.basis+3,w->e1,3*sizeof(double));memcpy(h.basis+6,w->e2,3*sizeof(double));
    }
    char path[2048],tmp[2048];hbm_path(path,dir,"leaf_state.asr");if(hbm_tail(path,h.base))return -1;
    hbm_path(path,dir,"leaf_state.asri");if(hbm_tail(path,h.index))return -1;
    hbm_path(path,dir,"leaf.references");if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return -1;
    HbmFile f={0};f.fp=fopen(tmp,"wb");if(!f.fp)return -1;VesSha256_init(&f.sha);int okay=1;
#define HBR_PUT(p,n) do{if(hbm_put(&f,(p),(n))){okay=0;goto finish;}}while(0)
    HBR_PUT("AHBREF01",8);HBR_PUT(&h,sizeof h);
    for(size_t c=0;c<run->n_charts;c++){
        const AsmChart *ch=run->charts+c;HbrChart r={0};
        if(summaries)r=summaries[c];
        else{r.has_uv=ch->uv!=NULL;r.has_placed=ch->placed_uv!=NULL;
            if(r.has_placed && ch->nv){memcpy(r.box,s->box+4*c,sizeof r.box);memcpy(r.origin,ch->placed_uv,sizeof r.origin);}}
        HBR_PUT(&r,sizeof r);
    }
    if(w){
        HBR_PUT(w->cross,w->n_rels*sizeof *w->cross);HBR_PUT(w->pair,w->n_pairs*sizeof *w->pair);
        HBR_PUT(w->pair_first,(w->n_charts+1)*sizeof *w->pair_first);HBR_PUT(w->pair_list,(size_t)h.list*sizeof *w->pair_list);
    }
finish:
    {char digest[65];VesSha256_hex(&f.sha,digest);if(okay && fwrite(digest,1,64,f.fp)!=64)okay=0;}
    return hbm_commit_file(f.fp,okay,tmp,path);
#undef HBR_PUT
}

static int hbr_base_write(const AhbState *s,const char *dir)
{return hbr_base_write_summaries(s,dir,NULL);}

static int hbr_base_read(const char *dir,const AsmRun *graph,const uint8_t *has_uv,Arena_T arena,HbrBase *out)
{
    char path[2048],base[65],index[65],magic[8];HbrBase result={0};HbrBaseHeader *h=&result.h;
    hbm_path(path,dir,"leaf_state.asr");if(hbm_tail(path,base))return -1;
    hbm_path(path,dir,"leaf_state.asri");if(hbm_tail(path,index))return -1;
    hbm_path(path,dir,"leaf.references");HbmFile f;int rc=-1;if(hbm_open_read(path,&f))return -1;
    if(hbm_get(&f,magic,8) || memcmp(magic,"AHBREF01",8) || hbm_get(&f,h,sizeof *h) || h->version!=1 ||
       h->chart_size!=sizeof(HbrChart) || h->cross_size!=sizeof(AsmWindingCross) || h->pair_size!=sizeof(AsmWindingPair) ||
       h->charts!=graph->n_charts || h->relations!=graph->n_rels || h->pairs>INT32_MAX || h->list>2*h->pairs ||
       h->winding>1 || (!h->winding && (h->pairs || h->list)) ||
       memcmp(h->base,base,65) || memcmp(h->index,index,65) || !memchr(h->dependency,0,65) ||
       h->policy[0]!=ASM_WINDING_AXIS_DOT || h->policy[1]!=ASM_WINDING_WALL_PITCH ||
       graph->repair_resume_size<sizeof(AhbHeader))goto done;
    AhbHeader hierarchy;memcpy(&hierarchy,graph->repair_resume,sizeof hierarchy);
    if(memcmp(h->dependency,hierarchy.dependency,65))goto done;
#define HBR_GET(p,n) do{size_t count=(size_t)(n);if(count>f.remaining/sizeof *(p))goto done; \
    (p)=ARENA_ALLOC(arena,(count?count:1)*sizeof *(p));if(hbm_get(&f,(p),count*sizeof *(p)))goto done;}while(0)
    HBR_GET(result.chart,h->charts);
    for(size_t c=0;c<graph->n_charts;c++){
        HbrChart *r=result.chart+c;
        if(r->has_uv>1 || r->has_placed>1 || (has_uv && r->has_uv!=has_uv[c]))goto done;
        if(r->has_placed){
            if(!r->has_uv || !graph->charts[c].nv)goto done;
            for(int d=0;d<2;d++)if(!isfinite(r->origin[d]) || !isfinite(r->box[d]) ||
                !isfinite(r->box[2+d]) || r->box[d]>r->box[2+d] ||
                r->origin[d]<r->box[d] || r->origin[d]>r->box[2+d])goto done;
        }
    }
    AsmWinding *w=&result.winding;
    if(h->winding){
        w->n_charts=graph->n_charts;w->n_rels=graph->n_rels;w->n_pairs=(size_t)h->pairs;
        for(int i=0;i<9;i++)if(!isfinite(h->basis[i]))goto done;
        memcpy(w->axis,h->basis,3*sizeof(double));memcpy(w->e1,h->basis+3,3*sizeof(double));memcpy(w->e2,h->basis+6,3*sizeof(double));
        HBR_GET(w->cross,w->n_rels);HBR_GET(w->pair,w->n_pairs);
        HBR_GET(w->pair_first,w->n_charts+1);HBR_GET(w->pair_list,h->list);
        if(w->pair_first[0] || w->pair_first[w->n_charts]!=h->list)goto done;
        uint8_t *seen=ARENA_CALLOC(arena,w->n_pairs,1);
        for(size_t p=0;p<w->n_pairs;p++){
            const AsmWindingPair *q=w->pair+p;
            if(q->valid>1 || q->wall>1 || q->via_valid>1 ||
                (q->via_valid && (!q->valid || q->via<0 || (size_t)q->via>=w->n_charts ||
                 q->via==q->a || q->via==q->b || !isfinite(q->lift_via))) ||
                (q->valid && (q->a<0 || q->b<0 || q->a==q->b ||
                (size_t)q->a>=w->n_charts || (size_t)q->b>=w->n_charts ||
                !isfinite(q->lift_a) || !isfinite(q->lift_b) || !isfinite(q->d_median) || !(q->d_median>0))))goto done;
        }
        for(size_t c=0;c<w->n_charts;c++){
            if(w->pair_first[c]>w->pair_first[c+1] || w->pair_first[c+1]>h->list)goto done;
            for(size_t j=w->pair_first[c];j<w->pair_first[c+1];j++){
                size_t p=w->pair_list[j];if(p>=w->n_pairs || !w->pair[p].valid)goto done;
                uint8_t bit=(size_t)w->pair[p].a==c?1:(size_t)w->pair[p].b==c?2:0;
                if(!bit || (seen[p]&bit))goto done;seen[p]|=bit;
            }
        }
        for(size_t p=0;p<w->n_pairs;p++)if(seen[p]!=(w->pair[p].valid?3:0))goto done;
        for(size_t r=0;r<w->n_rels;r++)if(w->cross[r].valid>1 || (w->cross[r].valid &&
            (!isfinite(w->cross[r].lift_a) || !isfinite(w->cross[r].lift_b) || !isfinite(w->cross[r].cross))))goto done;
    }
    if(hbm_verified_end(&f,NULL))goto done;*out=result;rc=0;
done:
    if(fclose(f.fp))rc=-1;return rc;
#undef HBR_GET
}
