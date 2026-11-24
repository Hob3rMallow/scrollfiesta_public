/* Compose disjoint spatial children into their original parent graph. The
 * children supply certified interior trees and placements. The parent's full
 * witnesses and negative layer tables remain authoritative at the interfaces.
 * Only changed UV records are streamed; no mesh vertices are copied or read. */
typedef struct HbcMap {
    HbpMapHeader h;
    size_t *chart,*relation,*layer,*pair;
    char digest[65];
} HbcMap;
typedef struct HbcPatch {HbrPatch record;const char *path;} HbcPatch;
typedef struct HbcChild {uint64_t id;char directory[2048],chain[2048],checkpoint[65],mapping[65];} HbcChild;
typedef struct HbcCoverage {uint8_t *chart,*relation,*layer,*pair;} HbcCoverage;

static int hbc_text_file(const char *path,const char *text)
{
    FILE *fp=fopen(path,"rb");size_t n=strlen(text);
    if(fp){
        int okay=1;for(size_t i=0;i<n;i++)if(fgetc(fp)!=(unsigned char)text[i]){okay=0;break;}
        if(okay && (fgetc(fp)!=EOF || ferror(fp)))okay=0;if(fclose(fp))okay=0;return okay?0:-1;
    }
    char tmp[2048];if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return -1;
    fp=fopen(tmp,"wb");if(!fp)return -1;return hbm_commit_file(fp,fwrite(text,1,n,fp)==n,tmp,path);
}

static int hbc_map_read(const char *child,const char *base,const AhbState *parent,const HbrReader *reader,
                        Arena_T arena,HbcMap *map)
{
    char path[2048],magic[8],absolute[2048],key[65]={0};hbm_path(path,child,"partition.map");
    HbmFile f;if(hbm_open_read(path,&f))return -1;int rc=-1;HbpMapHeader *h=&map->h;
    if(hbm_get(&f,magic,8) || memcmp(magic,"AHBPAR01",8) || hbm_get(&f,h,sizeof *h) || h->version!=1 || h->child>7 ||
       !h->charts || h->charts>parent->run->n_charts || h->relations>parent->run->n_rels || h->layers>parent->run->n_layers ||
       h->pairs>(parent->winding?parent->winding->n_pairs:0) || !memchr(h->parent,0,sizeof h->parent) ||
       hbl_absolute(base,absolute) || !hbl_same_path(h->parent,absolute) || memcmp(h->base,reader->summary.h.base,65) ||
       memcmp(h->references,reader->cache,65))goto done;
#define HBC_MAP(name,count,limit) do{size_t n=(size_t)(count);if(n>f.remaining/sizeof(size_t))goto done; \
    map->name=ARENA_ALLOC(arena,(n?n:1)*sizeof *map->name);if(hbm_get(&f,map->name,n*sizeof *map->name))goto done; \
    for(size_t i=0;i<n;i++)if(map->name[i]>=(limit) || (i && map->name[i-1]>=map->name[i]))goto done;}while(0)
    HBC_MAP(chart,h->charts,parent->run->n_charts);HBC_MAP(relation,h->relations,parent->run->n_rels);
    HBC_MAP(layer,h->layers,parent->run->n_layers);HBC_MAP(pair,h->pairs,parent->winding?parent->winding->n_pairs:0);
    if(hbm_verified_end(&f,map->digest))goto done;
    hbm_path(path,child,"leaf_state.key");FILE *fp=fopen(path,"rb");if(!fp)goto done;
    int okay=fread(key,1,64,fp)==64 && fgetc(fp)==EOF && !memcmp(key,map->digest,65);
    if(fclose(fp))okay=0;if(!okay)goto done;rc=0;
done:
    if(fclose(f.fp))rc=-1;return rc;
#undef HBC_MAP
}

static size_t hbc_node(size_t n,const size_t *mapping,size_t count)
{return n==SIZE_MAX?SIZE_MAX:n<count?mapping[n]:SIZE_MAX;}

static int hbc_merge_child(const char *base,const HbcMap *map,const AhbState *child,const HbrReader *reader,
                           const HbmResume *resume,AhbState *parent,HbrReader *original,HbcPatch *patch,
                           HbcCoverage *coverage,HbmResume *combined,Arena_T scratch)
{
    AsmRun *run=parent->run;const AsmRun *part=child->run;size_t nc=part->n_charts;
    if(map->h.charts!=nc || map->h.relations!=part->n_rels || map->h.layers!=part->n_layers ||
       map->h.pairs!=(child->winding?child->winding->n_pairs:0) || resume->h.phase || child->no_eject || child->join_marked ||
       !reader->sources.ref || reader->sources.h.version!=2 || parent->duplicates!=child->duplicates ||
       child->nodes<nc || child->nodes-nc>(size_t)INT32_MAX-parent->nodes)return -1;
    /* The child's geometry directory must be precisely the parent's selection,
     * including map/cut/split digests, rather than merely matching face counts. */
    HblHeader expected=original->sources.h;expected.version=2;expected.ref_size=sizeof(HblRef);expected.charts=nc;
    if(!original->sources.ref){
        char path[2048];expected.source_charts=run->n_charts;
        hbm_path(path,base,"leaf_state.asr");if(hbl_absolute(path,expected.source) || hbm_tail(path,expected.source_sha))return -1;
        hbm_path(path,base,"leaf_state.asri");if(hbl_absolute(path,expected.source_index) || hbm_tail(path,expected.index_sha))return -1;
    }
    if(memcmp(&expected,&reader->sources.h,sizeof expected))return -1;
    size_t *nodes=ARENA_ALLOC(scratch,child->nodes*sizeof *nodes),start=parent->nodes;
    for(size_t n=0;n<child->nodes;n++)nodes[n]=n<nc?map->chart[n]:start+n-nc;
    if(ahb_reserve(parent,start+child->nodes-nc))return -1;
    size_t attempts=parent->attempts,stamp=parent->stamp;
    for(size_t c=0;c<nc;c++){
        size_t g=map->chart[c];if(coverage->chart[g])return -1;coverage->chart[g]=(uint8_t)(map->h.child+1);
        HblRef ref={0};ref.owner=ref.chart=g;
        if(original->sources.ref)ref=original->sources.ref[g];
        if(memcmp(&ref,reader->sources.ref+c,sizeof ref) ||
           memcmp(original->summary.chart+g,reader->summary.chart+c,sizeof(HbrChart)) ||
           parent->input_mirror[g]!=child->input_mirror[c] || parent->incumbent[g]!=child->incumbent[c])return -1;
        AsmChart row=part->charts[c],old=run->charts[g];
        if(row.nv!=old.nv || row.nf!=old.nf || row.comp!=old.comp || row.area3d!=old.area3d ||
           memcmp(row.centroid,old.centroid,sizeof row.centroid) || memcmp(row.bbox_lo,old.bbox_lo,sizeof row.bbox_lo) ||
           memcmp(row.bbox_hi,old.bbox_hi,sizeof row.bbox_hi))return -1;
        row.id=(int32_t)g;row.cube=old.cube;row.parent=old.parent;
        if(row.placement_parent>=0){if((size_t)row.placement_parent>=nc)return -1;row.placement_parent=(int32_t)map->chart[row.placement_parent];}
        size_t owner=hbc_node(child->owner[c],nodes,child->nodes);
        row.placement_group=owner==SIZE_MAX?-1:(int32_t)owner;
        run->charts[g]=row;parent->owner[g]=owner;
        if(child->next[c]!=SIZE_MAX && child->next[c]>=nc)return -1;
        parent->next[g]=child->next[c]==SIZE_MAX?SIZE_MAX:map->chart[child->next[c]];
        parent->lazy[g]=child->lazy[c];memcpy(parent->box+4*g,child->box+4*c,4*sizeof(double));
        parent->stamp_of[g]=child->stamp_of[c]?stamp+child->stamp_of[c]:0;
        if(reader->patch[c].sequence){
            HbrFile *file=hbr_file(reader,reader->patch[c].sequence);if(!file)return -1;
            char *copy=ARENA_ALLOC(parent->arena,strlen(file->path)+1);strcpy(copy,file->path);
            patch[g].path=copy;patch[g].record=reader->patch[c];
        }
    }
    for(size_t n=0;n<child->nodes;n++){
        size_t g=nodes[n];AhbNode row=child->node[n];
        row.child[0]=hbc_node(row.child[0],nodes,child->nodes);row.child[1]=hbc_node(row.child[1],nodes,child->nodes);
        row.parent=hbc_node(row.parent,nodes,child->nodes);
        if((row.head!=SIZE_MAX && row.head>=nc) || (row.tail!=SIZE_MAX && row.tail>=nc))return -1;
        row.head=row.head==SIZE_MAX?SIZE_MAX:map->chart[row.head];row.tail=row.tail==SIZE_MAX?SIZE_MAX:map->chart[row.tail];
        if(row.attempt)row.attempt+=attempts;parent->node[g]=row;
        parent->frame[g]=nodes[child->frame[n]];
        parent->refused_frame[g]=hbc_node(child->refused_frame[n],nodes,child->nodes);
        parent->refused_stamp[g]=child->refused_stamp[n]?stamp+child->refused_stamp[n]:0;
        parent->refused_level[g]=child->refused_level[n];
        memcpy(parent->refused_box+4*g,child->refused_box+4*n,4*sizeof(double));
    }
    parent->nodes=start+child->nodes-nc;
    for(size_t r=0;r<part->n_rels;r++){
        size_t g=map->relation[r];AsmRelation row=part->rels[r],old=run->rels[g];
        if(coverage->relation[g])return -1;coverage->relation[g]=1;
        if(row.a<0 || row.b<0 || (size_t)row.a>=nc || (size_t)row.b>=nc ||
           map->chart[row.a]!=(size_t)old.a || map->chart[row.b]!=(size_t)old.b || row.corr_count!=old.corr_count ||
           row.corr_first<0 || (size_t)row.corr_first>part->n_corr || (size_t)row.corr_count>part->n_corr-(size_t)row.corr_first ||
           memcmp(part->corr+row.corr_first,run->corr+old.corr_first,(size_t)row.corr_count*sizeof *run->corr))return -1;
        row.a=old.a;row.b=old.b;row.corr_first=old.corr_first;run->rels[g]=row;
    }
    for(size_t l=0;l<part->n_layers;l++){
        size_t g=map->layer[l];AsmLayerPair row=part->layers[l],old=run->layers[g];
        if(coverage->layer[g] || row.a<0 || row.b<0 || (size_t)row.a>=nc || (size_t)row.b>=nc ||
            row.hit_count!=old.hit_count || row.hit_first<0 || (size_t)row.hit_first>part->n_layer_hits ||
            (size_t)row.hit_count>part->n_layer_hits-(size_t)row.hit_first)return -1;
        coverage->layer[g]=1;row.a=(int32_t)map->chart[row.a];row.b=(int32_t)map->chart[row.b];row.hit_first=old.hit_first;
        if(memcmp(&row,&old,sizeof row))return -1;
        for(int32_t k=0;k<old.hit_count;k++){
            AsmLayerHit hit=part->layer_hits[(size_t)part->layers[l].hit_first+(size_t)k];
            if(hit.a<0 || hit.b<0 || (size_t)hit.a>=nc || (size_t)hit.b>=nc)return -1;
            hit.a=(int32_t)map->chart[hit.a];hit.b=(int32_t)map->chart[hit.b];
            if(memcmp(&hit,run->layer_hits+(size_t)old.hit_first+(size_t)k,sizeof hit))return -1;
        }
    }
    if((parent->winding!=NULL)!=(child->winding!=NULL))return -1;
    if(child->winding){
        const AsmWinding *a=child->winding,*b=parent->winding;
        if(memcmp(a->axis,b->axis,sizeof a->axis) || memcmp(a->e1,b->e1,sizeof a->e1) || memcmp(a->e2,b->e2,sizeof a->e2))return -1;
        for(size_t r=0;r<part->n_rels;r++)if(memcmp(a->cross+r,b->cross+map->relation[r],sizeof *a->cross))return -1;
        for(size_t p=0;p<a->n_pairs;p++){
            AsmWindingPair row=a->pair[p],expected=b->pair[map->pair[p]];
            if(coverage->pair[map->pair[p]])return -1;coverage->pair[map->pair[p]]=1;
            if(row.a<0 || row.b<0 || (size_t)row.a>=nc || (size_t)row.b>=nc)return -1;
            row.a=(int32_t)map->chart[row.a];row.b=(int32_t)map->chart[row.b];
            if(row.via_valid){
                if(row.via<0 || (size_t)row.via>=nc)return -1;
                row.via=(int32_t)map->chart[row.via];
            }else if(expected.via_valid){
                if(expected.via<0 || (size_t)expected.via>=run->n_charts ||
                   coverage->chart[expected.via]==map->h.child+1)return -1;
                expected.via=-1;expected.via_valid=0;expected.lift_via=NAN;
            }
            if(memcmp(&row,&expected,sizeof row))return -1;
        }
    }
    for(size_t r=0;r<child->refusals;r++){
        AhbRefusal row=child->refusal[r];row.a=nodes[row.a];row.b=nodes[row.b];row.attempt+=attempts;
        AhbRefusal *out=ahb_refusal_add(parent,(size_t)row.a,(size_t)row.b);*out=row;
    }
    parent->roots+=child->roots;parent->merges+=child->merges;parent->attempts+=child->attempts;parent->ejected+=child->ejected;
    parent->merged_area+=child->merged_area;
#define HBC_ADD(name) parent->name+=child->name
    HBC_ADD(stamp);HBC_ADD(rounds);HBC_ADD(waves);HBC_ADD(corrections);HBC_ADD(limited);HBC_ADD(stalled);HBC_ADD(deferred);
    HBC_ADD(news_skipped);HBC_ADD(onto);HBC_ADD(resurveys);HBC_ADD(refits);HBC_ADD(refit_rigid);
    HBC_ADD(refused_stacked_layers);HBC_ADD(refused_winding_cycles);HBC_ADD(refused_layer_loss);HBC_ADD(stacked_layer_plans);
    HBC_ADD(layer_cut_withheld);HBC_ADD(accepted_work);HBC_ADD(refused_work);HBC_ADD(discarded_work);
#undef HBC_ADD
    if(child->widest>parent->widest)parent->widest=child->widest;
    combined->h.work_seconds[0]+=resume->h.work_seconds[0];return 0;
}

/* Copy current deformation records with a fixed-size buffer. Rigid child poses
 * stay in metadata; unchanged certified leaf UVs remain in their source packs. */
static int hbc_patches(const char *delta,AhbState *s,HbrReader *reader,const HbmRuntime *h,
                       const HbcPatch *patch,char digest[65],size_t *records,uint64_t *bytes)
{
    char path[2048],tmp[2048];
    if(snprintf(path,sizeof path,"%s.uv",delta)>=(int)sizeof path || snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return -1;
    HbmFile f={0};f.fp=fopen(tmp,"wb");if(!f.fp)return -1;VesSha256_init(&f.sha);int okay=1;
#define HBC_PUT(p,n) do{if(hbm_put(&f,(p),(n))){okay=0;goto finish;}}while(0)
    HBC_PUT("AHBUVP02",8);HBC_PUT(h->base,65);HBC_PUT(h->parent,65);HBC_PUT(&h->sequence,sizeof h->sequence);
    for(size_t c=0;c<s->run->n_charts;c++)if(patch[c].path){
        const HbrPatch *in=&patch[c].record;
        if(in->bytes!=2*s->run->charts[c].nv*sizeof(double)){okay=0;goto finish;}
        FILE *fp=fopen(patch[c].path,"rb");if(!fp){okay=0;goto finish;}
        HbrPatch out={0};out.sequence=h->sequence;out.offset=f.written;out.bytes=in->bytes;
        VesSha256 record;VesSha256_init(&record);double buffer[8192];uint64_t remain=in->bytes;
        if(hbr_seek(fp,in->offset))okay=0;
        while(remain && okay){
            size_t n=remain<sizeof buffer?(size_t)remain:sizeof buffer;
            if(fread(buffer,1,n,fp)!=n){okay=0;break;}
            for(size_t v=0;v<n/sizeof(double);v++)if(!isfinite(buffer[v]))okay=0;
            if(!okay)break;VesSha256_update(&record,buffer,n);
            if(hbm_put(&f,buffer,n)){okay=0;break;}remain-=n;
        }
        if(fclose(fp))okay=0;VesSha256_hex(&record,out.digest);
        if(!okay || memcmp(out.digest,in->digest,65)){okay=0;goto finish;}
        reader->patch[c]=out;(*records)++;*bytes+=out.bytes;
    }
finish:
    VesSha256_hex(&f.sha,digest);if(okay && fwrite(digest,1,64,f.fp)!=64)okay=0;
    return hbm_commit_file(f.fp,okay,tmp,path);
#undef HBC_PUT
}

static int hbc_same(const AhbState *a,const AhbState *b,const HbrReader *stored,const HbcPatch *patch)
{
    size_t nc=a->run->n_charts,nr=a->run->n_rels;
    if(b->run->n_charts!=nc || b->run->n_rels!=nr || a->nodes!=b->nodes || a->roots!=b->roots ||
       a->merges!=b->merges || a->attempts!=b->attempts || a->ejected!=b->ejected || a->refusals!=b->refusals ||
       a->stamp!=b->stamp || memcmp(a->run->rels,b->run->rels,nr*sizeof *a->run->rels))return 0;
#define HBC_SAME(name,n) if(memcmp(a->name,b->name,(n)*sizeof *a->name))return 0
    HBC_SAME(node,a->nodes);HBC_SAME(owner,nc);HBC_SAME(next,nc);HBC_SAME(lazy,nc);
    HBC_SAME(frame,a->nodes);HBC_SAME(refused_frame,a->nodes);HBC_SAME(refused_stamp,a->nodes);
    HBC_SAME(refused_level,a->nodes);HBC_SAME(refused_box,4*a->nodes);HBC_SAME(stamp_of,nc);HBC_SAME(source_group,nc);
    HBC_SAME(input_mirror,nc);HBC_SAME(incumbent,nc);
    if(a->refusals){HBC_SAME(refusal,a->refusals);}
#undef HBC_SAME
    for(size_t c=0;c<nc;c++){
        AsmChart x=a->run->charts[c],y=b->run->charts[c];hbm_chart_pointers(&x);hbm_chart_pointers(&y);
        if(memcmp(&x,&y,sizeof x) || (!!patch[c].path)!=(stored->patch[c].sequence!=0))return 0;
        if(patch[c].path && (patch[c].record.bytes!=stored->patch[c].bytes ||
            memcmp(patch[c].record.digest,stored->patch[c].digest,65)))return 0;
    }
    return 1;
}

static int hbc_receipt(const char *out,const char *identity,const char *parent,const AhbState *state,
                       const HbcChild *saved,size_t count,const HbcPatch *patch)
{
    size_t records=0;uint64_t bytes=0;
    for(size_t c=0;c<state->run->n_charts;c++)if(patch[c].path){records++;bytes+=patch[c].record.bytes;}
    char path[2048],tmp[2048],digest[65];hbm_path(path,out,"compose.ahbr");if(hbm_tail(path,digest))return -1;
    hbm_path(path,out,"compose.json");if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return -1;
    FILE *fp=fopen(tmp,"wb");if(!fp)return -1;
    int okay=fprintf(fp,"{\"schema\":\"assembly-reference-compose-v1\",\"identity\":\"%s\",\"parent_sha256\":\"%s\","
        "\"delta_sha256\":\"%s\",\"charts\":%zu,\"roots\":%zu,\"merges\":%zu,\"geometry_reads\":0,\"geometry_copied\":false,"
        "\"uv_records\":%zu,\"uv_bytes\":%llu,\"boundary_evidence_retained\":true,\"children\":[",
        identity,parent,digest,state->run->n_charts,state->roots,state->merges,records,(unsigned long long)bytes)>0;
    for(size_t i=0;i<count && okay;i++)okay=fprintf(fp,"%s{\"child\":%llu,\"checkpoint_sha256\":\"%s\",\"mapping_sha256\":\"%s\"}",
        i?",":"",(unsigned long long)saved[i].id,saved[i].checkpoint,saved[i].mapping)>0;
    if(okay)okay=fputs("]}\n",fp)!=EOF;return hbm_commit_file(fp,okay,tmp,path);
}

int AsmRepair_reference_compose_case(const char *base,const char *children,const char *output)
{
    Arena_T arena=Arena_new(),aux=Arena_new(),scratch=Arena_new(),child_arena=Arena_new(),child_aux=Arena_new();
    AsmRun run={0};AhbState state={0};HbrReader reader={0};HbmResume resume={0};int rc=-1;double started=ves_clock_sec();
    char base_path[2048],out[2048],path[2048],chain[2048],delta[2048],parent[65],identity[65];
    HbcChild saved[8]={{0}};size_t count=0,records=0;uint64_t bytes=0;FILE *list=NULL;
    ves_mkdir(output);
    if(hbl_absolute(base,base_path) || hbl_absolute(output,out) || hbl_same_path(base_path,out))goto done;
    hbm_path(chain,out,"empty-chain.txt");if(hbc_text_file(chain,""))goto done;FILE *fp=NULL;
    if(hbr_restore(base,chain,arena,aux,&run,&state,&resume,&reader,parent) || state.nodes!=run.n_charts ||
       state.merges || state.attempts || state.ejected || state.refusals)goto done;
    for(size_t c=0;c<run.n_charts;c++)if((state.owner[c]!=SIZE_MAX && state.owner[c]!=c) || state.lazy[c].pending || reader.patch[c].sequence)goto done;
    HbcPatch *patch=ARENA_CALLOC(arena,run.n_charts,sizeof *patch);HbcCoverage coverage={0};
    coverage.chart=ARENA_CALLOC(arena,run.n_charts,1);coverage.relation=ARENA_CALLOC(arena,run.n_rels?run.n_rels:1,1);
    coverage.layer=ARENA_CALLOC(arena,run.n_layers?run.n_layers:1,1);
    coverage.pair=ARENA_CALLOC(arena,state.winding?state.winding->n_pairs+1:1,1);
    state.roots=0;VesSha256 hash;VesSha256_init(&hash);VesSha256_update(&hash,"AHBCOMP1",8);
    VesSha256_update(&hash,base_path,strlen(base_path)+1);VesSha256_update(&hash,parent,65);VesSha256_update(&hash,reader.cache,65);
    list=fopen(children,"rb");if(!list)goto done;char line[4096];
    while(fgets(line,sizeof line,list)){
        size_t n=strcspn(line,"\r\n");if(line[n]==0 && !feof(list))goto done;line[n]=0;if(!n)continue;
        char *tab=strchr(line,'\t');if(!tab || strchr(tab+1,'\t') || count>=8)goto done;*tab++=0;
        HbcChild *entry=saved+count;
        if(hbl_absolute(line,entry->directory) || hbl_absolute(tab,entry->chain) || hbl_same_path(entry->directory,out))goto done;
        HbcMap map={0};if(hbc_map_read(entry->directory,base,&state,&reader,scratch,&map))goto done;
        entry->id=map.h.child;memcpy(entry->mapping,map.digest,65);
        if(count && entry->id<=saved[count-1].id)goto done;
        AsmRun child_run={0};AhbState child={0};HbrReader child_reader={0};HbmResume child_resume={0};
        if(hbr_restore(entry->directory,entry->chain,child_arena,child_aux,&child_run,&child,&child_resume,&child_reader,entry->checkpoint) ||
           hbc_merge_child(base,&map,&child,&child_reader,&child_resume,&state,&reader,patch,&coverage,&resume,scratch))goto done;
        VesSha256_update(&hash,&entry->id,sizeof entry->id);VesSha256_update(&hash,entry->mapping,65);VesSha256_update(&hash,entry->checkpoint,65);
        count++;Arena_free(child_aux);Arena_free(child_arena);Arena_free(scratch);
    }
    {int okay=!ferror(list);if(fclose(list))okay=0;list=NULL;if(!okay || !count)goto done;}
    for(size_t c=0;c<run.n_charts;c++)if(!coverage.chart[c])goto done;
    for(size_t r=0;r<run.n_rels;r++)if((coverage.chart[run.rels[r].a]==coverage.chart[run.rels[r].b])!=(coverage.relation[r]!=0))goto done;
    for(size_t l=0;l<run.n_layers;l++)if((coverage.chart[run.layers[l].a]==coverage.chart[run.layers[l].b])!=(coverage.layer[l]!=0))goto done;
    if(state.winding)for(size_t p=0;p<state.winding->n_pairs;p++){
        const AsmWindingPair *q=state.winding->pair+p;
        if((q->valid && coverage.chart[q->a]==coverage.chart[q->b])!=(coverage.pair[p]!=0))goto done;
    }
    VesSha256_hex(&hash,identity);if(hbm_leaf_identity(out,identity))goto done;
    state.first_attempt=state.attempts+1;state.batch_done=0;state.budget_level=0;
    ahb_index(&state);hbm_path(delta,out,"compose.ahbr");
    fp=fopen(delta,"rb");
    if(fp){
        fclose(fp);hbm_path(chain,out,"chain.txt");
        char text[2050];snprintf(text,sizeof text,"%s\n",delta);if(hbc_text_file(chain,text))goto done;
        Arena_free(child_arena);Arena_free(child_aux);
        AsmRun check_run={0};AhbState check={0};HbrReader check_reader={0};HbmResume check_resume={0};char key[65];
        if(hbr_restore(base,chain,child_arena,child_aux,&check_run,&check,&check_resume,&check_reader,key) ||
           !hbc_same(&state,&check,&check_reader,patch))goto done;
        for(size_t c=0;c<run.n_charts;c++)if(check_reader.patch[c].sequence){
            double *uv=NULL;if(hbr_patch_read(&check_reader,c,scratch,&uv))goto done;Arena_free(scratch);
        }
        if(hbm_step_receipt(delta,&check,&check_resume,check_resume.h.step_work,check_resume.h.step_wall) ||
           hbc_receipt(out,identity,parent,&state,saved,count,patch))goto done;rc=0;goto done;
    }
    resume.h.step_work=0;resume.h.step_wall=ves_clock_sec()-started;
    char patches[65];if(hbm_runtime_save(&state,&resume,parent,HBR_VERSION) ||
        hbc_patches(delta,&state,&reader,&resume.h,patch,patches,&records,&bytes) ||
        hbr_delta_manifest(delta,&state,&reader,&resume,patches) ||
        hbm_step_receipt(delta,&state,&resume,0,ves_clock_sec()-started))goto done;
    hbm_path(chain,out,"chain.txt");char text[2050];snprintf(text,sizeof text,"%s\n",delta);if(hbc_text_file(chain,text))goto done;
    if(hbc_receipt(out,identity,parent,&state,saved,count,patch))goto done;
    fprintf(stderr,"[assembly reference compose] %zu children: %zu charts, %zu roots, %zu inherited merges; %zu UV records; no geometry reads\n",
        count,run.n_charts,state.roots,state.merges,records);rc=0;
done:
    if(list)fclose(list);Arena_dispose(&child_aux);Arena_dispose(&child_arena);Arena_dispose(&scratch);
    Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}
