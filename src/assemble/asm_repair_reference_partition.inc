/* Spatial children of a certified, unmerged leaf base. Each child has local
 * chart/witness ids and a compact negative-layer certificate. Source meshes,
 * cut/split packs and map UVs remain immutable references. The checked mapping
 * back to the parent retains ownership of every omitted boundary obligation.
 * This is preparation for hierarchical reduction, not parent composition. */
typedef struct HbpMapHeader {
    uint64_t version,child,charts,relations,layers,pairs;
    char parent[2048],base[65],references[65];
} HbpMapHeader;

static int hbp_verified_file(const char *path,const char digest[65])
{
    HbmFile f;if(hbm_open_read(path,&f))return -1;int rc=-1;char buffer[65536],actual[65];
    while(f.remaining){size_t n=f.remaining<sizeof buffer?(size_t)f.remaining:sizeof buffer;
        if(hbm_get(&f,buffer,n))goto done;}
    if(!hbm_verified_end(&f,actual) && !memcmp(actual,digest,65))rc=0;
done:
    if(fclose(f.fp))rc=-1;return rc;
}

static int hbp_map_write(const char *dir,const HbpMapHeader *h,const size_t *charts,const size_t *relations,
                         const size_t *layers,const size_t *pairs,char digest[65])
{
    const void *data[]={"AHBPAR01",h,charts,relations,layers,pairs};
    size_t bytes[]={8,sizeof *h,(size_t)h->charts*sizeof *charts,(size_t)h->relations*sizeof *relations,
        (size_t)h->layers*sizeof *layers,(size_t)h->pairs*sizeof *pairs};
    VesSha256 sha;VesSha256_init(&sha);for(int i=0;i<6;i++)VesSha256_update(&sha,data[i],bytes[i]);
    VesSha256_hex(&sha,digest);char path[2048],tmp[2048];hbm_path(path,dir,"partition.map");
    FILE *existing=fopen(path,"rb");if(existing){fclose(existing);return hbp_verified_file(path,digest);}
    if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return -1;
    FILE *fp=fopen(tmp,"wb");if(!fp)return -1;int okay=1;
    for(int i=0;i<6 && okay;i++)if(bytes[i])okay=fwrite(data[i],1,bytes[i],fp)==bytes[i];
    if(okay)okay=fwrite(digest,1,64,fp)==64;
    return hbm_commit_file(fp,okay,tmp,path);
}

static int hbp_child(const char *parent,const char *out,unsigned child,const uint8_t *keep,
                     const AhbState *source,const HbrReader *reader,char child_base[65],char map_digest[65])
{
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;
    AhbState state={0};HblSources refs={0};HbpMapHeader map={0};int rc=-1;size_t *global=NULL;
    const AsmRun *original=source->run;char path[2048],index_path[2048],key[65];ves_mkdir(out);
    if(AsmStore_graph_subset(original,keep,&run,&global) || ahb_init(&state,&run,arena))goto done;
    int32_t *local=ARENA_ALLOC(arena,original->n_charts*sizeof *local);
    for(size_t c=0;c<original->n_charts;c++)local[c]=-1;
    for(size_t c=0;c<run.n_charts;c++)local[global[c]]=(int32_t)c;
    size_t *relations=ARENA_ALLOC(arena,(run.n_rels?run.n_rels:1)*sizeof *relations),nr=0;
    for(size_t r=0;r<original->n_rels;r++)if(keep[original->rels[r].a] && keep[original->rels[r].b])relations[nr++]=r;
    size_t *layers=ARENA_ALLOC(arena,(run.n_layers?run.n_layers:1)*sizeof *layers),nl=0;
    for(size_t l=0;l<original->n_layers;l++)if(keep[original->layers[l].a] && keep[original->layers[l].b])layers[nl++]=l;
    if(nr!=run.n_rels || nl!=run.n_layers)goto done;
    HbrChart *summary=ARENA_ALLOC(arena,run.n_charts*sizeof *summary);
    uint8_t *uv=ARENA_ALLOC(arena,run.n_charts),*placed=ARENA_ALLOC(arena,run.n_charts);
    refs=reader->sources;refs.h.version=2;refs.h.ref_size=sizeof(HblRef);refs.h.charts=run.n_charts;
    refs.ref=ARENA_CALLOC(arena,run.n_charts,sizeof *refs.ref);
    if(!reader->sources.ref){
        refs.h.source_charts=original->n_charts;
        hbm_path(path,parent,"leaf_state.asr");hbm_path(index_path,parent,"leaf_state.asri");
        if(hbl_absolute(path,refs.h.source) || hbl_absolute(index_path,refs.h.source_index) ||
            hbm_tail(path,refs.h.source_sha) || hbm_tail(index_path,refs.h.index_sha))goto done;
        refs.source=reader->base;
    }
    state.geometry_reader=hbl_read_chart;state.geometry_context=&refs;state.has_uv=uv;state.has_placed=placed;ahb_lazy_enable(&state);
    for(size_t c=0;c<run.n_charts;c++){
        size_t g=global[c];summary[c]=reader->summary.chart[g];uv[c]=(uint8_t)summary[c].has_uv;placed[c]=(uint8_t)summary[c].has_placed;
        if(reader->sources.ref)refs.ref[c]=reader->sources.ref[g];else refs.ref[c].owner=refs.ref[c].chart=g;
        memcpy(state.box+4*c,summary[c].box,sizeof summary[c].box);memcpy(state.lazy[c].box,summary[c].box,sizeof summary[c].box);
        memcpy(state.lazy[c].origin,summary[c].origin,sizeof summary[c].origin);
        state.input_mirror[c]=source->input_mirror[g];state.incumbent[c]=source->incumbent[g];
        if(source->owner[g]!=SIZE_MAX)ahb_leaf_register_summary(&state,c);else ahb_unregister(run.charts+c);
    }
    AsmWinding winding={0};size_t *pairs=NULL;
    if(source->winding){
        const AsmWinding *w=source->winding;winding=*w;winding.n_charts=run.n_charts;winding.n_rels=run.n_rels;winding.n_pairs=0;
        winding.cross=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *winding.cross);
        for(size_t r=0;r<nr;r++)winding.cross[r]=w->cross[relations[r]];
        for(size_t p=0;p<w->n_pairs;p++)if(w->pair[p].valid && keep[w->pair[p].a] && keep[w->pair[p].b])winding.n_pairs++;
        size_t np=winding.n_pairs,at=0;
        winding.pair=ARENA_ALLOC(arena,(np?np:1)*sizeof *winding.pair);pairs=ARENA_ALLOC(arena,(np?np:1)*sizeof *pairs);
        winding.pair_first=ARENA_CALLOC(arena,run.n_charts+1,sizeof *winding.pair_first);
        for(size_t p=0;p<w->n_pairs;p++)if(w->pair[p].valid && keep[w->pair[p].a] && keep[w->pair[p].b]){
            AsmWindingPair q=w->pair[p];
            if(q.via_valid){
                if(q.via<0 || (size_t)q.via>=original->n_charts)goto done;
                q.via=local[q.via];if(q.via<0){q.via_valid=0;q.lift_via=NAN;}
            }
            q.a=local[q.a];q.b=local[q.b];pairs[at]=p;winding.pair[at++]=q;
            winding.pair_first[(size_t)q.a+1]++;winding.pair_first[(size_t)q.b+1]++;
        }
        for(size_t c=0;c<run.n_charts;c++)winding.pair_first[c+1]+=winding.pair_first[c];
        winding.pair_list=ARENA_ALLOC(arena,(2*np+1)*sizeof *winding.pair_list);
        size_t *cursor=ARENA_ALLOC(arena,run.n_charts*sizeof *cursor);memcpy(cursor,winding.pair_first,run.n_charts*sizeof *cursor);
        for(size_t p=0;p<np;p++){const AsmWindingPair *q=winding.pair+p;
            winding.pair_list[cursor[q->a]++]=p;winding.pair_list[cursor[q->b]++]=p;}
        state.winding=&winding;
    }
    map.version=1;map.child=child;map.charts=run.n_charts;map.relations=nr;map.layers=nl;map.pairs=winding.n_pairs;
    if(hbl_absolute(parent,map.parent))goto done;
    memcpy(map.base,reader->summary.h.base,65);memcpy(map.references,reader->cache,65);
    if(hbp_map_write(out,&map,global,relations,layers,pairs,map_digest) || hbm_leaf_identity(out,map_digest))goto done;
    const char *required[]={"leaf_state.asr","leaf_state.asri","leaf.references","leaf.sources"};int complete=1;
    for(size_t i=0;i<sizeof required/sizeof required[0];i++){
        hbm_path(path,out,required[i]);FILE *fp=fopen(path,"rb");if(fp)fclose(fp);else complete=0;
    }
    if(complete){
        char chain[2048],restored[65];hbm_path(chain,out,"empty-chain.txt");FILE *fp=fopen(chain,"wb");if(!fp || fclose(fp))goto done;
        AsmRun saved={0};AhbState saved_state={0};HbrReader saved_reader={0};HbmResume resume={0};Arena_T aux=Arena_new();
        int valid=!hbr_restore(out,chain,scratch,aux,&saved,&saved_state,&resume,&saved_reader,restored) &&
            saved.n_charts==run.n_charts && saved.n_rels==run.n_rels && saved_state.nodes==run.n_charts &&
            saved_state.leaves==state.leaves && saved_state.merges==0 && saved_reader.sources.h.version==2;
        Arena_dispose(&aux);if(!valid)goto done;
    }else{
        state.no_escalate=source->no_escalate;state.duplicates=source->duplicates;
        if(hbl_sources_write(out,&refs,key) || ahb_save_key(&state,key))goto done;
        hbm_path(path,out,"leaf_state.asr");hbm_path(index_path,out,"leaf_state.asri");
        if(AsmStore_write_run_metadata(path,index_path,&run) || hbr_base_write_summaries(&state,out,summary))goto done;
    }
    hbm_path(path,out,"leaf_state.asr");if(hbm_tail(path,child_base))goto done;rc=0;
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

static int hbp_partition(const char *base,const char *out,const uint8_t *group,const AhbState *s,const HbrReader *reader)
{
    const AsmRun *run=s->run;char parent[2048],target[2048],key[65],path[2048],tmp[2048];
    if(!group || s->nodes!=run->n_charts || s->merges || s->attempts || s->ejected || s->refusals ||
        hbl_absolute(base,parent) || hbl_absolute(out,target) || hbl_same_path(parent,target))return -1;
    size_t counts[8]={0},cross=0,cross_layers=0,cross_winding=0;
    for(size_t c=0;c<run->n_charts;c++){
        if(group[c]>7 || (s->owner[c]!=SIZE_MAX && s->owner[c]!=c) || reader->patch[c].sequence || s->lazy[c].pending)return -1;
        counts[group[c]]++;
    }
    for(size_t r=0;r<run->n_rels;r++)cross+=group[run->rels[r].a]!=group[run->rels[r].b];
    for(size_t l=0;l<run->n_layers;l++){
        const AsmLayerPair *q=run->layers+l;
        if(q->a<0 || q->b<0 || (size_t)q->a>=run->n_charts || (size_t)q->b>=run->n_charts)return -1;
        cross_layers+=group[q->a]!=group[q->b];
    }
    if(s->winding)for(size_t p=0;p<s->winding->n_pairs;p++){const AsmWindingPair *q=s->winding->pair+p;
        if(q->valid)cross_winding+=group[q->a]!=group[q->b];}
    VesSha256 sha;VesSha256_init(&sha);VesSha256_update(&sha,"AHBPART1",8);VesSha256_update(&sha,parent,strlen(parent)+1);
    VesSha256_update(&sha,reader->summary.h.base,65);VesSha256_update(&sha,reader->cache,65);
    VesSha256_update(&sha,group,run->n_charts);VesSha256_hex(&sha,key);
    ves_mkdir(out);if(hbm_leaf_identity(out,key))return -1;
    Arena_T scratch=Arena_new();uint8_t *keep=ARENA_ALLOC(scratch,run->n_charts);int rc=-1;size_t children=0;
    char base_keys[8][65]={{0}},map_keys[8][65]={{0}};
    for(unsigned part=0;part<8;part++)if(counts[part]){
        if(snprintf(path,sizeof path,"%s/child%u",out,part)>=(int)sizeof path)goto done;
        for(size_t c=0;c<run->n_charts;c++)keep[c]=(uint8_t)(group[c]==part);
        if(hbp_child(base,path,part,keep,s,reader,base_keys[part],map_keys[part]))goto done;children++;
    }
    hbm_path(path,out,"partition.json");if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)goto done;
    FILE *fp=fopen(tmp,"wb");if(!fp)goto done;
    int okay=fprintf(fp,"{\"schema\":\"assembly-leaf-partition-v1\",\"identity\":\"%s\",\"parent_sha256\":\"%s\","
        "\"charts\":%zu,\"boundary_relations\":%zu,\"boundary_layers\":%zu,\"boundary_winding_pairs\":%zu,"
        "\"geometry_copied\":false,\"global_certificate\":false,\"children\":[",
        key,reader->summary.h.base,run->n_charts,cross,cross_layers,cross_winding)>0;
    size_t written=0;for(unsigned part=0;part<8 && okay;part++)if(counts[part])okay=fprintf(fp,
        "%s{\"child\":%u,\"directory\":\"child%u\",\"charts\":%zu,\"base_sha256\":\"%s\",\"mapping_sha256\":\"%s\"}",
        written++?",":"",part,part,counts[part],base_keys[part],map_keys[part])>0;
    if(okay)okay=fputs("]}\n",fp)!=EOF;
    if(hbm_commit_file(fp,okay,tmp,path))goto done;
    fprintf(stderr,"[assembly leaf partition] %zu charts in %zu children; %zu boundary relations retained by parent; geometry remains referenced\n",
        run->n_charts,children,cross);rc=0;
done:
    Arena_dispose(&scratch);return rc;
}

int AsmRepair_reference_partition_case(const char *base,const char *out,const double split[3])
{
    if(!split)return -1;for(int d=0;d<3;d++)if(!isfinite(split[d]))return -1;
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun run={0};AhbState state={0};HbmResume resume={0};HbrReader reader={0};
    char chain[2048],parent[65],source[2048],target[2048];int rc=-1;
    if(hbl_absolute(base,source) || hbl_absolute(out,target) || hbl_same_path(source,target))goto done;
    ves_mkdir(out);hbm_path(chain,out,"empty-chain.txt");FILE *fp=fopen(chain,"wb");if(!fp || fclose(fp))goto done;
    if(hbr_restore(base,chain,arena,aux,&run,&state,&resume,&reader,parent))goto done;
    uint8_t *group=ARENA_CALLOC(arena,run.n_charts,1);
    for(size_t c=0;c<run.n_charts;c++){
        const AsmChart *ch=run.charts+c;double point[3];memcpy(point,ch->centroid,sizeof point);
        if(ch->cube>=0 && (size_t)ch->cube<run.n_cubes && run.pile[ch->cube].has_id){
            const MeshPileEntry *cube=run.pile+ch->cube;
            point[0]=cube->oz+run.cube_size*.5;point[1]=cube->oy+run.cube_size*.5;point[2]=cube->ox+run.cube_size*.5;
        }
        for(int d=0;d<3;d++){if(!isfinite(point[d]))goto done;group[c]|=(uint8_t)((point[d]>=split[d])<<d);}
    }
    rc=hbp_partition(base,out,group,&state,&reader);
done:
    Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}
