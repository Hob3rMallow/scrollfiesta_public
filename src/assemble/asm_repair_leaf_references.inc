/* Ordered graph reduction with a bounded geometry working set. Every ordinary
 * chart keeps its original source geometry and map UV result. Only split parts
 * need a new geometry pack. Chart and witness ordering are the dense reducer's
 * ordering, including the two independently remapped ends of a shared seam. */
typedef struct HblMap {HbmLeaf h;HblRef ref;HbrChart summary;int eligible;} HblMap;

static void hbl_chart_arrays(AsmChart *to,const AsmChart *from)
{
    to->vid=from->vid;to->xyz=from->xyz;to->nrm=from->nrm;to->uv=from->uv;to->placed_uv=from->placed_uv;
    to->faces=from->faces;to->boundary=from->boundary;to->repaired=from->repaired;
}

static void hbl_chart_summary(HbrChart *out,const AsmChart *ch)
{
    memset(out,0,sizeof *out);out->has_uv=ch->uv!=NULL;out->has_placed=ch->placed_uv!=NULL;
    if(ch->placed_uv && ch->nv){ahb_bounds(ch->placed_uv,ch->nv,out->box);memcpy(out->origin,ch->placed_uv,sizeof out->origin);}
}

static int hbl_cut_graph(const HblSources *sources,HblRef *ref,const HbmLeaf *leaf,Arena_T arena,AsmRun *run,uint8_t **has_uv)
{
    char path[2048],index[2048],actual[65];ref->kind=1;ref->chart=0;
    if(hbl_geometry_path(sources,ref,path,index) || hbm_tail(path,actual) || memcmp(actual,leaf->cut_sha,65))return -1;
    const AsmStoreIndex *stored=AsmStore_open_index(arena,path,index);run->arena=arena;
    if(stored){if(AsmStore_index_graph(stored,run,has_uv))return -1;}
    else if(AsmStore_index_only(path,index,run,has_uv))return -1;
    if(!run->n_charts || run->charts[0].nv!=leaf->nv || run->charts[0].nf!=leaf->nf ||
        leaf->relations>run->n_rels || leaf->corr>run->n_corr || hbm_tail(index,ref->index))return -1;
    memcpy(ref->geometry,leaf->cut_sha,65);return 0;
}

static int hbl_split_pack(AsmRun *run,HblSources *sources,HbrChart *summary,size_t c,size_t first_new,
                          const size_t *incident,size_t nincident,size_t first_relation,Arena_T geometry,Arena_T eval)
{
    size_t parts=run->n_charts-first_new+1;AsmRun pack={0};pack.arena=geometry;pack.cube_size=run->cube_size;
    pack.n_charts=pack.cap_charts=parts;pack.charts=ARENA_ALLOC(geometry,parts*sizeof *pack.charts);
    size_t *cuts=ARENA_ALLOC(geometry,(nincident+run->n_rels-first_relation+1)*sizeof *cuts);
    for(size_t k=0;k<parts;k++){
        size_t id=k?first_new+k-1:c;AsmChart *ch=run->charts+id;size_t count=0;
        for(size_t j=0;j<nincident;j++){
            const AsmRelation *r=run->rels+incident[j];
            if(ahb_edge(r) && (size_t)r->a==id && r->a==r->b)cuts[count++]=incident[j];
        }
        for(size_t j=first_relation;j<run->n_rels;j++){
            const AsmRelation *r=run->rels+j;
            if(ahb_edge(r) && (size_t)r->a==id && r->a==r->b)cuts[count++]=j;
        }
        if(AsmChart_in_layout(ch)){
            double *uv=ARENA_ALLOC(geometry,2*ch->nv*sizeof *uv);const char *why=NULL;
            if(ahb_leaf_certify_relations(run,eval,id,cuts,count,uv,&why)){ch->placed_uv=uv;ahb_chart_leaf(ch,id);}
            else ahb_unregister(ch);
            Arena_free(eval);
        }
        hbl_chart_summary(summary+id,ch);pack.charts[k]=*ch;pack.charts[k].id=(int32_t)k;
    }
    HblRef ref={0};ref.kind=2;ref.owner=c;
    char path[2048],index[2048];
    if(hbl_geometry_path(sources,&ref,path,index) || AsmStore_write_run_indexed(path,index,&pack,NULL,NULL) ||
        hbm_tail(path,ref.geometry) || hbm_tail(index,ref.index))return -1;
    for(size_t k=0;k<parts;k++){
        size_t id=k?first_new+k-1:c;ref.chart=k;sources->ref[id]=ref;hbm_chart_pointers(run->charts+id);
    }
    return 0;
}

static int hbl_apply_splits(AsmRun *run,HblSources *sources,HblMap *maps,HbrChart *summary,size_t capacity,Arena_T arena)
{
    size_t nc=(size_t)sources->h.source_charts,successful=0;
    for(size_t c=0;c<nc;c++)successful+=maps[c].h.split!=0;if(!successful)return 0;
    Arena_T work=Arena_new(),geometry=Arena_new(),eval=Arena_new();int rc=-1;
    uint8_t *candidate=ARENA_CALLOC(work,nc,1);for(size_t c=0;c<nc;c++)candidate[c]=(uint8_t)(maps[c].h.split!=0);
    size_t *first=NULL,*index=NULL;ahb_cut_index(run,candidate,work,&first,&index);
    AhbSplitLink **head=ARENA_CALLOC(work,nc,sizeof *head),**tail=ARENA_CALLOC(work,nc,sizeof *tail);
    size_t visits=0;
    for(size_t c=0;c<nc;c++)if(candidate[c]){
        size_t nr=run->n_rels,old_charts=run->n_charts,n=first[c+1]-first[c],at=n;
        for(AhbSplitLink *p=head[c];p;p=p->next)n++;
        size_t *incident=ARENA_ALLOC(geometry,(n?n:1)*sizeof *incident);memcpy(incident,index+first[c],at*sizeof *incident);
        for(AhbSplitLink *p=head[c];p;p=p->next)incident[at++]=p->relation;
        char path[2048],digest[65];HbmLeaf leaf;AhbSplit split;double *uv=NULL;AsmChart chart;
        if(hbl_leaf_path(sources,c,path) || hbm_leaf_read_digest(path,sources->h.input_key,c,geometry,&leaf,&uv,&split,digest) ||
            memcmp(digest,maps[c].ref.leaf,65) || !split.ok || hbl_read_geometry(sources,c,geometry,&chart) ||
            chart.nv!=run->charts[c].nv || chart.nf!=run->charts[c].nf)goto done;
        hbl_chart_arrays(run->charts+c,&chart);run->charts[c].placed_uv=NULL;
        ahb_split_apply_relations(run,c,&split,geometry,incident,n);visits+=n;sources->h.charts=run->n_charts;
        if(run->n_charts>capacity || hbl_split_pack(run,sources,summary,c,old_charts,incident,n,nr,geometry,eval))goto done;
        /* Index newly split relations at both original ends. */
        for(size_t r=nr;r<run->n_rels;r++){
            size_t ends[2]={(size_t)run->rels[r].a,(size_t)run->rels[r].b};
            for(int side=0;side<2;side++){
                size_t end=ends[side];if(end>=nc || !candidate[end] || (side && end==ends[0]))continue;
                AhbSplitLink *p=ARENA_CALLOC(work,1,sizeof *p);p->relation=r;
                if(tail[end])tail[end]->next=p;else head[end]=p;tail[end]=p;
            }
        }
        Arena_free(geometry);
    }
    fprintf(stderr,"[assembly leaf references] %zu split packs; %zu incident relation visits\n",successful,visits);rc=0;
done:
    Arena_dispose(&eval);Arena_dispose(&geometry);Arena_dispose(&work);return rc;
}

int AsmRepair_leaf_reference_reduce_case(const char *input,const char *dir,const char *out)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0},graph={0};run.arena=graph.arena=arena;
    HblSources sources={0};sources.h.version=1;sources.h.ref_size=sizeof(HblRef);
    char path[2048],key[65],source_index[2048],digest[65];int rc=-1;double started=ves_clock_sec();
    ves_mkdir(out);
    if(hbl_absolute(input,sources.h.source) || hbl_absolute(dir,sources.h.maps) || hbl_absolute(out,sources.h.splits) ||
        hbl_same_path(sources.h.maps,sources.h.splits) || hbm_input_key(dir,key) || hbm_leaf_identity(out,key))goto done;
    hbm_path(source_index,dir,"source.asri");
    if(hbl_absolute(source_index,sources.h.source_index) || hbm_tail(input,sources.h.source_sha) ||
        hbm_tail(source_index,sources.h.index_sha) || !(sources.source=AsmStore_open_index(arena,input,source_index)))goto done;
    memcpy(sources.h.input_key,key,65);
    /* A completed base is immutable. Recover an interrupted final publication
     * only if some required file is absent; never overwrite a corrupt bundle. */
    const char *required[]={"leaf_state.asr","leaf_state.asri","leaf.references","leaf.sources"};int complete=1;
    for(size_t i=0;i<sizeof required/sizeof required[0];i++){
        hbm_path(path,out,required[i]);FILE *fp=fopen(path,"rb");if(fp)fclose(fp);else complete=0;
    }
    if(complete){
        hbm_path(path,out,"empty-chain.txt");FILE *fp=fopen(path,"wb");if(!fp || fclose(fp))goto done;
        AhbState state={0};HbmResume resume={0};HbrReader reader={0};char parent[65];
        if(hbr_restore(out,path,arena,scratch,&run,&state,&resume,&reader,parent) ||
            !reader.sources.ref || memcmp(reader.sources.h.input_key,key,65))goto done;
        rc=0;goto done;
    }
    uint8_t *has_uv=NULL;if(AsmStore_index_graph(sources.source,&run,&has_uv))goto done;
    hbm_path(path,dir,"graph.asr");if(AsmStore_read_run(path,&graph) || graph.n_charts!=run.n_charts)goto done;
    size_t nc=run.n_charts,capacity=nc;uint8_t *candidate=ARENA_CALLOC(arena,nc,1),*admit=ARENA_CALLOC(arena,nc,1);
    HblMap *maps=ARENA_CALLOC(arena,nc,sizeof *maps);
    sources.h.source_charts=sources.h.charts=nc;
    run.rels=graph.rels;run.n_rels=run.cap_rels=graph.n_rels;run.corr=graph.corr;run.n_corr=run.cap_corr=graph.n_corr;
    for(size_t c=0;c<nc;c++){
        AsmChart *ch=run.charts+c;admit[c]=(ch->flags&ASM_CHART_EXTRAS) && !(graph.charts[c].flags&ASM_CHART_EXTRAS);
        ch->flags=graph.charts[c].flags;ahb_unregister(ch);ch->pose_x=ch->pose_y=ch->pose_theta=0;
        candidate[c]=(uint8_t)(has_uv[c] && !(ch->flags&ASM_CHART_EXCLUDED_MASK));maps[c].eligible=candidate[c];
        maps[c].ref.owner=maps[c].ref.chart=c;maps[c].summary.has_uv=has_uv[c];
    }
    size_t *first=NULL,*index=NULL;ahb_cut_index(&run,candidate,arena,&first,&index);
    size_t total_relations=run.n_rels,total_corr=run.n_corr,eligible=0;
    for(size_t c=0;c<nc;c++)if(candidate[c]){
        HblMap *m=maps+c;double *uv=NULL;AhbSplit split;eligible++;
        if(hbl_leaf_path(&sources,c,path) || hbm_leaf_read_digest(path,key,c,scratch,&m->h,&uv,&split,m->ref.leaf))goto done;
        if(m->h.opened){
            AsmRun cut={0};uint8_t *cut_uv=NULL;
            if(hbl_cut_graph(&sources,&m->ref,&m->h,scratch,&cut,&cut_uv) || m->h.relations!=first[c+1]-first[c])goto done;
            total_relations+=cut.n_rels-(size_t)m->h.relations;total_corr+=cut.n_corr-(size_t)m->h.corr;
            run.charts[c]=cut.charts[0];run.charts[c].id=(int32_t)c;ahb_unregister(run.charts+c);
            m->summary.has_uv=cut_uv[0];
        }
        if(m->h.nv!=run.charts[c].nv || m->h.nf!=run.charts[c].nf || total_relations>INT32_MAX || total_corr>INT32_MAX)goto done;
        if(m->h.kept){
            if(!uv || !m->summary.has_uv)goto done;
            m->summary.has_placed=1;ahb_bounds(uv,(size_t)m->h.nv,m->summary.box);memcpy(m->summary.origin,uv,sizeof m->summary.origin);
            m->ref.map_uv=1;ahb_chart_leaf(run.charts+c,c);
        }
        if(m->h.split){
            if(m->h.pieces>(uint64_t)INT32_MAX-capacity)goto done;capacity+=(size_t)m->h.pieces;
        }
        Arena_free(scratch);
    }
    if(capacity>(size_t)INT32_MAX/2)goto done;
    sources.ref=ARENA_CALLOC(arena,capacity,sizeof *sources.ref);HbrChart *summary=ARENA_CALLOC(arena,capacity,sizeof *summary);
    for(size_t c=0;c<nc;c++){sources.ref[c]=maps[c].ref;summary[c]=maps[c].summary;}
    AsmRelation *rels=ARENA_ALLOC(arena,(total_relations?total_relations:1)*sizeof *rels);
    AsmCorr *corr=ARENA_ALLOC(arena,(total_corr?total_corr:1)*sizeof *corr);
    memcpy(rels,run.rels,run.n_rels*sizeof *rels);memcpy(corr,run.corr,run.n_corr*sizeof *corr);
    run.rels=rels;run.cap_rels=total_relations;run.corr=corr;run.cap_corr=total_corr;
    for(size_t c=0;c<nc;c++)if(maps[c].h.opened){
        HblMap *m=maps+c;AsmRun cut={0};if(hbl_cut_graph(&sources,&m->ref,&m->h,scratch,&cut,NULL))goto done;
        for(size_t j=0;j<m->h.relations;j++){
            const AsmRelation *r=run.rels+index[first[c]+j],*l=cut.rels+j;
            if(r->corr_count!=l->corr_count)goto done;
            for(int32_t k=0;k<r->corr_count;k++){
                AsmCorr *to=run.corr+r->corr_first+k;const AsmCorr *from=cut.corr+l->corr_first+k;
                if((size_t)r->a==c){to->va=from->va;to->trim_a=from->trim_a;}
                if((size_t)r->b==c){to->vb=from->vb;to->trim_b=from->trim_b;}
            }
        }
        for(size_t j=(size_t)m->h.relations;j<cut.n_rels;j++){
            AsmRelation r=cut.rels[j];size_t n=r.corr_count>0?(size_t)r.corr_count:0;
            if(n)memcpy(run.corr+run.n_corr,cut.corr+r.corr_first,n*sizeof *run.corr);
            r.a=r.b=(int32_t)c;r.corr_first=(int32_t)run.n_corr;run.n_corr+=n;run.rels[run.n_rels++]=r;
        }
        Arena_free(scratch);
    }
    if(run.n_rels!=total_relations || run.n_corr!=total_corr || hbl_apply_splits(&run,&sources,maps,summary,capacity,arena))goto done;
    sources.h.charts=run.n_charts;
    for(size_t c=0;c<nc;c++)if(admit[c] && !summary[c].has_placed)run.charts[c].flags|=ASM_CHART_EXTRAS;
    AhbState state={0};if(ahb_init(&state,&run,arena))goto done;
    uint8_t *intrinsic=ARENA_CALLOC(arena,run.n_charts,1),*placed=ARENA_CALLOC(arena,run.n_charts,1);
    state.geometry_reader=hbl_read_chart;state.geometry_context=&sources;state.has_uv=intrinsic;state.has_placed=placed;ahb_lazy_enable(&state);
    for(size_t c=0;c<run.n_charts;c++){
        intrinsic[c]=(uint8_t)summary[c].has_uv;placed[c]=(uint8_t)summary[c].has_placed;
        memcpy(state.box+4*c,summary[c].box,sizeof summary[c].box);memcpy(state.lazy[c].box,summary[c].box,sizeof summary[c].box);
        memcpy(state.lazy[c].origin,summary[c].origin,sizeof summary[c].origin);
    }
    /* Match dense registration order, including floating-point area sums. */
    for(size_t c=0;c<nc;c++)if(maps[c].eligible && maps[c].h.kept)ahb_leaf_register_summary(&state,c);
    for(size_t c=0;c<run.n_charts;c++)if((c>=nc || maps[c].h.split) && placed[c])ahb_leaf_register_summary(&state,c);
    AsmWinding winding={0};AsmWindingStats winding_stats={0};
    if(ASM_REPAIR_HIERARCHY_STACKED_LAYERS){
        char probe[2048];hbm_path(probe,dir,"source.asri");
        int found=AsmWinding_hits_resolve(probe,path,sizeof path);   /* (2026-11-05) the hits or the plan's record */
        if(found!=0 && !AsmWinding_hits_missing_allowed("assembly",dir))goto done;
        int status=found!=0?1:AsmWinding_build_reader(arena,&run,path,&winding,&winding_stats,hbl_read_geometry,&sources);
        if(status<0)goto done;if(!status && winding_stats.pairs_valid)state.winding=&winding;
    }
    if((ASM_REPAIR_HIERARCHY_LAYER_CUT_REJOIN_START || ASM_REPAIR_HIERARCHY_CROSSWRAP_REJOIN_START) && state.winding && ASM_WINDING_EJECT){
        size_t cross=0;ahb_rejoin_start(&run,ASM_REPAIR_HIERARCHY_LAYER_CUT_REJOIN_START,ASM_REPAIR_HIERARCHY_CROSSWRAP_REJOIN_START,&cross);ahb_index(&state);
    }
    ahb_hold_distortion_start(&state,&run,0,NULL);   /* (2026-11-04) as the bottom-up case */
    state.no_escalate=ASM_REPAIR_HIERARCHY_JOIN_PHASE;
    if(hbl_sources_write(out,&sources,digest) || ahb_save_key(&state,digest))goto done;
    char index_path[2048];hbm_path(path,out,"leaf_state.asr");hbm_path(index_path,out,"leaf_state.asri");
    if(AsmStore_write_run_metadata(path,index_path,&run) || hbr_base_write_summaries(&state,out,summary))goto done;
    fprintf(stderr,"[assembly leaf references] %zu map results, %zu certified leaves in %zu charts; metadata base committed in %.3f s\n",
        eligible,state.leaves,run.n_charts,ves_clock_sec()-started);rc=0;
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}
