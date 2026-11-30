/* Adopt the exact selected/packed proposal, whose final joins are absent from
 * the legacy pre-join hierarchy_state.asr. This imports ownership, not a new
 * geometry certificate. Every subsequent proposal still needs the complete
 * source/metric/seam/contact audits. Unserved charts remain unowned here and
 * must be reviewed against the separately retained pre-selection source. */
static int hba_pack_groups(AhbState *s,const char *pack,size_t *group)
{
    size_t nc=s->run->n_charts;char line[4096];FILE *fp=fopen(pack,"rb");int bad=1;
    if(!fp)return -1;
    if(!fgets(line,sizeof line,fp) || strncmp(line,"chart,protected_region,",sizeof "chart,protected_region,"-1))goto done;
    for(size_t c=0;c<nc;c++)group[c]=SIZE_MAX;
    while(fgets(line,sizeof line,fp)){
        size_t c,g;int used=0;
        if(!strchr(line,'\n') && !feof(fp))goto done;
        if(sscanf(line,"%zu,%zu,%n",&c,&g,&used)!=2 || used<=0 || c>=nc || g>=nc ||
           group[c]!=SIZE_MAX || !ahb_registered(s,c))goto done;
        group[c]=g;
    }
    if(ferror(fp))goto done;
    for(size_t c=0;c<nc;c++)if((group[c]!=SIZE_MAX)!=ahb_registered(s,c))goto done;
    bad=0;
done:
    if(fclose(fp))bad=1;return bad?-1:0;
}

static int hba_ownership(AhbState *s,const size_t *group)
{
    size_t nc=s->run->n_charts,*root=ARENA_ALLOC(s->arena,nc*sizeof *root);
    int32_t *source_group=ARENA_ALLOC(s->arena,nc*sizeof *source_group);
    for(size_t g=0;g<nc;g++){root[g]=SIZE_MAX;source_group[g]=-1;}
    for(size_t c=0;c<nc;c++)if(group[c]!=SIZE_MAX){
        size_t g=group[c];AsmChart *ch=s->run->charts+c;
        if(!ahb_registered(s,c) || !ahb_placed(s,c) || ch->placement_group<0 ||
           !isfinite(ch->area3d) || !(ch->area3d>0))return -1;
        /* A pack group cannot silently combine independent input frames. */
        if(source_group[g]>=0 && source_group[g]!=ch->placement_group)return -1;
        source_group[g]=ch->placement_group;
        s->node[c]=(AhbNode){{SIZE_MAX,SIZE_MAX},SIZE_MAX,c,c,1,ch->nf,0,0,AHB_LEAF,ch->area3d};
        s->leaves++;s->roots++;s->leaf_area+=ch->area3d;s->incumbent[c]=1;
        if(root[g]==SIZE_MAX){root[g]=c;continue;}
        size_t a=root[g],b=c,n=s->nodes++;
        if(n>=s->capacity)return -1; /* <= one extra node per registered chart */
        AhbNode *A=s->node+a,*B=s->node+b;
        s->node[n]=(AhbNode){{a<b?a:b,a<b?b:a},SIZE_MAX,A->head,B->tail,
            A->charts+B->charts,A->faces+B->faces,1+(A->level>B->level?A->level:B->level),
            0,AHB_PARENT,A->area+B->area};
        s->next[A->tail]=B->head;A->parent=B->parent=n;root[g]=n;s->roots--;s->merges++;
        if(s->node[n].area>s->merged_area)s->merged_area=s->node[n].area;
    }
    for(size_t c=0;c<nc;c++)if(group[c]!=SIZE_MAX)s->owner[c]=root[group[c]];
    return s->roots?0:-1;
}

int AsmRepair_reference_adopt_case(const char *input,const char *pack,const char *out)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState state={0};
    HblSources sources={0};sources.h.version=1;sources.h.ref_size=sizeof(HblRef);
    char path[2048],index[2048],output[2048],chain[2048],source_parent[2048],digest[65],pack_sha[65];
    int rc=-1;FILE *fp=NULL;double started=ves_clock_sec();ves_mkdir(out);
    if(hbl_absolute(input,sources.h.source) || hbl_absolute(out,output) || hbm_tail(input,sources.h.source_sha) ||
       hbm_path(path,out,"leaf.references"))goto done;
    fp=fopen(path,"rb");if(fp){fclose(fp);fp=NULL;goto done;}
    strcpy(source_parent,sources.h.source);char *slash=strrchr(source_parent,'/'),*back=strrchr(source_parent,'\\');
    if(back && (!slash || back>slash))slash=back;if(!slash)goto done;*slash=0;
    if(hbl_same_path(source_parent,output) || hbm_leaf_identity(out,sources.h.source_sha))goto done;
    /* CSV provenance is hashed in full, not treated as a checksummed ASR. */
    fp=fopen(pack,"rb");if(!fp)goto done;VesSha256 sha;VesSha256_init(&sha);char block[65536];size_t got;
    while((got=fread(block,1,sizeof block,fp))!=0)VesSha256_update(&sha,block,got);
    int bad=ferror(fp);if(fclose(fp))bad=1;fp=NULL;if(bad)goto done;VesSha256_hex(&sha,pack_sha);
    memcpy(sources.h.input_key,sources.h.source_sha,65);strcpy(sources.h.splits,output);
    if(hbm_path(index,out,"source.asri"))goto done;
    uint8_t *has_uv=NULL;fp=fopen(index,"rb");
    if(fp){fclose(fp);fp=NULL;}
    else if(AsmStore_index_only(input,index,&run,&has_uv))goto done;
    sources.source=AsmStore_open_index(arena,input,index);
    if(!sources.source || AsmStore_index_graph(sources.source,&run,&has_uv) || run.repair_resume_size ||
       hbl_absolute(index,sources.h.source_index) || hbm_tail(index,sources.h.index_sha) || ahb_init(&state,&run,arena))goto done;
    size_t nc=run.n_charts;sources.h.source_charts=sources.h.charts=nc;
    sources.ref=ARENA_CALLOC(arena,nc,sizeof *sources.ref);HbrChart *summary=ARENA_CALLOC(arena,nc,sizeof *summary);
    uint8_t *placed=ARENA_CALLOC(arena,nc,1);size_t *groups=ARENA_ALLOC(arena,nc*sizeof *groups);
    state.geometry_reader=hbl_read_chart;state.geometry_context=&sources;state.has_uv=has_uv;state.has_placed=placed;ahb_lazy_enable(&state);
    if(hba_pack_groups(&state,pack,groups))goto done;
    fprintf(stderr,"[orch] stage served_sources: Summarizing %zu exact final source charts\n",nc);
    for(size_t c=0;c<nc;c++){
        AsmChart ch;if(AsmStore_index_chart(sources.source,c,scratch,&ch))goto done;
        sources.ref[c].owner=sources.ref[c].chart=c;summary[c].has_uv=ch.uv!=NULL;summary[c].has_placed=ch.placed_uv!=NULL;
        if(summary[c].has_uv!=has_uv[c] || (AsmChart_registered(&ch)!=0)!=(groups[c]!=SIZE_MAX))goto done;
        placed[c]=(uint8_t)summary[c].has_placed;
        if(ch.placed_uv && ch.nv){
            for(size_t v=0;v<2*ch.nv;v++)if(!isfinite(ch.placed_uv[v]))goto done;
            ahb_bounds(ch.placed_uv,ch.nv,summary[c].box);memcpy(summary[c].origin,ch.placed_uv,sizeof summary[c].origin);
            memcpy(state.box+4*c,summary[c].box,sizeof summary[c].box);memcpy(state.lazy[c].box,summary[c].box,sizeof summary[c].box);
            memcpy(state.lazy[c].origin,summary[c].origin,sizeof summary[c].origin);
        }
        Arena_free(scratch);
        if(c%10000==0)fprintf(stderr,"[orch] status Final source charts %zu / %zu\n",c,nc);
    }
    if(hba_ownership(&state,groups))goto done;
    AsmWinding winding={0};AsmWindingStats stats={0};
    if(ASM_REPAIR_HIERARCHY_STACKED_LAYERS){
        char probe[2048];hbm_path(probe,source_parent,"source.asri");
        int found=AsmWinding_hits_resolve(probe,path,sizeof path);   /* (2026-11-05) the hits or the run's record */
        if(found!=0 && !AsmWinding_hits_missing_allowed("reference adopt",source_parent))goto done;
        int status=found!=0?1:AsmWinding_build_reader(arena,&run,path,&winding,&stats,hbl_read_geometry,&sources);
        if(status<0)goto done;if(!status && stats.pairs_valid)state.winding=&winding;
    }
    if(hbl_sources_write(out,&sources,digest) || ahb_save_key(&state,digest))goto done;
    hbm_path(path,out,"leaf_state.asr");hbm_path(index,out,"leaf_state.asri");
    if(AsmStore_write_run_metadata(path,index,&run))goto done;
    hbm_path(path,out,"served_ownership.csv");fp=fopen(path,"wb");if(!fp)goto done;
    fputs("chart,pack_group,source_placement_group,review_root,registered\n",fp);
    for(size_t c=0;c<nc;c++)fprintf(fp,"%zu,%lld,%d,%lld,%u\n",c,groups[c]==SIZE_MAX?-1:(long long)groups[c],
        run.charts[c].placement_group,state.owner[c]==SIZE_MAX?-1:(long long)state.owner[c],(unsigned)(groups[c]!=SIZE_MAX));
    bad=ferror(fp);if(fclose(fp))bad=1;fp=NULL;if(bad)goto done;
    hbm_path(path,out,"adoption.json");fp=fopen(path,"wb");if(!fp)goto done;
    fprintf(fp,"{\"schema\":\"served-source-adoption-v1\",\"geometry_changed\":false,\"geometry_recertified\":false,"
        "\"source_sha256\":\"%s\",\"pack_sha256\":\"%s\",\"charts\":%zu,\"registered\":%zu,\"roots\":%zu}\n",
        sources.h.source_sha,pack_sha,nc,state.leaves,state.roots);
    bad=ferror(fp);if(fclose(fp))bad=1;fp=NULL;if(bad)goto done;
    hbm_path(chain,out,"empty-chain.txt");fp=fopen(chain,"wb");if(!fp)goto done;
    bad=fclose(fp);fp=NULL;if(bad || hbr_base_write_summaries(&state,out,summary))goto done;
    fprintf(stderr,"[served source adoption] %zu selected charts, %zu existing pieces; %.3f s; geometry unchanged\n",
        state.leaves,state.roots,ves_clock_sec()-started);rc=0;
done:
    if(fp)fclose(fp);Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}
