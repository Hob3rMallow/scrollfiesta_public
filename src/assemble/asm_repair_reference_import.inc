/* Adopt a certified legacy hierarchy without repeating leaf cuts/splits or
 * copying its geometry. This is also the recovery path when a whole-case
 * deadline was exhausted before reduction. A fresh bounded-slice budget is
 * accounted by the reference reducer, independently of this one-time import. */
int AsmRepair_reference_import_case(const char *input,const char *out)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState state={0};
    HblSources sources={0};sources.h.version=1;sources.h.ref_size=sizeof(HblRef);
    char source_parent[2048],output[2048],path[2048],index[2048],chain[2048],dependency[65],digest[65];
    int rc=-1;double started=ves_clock_sec();ves_mkdir(out);
    if(hbl_absolute(input,sources.h.source) || hbl_absolute(out,output) || hbm_tail(input,sources.h.source_sha))goto done;
    strcpy(source_parent,sources.h.source);char *slash=strrchr(source_parent,'/'),*back=strrchr(source_parent,'\\');
    if(back && (!slash || back>slash))slash=back;if(!slash)goto done;*slash=0;
    if(hbl_same_path(source_parent,output) || hbm_leaf_identity(out,sources.h.source_sha))goto done;
    memcpy(sources.h.input_key,sources.h.source_sha,65);strcpy(sources.h.splits,output);
    hbm_path(chain,out,"empty-chain.txt");FILE *fp=fopen(chain,"rb");
    if(fp){int empty=fgetc(fp)==EOF && !ferror(fp);if(fclose(fp))empty=0;if(!empty)goto done;}
    else{fp=fopen(chain,"wb");if(!fp || fclose(fp))goto done;}
    const char *required[]={"leaf_state.asr","leaf_state.asri","leaf.references","leaf.sources"};int complete=1;
    for(size_t i=0;i<sizeof required/sizeof required[0];i++){
        hbm_path(path,out,required[i]);fp=fopen(path,"rb");if(fp)fclose(fp);else complete=0;
    }
    if(complete){
        HbmResume resume={0};HbrReader reader={0};char parent[65];
        if(hbr_restore(out,chain,arena,scratch,&run,&state,&resume,&reader,parent) || !reader.sources.ref ||
            !hbl_same_path(reader.sources.h.source,sources.h.source) || memcmp(reader.sources.h.input_key,sources.h.source_sha,65))goto done;
        rc=0;goto done;
    }
    hbm_path(index,out,"source.asri");uint8_t *has_uv=NULL;
    fp=fopen(index,"rb");
    if(fp){
        fclose(fp);sources.source=AsmStore_open_index(arena,input,index);
        if(!sources.source || AsmStore_index_graph(sources.source,&run,&has_uv))goto done;
    }else{
        fprintf(stderr,"[reference import] indexing and verifying existing checkpoint\n");
        if(AsmStore_index_only(input,index,&run,&has_uv) || !(sources.source=AsmStore_open_index(arena,input,index)))goto done;
    }
    if(run.repair_resume_size<sizeof(AhbHeader) || hbl_absolute(index,sources.h.source_index) ||
        hbm_tail(index,sources.h.index_sha) || ahb_init(&state,&run,arena))goto done;
    size_t nc=run.n_charts;sources.h.source_charts=sources.h.charts=nc;
    sources.ref=ARENA_CALLOC(arena,nc,sizeof *sources.ref);HbrChart *summary=ARENA_CALLOC(arena,nc,sizeof *summary);
    uint8_t *placed=ARENA_CALLOC(arena,nc,1);VesSha256 sha;VesSha256_init(&sha);
    state.geometry_reader=hbl_read_chart;state.geometry_context=&sources;state.has_uv=has_uv;state.has_placed=placed;ahb_lazy_enable(&state);
    fprintf(stderr,"[reference import] verifying hierarchy dependency and summarizing %zu existing charts\n",nc);
    for(size_t c=0;c<nc;c++){
        AsmChart ch;if(AsmStore_index_chart(sources.source,c,scratch,&ch))goto done;
        sources.ref[c].owner=sources.ref[c].chart=c;summary[c].has_uv=ch.uv!=NULL;summary[c].has_placed=ch.placed_uv!=NULL;
        if(summary[c].has_uv!=has_uv[c])goto done;placed[c]=(uint8_t)summary[c].has_placed;
        ahb_dependency_chart(&sha,c,&ch);
        if(ch.placed_uv && ch.nv){
            for(size_t v=0;v<2*ch.nv;v++)if(!isfinite(ch.placed_uv[v]))goto done;
            ahb_bounds(ch.placed_uv,ch.nv,summary[c].box);memcpy(summary[c].origin,ch.placed_uv,sizeof summary[c].origin);
            memcpy(state.box+4*c,summary[c].box,sizeof summary[c].box);memcpy(state.lazy[c].box,summary[c].box,sizeof summary[c].box);
            memcpy(state.lazy[c].origin,summary[c].origin,sizeof summary[c].origin);
        }
        Arena_free(scratch);
    }
    VesSha256_update(&sha,run.rels,run.n_rels*sizeof *run.rels);VesSha256_update(&sha,run.corr,run.n_corr*sizeof *run.corr);VesSha256_hex(&sha,dependency);
    if(ahb_load_key(&state,dependency)!=1)goto done;
    AsmWinding winding={0};AsmWindingStats stats={0};
    if(ASM_REPAIR_HIERARCHY_STACKED_LAYERS){
        char probe[2048];hbm_path(probe,source_parent,"source.asri");
        int found=AsmWinding_hits_resolve(probe,path,sizeof path);   /* (2026-11-05) the hits or the run's record */
        if(found!=0 && !AsmWinding_hits_missing_allowed("reference import",source_parent))goto done;
        fprintf(stderr,"[reference import] rebuilding source-layer certificate with bounded chart reads\n");
        int status=found!=0?1:AsmWinding_build_reader(arena,&run,path,&winding,&stats,hbl_read_geometry,&sources);
        if(status<0)goto done;if(!status && stats.pairs_valid)state.winding=&winding;
    }
    if(hbl_sources_write(out,&sources,digest) || ahb_save_key(&state,digest))goto done;
    hbm_path(path,out,"leaf_state.asr");hbm_path(index,out,"leaf_state.asri");
    if(AsmStore_write_run_metadata(path,index,&run) || hbr_base_write_summaries(&state,out,summary))goto done;
    fprintf(stderr,"[reference import] %zu charts, %zu roots, %zu existing merges; %.3f s; existing geometry retained\n",
        nc,state.roots,state.merges,ves_clock_sec()-started);rc=0;
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}
