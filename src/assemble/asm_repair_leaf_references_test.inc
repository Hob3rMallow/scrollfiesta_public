static int hbl_test_reduce(const char *input,const char *maps,const char *out)
{
    Arena_T arena=Arena_new(),aux=Arena_new(),scratch=Arena_new();AsmRun dense={0},run={0};dense.arena=arena;
    AhbState state={0};HbmResume resume={0};HbrReader reader={0};char path[2048],chain[2048],parent[65],before[65],after[65];int rc=-1;
#define HBL_CHECK(ok,what) do{if(!(ok)){fprintf(stderr,"  assembly leaf references FAIL: %s (line %d)\n",what,__LINE__);goto done;}}while(0)
    HBL_CHECK(AsmRepair_leaf_reference_reduce_case(input,maps,maps)!=0,"reference base cannot overwrite its map directory");
    HBL_CHECK(!AsmRepair_leaf_reference_reduce_case(input,maps,out),"stream leaf graph and geometry references");
    hbm_path(path,out,"leaf.sources");HBL_CHECK(!hbm_tail(path,before) && !AsmRepair_leaf_reference_reduce_case(input,maps,out) &&
        !hbm_tail(path,after) && !strcmp(before,after),"completed reference base is immutable on retry");
    hbm_path(chain,out,"test-chain.txt");FILE *fp=fopen(chain,"wb");HBL_CHECK(fp && !fclose(fp),"empty leaf reference chain");
    hbm_path(path,maps,"leaf_state.asr");HBL_CHECK(!AsmStore_read_run(path,&dense),"dense control base");
    AsmRun wrong_reader={0};wrong_reader.arena=scratch;hbm_path(path,out,"leaf_state.asr");
    HBL_CHECK(AsmStore_read_run(path,&wrong_reader)!=0,"metadata artifact cannot masquerade as a dense geometry checkpoint");
    Arena_free(scratch);
    HBL_CHECK(!hbr_restore(out,chain,arena,aux,&run,&state,&resume,&reader,parent) && reader.sources.ref && reader.reads==0,
        "metadata-only leaf base restores without geometry");
    HBL_CHECK(run.n_charts==dense.n_charts && run.n_rels==dense.n_rels && run.n_corr==dense.n_corr &&
        !memcmp(run.rels,dense.rels,run.n_rels*sizeof *run.rels) && !memcmp(run.corr,dense.corr,run.n_corr*sizeof *run.corr),
        "chart ordering and both remapped witness ends match dense leaf reducer");
    HbrBase dense_summary={0};HBL_CHECK(!hbr_base_read(maps,&dense,NULL,scratch,&dense_summary),"dense source-layer cache");
    HBL_CHECK(dense_summary.h.winding==reader.summary.h.winding,"same source-layer evidence availability");
    if(dense_summary.h.winding){
        const AsmWinding *a=&dense_summary.winding,*b=&reader.summary.winding;
        HBL_CHECK(a->n_pairs==b->n_pairs && !memcmp(a->axis,b->axis,sizeof a->axis) && !memcmp(a->e1,b->e1,sizeof a->e1) &&
            !memcmp(a->e2,b->e2,sizeof a->e2) && !memcmp(a->cross,b->cross,a->n_rels*sizeof *a->cross) &&
            !memcmp(a->pair,b->pair,a->n_pairs*sizeof *a->pair) && !memcmp(a->pair_first,b->pair_first,(a->n_charts+1)*sizeof *a->pair_first) &&
            !memcmp(a->pair_list,b->pair_list,a->pair_first[a->n_charts]*sizeof *a->pair_list),"exact streamed negative layer certificate");
    }
    Arena_free(scratch);
    for(size_t c=0;c<run.n_charts;c++){
        HBL_CHECK(!run.charts[c].xyz && !run.charts[c].uv && !run.charts[c].placed_uv && !run.charts[c].faces,"global leaf graph retains no geometry");
        AsmChart actual;HBL_CHECK(!ahb_read_current(scratch,&state,c,&actual),"read referenced leaf");
        AsmChart a=actual,b=dense.charts[c];hbm_chart_pointers(&a);hbm_chart_pointers(&b);
        HBL_CHECK(!memcmp(&a,&b,sizeof a),"exact leaf scalar metadata");
#define HBL_ARRAY(name,count) HBL_CHECK((actual.name!=NULL)==(dense.charts[c].name!=NULL) && \
    (!actual.name || !memcmp(actual.name,dense.charts[c].name,(count)*sizeof *actual.name)),"exact leaf " #name)
        HBL_ARRAY(vid,actual.nv);HBL_ARRAY(xyz,3*actual.nv);HBL_ARRAY(nrm,3*actual.nv);HBL_ARRAY(uv,2*actual.nv);
        HBL_ARRAY(placed_uv,2*actual.nv);HBL_ARRAY(faces,3*actual.nf);HBL_ARRAY(boundary,actual.nv);HBL_ARRAY(repaired,actual.nv);
#undef HBL_ARRAY
        Arena_free(scratch);
    }
    HBL_CHECK(!ahb_test_certified(&state,scratch),"reference leaves pass full geometry certificate");
    HBL_CHECK(!hbp_test(out,&state,&reader),"certified leaf children preserve cut/split geometry and boundary provenance");
    /* Export recomputes the dense dependency while streaming; byte identity
     * covers hierarchy, geometry, source metadata and witness ordering. */
    hbm_path(path,out,"dense-export.asr");HBL_CHECK(!AsmRepair_reference_export_case(out,chain,path) && !hbm_tail(path,after),"streamed dense export");
    hbm_path(path,maps,"leaf_state.asr");HBL_CHECK(!hbm_tail(path,before) && !strcmp(before,after),"entire exported leaf checkpoint equals dense output");
    HBL_CHECK(!hbi_test(out,path),"normal, cut and split checkpoints can resume as references without recertifying leaves");
    AhbState dense_state={0};HBL_CHECK(!ahb_init(&dense_state,&dense,arena) && ahb_load(&dense_state)==1 &&
        !hbf_test(out,chain,&dense_state,0),"bounded finalizer preserves normal, cut and split leaf proposals");
    /* Native merge slices consume the reference base directly. */
    hbm_path(path,out,"step.ahbr");HBL_CHECK(!AsmRepair_reference_step_case(out,chain,path,30,3,1,2,0),"reduce directly from referenced leaves");
    for(size_t c=0;c<run.n_charts;c++)if(reader.sources.ref[c].map_uv){
        HBL_CHECK(!hbl_leaf_path(&reader.sources,(size_t)reader.sources.ref[c].owner,path) && !hbm_test_flip(path,-65),"damage referenced map UV");
        AsmChart actual;int rejected=ahb_read_current(scratch,&state,c,&actual)!=0;
        HBL_CHECK(!hbm_test_flip(path,-65),"restore referenced map UV");
        HBL_CHECK(rejected && reader.failed,"changed map UV cannot be silently substituted");break;
    }
    hbm_path(path,out,"leaf.sources");HBL_CHECK(!hbm_test_flip(path,-65),"damage source directory");
    int rejected=AsmRepair_leaf_reference_reduce_case(input,maps,out)!=0;
    HBL_CHECK(!hbm_test_flip(path,-65),"restore source directory");
    HBL_CHECK(rejected && !AsmRepair_leaf_reference_reduce_case(input,maps,out),"retry rejects corrupt committed directory without replacing it");
    rc=0;
done:
    Arena_dispose(&scratch);Arena_dispose(&aux);Arena_dispose(&arena);
    fprintf(stderr,"  assembly bounded leaf reduction: %s\n",rc?"FAIL":"passed");return rc;
#undef HBL_CHECK
}

static int hbl_test_split_maps(const char *parent)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0},indexed={0};run.arena=indexed.arena=arena;
    char dir[2048],input[2048],index[2048],path[2048],out[2048],name[80],key[65];int rc=-1;
    hbm_path(dir,parent,"split_maps");ves_mkdir(dir);hbm_path(input,dir,"input.asr");hbm_path(index,dir,"source.asri");
    if(arl_fixture(arena,&run) || AsmStore_write_run(input,&run) || AsmStore_read_and_index(input,index,&indexed) ||
        hbm_plan(&indexed,dir) || hbm_input_key(dir,key))goto done;
    hbm_path(path,dir,"stage2_layer_hits.csv");FILE *hits=fopen(path,"wb");if(!hits)goto done;
    int wrote=fprintf(hits,"layer_pair,hit,chart_a,vertex_a,chart_b,face_b,l0,l1,distance,side,order,count,d_median\n"
        "0,0,0,0,1,0,1,0,15,1,1,1,15\n")>0;
    if(fclose(hits) || !wrote)goto done;
    for(size_t c=0;c<run.n_charts;c++){
        const AsmChart *ch=run.charts+c;HbmLeaf h={0};h.version=HBM_VERSION;h.chart=c;h.nv=ch->nv;h.nf=ch->nf;
        h.split=1;h.pieces=2;memcpy(h.input,key,65);strcpy(h.reason,"two_piece_reference_control");
        AhbSplit split={0};split.ok=1;split.pieces=2;split.piece=ARENA_ALLOC(scratch,ch->nf*sizeof *split.piece);
        split.uv=ch->uv;for(size_t f=0;f<ch->nf;f++)split.piece[f]=(int32_t)(f>=ch->nf/2);
        snprintf(name,sizeof name,"leaves/%09zu.leaf",c);hbm_path(path,dir,name);
        if(hbm_leaf_write(path,&h,NULL,&split))goto done;Arena_free(scratch);
    }
    hbm_path(out,dir,"reference_base");
    if(AsmRepair_leaf_reduce_case(input,dir) || hbl_test_reduce(input,dir,out))goto done;rc=0;
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);
    fprintf(stderr,"  assembly independent split leaf references: %s\n",rc?"FAIL":"passed");return rc;
}
