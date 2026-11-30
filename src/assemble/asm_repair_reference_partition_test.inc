/* Exercise ordinary, cut and split leaves through the same caller. A child
 * may use noncontiguous original owners; neither geometry nor UVs are copied. */
static int hbp_test(const char *base,const AhbState *source,const HbrReader *reader)
{
    Arena_T arena=Arena_new(),aux=Arena_new(),geometry=Arena_new();int rc=-1;
    const AsmRun *original=source->run;uint8_t *group=ARENA_ALLOC(arena,original->n_charts);
    char out[2048],path[2048],child[2048],chain[2048],key[65],parent_before[65],parent_after[65];
    hbm_path(out,base,"partition_control");
#define HBP_CHECK(ok,why) do{if(!(ok)){fprintf(stderr,"  leaf partition FAIL: %s (line %d)\n",why,__LINE__);goto done;}}while(0)
    for(size_t c=0;c<original->n_charts;c++)group[c]=(uint8_t)(c%2);
    hbm_path(path,base,"leaf_state.asr");HBP_CHECK(!hbm_tail(path,parent_before),"immutable parent digest");
    size_t before_reads=reader->reads;
    HBP_CHECK(!hbp_partition(base,out,group,source,reader) && before_reads==reader->reads,
        "split certified leaves with noncontiguous source owners without reading geometry");
    HBP_CHECK(!hbp_partition(base,out,group,source,reader),"completed children survive replay");
    size_t all_charts=0,all_relations=0;
    for(unsigned part=0;part<2;part++){
        if(part>=original->n_charts)break;
        snprintf(child,sizeof child,"%s/child%u",out,part);hbm_path(chain,child,"empty-chain.txt");
        FILE *fp=fopen(chain,"wb");HBP_CHECK(fp && !fclose(fp),"empty child chain");
        AsmRun run={0};AhbState state={0};HbrReader stored={0};HbmResume resume={0};
        HBP_CHECK(!hbr_restore(child,chain,arena,aux,&run,&state,&resume,&stored,key) &&
            stored.sources.h.version==2 && !stored.reads && state.nodes==run.n_charts && !state.merges,
            "compact child restores without source geometry or parent graph");
        hbm_path(path,child,"partition.map");HbmFile map;HbpMapHeader header={0};char magic[8];
        HBP_CHECK(!hbm_open_read(path,&map),"open parent mapping");
        int okay=!hbm_get(&map,magic,8) && !memcmp(magic,"AHBPAR01",8) && !hbm_get(&map,&header,sizeof header) &&
            header.charts==run.n_charts && header.relations==run.n_rels && header.layers==run.n_layers &&
            !strcmp(header.base,parent_before) && header.child==part;
        size_t total=(size_t)(header.charts+header.relations+header.layers+header.pairs);
        size_t *ids=ARENA_ALLOC(arena,(total?total:1)*sizeof *ids);
        okay=okay && !hbm_get(&map,ids,total*sizeof *ids) && !hbm_verified_end(&map,NULL);
        if(fclose(map.fp))okay=0;HBP_CHECK(okay,"verified child-to-parent witness provenance");
        const size_t *relations=ids+run.n_charts,*layers=relations+run.n_rels,*pairs=layers+run.n_layers;
        for(size_t c=0;c<run.n_charts;c++){
            size_t g=ids[c];HBP_CHECK(g<original->n_charts && group[g]==part && (c==0 || ids[c-1]<g),"exact partition membership/order");
            HBP_CHECK(!run.charts[c].xyz && !run.charts[c].placed_uv,"child metadata retains no arrays");
            AsmChart a,b;HBP_CHECK(!ahb_read_current(geometry,&state,c,&a) && !ahb_read_current(geometry,source,g,&b),"original referenced leaf read");
#define HBP_ARRAY(name,n) HBP_CHECK((a.name!=NULL)==(b.name!=NULL) && (!a.name || !memcmp(a.name,b.name,(n)*sizeof *a.name)),"unchanged child " #name)
            HBP_ARRAY(xyz,3*a.nv);HBP_ARRAY(faces,3*a.nf);HBP_ARRAY(uv,2*a.nv);HBP_ARRAY(placed_uv,2*a.nv);
            HBP_ARRAY(vid,a.nv);HBP_ARRAY(boundary,a.nv);HBP_ARRAY(repaired,a.nv);
#undef HBP_ARRAY
            Arena_free(geometry);
        }
        for(size_t r=0;r<run.n_rels;r++){
            HBP_CHECK(relations[r]<original->n_rels,"parent relation id in range");
            const AsmRelation *a=run.rels+r,*b=original->rels+relations[r];
            HBP_CHECK(ids[a->a]==(size_t)b->a && ids[a->b]==(size_t)b->b &&
                a->corr_count==b->corr_count && !memcmp(run.corr+a->corr_first,original->corr+b->corr_first,
                (size_t)a->corr_count*sizeof *run.corr),"both source witness endpoints and all trim data preserved");
        }
        if(source->winding){
            HBP_CHECK(state.winding && header.pairs==state.winding->n_pairs &&
                !memcmp(state.winding->axis,source->winding->axis,sizeof state.winding->axis),"parent source-layer basis retained");
            for(size_t r=0;r<run.n_rels;r++)HBP_CHECK(!memcmp(state.winding->cross+r,source->winding->cross+relations[r],
                sizeof *state.winding->cross),"exact inherited seam lift");
            for(size_t p=0;p<state.winding->n_pairs;p++){
                AsmWindingPair a=state.winding->pair[p],b=source->winding->pair[pairs[p]];
                if(a.via_valid)a.via=(int32_t)ids[a.via];
                else if(b.via_valid){
                    HBP_CHECK(group[b.via]!=part,"fold witness omitted only outside child");
                    b.via=-1;b.via_valid=0;b.lift_via=NAN;
                }
                a.a=(int32_t)ids[a.a];a.b=(int32_t)ids[a.b];HBP_CHECK(!memcmp(&a,&b,sizeof a),"exact inherited negative layer pair");
            }
        }
        HBP_CHECK(!ahb_test_certified(&state,geometry),"child passes independent geometry checks");Arena_free(geometry);
        hbm_path(path,child,"step.ahbr");HBP_CHECK(!AsmRepair_reference_step_case(child,chain,path,30,3,1,2,0),"child is independently resumable");
        all_charts+=run.n_charts;all_relations+=run.n_rels;
    }
    size_t boundary=0;for(size_t r=0;r<original->n_rels;r++)boundary+=group[original->rels[r].a]!=group[original->rels[r].b];
    HBP_CHECK(all_charts==original->n_charts && all_relations+boundary==original->n_rels,"complete disjoint cover and retained parent boundary obligations");
    HBP_CHECK(!hbc_test(base,out,source),"compose certified children, UV corrections and pending poses into the complete parent");
    group[0]^=1;int rejected=hbp_partition(base,out,group,source,reader)!=0;group[0]^=1;
    HBP_CHECK(rejected,"changed partition cannot replace committed children");
    hbm_path(path,out,"child0/leaf.sources");HBP_CHECK(!hbm_test_flip(path,-65),"damage committed child references");
    rejected=hbp_partition(base,out,group,source,reader)!=0;
    HBP_CHECK(!hbm_test_flip(path,-65) && rejected && !hbp_partition(base,out,group,source,reader),"replay rejects corrupt child without replacing it");
    AhbState merged=*source;merged.merges=1;
    HBP_CHECK(hbp_partition(base,out,group,&merged,reader)!=0,"assembled parents require certificate composition, not leaf re-registration");
    hbm_path(path,base,"leaf_state.asr");HBP_CHECK(!hbm_tail(path,parent_after) && !strcmp(parent_before,parent_after),"parent remains byte-identical");
    rc=0;
done:
    Arena_dispose(&geometry);Arena_dispose(&aux);Arena_dispose(&arena);
    fprintf(stderr,"  assembly certified leaf partition: %s\n",rc?"FAIL":"passed");return rc;
#undef HBP_CHECK
}
