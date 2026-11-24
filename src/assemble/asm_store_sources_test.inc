/* Retain a prototype ASRIDX01 fixture independently of the current writer.
 * Its only difference is the absent catalog offset/length/digest extension. */
static int hbs_legacy_index(const char *input,const char *output)
{
    FILE *f=fopen(input,"rb");if(!f)return -1;
    int rc=-1;long bytes=0;unsigned char *data=NULL;
    if(fseek(f,0,SEEK_END) || (bytes=ftell(f))<312 || fseek(f,0,SEEK_SET))goto done;
    size_t n=(size_t)bytes-64;data=malloc(n);if(!data)goto done;
    if(fread(data,1,n,f)!=n || memcmp(data,"ASRIDX02",8))goto done;
    if(fclose(f)){f=NULL;goto done;}f=fopen(output,"wb");if(!f)goto done;
    memcpy(data,"ASRIDX01",8);n-=80;VesSha256 sha;char digest[65];
    VesSha256_init(&sha);VesSha256_update(&sha,data,n);VesSha256_hex(&sha,digest);
    if(fwrite(data,1,n,f)==n && fwrite(digest,1,64,f)==64)rc=0;
done:
    free(data);if(f && fclose(f))rc=-1;return rc;
}

/* Full graph witnesses remain in the parent, including relations whose ends
 * live in different geometry shards. Check against an independently serialized
 * dense source, not another route through the reference implementation. */
static int hbs_sources_test(const char *parent,const char *input,const char *source_index)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();int bad=0;
    char dir[2048],child[2][2048],child_index[2][2048],path[2048],index[2048],nested[2048],nested_index[2048];
    char expected[65],actual[65],saved[65];hbm_path(dir,parent,"source_catalogs");ves_mkdir(dir);
    AsmRun graph={0};graph.arena=arena;uint8_t *has_uv=NULL;
    const AsmStoreIndex *original=AsmStore_open_index(arena,input,source_index);
#define HBS_CHECK(x,message) do{if(!(x)){fprintf(stderr,"  source catalogs FAIL: %s\n",message);bad++;goto done;}}while(0)
    HBS_CHECK(original && !AsmStore_index_graph(original,&graph,&has_uv),"load independently indexed source graph");
    HBS_CHECK(!graph.repair_resume_size && graph.n_charts>=2,"fixture is an unassembled multi-chart source");
    AsmStoreSource sources[2];AsmStoreChartRef *ref=ARENA_CALLOC(arena,graph.n_charts,sizeof *ref);
    uint8_t *keep=ARENA_ALLOC(arena,graph.n_charts);
    size_t cross=0;for(size_t r=0;r<graph.n_rels;r++)cross+=(graph.rels[r].a%2)!=(graph.rels[r].b%2);
    HBS_CHECK(cross,"fixture exercises cross-shard witnesses");
    for(int i=0;i<2;i++){
        snprintf(child[i],sizeof child[i],"%s/child%d.asr",dir,i);
        snprintf(child_index[i],sizeof child_index[i],"%s/child%d.asri",dir,i);
        for(size_t c=0;c<graph.n_charts;c++)keep[c]=(uint8_t)(c%2==(size_t)i);
        AsmRun part={0},verified={0};part.arena=verified.arena=scratch;size_t *global=NULL;
        HBS_CHECK(!AsmStore_write_index_subset(child[i],original,&graph,keep,&part,&global),"stream one child geometry shard");
        HBS_CHECK(!AsmStore_index_only(child[i],child_index[i],&verified,NULL),"verify child once");
        for(size_t c=0;c<part.n_charts;c++){ref[global[c]].source=(uint64_t)i;ref[global[c]].chart=c;}
        sources[i].path=child[i];sources[i].index=child_index[i];Arena_free(scratch);
    }
    hbm_path(path,dir,"parent.asrc");hbm_path(index,dir,"parent.asri");
    HBS_CHECK(!AsmStore_write_reference_graph(path,index,&graph,sources,2,ref),"compose source geometry by reference");
    char source_list[2048],chart_map[2048],case_path[2048],case_index[2048];
    hbm_path(source_list,dir,"sources.tsv");hbm_path(chart_map,dir,"chart_map.csv");
    hbm_path(case_path,dir,"case.asrc");hbm_path(case_index,dir,"case.asri");
    FILE *spec=fopen(source_list,"wb");HBS_CHECK(spec,"create CLI source list");
    for(int i=0;i<2;i++)fprintf(spec,"%s\t%s\n",child[i],child_index[i]);HBS_CHECK(!fclose(spec),"close CLI source list");
    spec=fopen(chart_map,"wb");HBS_CHECK(spec,"create CLI mapping");fputs("chart,source,source_chart\n",spec);
    for(size_t c=0;c<graph.n_charts;c++)fprintf(spec,"%zu,%llu,%llu\n",c,(unsigned long long)ref[c].source,(unsigned long long)ref[c].chart);
    HBS_CHECK(!fclose(spec) && !AsmStore_reference_case(input,source_index,source_list,chart_map,case_path,case_index) &&
        !hbm_tail(path,expected) && !hbm_tail(case_path,actual) && !strcmp(expected,actual),"explicit command produces the same catalog");
    const AsmStoreIndex *catalog=AsmStore_open_index(arena,path,index);AsmRun parent_graph={0};parent_graph.arena=arena;
    uint8_t *parent_uv=NULL;
    HBS_CHECK(catalog && !AsmStore_index_graph(catalog,&parent_graph,&parent_uv),"open checksummed source catalog");
    HBS_CHECK(!parent_graph.repair_resume_size && !memcmp(parent_uv,has_uv,graph.n_charts) &&
        parent_graph.n_rels==graph.n_rels && parent_graph.n_corr==graph.n_corr &&
        !memcmp(parent_graph.rels,graph.rels,graph.n_rels*sizeof *graph.rels) &&
        !memcmp(parent_graph.corr,graph.corr,graph.n_corr*sizeof *graph.corr),"all cross-child witness rows/order retained");
    for(size_t c=0;c<graph.n_charts;c++)HBS_CHECK(!parent_graph.charts[c].xyz && !parent_graph.charts[c].uv,
        "metadata restoration retains no geometry and uses an explicit presence mask");
    HbmTestReader reader={0};reader.index=catalog;reader.arena=scratch;char export_path[2048];
    hbm_path(export_path,dir,"parent_export.asr");
    HBS_CHECK(!AsmStore_write_run_reader(export_path,&parent_graph,hbm_test_chart_reader,&reader) &&
        !hbm_tail(input,expected) && !hbm_tail(export_path,actual) && !strcmp(expected,actual),"parent export exactly matches original dense source");
    Arena_free(scratch);
    AsmRun dense={0};dense.arena=scratch;
    HBS_CHECK(AsmStore_read_run(path,&dense)!=0,"legacy dense reader refuses referenced source");Arena_free(scratch);
    char rebuilt[2048];hbm_path(rebuilt,dir,"rebuilt.asri");AsmRun indexed={0};indexed.arena=scratch;uint8_t *indexed_uv=NULL;
    HBS_CHECK(!AsmStore_index_only(path,rebuilt,&indexed,&indexed_uv) && !indexed.repair_resume_size &&
        !memcmp(indexed_uv,has_uv,graph.n_charts) && !hbm_tail(index,expected) && !hbm_tail(rebuilt,actual) && !strcmp(expected,actual),
        "streamed planner reindex keeps source identity and UV presence");Arena_free(scratch);
    char legacy_index[2048];hbm_path(legacy_index,dir,"legacy.asri");
    HBS_CHECK(!hbs_legacy_index(index,legacy_index) && AsmStore_open_index(scratch,path,legacy_index),
        "prototype catalog indices remain readable");Arena_free(scratch);
    /* An indexed chart read does not need the whole parent relation table.
     * A damaged relation must fail a graph read, but the new catalog-open path
     * and an unaffected chart remain available. The old index scans the graph. */
    long relation_offset=132+(long)(graph.n_cubes*sizeof(MeshPileEntry))+
        (long)(graph.n_charts*(sizeof(AsmChart)+sizeof(uint32_t)));
    HBS_CHECK(graph.n_rels && !hbm_test_flip(path,relation_offset),"damage one parent relation");
    const AsmStoreIndex *direct=AsmStore_open_index(scratch,path,index);AsmRun damaged={0};damaged.arena=scratch;AsmChart unaffected;
    int direct_ok=direct && !AsmStore_index_chart(direct,0,scratch,&unaffected) &&
        AsmStore_index_graph(direct,&damaged,NULL)!=0 && !AsmStore_open_index(scratch,path,legacy_index);
    HBS_CHECK(!hbm_test_flip(path,relation_offset) && direct_ok,
        "direct catalog open skips the parent graph while independent graph verification still rejects corruption");
    Arena_free(scratch);
    hbm_path(nested,dir,"grandparent.asrc");hbm_path(nested_index,dir,"grandparent.asri");
    AsmStoreSource only={path,index};AsmStoreChartRef *identity=ARENA_CALLOC(arena,graph.n_charts,sizeof *identity);
    for(size_t c=0;c<graph.n_charts;c++)identity[c].chart=c;
    HBS_CHECK(!AsmStore_write_reference_graph(nested,nested_index,&parent_graph,&only,1,identity),"nested parent references child catalog");
    reader.index=AsmStore_open_index(arena,nested,nested_index);reader.calls=0;
    HBS_CHECK(reader.index && !AsmStore_write_run_reader(export_path,&parent_graph,hbm_test_chart_reader,&reader) &&
        !hbm_tail(input,expected) && !hbm_tail(export_path,actual) && !strcmp(expected,actual),"nested export retains exact source arrays/scalars");
    Arena_free(scratch);
    HBS_CHECK(!hbm_tail(path,saved),"remember immutable valid parent");
    graph.charts[0].nv++;
    int rejected=AsmStore_write_reference_graph(path,index,&graph,sources,2,ref)!=0;graph.charts[0].nv--;
    HBS_CHECK(rejected && !hbm_tail(path,actual) && !strcmp(saved,actual),"wrong physical chart metadata cannot replace output");
    uint64_t old=ref[0].chart;ref[0].chart=UINT64_MAX;
    rejected=AsmStore_write_reference_graph(path,index,&graph,sources,2,ref)!=0;ref[0].chart=old;
    HBS_CHECK(rejected && !hbm_tail(path,actual) && !strcmp(saved,actual),"out-of-range child chart cannot replace output");
    HBS_CHECK(AsmStore_write_reference_graph(child[0],rebuilt,&graph,&only,1,identity)!=0,
        "parent writer cannot overwrite an indirect geometry descendant");
    HBS_CHECK(!hbm_test_flip(child_index[0],-65),"damage child index");
    rejected=AsmStore_open_index(scratch,nested,nested_index)==NULL;
    HBS_CHECK(!hbm_test_flip(child_index[0],-65) && rejected,"nested open rejects substituted/damaged child index");Arena_free(scratch);
    HBS_CHECK(!hbm_test_flip(path,-65),"damage source catalog under unchanged footer");
    rejected=AsmStore_open_index(scratch,path,index)==NULL;
    HBS_CHECK(!hbm_test_flip(path,-65) && rejected,"catalog payload checksum is independently verified");Arena_free(scratch);
    /* Graph headers/index remain intact when a single child geometry byte
     * is damaged. Only reading that chart must fail; other shards still work. */
    long offset=132+(long)(sizeof(MeshPileEntry)*graph.n_cubes); /* use the child's actual header count below */
    FILE *f=fopen(child[0],"rb");uint64_t cubes=0;
    HBS_CHECK(f && !fseek(f,56,SEEK_SET) && fread(&cubes,sizeof cubes,1,f)==1 && !fclose(f),"read child cube count");
    offset=132+(long)(sizeof(MeshPileEntry)*cubes)+sizeof(AsmChart)+4;
    HBS_CHECK(!hbm_test_flip(child[0],offset),"damage a referenced chart array");
    catalog=AsmStore_open_index(scratch,nested,nested_index);AsmChart ch;
    rejected=catalog && AsmStore_index_chart(catalog,0,scratch,&ch)!=0 && !AsmStore_index_chart(catalog,1,scratch,&ch);
    HBS_CHECK(!hbm_test_flip(child[0],offset) && rejected,"chart-addressed read rejects damaged geometry and preserves other shard");
    Arena_free(scratch);
    char plan[2048],batch[2048],base[2048],chain[2048],check[2048];
    hbm_path(plan,dir,"plan");hbm_path(base,dir,"leaf_base");hbm_path(batch,dir,"batch.txt");
    hbm_path(chain,dir,"empty-chain.txt");hbm_path(check,dir,"leaf_check.json");
    spec=fopen(batch,"wb");HBS_CHECK(spec,"create native map task list");
    for(size_t c=0;c<graph.n_charts;c++)if(has_uv[c] && !(graph.charts[c].flags&ASM_CHART_EXCLUDED_MASK))fprintf(spec,"%zu\n",c);
    HBS_CHECK(!fclose(spec),"close native map task list");spec=fopen(chain,"wb");HBS_CHECK(spec && !fclose(spec),"create empty reducer chain");
    HBS_CHECK(!AsmRepair_bottom_up_plan_case(nested,plan) && !AsmRepair_leaf_map_case(nested,plan,batch,2) &&
        !AsmRepair_leaf_reference_reduce_case(nested,plan,base) && !AsmRepair_reference_check_case(base,chain,check),
        "native planner, chart maps, reference leaf reducer and geometry audit consume nested source catalogs");
    fprintf(stderr,"  source catalogs: nested geometry references, %zu boundary relations, exact dense parity and corruption/overwrite controls ok\n",cross);
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);return bad;
#undef HBS_CHECK
}
