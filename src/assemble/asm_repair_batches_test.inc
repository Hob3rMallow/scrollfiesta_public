/* Small real native geometry, exercised through independent process-style
 * loads. No wall-clock quantities enter the expected output comparison. */
static int hbm_test_flip(const char *path,long offset)
{
    FILE *f=fopen(path,"r+b");if(!f)return -1;int byte=-1,okay=1;
    if(fseek(f,offset,offset<0?SEEK_END:SEEK_SET) || (byte=fgetc(f))==EOF ||
       fseek(f,offset,offset<0?SEEK_END:SEEK_SET) || fputc(byte^1,f)==EOF)okay=0;
    if(fclose(f))okay=0;return okay?0:-1;
}

#include "asm_repair_reference_finish_test.inc"
#include "asm_repair_references_test.inc"
#include "asm_repair_reference_compose_test.inc"
#include "asm_repair_reference_partition_test.inc"
#include "asm_repair_leaf_references_test.inc"

typedef struct HbmTestReader {const AsmStoreIndex *index;Arena_T arena;AsmChart chart;int mode;size_t calls;} HbmTestReader;
static int hbm_test_chart_reader(void *context,size_t c,const AsmChart **out)
{
    HbmTestReader *r=context;r->calls++;Arena_free(r->arena);
    if((r->mode==1 && c==1) || AsmStore_index_chart(r->index,c,r->arena,&r->chart))return -1;
    if(r->mode==2 && c==1)r->chart.area3d+=1;
    *out=&r->chart;return 0;
}

#include "asm_store_sources_test.inc"

static int hbm_test_cut_maps(const char *parent)
{
    enum {N=8};Arena_T arena=Arena_new();AsmRun run={0},copy={0};run.arena=copy.arena=arena;
    float xyz[2][3*(N+1)]={0},uv[2][2*(N+1)]={0};int32_t vid[2][N+1],faces[2][3*N];AsmChart charts[2]={{0}};
    for(int c=0;c<2;c++){
        xyz[c][0]=(float)(10*c);xyz[c][2]=1;
        for(int v=0;v<=N;v++)vid[c][v]=v;
        for(int k=0;k<N;k++){
            double angle=2*acos(-1.)*k/N;
            uv[c][2*(k+1)]=(float)(.25*cos(angle));uv[c][2*(k+1)+1]=(float)(.25*sin(angle));
            xyz[c][3*(k+1)]=uv[c][2*(k+1)]+(float)(10*c);xyz[c][3*(k+1)+1]=uv[c][2*(k+1)+1];
            faces[c][3*k]=0;faces[c][3*k+1]=k+1;faces[c][3*k+2]=(k+1)%N+1;
        }
        charts[c].id=c;charts[c].parent=-1;charts[c].nv=N+1;charts[c].nf=N;charts[c].xyz=xyz[c];charts[c].uv=uv[c];
        charts[c].vid=vid[c];charts[c].faces=faces[c];charts[c].area3d=1;
    }
    AsmRelation relation={0};relation.a=0;relation.b=1;relation.flags=ASM_REL_WEAK;relation.continuity=ASM_CONT_SOURCE;
    relation.corr_count=N;relation.n_corr=N;AsmCorr corr[N]={{0}};
    for(int k=0;k<N;k++){
        corr[k].va=corr[k].vb=k+1;corr[k].valid=3;corr[k].trim_a.valid=corr[k].trim_b.valid=1;
        corr[k].trim_a.face=corr[k].trim_b.face=k;
    }
    run.charts=charts;run.n_charts=2;run.rels=&relation;run.n_rels=1;run.corr=corr;run.n_corr=N;run.continuity_ready=1;
    char dir[2048],input[2048],path[2048],batch[2048];hbm_path(dir,parent,"cut_maps");ves_mkdir(dir);
    hbm_path(input,dir,"input.asr");hbm_path(path,dir,"source.asri");int bad=0;
    if(AsmStore_write_run(input,&run) || AsmStore_read_and_index(input,path,&copy) || hbm_plan(&copy,dir)){bad=1;goto done;}
    hbm_path(batch,dir,"batch.txt");FILE *fp=fopen(batch,"wb");if(!fp){bad=1;goto done;}fputs("1\n0\n",fp);if(fclose(fp)){bad=1;goto done;}
    if(AsmRepair_leaf_map_case(input,dir,batch,2) || AsmRepair_leaf_reduce_case(input,dir)){bad=1;goto done;}
    char referenced[2048];hbm_path(referenced,dir,"reference_base");
    if(hbl_test_reduce(input,dir,referenced)){bad=1;goto done;}
    AsmRun reduced={0};reduced.arena=arena;hbm_path(path,dir,"leaf_state.asr");if(AsmStore_read_run(path,&reduced)){bad=1;goto done;}
    if(reduced.charts[0].nv<=N+1 || reduced.charts[1].nv<=N+1 || !AsmChart_registered(reduced.charts) || !AsmChart_registered(reduced.charts+1))bad=1;
    for(int k=0;k<N;k++){
        const AsmCorr *w=reduced.corr+reduced.rels[0].corr_first+k;
        for(int c=0;c<2;c++){
            const AsmChart *ch=reduced.charts+c;int32_t v=c?w->vb:w->va,face=c?w->trim_b.face:w->trim_a.face;int on=0;
            if(v<0 || (size_t)v>=ch->nv || face<0 || (size_t)face>=ch->nf){bad=1;continue;}
            for(int j=0;j<3;j++)on|=ch->faces[3*(size_t)face+j]==v;
            if(!on || ch->vid[v]!=k+1)bad=1;
        }
    }
done:
    Arena_dispose(&arena);fprintf(stderr,"  assembly independently cut neighbours: %s\n",bad?"FAIL":"passed");return bad;
}

/* A tile-cut leaf map (split 2) stores its corners and reads them back; an unknown split kind is refused. */
static int hbm_test_corner_leaf(const char *dir)
{
    Arena_T arena=Arena_new();char path[2048];int okay=1;hbm_path(path,dir,"corner_leaf.leaf");
    char key[65];memset(key,'a',64);key[64]=0;
    HbmLeaf h={0};h.version=HBM_VERSION;h.chart=7;h.nv=5;h.nf=3;h.split=2;h.pieces=2;memcpy(h.input,key,65);
    strcpy(h.reason,"corner_round_trip");
    AhbSplit split={0};int32_t piece[3]={0,1,-1};float corner[18];
    for(int i=0;i<18;i++)corner[i]=(float)i*0.5f-3.0f;
    split.ok=1;split.pieces=2;split.piece=piece;split.corner_uv=corner;
    okay=!hbm_leaf_write(path,&h,NULL,&split);
    HbmLeaf r;double *uv=NULL;AhbSplit back={0};
    okay=okay && !hbm_leaf_read(path,key,7,arena,&r,&uv,&back) && back.ok && back.pieces==2 && back.corner_uv && !back.uv &&
        !memcmp(back.piece,piece,sizeof piece) && !memcmp(back.corner_uv,corner,sizeof corner);
    h.split=3;hbm_path(path,dir,"corner_leaf_bad.leaf");
    okay=okay && !hbm_leaf_write(path,&h,NULL,&split) && hbm_leaf_read(path,key,7,arena,&r,&uv,&back)!=0;
    Arena_dispose(&arena);
    fprintf(stderr,"  assembly leaf map with per-corner split maps: %s\n",okay?"passed":"FAIL");
    return okay?0:-1;
}

int AsmRepair_batches_selftest(const char *dir)
{
    int fails=0,rc=-1;Arena_T arena=Arena_new(),scratch=Arena_new(),aux=Arena_new(),loaded=Arena_new();
    char input[2048],indexpath[2048],batch[2048],chain[2048],delta[2048],leafpath[2048],key[65];
    AsmRun source={0},indexed={0};source.arena=indexed.arena=arena;ves_mkdir(dir);
#define HBM_CHECK(ok,what) do{if(!(ok)){fprintf(stderr,"  assembly batches FAIL: %s (line %d)\n",what,__LINE__);fails++;goto done;}}while(0)
    HBM_CHECK(!arl_fixture(arena,&source),"fixture");
    HBM_CHECK(!hbm_test_corner_leaf(dir),"tile-cut leaf map round trip");
    /* Leave one chart's seams optional so phase 1 has actual work. */
    for(size_t i=0;i<source.n_rels;i++)if(source.rels[i].a==8 || source.rels[i].b==8)
        source.rels[i].continuity&=~(uint32_t)ASM_CONT_REQUIRED;
    hbm_path(input,dir,"input.asr");hbm_path(indexpath,dir,"source.asri");
    HBM_CHECK(!AsmStore_write_run(input,&source) && !AsmStore_read_and_index(input,indexpath,&indexed),"indexed source write/read");
    AsmStoreIndex *index=AsmStore_open_index(arena,input,indexpath);HBM_CHECK(index,"open source index");
    HBM_CHECK(!hbs_sources_test(dir,input,indexpath),"nested source catalogs preserve geometry and complete graph");
    char written[2048],write_index[2048],written_sha[65],original_sha[65];
    hbm_path(written,dir,"written_index.asr");hbm_path(write_index,dir,"written_index.asri");
    HBM_CHECK(!AsmStore_write_run_indexed(written,write_index,&source,NULL,NULL) &&
        !hbm_tail(input,original_sha) && !hbm_tail(written,written_sha) && !strcmp(original_sha,written_sha),
        "indexed writer preserves checkpoint bytes");
    HBM_CHECK(!hbm_tail(indexpath,original_sha) && !hbm_tail(write_index,written_sha) && !strcmp(original_sha,written_sha) &&
        AsmStore_open_index(aux,written,write_index),"single-pass writer index matches independent reader index");
    char streaming[2048],full_digest[65],stream_digest[65];uint8_t *has_uv=NULL;
    hbm_path(streaming,dir,"streaming.asri");AsmRun metadata_only={0};metadata_only.arena=aux;
    HBM_CHECK(!AsmStore_index_only(input,streaming,&metadata_only,&has_uv),"streamed source index");
    HBM_CHECK(!hbm_tail(indexpath,full_digest) && !hbm_tail(streaming,stream_digest) &&
        !strcmp(full_digest,stream_digest),"streamed and full index byte parity");
    HBM_CHECK(metadata_only.n_charts==source.n_charts && metadata_only.n_rels==source.n_rels &&
        metadata_only.n_corr==source.n_corr && !memcmp(metadata_only.rels,source.rels,source.n_rels*sizeof *source.rels) &&
        !memcmp(metadata_only.corr,source.corr,source.n_corr*sizeof *source.corr),"streamed graph parity");
    for(size_t c=0;c<source.n_charts;c++){
        const AsmChart *ch=metadata_only.charts+c;
        HBM_CHECK(ch->nv==source.charts[c].nv && ch->nf==source.charts[c].nf && has_uv[c]==(source.charts[c].uv!=NULL) &&
            !ch->vid && !ch->xyz && !ch->nrm && !ch->uv && !ch->placed_uv && !ch->faces && !ch->boundary && !ch->repaired,
            "streamed index retains counts without geometry");
    }
    AsmRun graph={0};graph.arena=arena;HBM_CHECK(!AsmStore_index_graph(index,&graph,NULL),"indexed graph digest");
    char writer_path[2048],writer_digest[65],source_digest[65];hbm_path(writer_path,dir,"streamed_writer.asr");
    HbmTestReader reader={0};reader.index=index;reader.arena=Arena_new();
    HBM_CHECK(!AsmStore_write_run_reader(writer_path,&graph,hbm_test_chart_reader,&reader) && reader.calls==graph.n_charts &&
        !hbm_tail(input,source_digest) && !hbm_tail(writer_path,writer_digest) && !strcmp(source_digest,writer_digest),
        "one-chart streaming writer preserves every source byte");
    for(int mode=1;mode<=2;mode++){
        reader.mode=mode;reader.calls=0;
        HBM_CHECK(AsmStore_write_run_reader(writer_path,&graph,hbm_test_chart_reader,&reader)!=0 && reader.calls==2 &&
            !hbm_tail(writer_path,writer_digest) && !strcmp(source_digest,writer_digest),
            "streaming writer preserves destination after reader failure or scalar mismatch");
    }
    Arena_dispose(&reader.arena);
    uint8_t *keep_subset=ARENA_CALLOC(arena,source.n_charts,1);keep_subset[0]=keep_subset[1]=keep_subset[3]=1;
    AsmRun subset={0};subset.arena=aux;size_t *subset_ids=NULL;
    HBM_CHECK(!AsmStore_index_subset(index,&graph,keep_subset,&subset,&subset_ids) && subset.n_charts==3 &&
        subset_ids[0]==0 && subset_ids[1]==1 && subset_ids[2]==3,"compact indexed subset and source identities");
    size_t subset_relations=0,subset_corr=0;
    for(size_t i=0;i<source.n_rels;i++)if(keep_subset[source.rels[i].a] && keep_subset[source.rels[i].b]){
        const AsmRelation *r=subset.rels+subset_relations++;
        HBM_CHECK(subset_ids[r->a]==(size_t)source.rels[i].a && subset_ids[r->b]==(size_t)source.rels[i].b &&
            r->corr_first==(int32_t)subset_corr && r->corr_count==source.rels[i].corr_count &&
            !memcmp(subset.corr+subset_corr,source.corr+source.rels[i].corr_first,(size_t)r->corr_count*sizeof *source.corr),
            "compact subset preserves both witness directions");
        subset_corr+=(size_t)r->corr_count;
    }
    HBM_CHECK(subset.n_rels==subset_relations && subset.n_corr==subset_corr && !subset.repair_resume,
        "subset omits external relations and stale global hierarchy");
    for(size_t c=0;c<subset.n_charts;c++)HBM_CHECK(subset.charts[c].id==(int32_t)c &&
        !memcmp(subset.charts[c].xyz,source.charts[subset_ids[c]].xyz,3*subset.charts[c].nv*sizeof(float)),
        "subset geometry remains byte-identical");
    AsmRun layered=graph,layer_subset={0};layer_subset.arena=aux;
    AsmLayerPair layer_pairs[2]={{0}},*lp=layer_pairs;AsmLayerHit layer_hits[2]={{0}};
    for(int i=0;i<2;i++){
        lp[i].a=i?2:0;lp[i].b=3;lp[i].count=1;lp[i].side=1;lp[i].d_median=12.5;
        lp[i].hit_first=i;lp[i].hit_count=1;lp[i].k=1;lp[i].nsign=-1;
        layer_hits[i].a=lp[i].a;layer_hits[i].b=3;layer_hits[i].va=2;layer_hits[i].fb=3;
        layer_hits[i].l0=.2f;layer_hits[i].l1=.3f;layer_hits[i].dist=12.5f;layer_hits[i].side=1;layer_hits[i].order=1;layer_hits[i].nsign=-1;
    }
    layered.layers=layer_pairs;layered.n_layers=layered.cap_layers=2;
    layered.layer_hits=layer_hits;layered.n_layer_hits=layered.cap_layer_hits=2;
    layered.chart_layer_d=ARENA_ALLOC(aux,layered.n_charts*sizeof(double));
    for(size_t c=0;c<layered.n_charts;c++)layered.chart_layer_d[c]=12.5+(double)c;
    HBM_CHECK(!AsmStore_index_subset(index,&layered,keep_subset,&layer_subset,NULL) &&
        layer_subset.n_layers==1 && layer_subset.n_layer_hits==1 && layer_subset.layers[0].a==0 && layer_subset.layers[0].b==2 &&
        layer_subset.layers[0].hit_first==0 && layer_subset.layers[0].nsign==-1 && layer_subset.layer_hits[0].a==0 &&
        layer_subset.layer_hits[0].b==2 && layer_subset.layer_hits[0].va==2 && layer_subset.layer_hits[0].fb==3 &&
        layer_subset.layer_hits[0].l0==.2f && layer_subset.chart_layer_d[2]==15.5,
        "compact subsets retain internal negative layer evidence, face/vertex ids and local pitch");
    char subset_full[2048],subset_stream[2048];hbm_path(subset_full,dir,"subset_full.asr");hbm_path(subset_stream,dir,"subset_stream.asr");
    AsmRun subset_metadata={0};subset_metadata.arena=aux;size_t *subset_global=NULL;
    HBM_CHECK(!AsmStore_write_run(subset_full,&layer_subset) &&
        !AsmStore_write_index_subset(subset_stream,index,&layered,keep_subset,&subset_metadata,&subset_global) &&
        !hbm_tail(subset_full,source_digest) && !hbm_tail(subset_stream,writer_digest) && !strcmp(source_digest,writer_digest),
        "streamed subset preserves geometry, internal obligations, layer evidence and pitch bytes");
    HBM_CHECK(subset_metadata.n_charts==3 && subset_global[2]==3 && !subset_metadata.charts[0].xyz &&
        !subset_metadata.charts[1].uv && !subset_metadata.charts[2].faces,"streamed subset retains only metadata");
    for(size_t c=0;c<source.n_charts;c++){
        AsmChart chart={0};HBM_CHECK(!AsmStore_index_chart(index,c,scratch,&chart),"indexed chart read");
        HBM_CHECK(chart.nv==source.charts[c].nv && chart.nf==source.charts[c].nf &&
            !memcmp(chart.xyz,source.charts[c].xyz,3*chart.nv*sizeof(float)) &&
            !memcmp(chart.faces,source.charts[c].faces,3*chart.nf*sizeof(int32_t)),"indexed chart byte parity");
        Arena_free(scratch);
    }
    long geometry=(long)(8+13*sizeof(uint64_t)+2*sizeof(double)+sizeof(int32_t)+source.n_cubes*sizeof(MeshPileEntry)+sizeof(AsmChart)+sizeof(uint32_t));
    AsmChart checked={0};HBM_CHECK(!hbm_test_flip(input,geometry),"damage one chart array");
    AsmRun damaged_stream={0};damaged_stream.arena=scratch;
    HBM_CHECK(AsmStore_index_only(input,streaming,&damaged_stream,NULL)!=0 &&
        !hbm_tail(streaming,stream_digest) && !strcmp(full_digest,stream_digest),
        "streamed index hashes discarded geometry and preserves previous index on failure");
    HBM_CHECK(AsmStore_index_chart(index,0,scratch,&checked)!=0,"damaged requested chart rejected");
    HBM_CHECK(!AsmStore_index_chart(index,1,scratch,&checked),"untouched chart remains readable without a source scan");
    HBM_CHECK(!hbm_test_flip(input,geometry),"restore chart array");
    long metadata=(long)(8+13*sizeof(uint64_t)+2*sizeof(double)+sizeof(int32_t)+source.n_cubes*sizeof(MeshPileEntry)+offsetof(AsmChart,pose_x));
    HBM_CHECK(!hbm_test_flip(input,metadata),"damage graph metadata");
    AsmRun broken_graph={0};broken_graph.arena=scratch;
    HBM_CHECK(AsmStore_index_graph(index,&broken_graph,NULL)!=0,"damaged graph rejected");
    HBM_CHECK(!hbm_test_flip(input,metadata) && !hbm_test_flip(indexpath,-65),"damage index");
    HBM_CHECK(!AsmStore_open_index(scratch,input,indexpath),"damaged index rejected");
    HBM_CHECK(!hbm_test_flip(indexpath,-65),"restore index");
    HBM_CHECK(!hbm_plan(&indexed,dir),"leaf plan");
    char meta_dir[2048],meta_index[2048],original_key[65],metadata_key[65];
    hbm_path(meta_dir,dir,"metadata_plan");ves_mkdir(meta_dir);hbm_path(meta_index,meta_dir,"source.asri");
    AsmRun meta_plan={0};meta_plan.arena=aux;uint8_t *meta_uv=NULL;
    HBM_CHECK(!AsmStore_index_only(input,meta_index,&meta_plan,&meta_uv) && !hbm_plan_metadata(&meta_plan,meta_dir,meta_uv) &&
        !hbm_input_key(dir,original_key) && !hbm_input_key(meta_dir,metadata_key) && !strcmp(original_key,metadata_key),
        "metadata-only planner produces identical graph, star packets and provenance");
    HbmStars stars={0};HBM_CHECK(!hbm_stars_open(dir,arena,&stars),"packed graph index");
    hbm_path(leafpath,dir,"stars.pack");HBM_CHECK(!hbm_test_flip(leafpath,(long)(stars.entry[0].offset+sizeof(HbmStarHeader))),"damage graph packet");
    AsmRun packet={0};size_t *global=NULL;
    HBM_CHECK(hbm_stars_read(&stars,0,scratch,&packet,&global)!=0,"damaged graph packet rejected");
    HBM_CHECK(!hbm_test_flip(leafpath,(long)(stars.entry[0].offset+sizeof(HbmStarHeader))),"restore graph packet");
    hbm_path(batch,dir,"batch.txt");FILE *fp=fopen(batch,"wb");HBM_CHECK(fp,"batch file");
    fputs("8\n6\n4\n2\n0\n",fp);HBM_CHECK(!fclose(fp),"close first batch");
    HBM_CHECK(!AsmRepair_leaf_map_case(input,dir,batch,2),"out-of-order maps");
    hbm_path(leafpath,dir,"leaves/000000000.leaf");HBM_CHECK(!hbm_tail(leafpath,key),"map identity");
    HBM_CHECK(!AsmRepair_leaf_map_case(input,dir,batch,1),"retry completed map batch");
    char again[65];HBM_CHECK(!hbm_tail(leafpath,again) && !strcmp(key,again),"map retry preserves output");
    HBM_CHECK(AsmRepair_leaf_reduce_case(input,dir)!=0,"missing map blocks reduction");
    HBM_CHECK(!hbm_test_flip(leafpath,-65),"damage completed map");
    HBM_CHECK(!AsmRepair_leaf_map_case(input,dir,batch,2),"corrupt map recomputed on retry");
    HBM_CHECK(!hbm_tail(leafpath,again) && !strcmp(key,again),"recomputed map parity");
    fp=fopen(batch,"wb");HBM_CHECK(fp,"second batch file");fputs("7\n5\n3\n1\n",fp);HBM_CHECK(!fclose(fp),"close second batch");
    HBM_CHECK(!AsmRepair_leaf_map_case(input,dir,batch,2) && !AsmRepair_leaf_reduce_case(input,dir),"ordered leaf reduce barrier");
    hbm_path(leafpath,dir,"leaf_state.asr");AsmRun reference={0};reference.arena=arena;AhbState serial={0};
    HBM_CHECK(!AsmStore_read_run(leafpath,&reference) && !ahb_init(&serial,&reference,arena) && ahb_load(&serial)==1,"reference hierarchy");
    serial.workers=2;serial.batch_plans=3;serial.batch_waves=1;serial.no_escalate=ASM_REPAIR_HIERARCHY_JOIN_PHASE;
    serial.first_attempt=1;size_t sole=0;
    for(int phase=0;phase<2;phase++){
        if(phase)ahb_join_prepare(&serial,&sole);
        for(int step=0;step<30;step++){
            HBM_CHECK(!ahb_reduce(&serial,ves_clock_sec()+30),"reference bounded reduction");
            if(serial.batch_done)break;HBM_CHECK(step<29,"reference converges");
        }
    }
    HBM_CHECK(!ahb_test_certified(&serial,scratch),"reference certificate");
    HBM_CHECK(!hbr_test(dir,&serial),"reference geometry and persistent placement backend");
    char referenced[2048];hbm_path(referenced,dir,"reference_base");
    HBM_CHECK(!hbl_test_reduce(input,dir,referenced),"bounded reference leaf reduction");
    hbm_path(chain,dir,"chain.txt");fp=fopen(chain,"wb");HBM_CHECK(fp && !fclose(fp),"empty delta chain");
    AhbState resumed={0};HbmResume receipt={0};AsmRun run={0};char parent[65];size_t slices=0;
    for(int phase=0;phase<2;phase++){
        for(int step=0;step<30;step++){
            char name[64];snprintf(name,sizeof name,"delta%03zu.ahbd",++slices);hbm_path(delta,dir,name);
            HBM_CHECK(!AsmRepair_batch_step_case(dir,chain,delta,30,3,1,2,phase),"independent reduce slice");
            if(!phase && !step){
                char before[65],after[65];HBM_CHECK(!hbm_tail(delta,before),"committed slice identity");
                HBM_CHECK(!AsmRepair_batch_step_case(dir,chain,delta,30,3,1,2,phase) && !hbm_tail(delta,after) &&
                    !strcmp(before,after),"retry after committed checkpoint preserves the exact delta");
                HBM_CHECK(AsmRepair_batch_step_case(dir,chain,delta,31,3,1,2,phase)!=0,"changed request cannot overwrite a committed slice");
            }
            fp=fopen(chain,"ab");HBM_CHECK(fp,"append delta chain");fprintf(fp,"%s\n",delta);HBM_CHECK(!fclose(fp),"close delta chain");
            Arena_free(loaded);Arena_free(aux);memset(&run,0,sizeof run);memset(&resumed,0,sizeof resumed);
            HBM_CHECK(!hbm_restore(dir,chain,loaded,aux,&run,&resumed,&receipt,parent),"resume committed delta chain");
            HBM_CHECK(receipt.h.sequence==slices && receipt.h.phase==(uint64_t)phase && resumed.waves<=slices,"slice phase/wave bound");
            if(resumed.batch_done)break;HBM_CHECK(step<29,"resumed reduction converges");
        }
    }
    HBM_CHECK(resumed.roots==serial.roots && resumed.merges==serial.merges && resumed.nodes==serial.nodes &&
        resumed.attempts==serial.attempts && resumed.budget_level==serial.budget_level && resumed.first_attempt==serial.first_attempt,
        "resumed hierarchy equals uninterrupted bounded execution");
    HBM_CHECK(!memcmp(resumed.node,serial.node,serial.nodes*sizeof *serial.node) &&
        !memcmp(resumed.owner,serial.owner,run.n_charts*sizeof *serial.owner),"same ownership and node order");
    for(size_t c=0;c<run.n_charts;c++){
        HBM_CHECK(AsmChart_registered(run.charts+c)==AsmChart_registered(reference.charts+c),"same registered material");
        if(run.charts[c].placed_uv)HBM_CHECK(!memcmp(run.charts[c].placed_uv,reference.charts[c].placed_uv,2*run.charts[c].nv*sizeof(double)),"bit-identical resumed placement");
    }
    HBM_CHECK(!ahb_test_certified(&resumed,scratch),"resumed full geometry certificate");
    /* These caches are not in the legacy v5 hierarchy payload. Losing them
     * would restart the refusal/escalation search on each scheduler slice. */
    resumed.budget_level=1;resumed.refused_frame[0]=0;resumed.refused_stamp[0]=resumed.stamp;
    resumed.refused_level[0]=1;resumed.refused_box[0]=3.25;resumed.news_skipped=17;
    /* Exercise the optional join-release cache even in builds where it is off. */
    resumed.join_marked=ARENA_CALLOC(loaded,run.n_rels?run.n_rels:1,1);if(run.n_rels)resumed.join_marked[0]=1;
    hbm_path(delta,dir,"runtime.ahbd");
    HBM_CHECK(!hbm_delta_write(delta,&resumed,&receipt,parent,resumed.stamp),"runtime cache checkpoint");
    fp=fopen(chain,"ab");HBM_CHECK(fp,"append runtime delta");fprintf(fp,"%s\n",delta);HBM_CHECK(!fclose(fp),"close runtime chain");
    Arena_free(loaded);Arena_free(aux);memset(&run,0,sizeof run);
    HBM_CHECK(!hbm_restore(dir,chain,loaded,aux,&run,&resumed,&receipt,parent),"resume runtime cache");
    HBM_CHECK(resumed.budget_level==1 && resumed.refused_frame[0]==0 && resumed.refused_stamp[0]==resumed.stamp &&
        resumed.refused_level[0]==1 && resumed.refused_box[0]==3.25 && resumed.news_skipped==17 && resumed.no_eject==1 &&
        resumed.join_marked && resumed.first_attempt==serial.first_attempt,"refusal frames, join marks and budget preserved");
    HBM_CHECK(!hbm_test_flip(delta,-65),"damage committed delta");
    Arena_free(loaded);Arena_free(aux);memset(&run,0,sizeof run);
    HBM_CHECK(hbm_restore(dir,chain,loaded,aux,&run,&resumed,&receipt,parent)!=0,"corrupt delta rejected");
    HBM_CHECK(!hbm_test_flip(delta,-65),"restore delta");
    char out[2048];hbm_path(out,dir,"finish");
    HBM_CHECK(!AsmRepair_batch_finish_case(dir,chain,out,1,0),"final packing only after slices");
    {   /* The convergence gate: a chain whose join phase has not exhausted its
         * frontier is refused without writing anything; --allow-partial makes
         * a preview whose receipt says so. */
        char empty[2048],refused[2048],partial[2048],receipt[2048];
        hbm_path(empty,dir,"empty_chain.txt");fp=fopen(empty,"wb");HBM_CHECK(fp && !fclose(fp),"empty chain file");
        hbm_path(refused,dir,"finish_refused");hbm_path(partial,dir,"finish_partial");
        HBM_CHECK(AsmRepair_batch_finish_case(dir,empty,refused,1,0)==ASM_REPAIR_FINISH_REFUSED,"unfinished chain refused at finish");
        hbm_path(receipt,refused,"bottom_up.json");FILE *none=fopen(receipt,"rb");
        if(none){fclose(none);HBM_CHECK(0,"a refused finish writes no receipt");}
        HBM_CHECK(!AsmRepair_batch_finish_case(dir,empty,partial,1,1),"explicit partial preview of an unfinished chain");
        hbm_path(receipt,partial,"bottom_up.json");FILE *rf=fopen(receipt,"rb");HBM_CHECK(rf,"partial receipt");
        char text[1024]={0};size_t got=fread(text,1,sizeof text-1,rf);fclose(rf);text[got]=0;
        HBM_CHECK(strstr(text,"\"converged\":false,\"partial\":true")!=NULL,"partial preview is labelled unconverged");
        hbm_path(receipt,out,"bottom_up.json");rf=fopen(receipt,"rb");HBM_CHECK(rf,"converged receipt");
        got=fread(text,1,sizeof text-1,rf);fclose(rf);text[got]=0;
        HBM_CHECK(strstr(text,"\"converged\":true,\"partial\":false")!=NULL,"a finished chain is labelled converged");
    }
    /* Reordering/missing a predecessor must not construct a plausible state. */
    fp=fopen(chain,"wb");HBM_CHECK(fp,"broken chain file");fprintf(fp,"%s\n",delta);HBM_CHECK(!fclose(fp),"close broken chain");
    Arena_free(loaded);Arena_free(aux);memset(&run,0,sizeof run);
    HBM_CHECK(hbm_restore(dir,chain,loaded,aux,&run,&resumed,&receipt,parent)!=0,"missing predecessor rejected");
    HBM_CHECK(!hbm_test_cut_maps(dir),"independent cut witnesses survive map/reduce");
    HBM_CHECK(!hbl_test_split_maps(dir),"independent split witnesses survive bounded leaf reduction");
    rc=0;
done:
    Arena_dispose(&loaded);Arena_dispose(&aux);Arena_dispose(&scratch);Arena_dispose(&arena);
    if(rc && !fails)fails++;
    fprintf(stderr,"  assembly batches selftest: %d failure(s)\n",fails);return fails;
#undef HBM_CHECK
}
