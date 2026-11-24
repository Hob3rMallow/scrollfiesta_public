#include "asm_repair_reference_rigid_test.inc"

static int hbr_test_winding_cache(const char *dir)
{
    if(hbw_selftest(dir))return -1;
    if(hbw_remeasure_selftest())return -1;
    if(hbs_selftest())return -1;
#ifdef VES_ASSEMBLY_SLIM_ONLY
    if(hbs_slim_selftest(dir))return -1;
#endif
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState state={0};int rc=-1;
    char path[2048];hbm_path(path,dir,"leaf_state.asr");
    if(AsmStore_read_run(path,&run) || ahb_init(&state,&run,arena) || ahb_load(&state)!=1 || !run.n_rels)goto done;
    AsmWinding w={0};w.n_charts=run.n_charts;w.n_rels=run.n_rels;w.n_pairs=2;
    w.axis[2]=w.e1[0]=w.e2[1]=1;
    w.cross=ARENA_CALLOC(arena,w.n_rels,sizeof *w.cross);w.pair=ARENA_CALLOC(arena,2,sizeof *w.pair);
    for(size_t i=0;i<w.n_rels;i++)w.cross[i].valid=1;
    w.pair[0].a=run.rels[0].a;w.pair[0].b=run.rels[0].b;w.pair[0].d_median=100;w.pair[0].valid=w.pair[0].wall=1;
    /* The unused pair/list tail must not be serialized or inspected. */
    w.pair[1].lift_a=w.pair[1].lift_b=NAN;
    w.pair_first=ARENA_CALLOC(arena,w.n_charts+1,sizeof *w.pair_first);w.pair_list=ARENA_ALLOC(arena,4*sizeof *w.pair_list);
    w.pair_list[0]=w.pair_list[1]=0;w.pair_list[2]=w.pair_list[3]=SIZE_MAX;
    for(size_t c=0;c<w.n_charts;c++)w.pair_first[c+1]=w.pair_first[c]+(c==(size_t)w.pair[0].a || c==(size_t)w.pair[0].b);
    size_t charts[2]={(size_t)w.pair[0].a,(size_t)w.pair[0].b};AsmWindingVerdict before={0},after={0};
    if(AsmWinding_union(&w,&run,scratch,charts,2,state.owner,charts[0],charts[1],state.rel_first,state.rel_list,&before) ||
        before.fused!=1)goto done;
    state.winding=&w;HbrBase loaded={0};
    if(hbr_base_write(&state,dir) || hbr_base_read(dir,&run,NULL,scratch,&loaded) || !loaded.h.winding || loaded.h.list!=2 ||
        AsmWinding_union(&loaded.winding,&run,scratch,charts,2,state.owner,charts[0],charts[1],state.rel_first,state.rel_list,&after) ||
        memcmp(&before,&after,sizeof before))goto restore;
    if(hbs_replay_selftest(dir,state.owner[charts[0]]))goto restore;
    rc=0;
restore:
    state.winding=NULL;if(hbr_base_write(&state,dir))rc=-1;
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);
    fprintf(stderr,"  assembly cached negative layer certificate: %s\n",rc?"FAIL":"passed");return rc;
}

/* A fast restore (the newest delta in full, only headers and links of the
 * superseded ones) equals a full chain replay, field for field. */
static int hbr_test_fast_restore(const char *dir,const char *chain,const char *what)
{
    Arena_T a1=Arena_new(),x1=Arena_new(),a2=Arena_new(),x2=Arena_new();int rc=-1;
    AsmRun r1={0},r2={0};AhbState s1={0},s2={0};HbmResume m1={0},m2={0};HbrReader d1={0},d2={0};char p1[65],p2[65];
    size_t f1=0,f2=0;
    if(hbr_restore_mode(dir,chain,a1,x1,&r1,&s1,&m1,&d1,p1,1) || hbr_restore_mode(dir,chain,a2,x2,&r2,&s2,&m2,&d2,p2,0))goto done;
    if(strcmp(p1,p2) || memcmp(&m1.h,&m2.h,sizeof m1.h) || r1.n_charts!=r2.n_charts || r1.n_rels!=r2.n_rels || s1.nodes!=s2.nodes)goto done;
    for(size_t c=0;c<r1.n_charts;c++){
        AsmChart x=r1.charts[c],y=r2.charts[c];hbm_chart_pointers(&x);hbm_chart_pointers(&y);
        if(memcmp(&x,&y,sizeof x) || memcmp(s1.lazy+c,s2.lazy+c,sizeof *s1.lazy) || memcmp(d1.patch+c,d2.patch+c,sizeof *d1.patch) ||
           memcmp(s1.box+4*c,s2.box+4*c,4*sizeof *s1.box))goto done;
    }
    if(memcmp(r1.rels,r2.rels,r1.n_rels*sizeof *r1.rels) || memcmp(s1.node,s2.node,s1.nodes*sizeof *s1.node) ||
       memcmp(s1.owner,s2.owner,r1.n_charts*sizeof *s1.owner) || s1.refusals!=s2.refusals ||
       (s1.refusals && memcmp(s1.refusal,s2.refusal,s1.refusals*sizeof *s1.refusal)) || s1.batch_done!=s2.batch_done ||
       s1.attempts!=s2.attempts || s1.merges!=s2.merges || s1.stamp!=s2.stamp)goto done;
    for(HbrFile *f=d1.files;f;f=f->next)f1++;
    for(HbrFile *f=d2.files;f;f=f->next)f2++;
    if(f1!=f2)goto done;
    rc=0;
done:
    hbr_cache_dispose(&d1);hbr_cache_dispose(&d2);
    Arena_dispose(&x2);Arena_dispose(&a2);Arena_dispose(&x1);Arena_dispose(&a1);
    fprintf(stderr,"  fast restore equals a full chain replay (%s): %s\n",what,rc?"FAIL":"passed");return rc;
}

static int hbr_test_chart_cache(HbrReader *r,size_t charts)
{
    Arena_T a=Arena_new(),b=Arena_new();int rc=-1;size_t largest=0;
    if(hbr_cache_init(r,8*1048576))goto done;
    for(size_t c=0;c<charts;c++){
        AsmChart x,y;
        if(hbr_read_chart(r,c,a,&x) || hbr_read_chart(r,c,b,&y) || x.nv!=y.nv || x.nf!=y.nf)goto done;
#define HBR_EQUAL(field,count) do{if(!!x.field!=!!y.field || (x.field && \
    (x.field==y.field || memcmp(x.field,y.field,(count)*sizeof *x.field))))goto done;}while(0)
        HBR_EQUAL(vid,x.nv);HBR_EQUAL(xyz,3*x.nv);HBR_EQUAL(nrm,3*x.nv);
        HBR_EQUAL(uv,2*x.nv);HBR_EQUAL(placed_uv,2*x.nv);HBR_EQUAL(faces,3*x.nf);
        HBR_EQUAL(boundary,x.nv);HBR_EQUAL(repaired,x.nv);
#undef HBR_EQUAL
        size_t bytes=hbr_chart_bytes(&x);if(bytes>largest)largest=bytes;
        if(x.nv && x.xyz){
            float original=x.xyz[0];x.xyz[0]+=100;Arena_free(b);
            if(hbr_read_chart(r,c,b,&y) || y.xyz[0]!=original)goto done;
        }
        Arena_free(a);Arena_free(b);
    }
    if(!r->charts->hits || r->charts->peak>r->charts->limit)goto done;
    hbr_cache_dispose(r);
    /* A one-chart byte budget must evict older entries without affecting the
     * source, and over-budget records must still be readable uncached. */
    if(hbr_cache_init(r,largest))goto done;
    size_t newest_bytes=0;
    for(size_t c=0;c<charts;c++){
        AsmChart ch;if(hbr_read_chart(r,c,a,&ch) || r->charts->bytes>largest)goto done;
        newest_bytes=hbr_chart_bytes(&ch);Arena_free(a);
    }
    /* LRU under a one-chart budget: older charts were evicted to make room,
     * never the newest, so re-reading the newest is a hit. */
    if(charts>1 && !r->charts->evictions)goto done;
    if(newest_bytes){
        size_t hits=r->charts->hits;AsmChart ch;
        if(hbr_read_chart(r,charts-1,a,&ch) || r->charts->hits!=hits+1)goto done;Arena_free(a);
    }
    hbr_cache_dispose(r);if(hbr_cache_init(r,1))goto done;
    {AsmChart ch;if(hbr_read_chart(r,0,a,&ch) || r->charts->bytes)goto done;}
    rc=0;
done:
    hbr_cache_dispose(r);Arena_dispose(&a);Arena_dispose(&b);
    fprintf(stderr,"  assembly immutable chart cache: %s\n",rc?"FAIL":"passed");return rc;
}

/* Process-boundary checks for reference geometry. The small native fixture
 * exercises the real reducer, complete certificate and compatibility reader. */
static int hbr_test(const char *dir,const AhbState *serial)
{
    Arena_T arena=Arena_new(),aux=Arena_new(),scratch=Arena_new();int rc=-1;
    char chain[2048],delta[2048],path[2048],parent[65],name[80];FILE *fp;
    AhbState state={0};AsmRun run={0};HbmResume resume={0};HbrReader reader={0};size_t slices=0;
#define HBR_CHECK(ok,what) do{if(!(ok)){fprintf(stderr,"  assembly references FAIL: %s (line %d)\n",what,__LINE__);goto done;}}while(0)
#define HBR_RESTORE() do{hbr_cache_dispose(&reader);Arena_free(arena);Arena_free(aux);memset(&run,0,sizeof run);memset(&reader,0,sizeof reader); \
    memset(&resume,0,sizeof resume);HBR_CHECK(!hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent),"restore reference state");}while(0)
    hbm_path(chain,dir,"reference_chain.txt");fp=fopen(chain,"wb");HBR_CHECK(fp && !fclose(fp),"empty reference chain");
    for(int phase=0;phase<2;phase++)for(int step=0;step<30;step++){
        snprintf(name,sizeof name,"reference%03zu.ahbr",++slices);hbm_path(delta,dir,name);
        HBR_CHECK(!AsmRepair_reference_step_case(dir,chain,delta,30,3,1,2,phase),"independent reference slice");
        if(!phase && !step){
            char before[65],after[65];HBR_CHECK(!hbm_tail(delta,before),"reference checkpoint identity");
            HBR_CHECK(!AsmRepair_reference_step_case(dir,chain,delta,30,3,1,2,phase) && !hbm_tail(delta,after) &&
                !strcmp(before,after),"retry preserves committed reference checkpoint");
            HBR_CHECK(AsmRepair_reference_step_case(dir,chain,delta,31,3,1,2,phase)!=0,"changed request rejected");
        }
        fp=fopen(chain,"ab");HBR_CHECK(fp,"append reference chain");fprintf(fp,"%s\n",delta);HBR_CHECK(!fclose(fp),"close reference chain");
        HBR_RESTORE();HBR_CHECK(reader.reads==0,"restore reads no chart geometry");
        for(size_t c=0;c<run.n_charts;c++)HBR_CHECK(!run.charts[c].xyz && !run.charts[c].uv && !run.charts[c].placed_uv &&
            !run.charts[c].faces,"restored global graph has no geometry arrays");
        HBR_CHECK(resume.h.sequence==slices && resume.h.phase==(uint64_t)phase && state.waves<=slices,"phase and wave bounds");
        if(state.batch_done)break;HBR_CHECK(step<29,"reference reduction converges");
    }
    HBR_CHECK(state.roots==serial->roots && state.merges==serial->merges && state.nodes==serial->nodes &&
        state.attempts==serial->attempts && !memcmp(state.owner,serial->owner,run.n_charts*sizeof *state.owner),
        "reference reducer preserves dense hierarchy and ownership");
    HBR_CHECK(slices<2 || !hbr_test_fast_restore(dir,chain,"merge slices"),"fast restore of the merge chain");
    HBR_CHECK(!hbr_test_chart_cache(&reader,run.n_charts),"cached arrays match verified source and remain isolated");
    for(size_t c=0;c<run.n_charts;c++){
        AsmChart current;HBR_CHECK(!ahb_read_current(scratch,&state,c,&current),"read current chart");
        HBR_CHECK(AsmChart_registered(&current)==AsmChart_registered(serial->run->charts+c),"same registered material");
        if(current.placed_uv)for(size_t v=0;v<2*current.nv;v++)HBR_CHECK(
            fabs(current.placed_uv[v]-serial->run->charts[c].placed_uv[v])<1e-8,"resumed reference placement matches dense result");
        Arena_free(scratch);
    }
    hbm_path(path,dir,"reference_export.asr");HBR_CHECK(!AsmRepair_reference_export_case(dir,chain,path),"stream reference checkpoint");
    AsmRun exported={0};AhbState dense={0};exported.arena=arena;
    HBR_CHECK(!AsmStore_read_run(path,&exported) && !ahb_init(&dense,&exported,arena) && ahb_load(&dense)==1 &&
        !ahb_test_certified(&dense,scratch),"export passes dense resume and full geometry certificate");
    HBR_CHECK(state.batch_done && resume.h.phase==(ASM_REPAIR_HIERARCHY_JOIN_PHASE?1u:0u) && hbm_chain_converged(&resume),
        "the reference chain finished its last phase");
    HBR_CHECK(!hbf_test(dir,chain,&dense,1),"bounded final selection and packing");
    HBR_CHECK(!hbi_test(dir,path),"legacy checkpoint import preserves certified geometry and hierarchy");
    HBR_CHECK(!hbm_test_flip(delta,-65),"damage reference manifest");
    Arena_free(arena);Arena_free(aux);memset(&run,0,sizeof run);memset(&reader,0,sizeof reader);
    HBR_CHECK(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent)!=0,"corrupt manifest rejected");
    HBR_CHECK(!hbm_test_flip(delta,-65),"repair reference manifest");
    fp=fopen(chain,"wb");HBR_CHECK(fp,"broken reference chain");fprintf(fp,"%s\n",delta);HBR_CHECK(!fclose(fp),"close broken chain");
    Arena_free(arena);Arena_free(aux);memset(&run,0,sizeof run);memset(&reader,0,sizeof reader);
    HBR_CHECK(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent)!=0,"missing reference predecessor rejected");

    /* Explicit deformation followed by rigid parents: preserve the patch
     * once, compose later poses, and do not write another vertex array. */
    fp=fopen(chain,"wb");HBR_CHECK(fp && !fclose(fp),"reset pose chain");HBR_RESTORE();
    AsmChart ch;HBR_CHECK(!ahb_read_current(scratch,&state,0,&ch) && ch.placed_uv,"pose fixture geometry");
    size_t nv=ch.nv;double *expected=ARENA_ALLOC(scratch,2*nv*sizeof(double));memcpy(expected,ch.placed_uv,2*nv*sizeof(double));
    AhbRefusal *refusal=ahb_refusal_add(&state,0,1);refusal->attempt=1;refusal->terminal=1;
    strcpy(refusal->reason,"reference_retry_control");state.attempts=state.stamp=1;
    for(int step=0;step<3;step++){
        if(step==1){
            for(size_t v=0;v<nv;v++){expected[2*v]+=.0125*(double)v;expected[2*v+1]-=.003*(double)v;}
            ahb_chart_replace(&state,0,expected);ahb_note(&state,0);
        }else{
            for(int k=0;k<20;k++){
                AhbMotion m={0};m.rigid=1;m.reflect=(k%3)==0;m.pose.cosine=cos(.037);m.pose.sine=sin(.037);
                m.pose.target[0]=.05;m.pose.target[1]=-.04;
                for(size_t v=0;v<nv;v++)ahb_move(&m,expected+2*v,expected+2*v);
                ahb_chart_move(&state,0,&m);ahb_note(&state,0);
            }
        }
        snprintf(name,sizeof name,"pose%03d.ahbr",step);hbm_path(delta,dir,name);
        resume.h.step_seconds=30;resume.h.step_plans=3;resume.h.step_waves=1;resume.h.step_workers=2;
        HBR_CHECK(!hbr_delta_write(delta,&state,&reader,&resume,parent),"write durable poses and patch");
        HBR_CHECK(!AsmRepair_reference_step_case(dir,chain,delta,30,3,1,2,0),"retry checkpoint with inherited refusals and correction patches");
        fp=fopen(chain,"ab");HBR_CHECK(fp,"append pose chain");fprintf(fp,"%s\n",delta);HBR_CHECK(!fclose(fp),"close pose chain");
        HBR_RESTORE();HBR_CHECK(reader.reads==0,"pose restore does not read geometry");
        HBR_CHECK(reader.last->bytes==8+65+65+sizeof(uint64_t)+(step==1?2*nv*sizeof(double):0),
            "rigid checkpoint contains no UV payload; correction contains exactly one chart");
        HBR_CHECK(reader.patch[0].sequence==(step?2u:0u),"later rigid checkpoint retains immutable correction reference");
        HBR_CHECK(!ahb_read_current(scratch,&state,0,&ch),"load composed correction");
        for(size_t v=0;v<2*nv;v++)HBR_CHECK(fabs(ch.placed_uv[v]-expected[v])<1e-10,"rigid pose and correction survive reload");
    }
    HBR_CHECK(!hbr_test_fast_restore(dir,chain,"rigid poses after a correction patch"),
        "fast restore keeps an older correction reference");
    /* Old correction files are checked on use, just like indexed base chart
     * records. Unused large geometry is deliberately not read during restore. */
    HbrFile *patch=hbr_file(&reader,2);HBR_CHECK(patch,"old patch reference");
    strcpy(path,patch->path);long offset=(long)reader.patch[0].offset;
    HBR_CHECK(!hbr_cache_init(&reader,8*1048576) && !ahb_read_current(scratch,&state,0,&ch),"warm source cache with corrected chart");
    HBR_CHECK(!hbm_test_flip(path,offset),"damage old correction payload");
    HBR_CHECK(ahb_read_current(scratch,&state,0,&ch)!=0 && reader.failed && reader.charts->hits,
        "corrupt correction rejected even when source geometry is cached");
    hbr_cache_dispose(&reader);
    HBR_CHECK(!hbm_test_flip(path,offset),"restore correction payload");
    hbm_path(path,dir,"leaf.references");HBR_CHECK(!hbm_test_flip(path,-65),"damage immutable certificate cache");
    Arena_free(arena);Arena_free(aux);memset(&run,0,sizeof run);memset(&reader,0,sizeof reader);
    HBR_CHECK(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent)!=0,"corrupt certificate cache rejected");
    HBR_CHECK(!hbm_test_flip(path,-65),"restore certificate cache");
    HBR_CHECK(!hbr_test_winding_cache(dir),"negative layer verdict survives cache serialization");rc=0;
done:
    hbr_cache_dispose(&reader);Arena_dispose(&scratch);Arena_dispose(&aux);Arena_dispose(&arena);
    fprintf(stderr,"  assembly reference geometry, durable poses, patches and corruption: %s\n",rc?"FAIL":"passed");return rc;
#undef HBR_RESTORE
#undef HBR_CHECK
}
