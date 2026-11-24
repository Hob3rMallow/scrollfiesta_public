static int hbs_single_output_selftest(void)
{
    uint8_t removed[4]={0};size_t labels[4]={3,3,3,3};AhbFix fix={0};
    fix.U.charts=4;fix.removed=removed;fix.label=labels;
    int bad=!hbs_single_output(&fix);
    removed[3]=1;bad|=hbs_single_output(&fix);removed[3]=0;
    labels[3]=4;bad|=hbs_single_output(&fix);labels[3]=3;
    /* All source charts are preserved and the largest output is bigger, but
     * a second component is still not a successful one-component close-up. */
    double before=100.0*100+60.0*60,after=150.0*150+10.0*10;
    labels[3]=4;bad|=!hbs_connectivity_gain(before,after) || hbs_single_output(&fix);
    labels[0]=labels[1]=labels[2]=labels[3]=SIZE_MAX;bad|=hbs_single_output(&fix);
    fix.U.charts=0;bad|=hbs_single_output(&fix);
    fprintf(stderr,"  close-up component contract: one complete output, no ejected charts or area-score fragments: %s\n",bad?"FAIL":"passed");
    return bad;
}

static int hbs_retained_selftest(void)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState s={0};int bad=1;
    ahb_test_chart(arena,&run,0,0,0,40000);ahb_test_chart(arena,&run,20,0,0,40000);
    ahb_test_chart(arena,&run,40,0,0,100);
    ahb_test_relation(&run,0,1,0,0,0,0);ahb_test_relation(&run,1,2,0,0,0,0);
    if(ahb_init(&s,&run,arena) || ahb_test_leaves(&s,scratch) ||
       ahb_attempt(&s,1,2,ves_clock_sec()+30,NULL)!=1)goto done;
    size_t b=s.owner[1],first=s.nodes;double moment=0;
    double old_moment=s.node[0].area*s.node[0].area+s.node[b].area*s.node[b].area;
    double *uv=ARENA_ALLOC(arena,2*run.charts[2].nv*sizeof *uv);
    memcpy(uv,run.charts[2].placed_uv,2*run.charts[2].nv*sizeof *uv);
    uint32_t flags=run.charts[2].flags;
    AhbWork work=ahb_work(arena,run.n_charts);AhbPlan p={0};p.x=0;p.y=b;
    ahb_survey(&s,&p,&work,ves_clock_sec()+30,1,0);
    if(p.status!=0){ahb_verdict_free(&p.verdict);goto done;}
    AhbUnion u={0};if(ahb_union(arena,&s,p.anchor,p.core,&u)){ahb_verdict_free(&p.verdict);goto done;}
    uint8_t removed[]={0,0,1};size_t label[]={0,0,SIZE_MAX},remnants=0;double *override[]={NULL,NULL,NULL};
    AhbFix proposed={0};proposed.U=u;
    proposed.removed=ARENA_CALLOC(arena,u.charts,1);proposed.label=ARENA_ALLOC(arena,u.charts*sizeof *proposed.label);
    for(size_t k=0;k<u.charts;k++){size_t c=u.chart[k];proposed.removed[k]=c==2;proposed.label[k]=c==2?SIZE_MAX:0;}
    double projected=hbs_proposed_moment(&s,&proposed,scratch);
    if(projected!=6400010000.0 || !hbs_connectivity_gain(old_moment,projected)){
        ahb_verdict_free(&p.verdict);goto done;
    }
    /* Two genuinely stacked charts may be retained in different outputs.
     * The same material in one output must still be refused, before publish. */
    s.winding=ahb_test_winding(arena,&run,0,2,0);
    AsmWindingChartSpan pre_spans[3]={{0}};
    if(hbs_proposed_layers(&s,&proposed,pre_spans,scratch)){
        ahb_verdict_free(&p.verdict);goto done;
    }
    for(size_t k=0;k<u.charts;k++){proposed.removed[k]=0;proposed.label[k]=0;}
    if(!hbs_proposed_layers(&s,&proposed,pre_spans,scratch)){
        ahb_verdict_free(&p.verdict);goto done;
    }
    for(size_t k=0;k<u.charts;k++){size_t c=u.chart[k];proposed.removed[k]=0;proposed.label[k]=c?1:0;}
    if(hbs_connectivity_gain(old_moment,hbs_proposed_moment(&s,&proposed,scratch)) ||
       hbs_connectivity_gain(old_moment,nextafter(old_moment,INFINITY))){
        ahb_verdict_free(&p.verdict);goto done;
    }
    size_t parent=ahb_publish(&s,scratch,&u,&p,override,removed,label,0,&remnants);
    ahb_verdict_free(&p.verdict);
    s.winding=ahb_test_winding(arena,&run,0,1,(float)(2*3.141592653589793));
    AsmWindingChartSpan spans[3]={{0}};
    if(parent==SIZE_MAX || s.roots!=2 || s.node[parent].charts!=2 || s.owner[2]==parent ||
       flags!=run.charts[2].flags || memcmp(uv,run.charts[2].placed_uv,2*run.charts[2].nv*sizeof *uv) ||
       hbs_outputs(&s,(size_t[]){0,1,2},3,spans,first,s.nodes,old_moment,&moment,scratch) ||
       moment!=6400010000.0)goto done;
    /* An omitted or duplicate chart, or a bad retained fragment, must fail. */
    if(!hbs_outputs(&s,(size_t[]){0,1},2,spans,first,s.nodes,old_moment,&moment,scratch) ||
       !hbs_outputs(&s,(size_t[]){0,0,2},3,spans,first,s.nodes,old_moment,&moment,scratch))goto done;
    for(size_t v=0;v<run.charts[2].nv;v++)run.charts[2].placed_uv[2*v]*=2;
    if(!hbs_outputs(&s,(size_t[]){0,1,2},3,spans,first,s.nodes,old_moment,&moment,scratch))goto done;
    bad=0;
done:
    fprintf(stderr,"  retained recovery partition: exact ownership, source preservation and every piece checked: %s\n",bad?"FAIL":"passed");
    Arena_dispose(&scratch);Arena_dispose(&arena);return bad;
}

static int hbs_source_pair_selftest(void)
{
    Arena_T arena=Arena_new();AsmRun run={0};AhbState state={0};
    AsmRelation rel[3]={0};size_t owner[]={10,10,20,20,30};
    run.n_charts=5;run.n_rels=3;run.rels=rel;state.run=&run;state.owner=owner;
    rel[0].a=0;rel[0].b=2;rel[0].corr_count=1;rel[0].seam_len=1;
    rel[1].a=1;rel[1].b=3;rel[1].corr_count=1;rel[1].seam_len=100;
    rel[2].a=1;rel[2].b=4;rel[2].corr_count=1;rel[2].seam_len=500;
    HbsPair input={10,20,0,2,0,0},*edges=NULL;size_t count=0;
    int bad=hbs_source_pairs(arena,&state,&input,1,&edges,&count) || count!=2;
    if(!bad){
        /* Both saved heads are now separate crumbs, while the real seam is
         * still between the two substantial output pieces. */
        owner[0]=31;owner[2]=32;owner[1]=40;owner[3]=50;
        bad=edges[0].source_a!=1 || edges[0].source_b!=3 || owner[edges[0].source_a]!=40 ||
            owner[edges[0].source_b]!=50 || owner[edges[1].source_a]!=31 || owner[edges[1].source_b]!=32;
        HbsTried tried[8]={{0}};
        bad|=hbs_seen_pair(tried,8,40,50) || !hbs_seen_pair(tried,8,50,40) ||
             hbs_seen_pair(tried,8,40,51) || !hbs_seen_pair(tried,8,40,51);
    }
    Arena_dispose(&arena);
    fprintf(stderr,"  recovery source interfaces survive retired heads and preserve every seam: %s\n",bad?"FAIL":"passed");
    return bad;
}

#include "asm_repair_reference_hypothesis_test.inc"

static int hbs_selftest(void)
{
    int bad=0;
    for(int mode=0;mode<3;mode++){
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState s={0};
        ahb_test_chart(arena,&run,0,0,0,400);ahb_test_chart(arena,&run,20,0,0,400);
        ahb_test_relation(&run,0,1,0,0,0,0);
        int fail=ahb_init(&s,&run,arena) || ahb_test_leaves(&s,scratch);
        if(!fail){
            s.winding=ahb_test_winding(arena,&run,0,1,mode==1?0:(float)(2*3.141592653589793));
            if(mode==2)for(size_t v=0;v<run.charts[1].nv;v++)run.charts[1].placed_uv[2*v]*=2;
            double *before=ARENA_ALLOC(arena,2*run.charts[1].nv*sizeof *before);
            memcpy(before,run.charts[1].placed_uv,2*run.charts[1].nv*sizeof *before);
            AsmWindingChartSpan spans[2]={{0}};HbsRow row={0};size_t attempts=s.attempts;
            int rc=hbs_try(&s,0,1,spans,&row);
            if(mode==0)fail=rc!=1 || !row.accepted || s.roots!=1 || hbs_check(&s,(size_t[]){0,1},2,spans,scratch);
            else fail=rc!=0 || row.accepted || s.roots!=2 || s.attempts!=attempts ||
                memcmp(before,run.charts[1].placed_uv,2*run.charts[1].nv*sizeof *before);
#ifdef VES_ASSEMBLY_SLIM_ONLY
            if(!fail && mode==1)for(int correction=7;correction<=8 && !fail;correction++){
                rc=hbs_attempt(&s,0,1,spans,correction,15,1,&row);
                fail=rc!=0 || row.accepted || s.roots!=2 || s.attempts!=attempts ||
                    memcmp(before,run.charts[1].placed_uv,2*run.charts[1].nv*sizeof *before);
            }
#endif
        }
        bad+=fail;Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    fprintf(stderr,"  rigid barrier transaction: full geometry, real layer refusal and metric rejection preserve inputs: %s\n",bad?"FAIL":"passed");return bad+hbs_single_output_selftest()+hbs_retained_selftest()+hbs_source_pair_selftest()+hbs_hypothesis_selftest();
}

#ifdef VES_ASSEMBLY_SLIM_ONLY
static int hbs_test_source(Arena_T arena,AsmRun *run,const char *dir)
{
    size_t nv=0,nf=0;char path[2048];
    for(size_t c=0;c<run->n_charts;c++){nv+=run->charts[c].nv;nf+=run->charts[c].nf;}
    float *xyz=ARENA_ALLOC(arena,3*nv*sizeof *xyz);int32_t *faces=ARENA_ALLOC(arena,3*nf*sizeof *faces);
    size_t vo=0,fo=0;
    for(size_t c=0;c<run->n_charts;c++){
        AsmChart *ch=run->charts+c;ch->cube=2;
        memcpy(xyz+3*vo,ch->xyz,3*ch->nv*sizeof *xyz);
        for(size_t v=0;v<ch->nv;v++)ch->vid[v]=(int32_t)(vo+v);
        for(size_t k=0;k<3*ch->nf;k++)faces[3*fo+k]=ch->faces[k]+(int32_t)vo;
        vo+=ch->nv;fo+=ch->nf;
    }
    if(hbm_path(path,dir,"slim_original_cube.vmesh"))return -1;
    ves_ensure_parent_dir(path);if(MeshBin_write(path,xyz,nv,faces,nf,NULL))return -1;
    run->n_cubes=3;run->pile=ARENA_CALLOC(arena,3,sizeof *run->pile);
    strcpy(run->pile[0].path,"unselected_source_must_not_be_opened.vmesh");
    if(strlen(path)>=sizeof run->pile[2].path)return -1;strcpy(run->pile[2].path,path);
    AsmRelation optional=run->rels[0];optional.flags|=ASM_REL_CONTACT;optional.continuity=0;
    AsmRun_push_rel(run,&optional);return 0;
}

static int hbs_before_selftest(const char *dir)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState s={0};int bad=1;
    char source[2048],before_dir[2048],after_dir[2048],before_path[2048],after_path[2048],report[2048];size_t tag=SIZE_MAX;
    if(hbm_path(source,dir,"before_export_control") || hbm_path(before_dir,source,"before") ||
       hbm_path(after_dir,source,"after") || hbm_path(report,source,"preservation.json"))goto done;
    ahb_test_chart(arena,&run,0,0,0,400);ahb_test_chart(arena,&run,20,0,0,400);ahb_test_relation(&run,0,1,0,0,0,0);
    if(hbs_test_source(arena,&run,source) || ahb_init(&s,&run,arena) || ahb_test_leaves(&s,scratch))goto done;
    size_t nodes=s.nodes,roots=s.roots;size_t owner[]={s.owner[0],s.owner[1]},next[]={s.next[0],s.next[1]};
    double original[2];AsmChart_point(run.charts+1,0,original);
    if(hbs_export_inputs(&s,0,1,before_dir,&tag) || s.nodes!=nodes || s.roots!=roots ||
       memcmp(owner,s.owner,sizeof owner) || memcmp(next,s.next,sizeof next) ||
       !hbs_export_inputs(&s,0,0,before_dir,&tag) ||
       snprintf(before_path,sizeof before_path,"%s/root_%zu/case.asr",before_dir,tag)>=(int)sizeof before_path)goto done;
    for(size_t v=0;v<run.charts[1].nv;v++)run.charts[1].placed_uv[2*v]+=1;
    AsmRun saved={0};saved.arena=arena;double observed[2];
    if(AsmStore_read_run(before_path,&saved) || saved.n_charts!=2)goto done;
    AsmChart_point(saved.charts+1,0,observed);if(memcmp(observed,original,sizeof original))goto done;
    if(hbs_export_inputs(&s,0,1,after_dir,&tag) ||
       snprintf(after_path,sizeof after_path,"%s/root_%zu/case.asr",after_dir,tag)>=(int)sizeof after_path ||
       AsmRepair_preservation(before_path,after_path,report))goto done;
    bad=0;
done:
    fprintf(stderr,"  original input export: immutable before UV, unchanged ownership and independent preservation: %s\n",bad?"FAIL":"passed");
    Arena_dispose(&scratch);Arena_dispose(&arena);return bad;
}

static int hbs_slim_selftest(const char *dir)
{
    int bad=0;
    for(int variant=0;variant<2;variant++)for(int mode=0;mode<3;mode++){
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState s={0};
        ahb_test_chart(arena,&run,0,0,0,400);ahb_test_chart(arena,&run,20,0,0,400);
        ahb_test_relation(&run,0,1,0,0,0,0);apr_test_scale(&run,32);
        for(size_t v=0;v<run.charts[1].nv;v++)run.charts[1].uv[2*v+1]*=1.08f;
        int fail=ahb_init(&s,&run,arena) || ahb_test_leaves(&s,scratch);
        if(!fail){
            s.winding=ahb_test_winding(arena,&run,0,1,mode==1?0:(float)(2*3.141592653589793));
            double *before=ARENA_ALLOC(arena,2*run.charts[1].nv*sizeof *before);
            memcpy(before,run.charts[1].placed_uv,2*run.charts[1].nv*sizeof *before);
            AsmWindingChartSpan spans[2]={{0}};HbsRow row={0};size_t attempts=s.attempts;
            int rc=hbs_attempt(&s,0,1,spans,variant?9:2,mode==2?-1:15,1,&row);
            if(mode==0){
                fail=rc!=1 || !row.accepted || !row.levels || s.roots!=1 || row.removed ||
                    row.output_end-row.output_first!=1 || row.parent_area<=fmax(row.area_a,row.area_b) ||
                    hbs_check(&s,(size_t[]){0,1},2,spans,scratch);
                char path[2048];
                if(!fail && (hbs_test_source(arena,&run,dir) ||
                             snprintf(path,sizeof path,"%s/slim_recovery_export%s",dir,variant?"_single":"")>=(int)sizeof path ||
                             hbs_export(&s,row.parent,path)))fail=1;
                if(!fail){
                    char saved_path[2048];AsmRun saved={0};saved.arena=arena;
                    if(snprintf(saved_path,sizeof saved_path,"%s/root_%zu/case.asr",path,row.parent)>=(int)sizeof saved_path ||
                       AsmStore_read_run(saved_path,&saved) || saved.n_cubes!=1 || saved.n_rels!=2 ||
                       saved.n_corr!=2*run.n_corr || saved.charts[0].cube || saved.charts[1].cube ||
                       strcmp(saved.pile[0].path,run.pile[2].path))fail=1;
                }
            }else fail=rc!=0 || row.accepted || s.roots!=2 || s.attempts!=attempts ||
                memcmp(before,run.charts[1].placed_uv,2*run.charts[1].nv*sizeof *before);
        }
        bad+=fail;Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    fprintf(stderr,"  SLIM barrier recovery: complete join, exact export, real layer refusal and deadline preserve inputs: %s\n",bad?"FAIL":"passed");return bad+hbs_before_selftest(dir);
}
#endif

static int hbs_replay_selftest(const char *dir,size_t root)
{
    char chain[2048],roots[2048],report[2048];FILE *fp;
    if(hbm_path(chain,dir,"normal-check-chain.txt") || hbm_path(roots,dir,"normal-check-roots.csv") ||
       hbm_path(report,dir,"normal-check.json"))return -1;
    fp=fopen(chain,"wb");if(!fp || fclose(fp))return -1;
    fp=fopen(roots,"wb");if(!fp)return -1;
    int okay=fprintf(fp,"root\n%zu\n",root)>0;if(fclose(fp))okay=0;
    if(!okay || AsmRepair_reference_normal_check_case(dir,chain,roots,report))return -1;
    /* A completed independent check must never be silently overwritten. */
    if(!AsmRepair_reference_normal_check_case(dir,chain,roots,report))return -1;
    if(hbm_path(report,dir,"connection-review") || AsmRepair_reference_connections_case(dir,chain,report))return -1;
    if(!AsmRepair_reference_connections_case(dir,chain,report))return -1;
    fprintf(stderr,"  complete connection review: saved ownership, all relations and immutable report: passed\n");
    if(hbm_path(report,dir,"gate-review") || AsmRepair_reference_gate_review_case(dir,chain,report))return -1;
    if(!AsmRepair_reference_gate_review_case(dir,chain,report))return -1;
    fprintf(stderr,"  seam rotation reference diagnostic: immutable report and unchanged raw measurements: passed\n");
    if(hbg_policy_selftest() || hbm_path(report,dir,"raw-regate") ||
       AsmRepair_reference_regate_case(dir,chain,report))return -1;
    if(!AsmRepair_reference_regate_case(dir,chain,report))return -1;
    if(hbm_path(report,dir,"raw-regate-selected") ||
       AsmRepair_reference_regate_roots_case(dir,chain,roots,report))return -1;
    if(!AsmRepair_reference_regate_roots_case(dir,chain,roots,report))return -1;
    fprintf(stderr,"  raw seam regate: immutable checkpoint, unchanged geometry and protected vetoes: passed\n");
    fprintf(stderr,"  source-normal replay: saved ownership, source geometry and immutable report: passed\n");return 0;
}
