typedef struct AhbSlowRead { const AsmRun *run; int delay_ms; size_t reads; } AhbSlowRead;
static int ahb_slow_read(void *context,size_t c,Arena_T arena,AsmChart *out)
{
    AhbSlowRead *read=context;(void)arena;
    if(c>=read->run->n_charts)return -1;
    if(!read->reads++ && read->delay_ms)ves_sleep_ms(read->delay_ms);
    *out=read->run->charts[c];return 0;
}

/* Identical original geometry, with one read delayed beyond the scheduler
 * slice. Once admitted, the same numerical work must produce identical UVs. */
static int ahb_work_budget_selftest(void)
{
    Arena_T saved=Arena_new();double *expected=NULL;size_t expected_count=0;int failures=0;
    for(int slow=0;slow<2;slow++){
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState s={0};
        ahb_test_chart(arena,&run,0,0,0,400);ahb_test_chart(arena,&run,20,0,0,400);
        ahb_test_relation(&run,0,1,0,0,0,0);apr_test_scale(&run,32);
        for(size_t v=0;v<run.charts[1].nv;v++)run.charts[1].uv[2*v+1]*=1.08f;
        int bad=ahb_init(&s,&run,arena) || ahb_test_leaves(&s,scratch);
        if(!bad){
            s.no_eject=1;s.budget_level=1;
            s.reflatten_mode=0;   /* (2026-11-02) this tests the restoration itself; the hybrid re-flatten (on by default) would certify first */
            AhbSlowRead reader={&run,slow?200:0,0};uint8_t present[]={1,1};
            s.geometry_reader=ahb_slow_read;s.geometry_context=&reader;s.has_uv=s.has_placed=present;
            AhbWork work=ahb_work(arena,run.n_charts);AhbPlan p={0};p.x=0;p.y=1;
            double deadline=slow?ves_clock_sec()+.1:DBL_MAX;
            ahb_survey(&s,&p,&work,deadline,1,0);p.origin=p.anchor;
            AhbFix fix={0};ahb_fix_compute(&s,&p,&work,deadline,1,&fix);
            AhbPublish pub=ahb_publish_scratch(arena,run.n_charts);
            bad=p.status!=1 || !reader.reads || !s.work_budget || !fix.computed || fix.out.limited ||
                !ahb_fix_accepted(&s,&p,&fix) || ahb_commit(&s,&p,&fix,&pub,0,NULL)!=1 || s.roots!=1;
            size_t count=0;for(size_t c=0;c<run.n_charts;c++)count+=2*run.charts[c].nv;
            if(!slow){expected_count=count;expected=ARENA_ALLOC(saved,count*sizeof *expected);}
            if(count!=expected_count)bad=1;
            if(!bad){
                size_t at=0;
                for(size_t c=0;c<run.n_charts;c++){
                    size_t n=2*run.charts[c].nv;
                    if(slow)bad|=memcmp(expected+at,run.charts[c].placed_uv,n*sizeof *expected)!=0;
                    else memcpy(expected+at,run.charts[c].placed_uv,n*sizeof *expected);
                    at+=n;
                }
            }
            ahb_fix_free(&fix);ahb_verdict_free(&p.verdict);Arena_dispose(&pub.scratch);
        }
        failures+=bad;Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    Arena_dispose(&saved);
    fprintf(stderr,"  complete join work budget: delayed source read preserves identical geometry: %s\n",failures?"FAIL":"passed");
    return failures;
}

/* Base-level failures stay retryable, then the converged frontier reaches
 * restoration. Source conflicts and expired campaigns still stop it. */
static int ahb_restore_selftest(void)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;
    AhbState s={0};int failures=0;
    if(ahb_restore_deadline(&s,100,10000)!=100+ASM_REPAIR_HIERARCHY_RESTORE_SECONDS)failures++;
    s.restoration_seconds=900;
    if(ahb_restore_deadline(&s,100,10000)!=1000 ||
       ahb_restore_deadline(&s,100,400)!=400 || ahb_restore_deadline(&s,100,99)!=99)failures++;
    s.restoration_seconds=5;
    if(ahb_restore_deadline(&s,100,10000)!=105)failures++;
    s.restoration_seconds=0;
    ahb_test_chart(arena,&run,0,0,0,400);ahb_test_chart(arena,&run,20,0,0,400);
    ahb_test_relation(&run,0,1,0,0,0,0);apr_test_scale(&run,32);
    for(size_t v=0;v<run.charts[1].nv;v++)run.charts[1].uv[2*v+1]*=1.08f;
    if(ahb_init(&s,&run,arena) || ahb_test_leaves(&s,scratch)){failures++;goto done;}
    s.no_eject=1;ahb_test_tune(&s,0);
    s.reflatten_mode=0;   /* (2026-11-02) this tests the restoration itself; the hybrid re-flatten (on by default) would certify first */
    AhbWork work=ahb_work(arena,run.n_charts);AhbPlan p={0};p.x=0;p.y=1;
    ahb_survey(&s,&p,&work,ves_clock_sec()+10,1,0);p.origin=p.anchor;
    if(p.status!=1 || !p.verdict.complete || !p.verdict.edges){failures++;ahb_verdict_free(&p.verdict);goto done;}
    AhbFix fix={0};ahb_fix_compute(&s,&p,&work,ves_clock_sec()+10,1,&fix);
    AhbPublish pub=ahb_publish_scratch(arena,run.n_charts);
    if(!fix.computed || fix.out.levels || !fix.out.limited || !ahb_conflicts(&fix.out.best) ||
       ahb_fix_accepted(&s,&p,&fix) || ahb_commit(&s,&p,&fix,&pub,0,NULL)!=0 ||
       ahb_test_roots(&s)!=2 || !ahb_skip(&s,p.x,p.y) || !ahb_no_news(&s,p.anchor,p.core))failures++;
    ahb_fix_free(&fix);
    s.no_escalate=1;if(ahb_escalate(&s) || s.budget_level)failures++;
    s.no_escalate=0;
    if(!ahb_escalate(&s) || s.budget_level!=1 || ahb_skip(&s,p.x,p.y) ||
       ahb_no_news(&s,p.anchor,p.core))failures++;
    ahb_fix_compute(&s,&p,&work,ves_clock_sec()+10,1,&fix);
    if(!fix.computed || fix.out.levels!=1 || ahb_conflicts(&fix.out.best) ||
       fix.out.best.removed_area || !ahb_fix_accepted(&s,&p,&fix))failures++;
    for(size_t c=0;c<run.n_charts;c++)if(work.local[c]!=SIZE_MAX)failures++;
    AhbFix recovered=fix;memset(&fix,0,sizeof fix);
    /* Use the same real failed survey to check that neither source conflict
     * nor rigid-only requests can route around its original refusal. */
    p.fused=1;ahb_fix_compute(&s,&p,&work,ves_clock_sec()+10,1,&fix);
    if(!fix.computed || fix.out.levels || !ahb_conflicts(&fix.out.best))failures++;
    ahb_fix_free(&fix);p.fused=0;p.rigid_only=1;
    ahb_fix_compute(&s,&p,&work,ves_clock_sec()+10,1,&fix);
    if(!fix.computed || fix.out.levels || !ahb_conflicts(&fix.out.best))failures++;
    ahb_fix_free(&fix);p.rigid_only=0;
    ahb_fix_compute(&s,&p,&work,ves_clock_sec()-1,1,&fix);
    if(fix.computed || fix.out.levels)failures++;
    ahb_fix_free(&fix);
    if(recovered.computed && !ahb_conflicts(&recovered.out.best)){
        AhbOutcome outcome={0};
        if(ahb_fix_publish(&s,&pub,&p,&recovered,&outcome) || !outcome.accepted ||
           ahb_test_roots(&s)!=1 || ahb_test_certified(&s,scratch))failures++;
    }
    Arena_dispose(&pub.scratch);
    ahb_fix_free(&recovered);ahb_verdict_free(&p.verdict);
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);
    fprintf(stderr,"  bottom-up deferred complete join restoration, source refusal and shared deadline: %s (%d failures)\n",
        failures?"FAIL":"ok",failures);
    return failures+ahb_work_budget_selftest();
}
