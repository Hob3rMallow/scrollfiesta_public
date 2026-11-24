/* (2026-11-02, bottom-up speed lane) The measured-pace end of a join restoration's closure ladder
 * (ars_progress_record, ASM_RESTORATION_PROGRESS_*). The sequences are seam violations traced by
 * VESUVIUS_RESTORE_TRACE: three PHerc0358 C4 escalation restorations -- a hopeless 49-chart one (298 vox at 0.2-2%
 * per step, partial after 389 s), one that closes 14 vox and qualified, a 1,070-vox one that ended partial at
 * 37.6 vox -- and a PHerc1203 core-crop one that crawled for two steps (94.6 -> 85.5 vox), then closed and qualified.
 * The rule must never end a qualifying ladder, must end the hopeless one at its sixth accepted step (the first it
 * judges), and must not judge the last iteration of a ladder. */
static int ars_progress_run(const double *violation,size_t n,int budget,int *stopped_at)
{
    AsmRepairStats stats={0};AprSolver s;memset(&s,0,sizeof s);s.stats=&stats;AsmRepair_defaults(&s.opts);
    s.opts.restore_progress=1;s.opts.restore_progress_window=ASM_RESTORATION_PROGRESS_WINDOW;
    s.opts.restore_progress_min_steps=ASM_RESTORATION_PROGRESS_MIN_STEPS;s.opts.restore_progress_vox=ASM_RESTORATION_PROGRESS_VOX;
    s.restore_levels=3;*stopped_at=-1;
    for(size_t k=1;k<n;k++){
        int step=(int)(k-1);s.restore_level=step/budget;
        if(ars_progress_record(&s,violation[k-1],violation[k],step%budget,budget)){*stopped_at=(int)k;break;}
    }
    return 0;
}

static int ars_progress_control(void)
{
    int fails=0,at=-1;
    const double hopeless[]={298.360137,297.425541,296.053492,294.801548,290.832383,284.767317,283.524204,277.563696,
                             269.598217};
    const double closes[]={14.1611176,13.2170365,11.4836809,9.37277605,5.67873407,3.77265561,2.68854715,2.24365487,
                           1.85041824,0.692622697,0,0,0};
    const double slow[]={1069.59277,1001.05509,695.337339,494.446101,473.227714,451.265634,446.85388,445.972479,
                         436.82352,427.015789};
    /* PHerc1203 core crop: slow first steps, then it closed and qualified (a137336_c143415): never judged hopeless */
    const double late[]={94.6178085,91.5547411,85.523716,76.5023571,75.3904838,62.3720078,35.1474841,14.1273067,
                         11.6887128,11.4600326,9.30165722,3.56457713,1.91041346,0.16601358,0.0998972732,0.0665393035,
                         0.0199888198,0};
    ars_progress_run(hopeless,sizeof hopeless/sizeof *hopeless,12,&at);fails+=at!=6;
    int hopeless_at=at;
    ars_progress_run(closes,sizeof closes/sizeof *closes,12,&at);fails+=at!=-1;
    int closes_at=at;
    ars_progress_run(slow,sizeof slow/sizeof *slow,12,&at);fails+=at!=8;
    int slow_at=at;
    ars_progress_run(late,sizeof late/sizeof *late,12,&at);fails+=at!=-1;
    int late_at=at;
    /* The ladder's last iteration is never judged: a one-level ladder of two iterations at a hopeless pace. */
    {
        AsmRepairStats stats={0};AprSolver s;memset(&s,0,sizeof s);s.stats=&stats;AsmRepair_defaults(&s.opts);
        s.opts.restore_progress=1;s.opts.restore_progress_window=4;s.opts.restore_progress_min_steps=1;s.opts.restore_progress_vox=8;
        s.restore_levels=1;s.restore_level=0;
        fails+=ars_progress_record(&s,300,299,0,2)!=1;   /* one iteration left: 299*(299/300)^1 > 8 */
        fails+=ars_progress_record(&s,299,298,1,2)!=0;   /* the last iteration */
    }
    /* A closed violation is never judged. */
    {
        AsmRepairStats stats={0};AprSolver s;memset(&s,0,sizeof s);s.stats=&stats;AsmRepair_defaults(&s.opts);
        s.opts.restore_progress=1;s.opts.restore_progress_window=4;s.opts.restore_progress_min_steps=1;s.opts.restore_progress_vox=8;
        s.restore_levels=3;s.restore_level=0;
        fails+=ars_progress_record(&s,30,0,0,12)!=0;
    }
    fprintf(stderr,"  restoration measured-pace end (hopeless at step %d, closing never %d, slow at step %d, late closer never %d): %s (%d failures)\n",
        hopeless_at,closes_at,slow_at,late_at,fails?"FAIL":"ok",fails);
    /* (2026-11-02) the deterministic work allowance (VES_ASSEMBLY_WORK_ALLOWANCE): a solve with a work limit is
     * expired exactly when its counter reaches the limit; no limit or no counter never expires on work. */
    {
        AsmRepairOpts o;AsmRepair_defaults(&o);o.work_budget=1;double used=0;int work_fails=0;
        work_fails+=apr_expired(&o);                                   /* no limit, no counter */
        o.work_limit=100;work_fails+=apr_expired(&o);                  /* a limit without a counter */
        o.work_used=&used;used=99.5;work_fails+=apr_expired(&o);       /* under the limit */
        used=100;work_fails+=!apr_expired(&o);                         /* at the limit */
        o.work_limit=0;used=1e300;work_fails+=apr_expired(&o);         /* counter, no limit */
        fprintf(stderr,"  deterministic work allowance (expiry at the limit only): %s (%d failures)\n",work_fails?"FAIL":"ok",work_fails);
        fails+=work_fails;
    }
    /* (2026-11-05) a step-work-capped closure QP ends the ladder (ars_work_cap_ends, ASM_RESTORATION_WORK_CAP_STOP): only
     * with the option, only on the closure (the stretch keeps its OSQP fallback), only for an unsolved QP whose reason
     * is the work/time stop while the solve's own deadline has not passed; every other refusal reason keeps the fallback. */
    {
        AsmRepairStats stats={0};AprSolver s;memset(&s,0,sizeof s);s.stats=&stats;AsmRepair_defaults(&s.opts);int cap_fails=0;
        cap_fails+=s.opts.restore_work_stop!=0;                                     /* off for every caller that does not set it */
        cap_fails+=ars_work_cap_ends(&s,0,0,ASQP_REASON_TIME);
        s.opts.restore_work_stop=1;
        cap_fails+=!ars_work_cap_ends(&s,0,0,ASQP_REASON_TIME);                     /* the capped closure QP ends the ladder */
        cap_fails+=ars_work_cap_ends(&s,1,0,ASQP_REASON_TIME);                      /* the stretch */
        cap_fails+=ars_work_cap_ends(&s,0,1,ASQP_REASON_TIME);                      /* a solved QP */
        const int other[]={ASQP_REASON_OK,ASQP_REASON_INPUT,ASQP_REASON_MEMORY,ASQP_REASON_FACTOR,ASQP_REASON_SOLVE,
                           ASQP_REASON_INFEASIBLE,ASQP_REASON_STEPS,ASQP_REASON_CAP,ASQP_REASON_DENSE,ASQP_REASON_ILLPOSED};
        for(size_t k=0;k<sizeof other/sizeof *other;k++)cap_fails+=ars_work_cap_ends(&s,0,0,other[k]);
        s.opts.deadline=ves_clock_sec()-1;cap_fails+=ars_work_cap_ends(&s,0,0,ASQP_REASON_TIME);   /* its wall deadline passed */
        s.opts.work_budget=1;cap_fails+=!ars_work_cap_ends(&s,0,0,ASQP_REASON_TIME);              /* no wall deadline under a work budget */
        double used=10;s.opts.work_limit=10;s.opts.work_used=&used;cap_fails+=ars_work_cap_ends(&s,0,0,ASQP_REASON_TIME); /* allowance spent */
        const char *e=getenv("VES_ASSEMBLY_RESTORE_WORK_STOP");
        cap_fails+=ars_work_stop_setting()!=(e && *e?*e!='0':ASM_RESTORATION_WORK_CAP_STOP);
        cap_fails+=ASM_RESTORATION_WORK_CAP_STOP!=1;
        { AsmRepairOpts o;memset(&o,0,sizeof o);ahb_restore_progress(&o);cap_fails+=o.restore_work_stop!=ars_work_stop_setting(); }
        fprintf(stderr,"  restoration step-work-capped closure QP ends the ladder: %s (%d failures)\n",cap_fails?"FAIL":"ok",cap_fails);
        fails+=cap_fails;
    }
    return fails;
}
