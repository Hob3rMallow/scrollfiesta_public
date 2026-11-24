/* Explicit, bounded neighborhood admission. A successful attempt changes
 * the incumbent, so its old spatial index is never reused afterward. */
static int ajf_resume_guess(const AsmRun *run,size_t target,const uint8_t *moving,
                            const AsmRepairOpts *policy,ApaContinuation *guess)
{
    if(!run->repair_resume_size || target>=run->n_charts || AsmChart_registered(run->charts+target))return 0;
    Arena_T arena=Arena_new();size_t nc=run->n_charts;ArrStats stats={0};
    ApaContinuation *states=ARENA_CALLOC(arena,nc,sizeof *states);
    uint8_t **pending=ARENA_CALLOC(arena,nc,sizeof *pending),**dependencies=ARENA_CALLOC(arena,nc,sizeof *dependencies);
    size_t *rounds=ARENA_CALLOC(arena,nc,sizeof *rounds);double *forecast=ARENA_CALLOC(arena,nc,sizeof *forecast);
    int okay=!arr_resume_read(run,policy,arena,states,pending,dependencies,rounds,forecast,&stats) && states[target].arena;
    fprintf(stderr,"[joint resume] target %zu: %zu loaded, %zu stale, %zu invalid, target available %d\n",
        target,stats.resume_loaded,stats.resume_stale,stats.resume_invalid,okay);
    /* The diagnostic's requested moving set remains authoritative. A saved
     * guess cannot silently unfreeze an additional chart. The normal decoder
     * has already checked source, parity, witnesses and all fixed context. */
    if(okay)for(size_t c=0;c<nc;c++)if(states[target].uv[c] && c!=target && !moving[c])okay=0;
    if(okay){*guess=states[target];memset(states+target,0,sizeof *states);}
    for(size_t c=0;c<nc;c++)apa_continuation_clear(states+c);
    Arena_dispose(&arena);return okay;
}

static int ajf_run(const char *input,const char *dir,int chart,const char *moving_charts,double seconds,int iterations,int method,
                   AsmRun *shared,double shared_deadline,int sources)
{
    if((!input && !shared) || !dir || !moving_charts || chart<0 || !(seconds>0) || !isfinite(seconds) || iterations<0 || iterations>256 || method<0 || method>3)return -1;
    double started=ves_clock_sec();Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
    FILE *trace=NULL,*summary=NULL;int rc=-1,resumed=0;char path[2048];ApaContinuation guess={0};
    if(shared)run=*shared;else if(AsmStore_read_run(input,&run))goto done;
    if(!run.continuity_ready || (size_t)chart>=run.n_charts || AsmChart_registered(run.charts+chart))goto done;
    size_t nc=run.n_charts,count=0;uint8_t *moving=ARENA_CALLOC(arena,nc,1),*core=ARENA_CALLOC(arena,nc,1);core[chart]=1;
    if(strcmp(moving_charts,"none")){
        const char *at=moving_charts;
        for(;;){
            char *end=NULL;long c=strtol(at,&end,10);
            if(end==at || c<0 || (size_t)c>=nc || c==chart || moving[c] || !AsmChart_registered(run.charts+c))goto done;
            /* Original-face and coordinate caps bound the moving work.
             * A chart-count cap can strand a small but wider neighborhood. */
            moving[c]=1;count++;if(!*end)break;if(*end!=',')goto done;at=end+1;
        }
    }
    for(size_t i=0;i<run.n_rels;i++)if(run.rels[i].a<0 || run.rels[i].b<0 || (size_t)run.rels[i].a>=nc || (size_t)run.rels[i].b>=nc)goto done;
    AsmChart *original=ARENA_ALLOC(arena,nc*sizeof *original);memcpy(original,run.charts,nc*sizeof *original);
    AsmRelation *relations=ARENA_ALLOC(arena,run.n_rels*sizeof *relations);memcpy(relations,run.rels,run.n_rels*sizeof *relations);
    AsmField_threads(24);AsmField *incumbent=AsmField_new(arena,&run);
    if(!incumbent || AsmContacts_refit(incumbent->contacts,incumbent->uv))goto done;
    ApaBox *boxes=ARENA_ALLOC(arena,nc*sizeof *boxes);apa_chart_boxes(&run,boxes);
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.compact=1;opts.threads=24;
    opts.iterations=opts.clearance_iterations=iterations;opts.clearance_method=method;opts.closure_iterations=0;
    opts.admission_rounds=1;opts.admission_moving=count?moving:NULL;opts.admission_incident_sources=sources;
    /* A prior UV-only guess did not retain this proposed source selection. */
    resumed=sources?0:ajf_resume_guess(&run,(size_t)chart,moving,&opts,&guess);
    if(resumed)opts.admission_continuation=&guess;
    opts.regional=opts.source_trials=0;double work_start=ves_clock_sec();opts.deadline=work_start+seconds;
    if(shared_deadline>0)opts.deadline=fmin(opts.deadline,shared_deadline);
    ves_mkdir(dir);snprintf(path,sizeof path,"%s/joint_trace.jsonl",dir);trace=fopen(path,"wb");if(!trace)goto done;
    size_t choice=apa_next_frontier_anchor(&run,core,SIZE_MAX),attempts=0;int accepted=0,export_failed=0;
    size_t anchors=0;const char *reason="not_attempted";AsmRepairStats stats={0};ApaReport report={0};
    do{
        char endpoint[2048];snprintf(endpoint,sizeof endpoint,"%s/attempt_%zu",dir,attempts);opts.admission_trace_dir=endpoint;
        long long relation=choice==SIZE_MAX?-1LL:(long long)choice;
        fprintf(trace,"{\"phase\":\"begin\",\"chart\":%d,\"anchor_relation\":%lld,\"moving_neighbors\":%zu}\n",chart,relation,count);
        accepted=apa_attempt_anchor(&run,&opts,core,&anchors,&stats,&reason,trace,boxes,incumbent,NULL,&report,4,choice);attempts++;
        export_failed|=report.endpoint_export_failed;
        fprintf(trace,"{\"phase\":\"result\",\"chart\":%d,\"accepted\":%s,\"reason\":\"%s\",\"seconds\":%.17g}\n",chart,accepted?"true":"false",reason,report.sec);
        if(fflush(trace))goto done;
        if(accepted || choice==SIZE_MAX)break;choice=apa_next_frontier_anchor(&run,core,choice);
    }while(choice!=SIZE_MAX && !apr_expired(&opts));
    double work_seconds=ves_clock_sec()-work_start;int expired=apr_expired(&opts);
    if(fclose(trace)){trace=NULL;goto done;}trace=NULL;
    int unchanged=!memcmp(original,run.charts,nc*sizeof *original) && !memcmp(relations,run.rels,run.n_rels*sizeof *relations);
    if(!accepted && !unchanged)goto done;
    AsmAuditStats audit={0};
    if(accepted && !shared){
        snprintf(path,sizeof path,"%s/proposal.asr",dir);if(AsmStore_write_run(path,&run) || AsmAudit_checkpoint(&run,dir,&audit))goto done;
        AsmChart *display=ARENA_ALLOC(arena,nc*sizeof *display);memcpy(display,run.charts,nc*sizeof *display);
        for(size_t c=0;c<nc;c++){display[c].placed=AsmChart_registered(display+c);display[c].component=0;}
        snprintf(path,sizeof path,"%s/proposal.png",dir);if(AsmReport_layout_png(arena,path,display,nc,NULL,0,1,8192,1))goto done;
    }
    snprintf(path,sizeof path,"%s/joint_admission.json",dir);summary=fopen(path,"wb");if(!summary)goto done;
    int okay=fprintf(summary,"{\"diagnostic_only\":true,\"chart\":%d,\"moving_neighbors\":%zu,\"attempts\":%zu,\"accepted\":%s,"
        "\"reason\":\"%s\",\"failed_run_unchanged\":%s,\"resumed_private_candidate\":%s,\"incident_source_closure\":%s,\"iterations\":%d,\"clearance_method\":%d,\"candidate_budget_seconds\":%.17g,"
        "\"candidate_seconds\":%.17g,\"deadline_reached\":%s,\"endpoint_export_failed\":%s,\"audit_performed\":%s,\"wall_seconds\":%.17g,\"geometry_qualified\":%s,"
        "\"contact_tolerance_vox\":%.17g,\"contact_policy\":\"%s\",\"metric_singular_value_roundoff\":%.17g}\n",
        chart,count,attempts,accepted?"true":"false",reason,unchanged?"true":"false",resumed?"true":"false",sources?"true":"false",iterations,method,seconds,work_seconds,expired?"true":"false",
        export_failed?"true":"false",accepted && !shared?"true":"false",ves_clock_sec()-started,audit.geometry_qualified?"true":"false",
        AsmContacts_material_tolerance(),AsmContacts_material_policy(),(double)ASM_METRIC_ROUNDOFF)>=0;
    if(fclose(summary))okay=0;summary=NULL;if(okay && !export_failed){rc=0;if(shared)*shared=run;}
done:
    if(trace)fclose(trace);if(summary)fclose(summary);apa_continuation_clear(&guess);Arena_dispose(&arena);return rc;
}

int AsmRepair_joint_frontier_case(const char *input,const char *dir,int chart,const char *moving_charts,double seconds,int iterations,int method)
{return ajf_run(input,dir,chart,moving_charts,seconds,iterations,method,NULL,0,0);}

int AsmRepair_joint_source_case(const char *input,const char *dir,int chart,const char *moving_charts,double seconds,int iterations,int method)
{return ajf_run(input,dir,chart,moving_charts,seconds,iterations,method,NULL,0,1);}
