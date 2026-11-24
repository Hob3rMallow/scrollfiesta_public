/* Schedule source-observed cavities on one sheet. Selection and context
 * discovery never alter evidence; the private admission transaction owns
 * proposed source constraints and every geometry/contact certificate. */
static int asi_edge(const AsmRelation *r)
{
    return apa_source(r) && !(r->flags&(ASM_REL_DROPPED|ASM_REL_CONTACT|ASM_REL_CROSSWRAP));
}

static size_t asi_next_mode(Arena_T arena,const AsmRun *run,const uint8_t *tried,const uint8_t *targets,int boundaries)
{
    size_t nc=run->n_charts,best=SIZE_MAX;
    uint8_t *required=ARENA_CALLOC(arena,nc,1);
    size_t *first=ARENA_ALLOC(arena,nc*sizeof *first);uint8_t *multiple=ARENA_CALLOC(arena,nc,1);
    for(size_t c=0;c<nc;c++)first[c]=SIZE_MAX;
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!asi_edge(r))continue;
        int a=AsmChart_registered(run->charts+r->a),b=AsmChart_registered(run->charts+r->b);
        if(a==b)continue;
        size_t missing=(size_t)(a?r->b:r->a),present=(size_t)(a?r->a:r->b);
        if(targets && (!targets[missing] || !targets[present]))continue;
        if(first[missing]==SIZE_MAX)first[missing]=present;else if(first[missing]!=present)multiple[missing]=1;
        if(apa_required_source(r))required[missing]=1;
    }
    /* A required boundary is already a source obligation. Requiring an
     * additional deferred observation here skipped ordinary cavities whose
     * boundaries were all selected. Boundary mode also considers two
     * distinct observed neighbors of the growing piece. */
    for(size_t c=0;c<nc;c++)if(!tried[c] && (required[c] || (boundaries && multiple[c])) && AsmChart_in_layout(run->charts+c) &&
       !AsmChart_registered(run->charts+c) && (best==SIZE_MAX || run->charts[c].area3d>run->charts[best].area3d))best=c;
    return best;
}

static size_t asi_next(Arena_T arena,const AsmRun *run,const uint8_t *tried,const uint8_t *targets)
{return asi_next_mode(arena,run,tried,targets,0);}

static int asi_context_mode(Arena_T arena,const AsmRun *run,size_t target,const AsmRepairOpts *opts,uint8_t *moving,size_t *count,int boundaries)
{
    size_t nc=run->n_charts,faces=0,coordinates=0,first=SIZE_MAX;int anchored=0,multiple=0;
    memset(moving,0,nc);*count=0;
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;
        if(!asi_edge(r) || ((size_t)r->a!=target && (size_t)r->b!=target))continue;
        size_t other=(size_t)r->a==target?(size_t)r->b:(size_t)r->a;
        if(!AsmChart_registered(run->charts+other))continue;
        if(first==SIZE_MAX)first=other;else if(first!=other)multiple=1;
        anchored|=apa_required_source(r);
        if(!(opts->fixed_charts && opts->fixed_charts[other]))moving[other]=1;
    }
    if((!anchored && !(boundaries && multiple)) || !arr_cost(run,target,moving,opts,&faces,&coordinates))return 0;
    /* The immutable source halo supplies the gauge. Free the immediate
     * anchors as well: fixing one cavity wall stranded the marked patches. */
    for(size_t ring=0;ring<ASM_REPAIR_INCIDENT_INITIAL_RINGS;ring++)
        if(!arl_expand(arena,run,target,SIZE_MAX,opts,moving))break;
    for(size_t c=0;c<nc;c++)*count+=moving[c]!=0;
    return 1;
}

static int asi_context(Arena_T arena,const AsmRun *run,size_t target,const AsmRepairOpts *opts,uint8_t *moving,size_t *count)
{return asi_context_mode(arena,run,target,opts,moving,count,0);}

static int asi_work_scoped_mode(AsmRun *run,const char *dir,double seconds,ArlStats *out,const uint8_t *targets,const uint8_t *fixed,int boundaries)
{
    memset(out,0,sizeof *out);double started=ves_clock_sec();int rc=-1;
    Arena_T arena=Arena_new(),scratch=Arena_new();size_t nc=run->n_charts;char path[2048];
    FILE *ledger=NULL,*trace=NULL;
    uint8_t *tried=ARENA_CALLOC(arena,nc,1),*moving=ARENA_CALLOC(arena,nc,1),*core=ARENA_CALLOC(arena,nc,1);
    Arena_Mark initial=Arena_save(scratch);size_t first=asi_next_mode(scratch,run,tried,targets,boundaries);Arena_restore(scratch,initial);
    if(first==SIZE_MAX){rc=0;goto done;}
    AsmRepairOpts policy;AsmRepair_defaults(&policy);policy.compact=1;policy.threads=ASM_REGION_REFINE_CONTACT_THREADS;
    policy.admission_targets=targets;policy.fixed_charts=fixed;policy.admission_incident_sources=1;
    policy.admission_rounds=1;policy.regional=policy.source_trials=0;
    policy.iterations=policy.clearance_iterations=ASM_REGION_REFINE_ITERATIONS;policy.closure_iterations=0;
    /* UV-only resume records do not encode this proposed constraint set. */
    fprintf(stderr,"[source joint] building complete incumbent field; first target %zu\n",first);
    AsmField_threads(policy.threads);AsmField *incumbent=AsmField_new(arena,run);
    if(!incumbent || AsmContacts_refit(incumbent->contacts,incumbent->uv))goto done;
    ApaBox *boxes=ARENA_ALLOC(arena,nc*sizeof *boxes);apa_chart_boxes(run,boxes);
    ApaOverlay overlay={0};overlay.arena=arena;overlay.n_charts=nc;
    overlay.batched=overlay.query_scaled_budget=1;overlay.incremental=ASM_REPAIR_OVERLAY_INCREMENTAL;
    overlay.changed_charts=ARENA_CALLOC(arena,nc,1);overlay.threads=policy.threads;
    ApaFeedback feedback={0};feedback.count=nc;
    feedback.contact_area=ARENA_CALLOC(arena,nc,sizeof(double));feedback.seam_ratio=ARENA_CALLOC(arena,nc,sizeof(double));
    feedback.context=ARENA_CALLOC(arena,nc,1);
    ves_mkdir(dir);snprintf(path,sizeof path,"%s/source_joint_attempts.csv",dir);ledger=fopen(path,"wb");if(!ledger)goto done;
    snprintf(path,sizeof path,"%s/source_joint_trace.jsonl",dir);trace=fopen(path,"wb");if(!trace)goto done;
    if(fputs("chart,source_area,moving_charts,attempt,accepted,reason,seconds,violation\n",ledger)<0)goto done;
    double ready=ves_clock_sec(),deadline=ready+seconds;out->setup_seconds=ready-started;
    while(ves_clock_sec()<deadline){
        Arena_Mark mark=Arena_save(scratch);size_t target=asi_next_mode(scratch,run,tried,targets,boundaries),count=0;
        if(target==SIZE_MAX){Arena_restore(scratch,mark);break;}
        tried[target]=1;out->targets++;
        if(!asi_context_mode(scratch,run,target,&policy,moving,&count,boundaries)){
            out->workspace_refusals++;
            if(fprintf(ledger,"%zu,%.17g,0,0,0,source_context_workspace,0,inf\n",target,run->charts[target].area3d)<0 || fflush(ledger))goto done;
            Arena_restore(scratch,mark);continue;
        }
        out->corridors++;core[target]=1;
        double target_stop=fmin(deadline,ves_clock_sec()+ASM_REPAIR_LOOP_TARGET_SEC);size_t attempt=0;
        while(ves_clock_sec()<target_stop){
            AsmRepairOpts opts=policy;opts.admission_moving=count?moving:NULL;
            opts.deadline=fmin(target_stop,ves_clock_sec()+ASM_REPAIR_INCIDENT_QUANTUM_SEC);
            opts.admission_feedback=&feedback;arr_feedback_reset(&feedback);feedback.deadline=target_stop;
            AsmRepairStats stats={0};ApaReport report={0};size_t anchors=0;const char *reason="";
            fprintf(trace,"{\"phase\":\"source_joint_begin\",\"chart\":%zu,\"moving_neighbors\":%zu}\n",target,count);
            int accepted=apa_attempt_anchor(run,&opts,core,&anchors,&stats,&reason,trace,boxes,incumbent,&overlay,&report,4,SIZE_MAX);
            out->attempts++;attempt++;
            double value=accepted?0:feedback.complete?feedback.violation:INFINITY;
            if(fprintf(ledger,"%zu,%.17g,%zu,%zu,%d,%s,%.17g,%.17g\n",target,run->charts[target].area3d,
                       count,attempt,accepted,reason,report.sec,value)<0 || fflush(ledger) || fflush(trace))goto done;
            fprintf(stderr,"[source joint] chart %zu, %zu moving charts: %s, %.3f seconds, violation %.9g\n",
                    target,count,reason,report.sec,value);
            if(accepted){
                out->admitted++;out->area+=run->charts[target].area3d;
                for(size_t c=0;c<nc;c++)if(c==target || moving[c])apa_chart_box(run->charts+c,boxes+c);
                break;
            }
            if(ves_clock_sec()>=target_stop || !feedback.complete)break;
            size_t added=arr_expand_mode(run,target,moving,&policy,&feedback,0);
            if(!added)added=arr_expand_mode(run,target,moving,&policy,&feedback,1);
            if(!added)added=arl_expand(scratch,run,target,SIZE_MAX,&policy,moving);
            if(!added)break;
            out->expansions++;count+=added;
            fprintf(stderr,"[source joint] chart %zu: added %zu context charts; %.3f target seconds remain\n",
                    target,added,fmax(0,target_stop-ves_clock_sec()));
        }
        core[target]=0;Arena_restore(scratch,mark);
    }
    out->work_seconds=ves_clock_sec()-ready;rc=0;
done:
    if(ledger && fclose(ledger))rc=-1;if(trace && fclose(trace))rc=-1;
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

static int asi_work_scoped(AsmRun *run,const char *dir,double seconds,ArlStats *out,const uint8_t *targets,const uint8_t *fixed)
{return asi_work_scoped_mode(run,dir,seconds,out,targets,fixed,0);}
