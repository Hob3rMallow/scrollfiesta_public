/* Repair a missing chart by reconciling the represented paths around it.
 * Path discovery changes only the movable set. Original observations, source
 * geometry and the complete admission transaction remain authoritative. */
typedef struct ArlPath {
    size_t anchors,charts,longest,gauge;
    const char *reason;
} ArlPath;

typedef struct ArlStats {
    size_t targets,corridors,attempts,admitted,expansions,workspace_refusals;
    size_t resumed,saved;
    double area,setup_seconds,work_seconds;
} ArlStats;

static int arl_edge(const AsmRelation *r)
{
    return apa_required_source(r) && !(r->flags&(ASM_REL_DROPPED|ASM_REL_CONTACT|ASM_REL_CROSSWRAP));
}

static int arl_context(Arena_T arena,const AsmRun *run,size_t target,const AsmRepairOpts *opts,
                       uint8_t *moving,ArlPath *out)
{
    size_t nc=run->n_charts;memset(out,0,sizeof *out);memset(moving,0,nc);
    out->gauge=SIZE_MAX;out->reason="no_source_anchor";
    uint8_t *anchor=ARENA_CALLOC(arena,nc,1);
    size_t *offset=ARENA_CALLOC(arena,nc+1,sizeof *offset);
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!arl_edge(r))continue;
        size_t a=(size_t)r->a,b=(size_t)r->b;
        if(a==target || b==target){
            size_t c=a==target?b:a;
            if(AsmChart_registered(run->charts+c) && !anchor[c]){
                anchor[c]=1;out->anchors++;
                if(out->gauge==SIZE_MAX || run->charts[c].area3d>run->charts[out->gauge].area3d)out->gauge=c;
            }
        }else if(AsmChart_registered(run->charts+a) && AsmChart_registered(run->charts+b)){
            offset[a+1]++;offset[b+1]++;
        }
    }
    if(!out->anchors)return 0;
    for(size_t c=1;c<=nc;c++)offset[c]+=offset[c-1];
    size_t *next=ARENA_ALLOC(arena,(offset[nc]?offset[nc]:1)*sizeof *next);
    size_t *cursor=ARENA_ALLOC(arena,nc*sizeof *cursor);memcpy(cursor,offset,nc*sizeof *cursor);
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!arl_edge(r))continue;
        size_t a=(size_t)r->a,b=(size_t)r->b;
        if(a!=target && b!=target && AsmChart_registered(run->charts+a) && AsmChart_registered(run->charts+b)){
            next[cursor[a]++]=b;next[cursor[b]++]=a;
        }
    }
    size_t *parent=ARENA_ALLOC(arena,nc*sizeof *parent),*queue=ARENA_ALLOC(arena,nc*sizeof *queue);
    size_t *depth=ARENA_CALLOC(arena,nc,sizeof *depth);
    for(size_t c=0;c<nc;c++)parent[c]=SIZE_MAX;
    size_t head=0,tail=0,found=1;queue[tail++]=out->gauge;parent[out->gauge]=out->gauge;
    while(head<tail && found<out->anchors){
        size_t a=queue[head++];
        for(size_t k=offset[a];k<offset[a+1];k++){
            size_t b=next[k];if(parent[b]!=SIZE_MAX)continue;
            parent[b]=a;depth[b]=depth[a]+1;queue[tail++]=b;found+=anchor[b]!=0;
        }
    }
    if(found!=out->anchors){out->reason="anchors_in_different_pieces";return 0;}
    for(size_t c=0;c<nc;c++)if(anchor[c]){
        if(depth[c]>out->longest)out->longest=depth[c];
        for(size_t v=c;v!=out->gauge;v=parent[v])moving[v]=1;
    }
    /* One unchanged chart fixes the common rigid gauge. Exterior source
     * neighbours remain fixed through the existing admission field builder. */
    if(opts->fixed_charts)for(size_t c=0;c<nc;c++)if(opts->fixed_charts[c])moving[c]=0;
    for(size_t c=0;c<nc;c++)out->charts+=moving[c]!=0;
    if(out->anchors>1 && out->longest<2){out->reason="no_long_loop";return 0;}
    size_t faces=0,coordinates=0;
    if(!arr_cost(run,target,moving,opts,&faces,&coordinates)){
        out->reason="loop_workspace_budget";return 0;
    }
    /* An explicitly selected single-anchor chart starts with a fixed gauge
     * and no movable incumbents. The same measured-contact feedback then
     * admits collision owners and constrained source neighbors to the
     * private solve. Automatic loop ranking still selects multi-anchor
     * targets; this does not turn every frontier into a long-loop job. */
    out->reason=out->anchors==1?"anchored_contact_probe":"source_path_corridor";return 1;
}

/* Extend one complete source ring; never partially truncate a ring to meet
 * a face count. Failure means this workspace cannot attempt the wider solve. */
static size_t arl_expand(Arena_T arena,const AsmRun *run,size_t target,size_t gauge,
                         const AsmRepairOpts *opts,uint8_t *moving)
{
    size_t nc=run->n_charts,added=0;uint8_t *next=ARENA_ALLOC(arena,nc);memcpy(next,moving,nc);
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!arl_edge(r))continue;
        size_t a=(size_t)r->a,b=(size_t)r->b;
        for(int d=0;d<2;d++){
            size_t from=d?b:a,to=d?a:b;
            if((moving[from] || from==target) && to!=target && to!=gauge && !next[to] &&
               AsmChart_registered(run->charts+to) && !(opts->fixed_charts && opts->fixed_charts[to])){
                next[to]=1;added++;
            }
        }
    }
    size_t faces=0,coordinates=0;
    if(!added || !arr_cost(run,target,next,opts,&faces,&coordinates))return 0;
    memcpy(moving,next,nc);return added;
}

/* A collider can be nearby in UV but many source edges from the original
 * loop. Follow measured obstruction owners before growing another blind
 * ring. Keep the gauge and the caller's fixed exterior immutable. */
static size_t arl_expand_measured(Arena_T arena,const AsmRun *run,size_t target,size_t gauge,
                                  const AsmRepairOpts *opts,uint8_t *moving,const ApaFeedback *feedback,
                                  int boundary,FILE *trace)
{
    size_t nc=run->n_charts;if(!feedback->complete || gauge>=nc)return 0;
    uint8_t *fixed=ARENA_CALLOC(arena,nc,1),*before=ARENA_ALLOC(arena,nc);
    if(opts->fixed_charts)memcpy(fixed,opts->fixed_charts,nc);
    fixed[gauge]=1;memcpy(before,moving,nc);
    AsmRepairOpts policy=*opts;policy.fixed_charts=fixed;
    size_t added=arr_expand_mode(run,target,moving,&policy,feedback,boundary);
    if(trace)for(size_t c=0;c<nc;c++)if(moving[c] && !before[c])
        fprintf(trace,"{\"phase\":\"loop_measured_context\",\"target\":%zu,\"chart\":%zu,\"reason\":\"%s\"}\n",
                target,c,feedback->contact_area[c]>0?"measured_contact":"constrained_source_boundary");
    return added;
}

/* Saved measured context need not be a source ring. Reconstruct the exact
 * movable union, subject to the current gauge, fixed scope and workspace,
 * instead of discarding a useful guess when three rings cannot reach it. */
static int arl_restore_context(Arena_T arena,const AsmRun *run,size_t target,size_t gauge,
                               const AsmRepairOpts *opts,const uint8_t *pending,uint8_t *moving,size_t *charts)
{
    size_t nc=run->n_charts,faces=0,coordinates=0,count=0;
    uint8_t *next=ARENA_ALLOC(arena,nc);memcpy(next,moving,nc);
    for(size_t c=0;c<nc;c++)if(pending[c]){
        if(c==target || c==gauge || !AsmChart_registered(run->charts+c) ||
           (opts->fixed_charts && opts->fixed_charts[c]))return 0;
        next[c]=1;
    }
    if(!arr_cost(run,target,next,opts,&faces,&coordinates))return 0;
    for(size_t c=0;c<nc;c++)count+=next[c]!=0;
    memcpy(moving,next,nc);*charts=count;return 1;
}

static size_t arl_next_scoped(Arena_T arena,const AsmRun *run,const uint8_t *tried,const double *forecast,double *potential,const uint8_t *targets)
{
    size_t nc=run->n_charts,best=SIZE_MAX;
    size_t *parent=ARENA_ALLOC(arena,nc*sizeof *parent),*anchors=ARENA_CALLOC(arena,nc,sizeof *anchors);
    uint8_t *supported=targets?ARENA_CALLOC(arena,nc,1):NULL;
    if(targets)apf_scope_support(run,targets,supported);
    double *area=ARENA_CALLOC(arena,nc,sizeof *area);double best_score=0;*potential=0;
    for(size_t c=0;c<nc;c++)parent[c]=c;
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!arl_edge(r))continue;
        int a=AsmChart_registered(run->charts+r->a),b=AsmChart_registered(run->charts+r->b);
        if(a!=b)anchors[a?r->b:r->a]++;
        else if(!a){size_t x=apr_root(parent,r->a),y=apr_root(parent,r->b);parent[x>y?x:y]=x<y?x:y;}
    }
    for(size_t c=0;c<nc;c++)if(AsmChart_in_layout(run->charts+c) && !AsmChart_registered(run->charts+c))
        area[apr_root(parent,c)]+=run->charts[c].area3d;
    for(size_t c=0;c<nc;c++)if(!tried[c] && (!targets || (targets[c] && supported[c])) && anchors[c]>=2 && AsmChart_in_layout(run->charts+c) &&
                             !AsmChart_registered(run->charts+c)){
        double gain=area[apr_root(parent,c)];
        double estimate=forecast?forecast[c]:ASM_REPAIR_LOOP_TARGET_SEC;
        double score=gain/fmax(ASM_REGION_REFINE_ESTIMATE_FLOOR_SEC,estimate);
        if(best==SIZE_MAX || score>best_score || (score==best_score && run->charts[c].area3d>run->charts[best].area3d)){
            best=c;best_score=score;*potential=gain;
        }
    }
    return best;
}

/* A tiny positive gain can reset the stall counter indefinitely. If even
 * its linear completion estimate exceeds this target's remaining time,
 * try a wider source collar instead of paying for the same constrained
 * corridor again. This changes scheduling only, never admission bounds. */
static int arl_widen_by_rate(double before,double after,double spent,double remaining)
{
    return isfinite(before) && isfinite(after) && before>after && after>0 &&
        isfinite(spent) && spent>0 && isfinite(remaining) && remaining>0 &&
        after*spent/(before-after)>remaining;
}

static int arl_work_scoped(AsmRun *run,const char *dir,double seconds,int selected,ArlStats *out,const uint8_t *targets,const uint8_t *fixed)
{
    memset(out,0,sizeof *out);double started=ves_clock_sec();int rc=-1;
    Arena_T arena=Arena_new(),scratch=Arena_new();size_t nc=run->n_charts;char path[2048];
    FILE *ledger=NULL,*trace=NULL;ArrStats resume={0};
    ApaContinuation *states=ARENA_CALLOC(arena,nc,sizeof *states);
    uint8_t **pending=ARENA_CALLOC(arena,nc,sizeof *pending),**dependencies=ARENA_CALLOC(arena,nc,sizeof *dependencies);
    size_t *rounds=ARENA_CALLOC(arena,nc,sizeof *rounds);double *forecast=ARENA_ALLOC(arena,nc*sizeof *forecast);
    for(size_t c=0;c<nc;c++)forecast[c]=ASM_REPAIR_LOOP_TARGET_SEC;
    uint8_t *tried=ARENA_CALLOC(arena,nc,1),*moving=ARENA_CALLOC(arena,nc,1),*core=ARENA_CALLOC(arena,nc,1);
    ApaBox *boxes=ARENA_ALLOC(arena,nc*sizeof *boxes);
    ApaOverlay overlay={0};overlay.arena=arena;overlay.n_charts=nc;
    overlay.batched=overlay.query_scaled_budget=1;overlay.incremental=ASM_REPAIR_OVERLAY_INCREMENTAL;
    overlay.changed_charts=ARENA_CALLOC(arena,nc,1);overlay.threads=ASM_REGION_REFINE_CONTACT_THREADS;
    AsmRepairOpts policy;AsmRepair_defaults(&policy);policy.compact=1;policy.threads=overlay.threads;
    policy.admission_targets=targets;policy.fixed_charts=fixed;
    policy.admission_metric_margin=ASM_REGION_REFINE_METRIC_MARGIN;
    if(arr_resume_read(run,&policy,arena,states,pending,dependencies,rounds,forecast,&resume))goto done;
    out->resumed=resume.resume_loaded;
    double first_potential=0;size_t first=selected>=0?(size_t)selected:arl_next_scoped(scratch,run,tried,forecast,&first_potential,targets);
    if(first==SIZE_MAX){rc=0;goto done;}
    fprintf(stderr,"[loop closure] building complete incumbent field; first target %zu; %zu saved private candidates loaded\n",first,out->resumed);
    AsmField_threads(policy.threads);AsmField *incumbent=AsmField_new(arena,run);
    if(!incumbent || AsmContacts_refit(incumbent->contacts,incumbent->uv))goto done;
    apa_chart_boxes(run,boxes);
    ApaFeedback feedback={0};feedback.count=nc;
    feedback.contact_area=ARENA_CALLOC(arena,nc,sizeof(double));feedback.seam_ratio=ARENA_CALLOC(arena,nc,sizeof(double));
    feedback.context=ARENA_CALLOC(arena,nc,1);
    ves_mkdir(dir);
    snprintf(path,sizeof path,"%s/loop_attempts.csv",dir);ledger=fopen(path,"wb");if(!ledger)goto done;
    snprintf(path,sizeof path,"%s/loop_trace.jsonl",dir);trace=fopen(path,"wb");if(!trace)goto done;
    if(fputs("chart,potential_area,anchors,path_charts,longest_path,gauge,ring,quantum,accepted,reason,seconds,violation,rigid_steps,deformation_steps\n",ledger)<0)goto done;
    double ready=ves_clock_sec(),deadline=ready+seconds;out->setup_seconds=ready-started;
    while(ves_clock_sec()<deadline){
        Arena_Mark mark=Arena_save(scratch);double potential=0;
        size_t target=selected>=0?(size_t)selected:arl_next_scoped(scratch,run,tried,forecast,&potential,targets);
        if(target==SIZE_MAX || tried[target]){Arena_restore(scratch,mark);break;}
        tried[target]=1;out->targets++;ArlPath corridor={0};
        if(!arl_context(scratch,run,target,&policy,moving,&corridor)){
            out->workspace_refusals+=!strcmp(corridor.reason,"loop_workspace_budget");
            fprintf(ledger,"%zu,%.17g,%zu,%zu,%zu,%zu,0,0,0,%s,0,0,0,0\n",target,potential,corridor.anchors,
                    corridor.charts,corridor.longest,corridor.gauge,corridor.reason);
            fflush(ledger);Arena_restore(scratch,mark);continue;
        }
        out->corridors++;core[target]=1;double target_stop=fmin(deadline,ves_clock_sec()+ASM_REPAIR_LOOP_TARGET_SEC);
        size_t ring=0,quantum=0,stalled=0;double best=INFINITY,previous=INFINITY;int accepted=0;
        ApaContinuation *guess=states+target;
        if(guess->arena && pending[target]){
            if(guess->uv[corridor.gauge] || !arl_restore_context(scratch,run,target,corridor.gauge,
                &policy,pending[target],moving,&corridor.charts))apa_continuation_clear(guess);
        }
        if(!dependencies[target])dependencies[target]=ARENA_CALLOC(arena,nc,1);
        while(ves_clock_sec()<target_stop){
            AsmRepairOpts opts=policy;opts.admission_moving=moving;opts.admission_continuation=guess;
            opts.iterations=opts.clearance_iterations=ASM_REGION_REFINE_ITERATIONS;opts.closure_iterations=0;
            opts.pose_iterations=ASM_REPAIR_LOOP_POSE_ITERATIONS;opts.pose_seconds=ASM_REPAIR_LOOP_POSE_SEC;
            opts.admission_rounds=1;opts.regional=opts.source_trials=0;
            opts.deadline=fmin(target_stop,ves_clock_sec()+ASM_REPAIR_LOOP_QUANTUM_SEC);
            opts.admission_feedback=&feedback;arr_feedback_reset(&feedback);feedback.deadline=target_stop;
            guess->changed=0;AsmRepairStats stats={0};ApaReport report={0};size_t anchors=0;const char *reason="";
            accepted=apa_attempt_anchor(run,&opts,core,&anchors,&stats,&reason,trace,boxes,incumbent,&overlay,&report,4,SIZE_MAX);
            out->attempts++;quantum++;
            double value=accepted?0:feedback.complete?feedback.violation:INFINITY;
            forecast[target]=arr_remaining(best,value,report.sec,ASM_REPAIR_LOOP_TARGET_SEC);rounds[target]++;
            for(size_t c=0;c<nc;c++)dependencies[target][c]|=feedback.context[c] || moving[c] || c==target;
            if(fprintf(ledger,"%zu,%.17g,%zu,%zu,%zu,%zu,%zu,%zu,%d,%s,%.17g,%.17g,%zu,%zu\n",target,potential,
                       corridor.anchors,corridor.charts,corridor.longest,corridor.gauge,ring,quantum,accepted,reason,
                       report.sec,value,stats.accepted_rigid,stats.accepted_deformation)<0 || fflush(ledger))goto done;
            fprintf(stderr,"[loop closure] chart %zu, %zu path charts, ring %zu: %s, %.3f seconds, violation %.9g\n",
                    target,corridor.charts,ring,reason,report.sec,value);
            if(accepted){
                out->admitted++;out->area+=run->charts[target].area3d;
                for(size_t c=0;c<nc;c++)if(c==target || moving[c])apa_chart_box(run->charts+c,boxes+c);
                break;
            }
            double remaining=target_stop-ves_clock_sec();
            int slow=arl_widen_by_rate(previous,value,report.sec,remaining);previous=value;
            if(isfinite(value) && (!isfinite(best) || value<best*(1-ASM_REPAIR_LOOP_PROGRESS_FRACTION))){best=value;stalled=0;}
            else stalled++;
            if(!(remaining>0))break;
            size_t added=arl_expand_measured(scratch,run,target,corridor.gauge,&policy,moving,&feedback,0,trace);
            const char *expansion="measured contact owners";
            if(!added && (!guess->changed || stalled>=2 || slow)){
                added=arl_expand_measured(scratch,run,target,corridor.gauge,&policy,moving,&feedback,1,trace);
                expansion="measured source boundary";
                if(!added){
                    if(ring>=ASM_REPAIR_LOOP_MAX_RINGS)break;
                    added=arl_expand(scratch,run,target,corridor.gauge,&policy,moving);if(!added)break;
                    ring++;expansion="source ring after stalled progress";
                }
            }
            if(added){
                out->expansions++;corridor.charts+=added;stalled=0;best=previous=INFINITY;
                fprintf(stderr,"[loop closure] added %zu moving charts from %s (ring %zu); %.3f target seconds remain\n",
                        added,expansion,ring,fmax(0,remaining));
                /* Context changed; the prior candidate remains only a guess.
                 * Its seam and contact measurements cannot claim progress. */
            }
        }
        core[target]=0;
        if(accepted)apa_continuation_clear(guess);
        else if(guess->arena){if(!pending[target])pending[target]=ARENA_ALLOC(arena,nc);memcpy(pending[target],moving,nc);}
        Arena_restore(scratch,mark);
    }
    out->work_seconds=ves_clock_sec()-ready;
    if(arr_resume_write(run,states,pending,dependencies,rounds,forecast,&resume))goto done;
    out->saved=resume.resume_saved;rc=0;
done:
    for(size_t c=0;c<nc;c++)apa_continuation_clear(states+c);apa_overlay_clear(&overlay);
    if(ledger && fclose(ledger))rc=-1;if(trace && fclose(trace))rc=-1;
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

static int arl_work(AsmRun *run,const char *dir,double seconds,int selected,ArlStats *out)
{ return arl_work_scoped(run,dir,seconds,selected,out,NULL,NULL); }

int AsmRepair_loop_case(const char *input,const char *dir,double seconds,int selected)
{
    if(!input || !dir || !(seconds>0) || !isfinite(seconds) || selected< -1)return -1;
    ves_mkdir(dir);
    double started=ves_clock_sec();Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int rc=-1;char path[2048];
    if(AsmStore_read_run(input,&run) || !run.continuity_ready || (selected>=0 &&
       ((size_t)selected>=run.n_charts || AsmChart_registered(run.charts+selected))))goto done;
    /* A small sidecar retains private guesses even when no chart was admitted,
     * avoiding a second full 27-GB inventory. Decoder checks every dependency. */
    snprintf(path,sizeof path,"%s/loop_resume.bin",dir);FILE *resume_file=fopen(path,"rb");
    if(resume_file){
        int okay=!fseek(resume_file,0,SEEK_END);long bytes=okay?ftell(resume_file):-1;
        if(bytes<0 || (size_t)bytes>ASM_REPAIR_PATCH_BYTES || fseek(resume_file,0,SEEK_SET)){fclose(resume_file);goto done;}
        uint8_t *blob=ARENA_ALLOC(arena,(size_t)bytes+1);okay=fread(blob,1,(size_t)bytes,resume_file)==(size_t)bytes;
        if(fclose(resume_file))okay=0;if(!okay)goto done;run.repair_resume=blob;run.repair_resume_size=(size_t)bytes;
    }
    ArlStats stats={0};if(arl_work(&run,dir,seconds,selected,&stats))goto done;
    AsmAuditStats audit={0};double finalize=ves_clock_sec();
    snprintf(path,sizeof path,"%s/loop_resume.bin",dir);resume_file=fopen(path,"wb");if(!resume_file)goto done;
    int resume_ok=fwrite(run.repair_resume,1,run.repair_resume_size,resume_file)==run.repair_resume_size;
    if(fclose(resume_file))resume_ok=0;if(!resume_ok)goto done;
    if(stats.admitted){
        snprintf(path,sizeof path,"%s/proposal.asr",dir);
        if(AsmStore_write_run(path,&run) || AsmAudit_checkpoint(&run,dir,&audit))goto done;
    }
    snprintf(path,sizeof path,"%s/loop_closure.json",dir);FILE *fp=fopen(path,"wb");if(!fp)goto done;
    int okay=fprintf(fp,"{\"schema\":\"native-source-loop-closure-v1\",\"targets\":%zu,\"corridors\":%zu,"
        "\"attempts\":%zu,\"admitted_charts\":%zu,\"added_source_area\":%.17g,\"ring_expansions\":%zu,"
        "\"workspace_refusals\":%zu,\"private_candidates_loaded\":%zu,\"private_candidates_saved\":%zu,\"work_budget_seconds\":%.17g,\"setup_seconds\":%.17g,\"work_seconds\":%.17g,"
        "\"finalize_seconds\":%.17g,\"wall_seconds\":%.17g,\"audit_performed\":%s,\"geometry_qualified\":%s,"
        "\"scope\":\"Source-path corridors; original geometry and observations unchanged; ordering identity is not certified\"}\n",
        stats.targets,stats.corridors,stats.attempts,stats.admitted,stats.area,stats.expansions,stats.workspace_refusals,
        stats.resumed,stats.saved,seconds,stats.setup_seconds,stats.work_seconds,ves_clock_sec()-finalize,ves_clock_sec()-started,
        stats.admitted?"true":"false",audit.geometry_qualified?"true":"false")>=0;
    if(fclose(fp))okay=0;if(okay)rc=0;
done:
    Arena_dispose(&arena);return rc;
}
