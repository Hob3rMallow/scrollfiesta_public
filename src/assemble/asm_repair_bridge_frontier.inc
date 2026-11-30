/* Batch missing-bridge trials against one immutable field per accepted state.
 * A committed move invalidates that field; rebuild before any later trial. */
typedef struct AbfCandidate { size_t bridge,moving,faces;double gain; } AbfCandidate;
typedef struct AbfStats {
    size_t attempts,admitted,fields,initial_candidates,maximum_candidates;
    double added_area,seconds,field_seconds,candidate_seconds;
    int exhausted,expired;
} AbfStats;

static int abf_pair_order(const void *a,const void *b)
{
    const AbfCandidate *x=a,*y=b;
    if(x->bridge!=y->bridge)return x->bridge<y->bridge?-1:1;
    return x->moving<y->moving?-1:x->moving>y->moving;
}

static int abf_gain_order(const void *a,const void *b)
{
    const AbfCandidate *x=a,*y=b;
    if(x->gain!=y->gain)return x->gain>y->gain?-1:1;
    if(x->faces!=y->faces)return x->faces<y->faces?-1:1;
    return abf_pair_order(a,b);
}

static AbfCandidate *abf_queue(Arena_T arena,const AsmRun *run,const AsmField *field,size_t cap,size_t *count)
{
    size_t nc=run->n_charts;*count=0;
    size_t *group=ARENA_ALLOC(arena,nc*sizeof *group),*faces=ARENA_CALLOC(arena,nc,sizeof *faces);
    double *area=ARENA_CALLOC(arena,nc,sizeof *area);
    for(size_t c=0;c<nc;c++)group[c]=c;
    for(size_t i=0;i<field->n_seams;i++){
        AsmSeamMeasure m;AsmField_seam(field,i,field->uv,&m);
        if(m.pass){size_t a=apr_root(group,field->seams[i].a),b=apr_root(group,field->seams[i].b);group[a>b?a:b]=a<b?a:b;}
    }
    for(size_t c=0;c<nc;c++)if(field->vertex_offset[c]!=SIZE_MAX){
        size_t g=apr_root(group,c);faces[g]+=run->charts[c].nf;area[g]+=run->charts[c].area3d;
    }
    AbfCandidate *queue=ARENA_ALLOC(arena,(field->n_seams?field->n_seams:1)*sizeof *queue);size_t n=0;
    for(size_t i=0;i<field->n_seams;i++){
        const AsmFieldSeam *s=field->seams+i;if(!s->required || !s->source_run)continue;
        int a=field->vertex_offset[s->a]!=SIZE_MAX,b=field->vertex_offset[s->b]!=SIZE_MAX;
        if(a==b)continue;
        size_t bridge=(size_t)(a?s->b:s->a),moving=apr_root(group,(size_t)(a?s->a:s->b));
        const AsmChart *c=run->charts+bridge;
        if(!c->nv || !c->nf || !c->uv || (c->flags&(ASM_CHART_BLOB|ASM_CHART_NONMANIFOLD|ASM_CHART_TINY)))continue;
        queue[n++]=(AbfCandidate){bridge,moving,0,0};
    }
    qsort(queue,n,sizeof *queue,abf_pair_order);
    size_t unique=0;
    for(size_t i=0;i<n;i++)if(!unique || abf_pair_order(queue+i,queue+unique-1))queue[unique++]=queue[i];
    n=0;
    for(size_t first=0;first<unique;){
        size_t end=first+1;while(end<unique && queue[end].bridge==queue[first].bridge)end++;
        if(end-first>1){
            double total=0;for(size_t i=first;i<end;i++)total+=area[queue[i].moving];
            for(size_t i=first;i<end;i++){
                AbfCandidate q=queue[i];size_t bridge_faces=run->charts[q.bridge].nf;
                if(bridge_faces>cap || faces[q.moving]>cap-bridge_faces)continue;
                q.faces=bridge_faces+faces[q.moving];q.gain=fmin(area[q.moving],total-area[q.moving]);
                if(q.gain>0 && isfinite(q.gain))queue[n++]=q;
            }
        }
        first=end;
    }
    qsort(queue,n,sizeof *queue,abf_gain_order);*count=n;return queue;
}

static int abf_solve(AsmRun *run,const AsmRepairOpts *opts,AbfStats *out,FILE *ledger,FILE *trace)
{
    memset(out,0,sizeof *out);double started=ves_clock_sec();int rc=-1;
    Arena_T arena=Arena_new();
    if(ledger && fputs("attempt,bridge,moving,estimated_connected_area_gain,moving_faces,kept,reason,seconds,local_pairs,local_area,external_pairs,external_area,contact_regressions,bridge_passing,bridge_seams\n",ledger)<0)goto done;
    while(!apr_expired(opts)){
        Arena_Mark mark=Arena_save(arena);double field_started=ves_clock_sec();
        AsmField *field=AsmField_new(arena,run);
        if(!field || AsmContacts_refit(field->contacts,field->uv))goto done;
        out->fields++;out->field_seconds+=ves_clock_sec()-field_started;
        size_t count=0;AbfCandidate *queue=abf_queue(arena,run,field,opts->patch_faces,&count);
        if(out->fields==1)out->initial_candidates=count;
        if(count>out->maximum_candidates)out->maximum_candidates=count;
        int changed=0;
        for(size_t i=0;i<count && !apr_expired(opts);i++){
            const AbfCandidate *q=queue+i;AsmRepairOpts local=*opts;
            if(opts->patch_seconds>0)local.deadline=opts->deadline>0?fmin(opts->deadline,ves_clock_sec()+opts->patch_seconds):ves_clock_sec()+opts->patch_seconds;
            if(trace)fprintf(trace,"{\"phase\":\"begin\",\"attempt\":%zu,\"bridge\":%zu,\"moving\":%zu}\n",out->attempts,q->bridge,q->moving);
            AbrResult result;int kept=abr_attempt(run,field,q->bridge,q->moving,&local,&result,trace,NULL,NULL);
            out->attempts++;out->candidate_seconds+=result.seconds;
            if(ledger){
                if(fprintf(ledger,"%zu,%zu,%zu,%.17g,%zu,%d,%s,%.17g,%zu,%.17g,%zu,%.17g,%zu,%zu,%zu\n",
                    out->attempts-1,q->bridge,q->moving,q->gain,result.moving_faces,kept,result.reason,result.seconds,
                    result.local_pairs,result.local_area,result.external_pairs,result.external_area,result.contact_regressions,
                    result.bridge_passing,result.bridge_seams)<0 || fflush(ledger))goto done;
            }
            if(trace){
                fprintf(trace,"{\"phase\":\"end\",\"attempt\":%zu,\"kept\":%s,\"reason\":\"%s\",\"bridge_pose\":",out->attempts-1,kept?"true":"false",result.reason);
                abr_pose_report(trace,&result.bridge_pose);fputs(",\"piece_pose\":",trace);abr_pose_report(trace,&result.piece_pose);fputs("}\n",trace);
                if(ferror(trace) || fflush(trace))goto done;
            }
            fprintf(stderr,"[bridge frontier] %zu: bridge %zu moving %zu, %s, %.3f seconds\n",out->attempts,q->bridge,q->moving,result.reason,result.seconds);
            if(kept){out->admitted++;out->added_area+=run->charts[q->bridge].area3d;changed=1;break;}
        }
        Arena_restore(arena,mark);
        if(!changed){out->exhausted=!apr_expired(opts);break;}
    }
    rc=0;
done:
    out->expired=apr_expired(opts);out->seconds=ves_clock_sec()-started;Arena_dispose(&arena);return rc;
}

int AsmRepair_bridge_frontier_case(const char *input,const char *dir,double seconds)
{
    if(!input || !dir || !(seconds>0) || !isfinite(seconds))return -1;
    double started=ves_clock_sec();Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int rc=-1;
    FILE *ledger=NULL,*trace=NULL,*report=NULL;char path[2048];
    if(AsmStore_read_run(input,&run) || !run.continuity_ready)goto done;
    ves_mkdir(dir);snprintf(path,sizeof path,"%s/bridge_frontier.csv",dir);ledger=fopen(path,"wb");
    snprintf(path,sizeof path,"%s/bridge_frontier_trace.jsonl",dir);trace=fopen(path,"wb");
    if(!ledger || !trace)goto done;
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.patch_faces=1000000;opts.patch_field_faces=2000000;
    opts.patch_seconds=10;opts.deadline=started+seconds;AsmField_threads(24);AbfStats stats;
    if(abf_solve(&run,&opts,&stats,ledger,trace))goto done;
    if(fclose(ledger)){ledger=NULL;goto done;}ledger=NULL;
    if(fclose(trace)){trace=NULL;goto done;}trace=NULL;
    snprintf(path,sizeof path,"%s/proposal.asr",dir);AsmAuditStats audit={0};
    if(AsmStore_write_run(path,&run) || AsmAudit_checkpoint(&run,dir,&audit))goto done;
    AsmChart *display=ARENA_ALLOC(arena,run.n_charts*sizeof *display);memcpy(display,run.charts,run.n_charts*sizeof *display);
    for(size_t c=0;c<run.n_charts;c++){display[c].placed=AsmChart_registered(display+c);display[c].component=0;}
    snprintf(path,sizeof path,"%s/proposal.png",dir);if(AsmReport_layout_png(arena,path,display,run.n_charts,NULL,0,1,8192,1))goto done;
    snprintf(path,sizeof path,"%s/bridge_frontier.json",dir);report=fopen(path,"wb");if(!report)goto done;
    fprintf(report,"{\"diagnostic_only\":true,\"attempts\":%zu,\"admitted_charts\":%zu,\"added_area\":%.17g,\"field_builds\":%zu,\"initial_candidates\":%zu,\"maximum_candidates\":%zu,"
        "\"work_budget_seconds\":%.17g,\"work_seconds\":%.17g,\"field_seconds\":%.17g,\"candidate_seconds\":%.17g,\"queue_exhausted\":%s,\"deadline_reached\":%s,\"wall_seconds\":%.17g,\"geometry_qualified\":%s}\n",
        stats.attempts,stats.admitted,stats.added_area,stats.fields,stats.initial_candidates,stats.maximum_candidates,seconds,stats.seconds,stats.field_seconds,stats.candidate_seconds,
        stats.exhausted?"true":"false",stats.expired?"true":"false",ves_clock_sec()-started,audit.geometry_qualified?"true":"false");
    int okay=!ferror(report);if(fclose(report))okay=0;report=NULL;if(okay)rc=0;
done:
    if(ledger)fclose(ledger);if(trace)fclose(trace);if(report)fclose(report);Arena_dispose(&arena);return rc;
}
