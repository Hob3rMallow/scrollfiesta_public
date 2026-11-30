/* A failed fast correction does not establish that a source-consistent join
 * is impossible. After the ordinary join frontier converges, reopen the
 * complete component under the existing workspace and campaign deadline,
 * then use the ordinary union judge. */
typedef struct AhbRestore {
    const AhbUnion *component;
    double **uv;
    AhbEval *best;
    uint8_t *conflict,*removed,*seen;
    size_t *label;
    double work_spent;   /* (2026-11-02, hybrid re-flatten) work already spent on this pair in the shared restoration allowance */
} AhbRestore;

/* (2026-11-02, bottom-up speed lane) The measured-pace end of a join restoration's closure ladder
 * (ASM_RESTORATION_PROGRESS_*): VES_ASSEMBLY_RESTORE_PROGRESS=0 off, =1 on, "on,window,min_steps,vox" for an A/B. */
static void ahb_restore_progress(AsmRepairOpts *o)
{
    o->restore_progress=ASM_RESTORATION_PROGRESS_STOP;o->restore_progress_window=ASM_RESTORATION_PROGRESS_WINDOW;
    o->restore_progress_min_steps=ASM_RESTORATION_PROGRESS_MIN_STEPS;o->restore_progress_vox=ASM_RESTORATION_PROGRESS_VOX;
    o->restore_work_stop=ars_work_stop_setting();   /* (2026-11-05) a step-work-capped closure QP ends the ladder */
    const char *e=getenv("VES_ASSEMBLY_RESTORE_PROGRESS");
    if(!e || !*e)return;
    char *end=NULL;long on=strtol(e,&end,10);
    if(end==e)return;
    o->restore_progress=on!=0;
    if(*end!=',')return;
    long window=strtol(end+1,&end,10);if(window>=1 && window<=16)o->restore_progress_window=(int)window;
    if(*end!=',')return;
    long least=strtol(end+1,&end,10);if(least>=1 && least<=64)o->restore_progress_min_steps=(int)least;
    if(*end!=',')return;
    double vox=strtod(end+1,&end);if(vox>0 && isfinite(vox))o->restore_progress_vox=vox;
}

static double ahb_restore_deadline(const AhbState *s,double started,double deadline)
{
    if(s->work_budget)return DBL_MAX;
    double seconds=s->restoration_seconds>0?s->restoration_seconds:ASM_REPAIR_HIERARCHY_RESTORE_SECONDS;
    return fmin(deadline,started+seconds);
}

static int ahb_restore_needed(const AhbState *s,const AhbPlan *p,const AhbEval *best,double now,double deadline)
{
    return s->no_eject && !s->cheap_only && !p->rigid_only && !p->fused &&
        best->complete && ahb_conflicts(best) && now<deadline;
}

static size_t ahb_restore_workspace(const AhbState *s,const AhbUnion *u)
{
    size_t vertices=0,faces=0,witnesses=0;
    const AsmRun *run=s->run;
    for(size_t k=0;k<u->charts;k++){
        size_t c=u->chart[k];
        if(!apr_bytes_add(&vertices,run->charts[c].nv,1) || !apr_bytes_add(&faces,run->charts[c].nf,1))return SIZE_MAX;
        for(size_t at=s->rel_first[c];at<s->rel_first[c+1];at++){
            const AsmRelation *r=run->rels+s->rel_list[at];size_t o=ahb_other(r,c);
            if(c<o && (s->owner[o]==u->anchor || s->owner[o]==u->core) &&
               (r->corr_count<0 || !apr_bytes_add(&witnesses,(size_t)r->corr_count,2)))return SIZE_MAX;
        }
        for(size_t at=s->cut_first[c];at<s->cut_first[c+1];at++){
            const AsmRelation *r=run->rels+s->cut_rel[at];
            if(r->corr_count<0 || !apr_bytes_add(&witnesses,(size_t)r->corr_count,2))return SIZE_MAX;
        }
    }
    if(vertices>(size_t)INT_MAX/2 || faces>(size_t)INT_MAX)return SIZE_MAX;
    return apr_workspace_estimate(vertices,faces,witnesses,u->charts);
}

static void ahb_restore_join(const AhbState *s,const AhbPlan *p,AhbWork *work,
                             const AsmRepairOpts *base,double deadline,int threads,AhbFix *fix,AhbRestore *target)
{
    double started=ves_clock_sec();
    if(!ahb_restore_needed(s,p,target->best,started,deadline))return;
    /* Full restoration can cost much more than the base correction. Running
     * it in base-level waves starves ordinary joins before they converge.
     * Keep this refusal retryable by the existing escalation machinery. */
    if(!s->budget_level){fix->out.limited=1;return;}
    const AhbUnion *u=target->component;const AsmRun *run=s->run;
    size_t estimate=ahb_restore_workspace(s,u);
    if(!apr_workspace_check(base,estimate)){
        fprintf(stderr,"[assemble join restoration] deferred: workspace estimate %zu bytes\n",estimate);return;
    }
    AsmRepairOpts opts=*base;
    opts.deadline=ahb_restore_deadline(s,started,deadline);
    opts.threads=threads>0?threads:1;opts.regional=opts.admission=opts.source_trials=0;
    opts.stall_steps=ASM_REPAIR_HIERARCHY_STALL_STEPS;opts.stall_ratio=ASM_REPAIR_HIERARCHY_STALL_RATIO;
    /* Once original metrics and required seams pass, spend the remaining
     * allowance on contact separation. Large components otherwise consume
     * the complete deadline minimizing fitting energy before clearance gets
     * a turn. The complete original-face certificate remains unchanged. */
    opts.finish_clearance=opts.admission_incident_sources=1;
    opts.clearance_iterations=ASM_REGION_REFINE_ITERATIONS;
    opts.clearance_first=target->best->contact_edges && !target->best->seam_edges && !target->best->forced;
    ahb_restore_progress(&opts);
    /* (2026-11-03) end after a failed contact separation with contacts left (apr_solve): default ASM_REPAIR_RESTORE_GIVE_UP,
     * VES_ASSEMBLY_RESTORE_GIVE_UP=0 the A/B control */
    {static int give_up=-1;if(give_up<0){const char *e=getenv("VES_ASSEMBLY_RESTORE_GIVE_UP");give_up=e && *e?*e!='0':ASM_REPAIR_RESTORE_GIVE_UP;}
     opts.give_up_unseparated=give_up;}
    /* (2026-11-03, vesuvius-c-4c) end the seam closure when it stalls above the seam tolerance (apr_closure_stalled):
     * default ASM_REPAIR_CLOSURE_STALL, VES_ASSEMBLY_CLOSURE_STALL=0 the A/B control */
    {static int stall=-1;if(stall<0){const char *e=getenv("VES_ASSEMBLY_CLOSURE_STALL");stall=e && *e?*e!='0':ASM_REPAIR_CLOSURE_STALL;}
     opts.closure_stall=stall;}
    double work_used=target->work_spent;   /* (2026-11-02) deterministic work allowance (s->work_rate), 0 = off; shared with the re-flatten */
    if(s->work_rate>0){opts.work_limit=(s->restoration_seconds>0?s->restoration_seconds:ASM_REPAIR_HIERARCHY_RESTORE_SECONDS)*s->restore_work_rate;opts.work_used=&work_used;}
    else{opts.work_limit=0;opts.work_used=NULL;}
    Arena_T arena=Arena_new_sized((size_t)1<<24),scratch=Arena_new_sized((size_t)1<<20);
    AhbLocal local={0};AsmRepairStats stats={0};int adopted=0;size_t strict_bad=0;
    const char *reason="field_failed";
    if(ahb_local_build(arena,s,u->chart,u->charts,p->core,&p->motion,target->uv,work->local,1,opts.threads,&local))goto done;
    for(size_t k=0;k<u->charts;k++)target->seen[u->chart[k]]=1;
    if(!apr_workspace_check(&opts,apr_workspace_estimate(local.field->nv,local.field->nf,local.field->n_witness,local.charts))){
        reason="workspace";goto done;
    }
    if(ves_clock_sec()>=opts.deadline){fix->out.limited=1;reason="deadline_before_solve";goto done;}
    fix->out.levels++;if(u->charts>fix->out.band_max)fix->out.band_max=u->charts;
    if(s->work_budget)fprintf(stderr,"[assemble join restoration] %zu charts, %zu original faces; numerical steps and measured progress bound this solve\n",
        u->charts,local.field->nf);
    else fprintf(stderr,"[assemble join restoration] %zu charts, %zu original faces, %.3f s remaining\n",
        u->charts,local.field->nf,opts.deadline-ves_clock_sec());
    snprintf(apr_trace_key,sizeof apr_trace_key,"a%zu_c%zu_l%zu",p->anchor,p->core,s->budget_level);
    if(apr_trace_on())fprintf(stderr,"[restore trace] %s start charts %zu faces %zu seam_edges %zu contact_edges %zu contact_pairs %zu forced %zu released %zu "
        "violation %.9g contact_area %.9g t %.3f\n",apr_trace_key,u->charts,local.field->nf,target->best->seam_edges,target->best->contact_edges,
        target->best->contact_pairs,target->best->forced,target->best->released,target->best->violation,target->best->contact_area,ves_clock_sec());
    if(apr_solve(local.field,&opts,&stats)){reason="solve_failed";goto done;}
    fix->out.limited|=stats.deadline_reached;
    if(s->work_rate>0)fprintf(stderr,"[assemble join restoration] work %.0f of %.0f evaluated faces\n",work_used,opts.work_limit);
    for(size_t t=0;t<local.field->nf;t++){
        double j[4],lo,hi,det;AsmField_face(local.field,t,local.field->uv,j,&lo,&hi,&det);
        strict_bad+=!(det>0) || (opts.connection_metric_ratio>1 ?
            !AsmMetric_connection_bound(lo,hi,opts.connection_metric_ratio) : !AsmMetric_within25(lo,hi));
    }
    AhbMeasure measure={0};
    if(ahb_measure(scratch,&local,&measure) || !measure.complete){reason="incomplete_audit";goto done;}
    /* A complete restoration adds all the original material. Partial results
     * do not replace the fast path's retained field or its ejection decision. */
    if(strict_bad || measure.forced || measure.edges || measure.released){reason="partial";goto done;}
    AhbVerdict verdict={0};AhbEval trial={0};
    ahb_verdict_take(scratch,&local,&measure,&verdict);
    size_t nc=run->n_charts;uint8_t *conflict=ARENA_ALLOC(scratch,nc),*removed=ARENA_ALLOC(scratch,nc);
    size_t *label=ARENA_ALLOC(scratch,nc*sizeof *label);
    if(ahb_judge(scratch,s,u,&verdict,NULL,0,conflict,removed,label,&trial) ||
       !trial.complete || ahb_conflicts(&trial) || trial.removed_area || !ahb_better(&trial,target->best,s->contact_progress)){
        reason="union_refused";goto done;
    }
    for(size_t k=0;k<u->charts;k++){
        size_t c=u->chart[k],i=work->local[c],count=2*run->charts[c].nv;
        double *copy=ARENA_ALLOC(fix->arena,count*sizeof *copy);
        memcpy(copy,local.field->uv+2*local.field->vertex_offset[i],count*sizeof *copy);target->uv[c]=copy;
        target->conflict[c]=conflict[c];target->removed[c]=removed[c];target->label[c]=label[c];
    }
    *target->best=trial;adopted=1;reason="qualified";
done:
    if(s->work_rate>0)target->work_spent=work_used;
    fprintf(stderr,"[assemble join restoration] %s, adopted %d, strict bad faces %zu, stretch steps %zu, %.3f s%s%s\n",
        reason,adopted,strict_bad,stats.stretch_steps,ves_clock_sec()-started,stats.restoration_progress_stops?" (ladder ended by its measured pace)":"",
        stats.closure_stall_stops?" (closure ended by its stall)":"");
    if(stats.restoration_work_stops)fprintf(stderr,"[assemble join restoration] the ladder ended at a step-work-capped closure QP\n");
    if(apr_trace_on())fprintf(stderr,"[restore trace] %s done %s adopted %d strict_bad %zu seconds %.3f t %.3f\n",
        apr_trace_key,reason,adopted,strict_bad,ves_clock_sec()-started,ves_clock_sec());
    apr_trace_key[0]=0;
    ahb_local_clear(&local,work->local);Arena_dispose(&scratch);Arena_dispose(&arena);
}
