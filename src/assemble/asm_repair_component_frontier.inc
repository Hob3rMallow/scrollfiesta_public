/* Join already represented pieces using one complete field. No faces enter
 * or leave it, so refitting its contact tree after each accepted move is enough.
 * Every proposal still uses the original metric, seam and material guards. */
typedef struct AcfCandidate { size_t seam,moving,faces;double gain,priority; } AcfCandidate;
typedef struct AcfStats {
    size_t attempts,rigid_attempts,repair_attempts,joined,initial_candidates,refits;
    double seconds,candidate_seconds,refit_seconds;
    int exhausted,expired;
} AcfStats;

static double acf_growth_deadline(double started,double seconds)
{
    double work=seconds-ASM_REPAIR_SEQUENCE_FINALIZE_SEC;
    return started+work-fmin(ASM_REPAIR_COMPONENT_JOIN_SEC,ASM_REPAIR_COMPONENT_JOIN_WORK_FRACTION*work);
}

static int acf_order(const void *a,const void *b)
{
    const AcfCandidate *x=a,*y=b;
    if(x->priority!=y->priority)return x->priority>y->priority?-1:1;
    return x->seam<y->seam?-1:x->seam>y->seam;
}

static AcfCandidate *acf_queue(Arena_T arena,const AsmField *field,const uint8_t *tried,const double *cost,int repair,size_t cap,size_t *count)
{
    const AsmRun *run=field->run;size_t nc=run->n_charts;*count=0;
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
    AcfCandidate *queue=ARENA_ALLOC(arena,(field->n_seams?field->n_seams:1)*sizeof *queue);
    for(size_t i=0;i<field->n_seams;i++){
        const AsmFieldSeam *s=field->seams+i;const AsmRelation *r=run->rels+s->relation;
        if(tried[i]!=(repair?1:0) || !s->complete || !s->source_run ||
           (r->flags&(ASM_REL_DROPPED|ASM_REL_CONTACT|ASM_REL_CROSSWRAP)))continue;
        size_t a=apr_root(group,s->a),b=apr_root(group,s->b);
        if(a==b)continue;
        size_t moving=faces[a]<faces[b]?a:faces[a]>faces[b]?b:(a<b?b:a);
        if(!faces[moving] || faces[moving]>cap)continue;
        double gain=fmin(area[a],area[b]);if(!(gain>0) || !isfinite(gain))continue;
        /* Prefer connecting substantial area, discounted by moving work. */
        queue[(*count)++]=(AcfCandidate){i,moving,faces[moving],gain,gain/(sqrt((double)faces[moving])*(repair?fmax(1,cost[i]):1))};
    }
    qsort(queue,*count,sizeof *queue,acf_order);return queue;
}

static void acf_required(AsmField *field,size_t seam,int required)
{
    AsmFieldSeam *s=field->seams+seam;s->required=required;
    for(size_t k=0;k<s->count;k++)if(field->witness[s->first+k].valid)
        field->witness[s->first+k].required=required;
}

static int acf_solve(AsmRun *run,AsmField *field,const AsmRepairOpts *opts,AcfStats *out,FILE *ledger)
{
    memset(out,0,sizeof *out);double started=ves_clock_sec();int rc=-1,first=1;
    Arena_T arena=Arena_new();uint8_t *tried=ARENA_CALLOC(arena,field->n_seams?field->n_seams:1,1);
    double *cost=ARENA_CALLOC(arena,field->n_seams?field->n_seams:1,sizeof *cost);
    uint8_t *changed_charts=ARENA_CALLOC(arena,run->n_charts?run->n_charts:1,1);
    uint8_t *changed_faces=ARENA_CALLOC(arena,field->nf?field->nf:1,1);
    if(ledger && fputs("attempt,phase,relation,moving,estimated_connected_area_gain,moving_faces,kept,reason,seconds,initial_rms,final_rms,local_pairs,external_pairs,contact_regressions,collision_halo_charts,repair_seconds\n",ledger)<0)goto done;
    /* Survey every cheap rigid fit before spending the budget on deformation.
     * Then prioritize measured contact residue, not only the largest piece. */
    for(int repair=0;repair<2 && !apr_expired(opts);repair++)while(!apr_expired(opts)){
        Arena_Mark mark=Arena_save(arena);size_t count=0;
        AcfCandidate *queue=acf_queue(arena,field,tried,cost,repair,opts->patch_faces,&count);
        if(first){out->initial_candidates=count;first=0;}
        int changed=0;
        for(size_t i=0;i<count && !apr_expired(opts);i++){
            AcfCandidate q=queue[i];AsmFieldSeam *s=field->seams+q.seam;AsmRelation *r=run->rels+s->relation;
            uint32_t old_continuity=r->continuity;int old_required=s->required;
            tried[q.seam]=2;r->continuity|=ASM_CONT_REQUIRED;acf_required(field,q.seam,1);
            AsmRepairOpts local=*opts;
            if(opts->patch_seconds>0)local.deadline=opts->deadline>0?fmin(opts->deadline,ves_clock_sec()+opts->patch_seconds):ves_clock_sec()+opts->patch_seconds;
            AgpResult result;int kept=agp_attempt_repair(field,q.seam,q.moving,&local,&result,NULL,repair,changed_charts);
            if(!kept){r->continuity=old_continuity;acf_required(field,q.seam,old_required);}
            if(!repair && !kept && (!strcmp(result.reason,"local_contact_regression") || !strcmp(result.reason,"external_contact_regression"))){
                tried[q.seam]=1;cost[q.seam]=(double)result.contact_regressions;
            }
            if(repair)out->repair_attempts++;else out->rigid_attempts++;
            out->attempts++;out->candidate_seconds+=result.seconds;
            if(ledger && (fprintf(ledger,"%zu,%s,%zu,%zu,%.17g,%zu,%d,%s,%.17g,%.17g,%.17g,%zu,%zu,%zu,%zu,%.17g\n",
                out->attempts-1,repair?"repair":"rigid",s->relation,q.moving,q.gain,result.faces,kept,result.reason,result.seconds,
                result.initial_rms,result.final_rms,result.local_pairs,result.external_pairs,result.contact_regressions,
                result.halo_charts,result.repair_seconds)<0 || fflush(ledger)))goto done;
            fprintf(stderr,"[component frontier] %zu: relation %zu moving %zu, %s, %.3f seconds\n",out->attempts,s->relation,q.moving,result.reason,result.seconds);
            if(kept){
                out->joined++;changed=1;double refit_started=ves_clock_sec();
                memset(changed_faces,0,field->nf);
                for(size_t c=0;c<run->n_charts;c++)if(changed_charts[c])
                    memset(changed_faces+field->face_offset[c],1,run->charts[c].nf);
                if(AsmContacts_refit_changed(field->contacts,field->uv,changed_faces))goto done;
                out->refits++;out->refit_seconds+=ves_clock_sec()-refit_started;
                break; /* Recompute complete protected groups in the new state. */
            }
        }
        Arena_restore(arena,mark);
        if(!changed){out->exhausted=repair && !apr_expired(opts);break;}
    }
    if(out->joined && AsmField_commit(field,run))goto done;
    rc=0;
done:
    out->expired=apr_expired(opts);out->seconds=ves_clock_sec()-started;Arena_dispose(&arena);return rc;
}

/* A dedicated continuation can budget useful joining work independently of
 * the full-box load, contact-field construction and independent final audit. */
static double acf_case_deadline(double started,double ready,double seconds,int work_budget)
{
    return work_budget?ready+seconds:started+seconds-ASM_REPAIR_SEQUENCE_FINALIZE_SEC;
}

static int acf_case(const char *input,const char *dir,double seconds,int work_budget)
{
    if(!input || !dir || !(seconds>(work_budget?0:ASM_REPAIR_SEQUENCE_FINALIZE_SEC)) || !isfinite(seconds))return -1;
    double started=ves_clock_sec();Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
    int rc=-1;FILE *ledger=NULL,*report=NULL;char path[2048];
    if(AsmStore_read_run(input,&run) || !run.continuity_ready)goto done;
    ves_mkdir(dir);snprintf(path,sizeof path,"%s/component_frontier.csv",dir);ledger=fopen(path,"wb");if(!ledger)goto done;
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.patch_faces=ASM_REPAIR_COMPONENT_PATCH_FACES;
    opts.patch_field_faces=ASM_REPAIR_COMPONENT_FIELD_FACES;
    opts.patch_bytes=ASM_REPAIR_COMPONENT_PATCH_BYTES;
    opts.patch_seconds=ASM_REPAIR_COMPONENT_PATCH_SEC;
    opts.deadline=work_budget?0:acf_case_deadline(started,started,seconds,0);
    double field_started=ves_clock_sec();AsmField_threads(24);AsmField *field=AsmField_new_local(arena,&run,NULL,NULL);
    if(!field)goto done;
    /* Texture packing is not physical adjacency. Give each protected source
     * frame room before fitting joins; keep full collision checks afterwards.
     * Required paths through absent charts also stay in one protected frame. */
    AnpStats separated;double separate_started=ves_clock_sec();
    snprintf(path,sizeof path,"%s/component_work_frames.csv",dir);FILE *frames=fopen(path,"wb");if(!frames)goto done;
    int separated_ok=anp_pack(&run,field,ASM_REPAIR_COMPONENT_FRAME_GAP,opts.deadline,&separated,frames);
    if(fclose(frames))separated_ok=0;
    fprintf(stderr,"[component frames] %zu frames, %s, %.3f seconds\n",separated.regions,separated.reason,separated.seconds);
    if(!separated_ok)goto done;
    double separate_seconds=ves_clock_sec()-separate_started;
    if(AsmField_build_contacts(field) || AsmContacts_refit(field->contacts,field->uv))goto done;
    double field_seconds=ves_clock_sec()-field_started;AcfStats stats;
    double ready=ves_clock_sec();opts.deadline=acf_case_deadline(started,ready,seconds,work_budget);
    fprintf(stderr,"[component budget] setup %.3f seconds, joining allowance %.3f seconds, scope %s\n",
            ready-started,fmax(0,opts.deadline-ready),work_budget?"joining work":"total including finalize reserve");
    if(acf_solve(&run,field,&opts,&stats,ledger))goto done;
    if(fclose(ledger)){ledger=NULL;goto done;}ledger=NULL;
    /* All collision queries are finished. Pack connected unions together,
     * preserving their seams, then independently audit the resulting field. */
    double finalize_started=ves_clock_sec();
    field->contacts=NULL;if(!apf_pack_mode(&run,field,dir,1))goto done;
    snprintf(path,sizeof path,"%s/proposal.asr",dir);AsmAuditStats audit={0};
    if(AsmStore_write_run(path,&run) || AsmAudit_checkpoint(&run,dir,&audit))goto done;
    snprintf(path,sizeof path,"%s/component_frontier.json",dir);report=fopen(path,"wb");if(!report)goto done;
    double wall=ves_clock_sec()-started;
    char total_budget[64];
    if(work_budget)strcpy(total_budget,"null");else snprintf(total_budget,sizeof total_budget,"%.17g",seconds);
    int okay=fprintf(report,"{\"schema\":\"native-component-frontier-v1\",\"diagnostic_only\":true,\"attempts\":%zu,\"rigid_attempts\":%zu,\"repair_attempts\":%zu,\"joined\":%zu,"
        "\"initial_candidates\":%zu,\"field_builds\":1,\"field_seconds\":%.17g,\"working_frame_seconds\":%.17g,\"refits\":%zu,\"refit_seconds\":%.17g,"
        "\"candidate_seconds\":%.17g,\"work_seconds\":%.17g,\"single_pass_exhausted\":%s,\"work_deadline_reached\":%s,"
        "\"budget_scope\":\"%s\",\"requested_budget_seconds\":%.17g,\"setup_seconds\":%.17g,"
        "\"finalize_seconds\":%.17g,\"wall_seconds\":%.17g,\"within_requested_budget\":%s,"
        "\"total_budget_seconds\":%s,\"within_total_budget\":%s,\"geometry_qualified\":%s}\n",
        stats.attempts,stats.rigid_attempts,stats.repair_attempts,stats.joined,stats.initial_candidates,field_seconds,separate_seconds,stats.refits,stats.refit_seconds,
        stats.candidate_seconds,stats.seconds,stats.exhausted?"true":"false",stats.expired?"true":"false",
        work_budget?"joining_work":"total",seconds,ready-started,ves_clock_sec()-finalize_started,wall,
        (work_budget?stats.seconds:wall)<=seconds?"true":"false",total_budget,
        work_budget?"null":wall<=seconds?"true":"false",audit.geometry_qualified?"true":"false")>=0;
    if(fclose(report))okay=0;report=NULL;if(okay)rc=0;
done:
    if(ledger)fclose(ledger);if(report)fclose(report);Arena_dispose(&arena);return rc;
}

int AsmRepair_component_frontier_case(const char *input,const char *dir,double seconds)
{ return acf_case(input,dir,seconds,0); }

int AsmRepair_component_frontier_work_case(const char *input,const char *dir,double seconds)
{ return acf_case(input,dir,seconds,1); }
