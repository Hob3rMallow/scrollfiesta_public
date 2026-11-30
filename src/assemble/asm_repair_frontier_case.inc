/* Diagnostic source growth at the original-chart boundary. Production
 * admission still uses complete missing components. Nothing here weakens
 * an emitted face's metric, seam, ownership or collision certificate. */
/* ASM_FRONTIER_CLOSURE_FIRST: with rigid-first growth, a candidate's next
 * action is its rigid attempt at its current anchor count, else its repair;
 * candidates go by anchor count first and, at equal anchors, rigid before
 * repair and then by area.  A chart between two fronts is repaired while
 * their disagreement is still small. */
static const int apf_closure_first=ASM_FRONTIER_CLOSURE_FIRST;
/* ASM_FRONTIER_COMPACT: at equal anchors and action, the chart that has been a
 * candidate longest (`since`, the attempt count when it gained its first
 * anchor) goes before a larger one, so the front advances evenly instead of
 * growing tendrils around charts it keeps passing over. */
static const int apf_compact=ASM_FRONTIER_COMPACT;

static size_t apf_next_policy(const AsmRun *run,const size_t *anchors,const size_t *tried,const size_t *rigid_tried,
                              const size_t *required,const size_t *since,int selected,int rigid_first,int closure_first,int *rigid)
{
    *rigid=0;
    if(closure_first && rigid_first){
        for(int strength=0;strength<(required?2:1);strength++){
            size_t best=SIZE_MAX;int best_cheap=0;
            for(size_t c=0;c<run->n_charts;c++){
                if(required && !!required[c]!=(strength==0))continue;
                if(AsmChart_registered(run->charts+c) || (selected>=0?(int)c!=selected:!anchors[c]))continue;
                int cheap=rigid_tried[c]!=anchors[c];
                if(!cheap && tried[c]==anchors[c])continue;
                int older=since && best!=SIZE_MAX && since[c]<since[best],same=!since || best==SIZE_MAX || since[c]==since[best];
                if(best==SIZE_MAX || anchors[c]>anchors[best] || (anchors[c]==anchors[best] &&
                   (cheap>best_cheap || (cheap==best_cheap && (older || (same && run->charts[c].area3d>run->charts[best].area3d)))))){best=c;best_cheap=cheap;}
            }
            if(best!=SIZE_MAX){*rigid=best_cheap;return best;}
        }
        return SIZE_MAX;
    }
    for(int strength=0;strength<(required?2:1);strength++)for(int pass=0;pass<(rigid_first?2:1);pass++){
        int cheap=rigid_first && pass==0;const size_t *seen=cheap?rigid_tried:tried;
        size_t best=SIZE_MAX;
        for(size_t c=0;c<run->n_charts;c++){
            if(required && !!required[c]!=(strength==0))continue;
            if(AsmChart_registered(run->charts+c) || (selected>=0?(int)c!=selected:!anchors[c]) || seen[c]==anchors[c])continue;
            if(best==SIZE_MAX || anchors[c]>anchors[best] ||
               (anchors[c]==anchors[best] && run->charts[c].area3d>run->charts[best].area3d))best=c;
        }
        if(best!=SIZE_MAX){*rigid=cheap;return best;}
    }
    return SIZE_MAX;
}

static size_t apf_next_ordered(const AsmRun *run,const size_t *anchors,const size_t *tried,
                              const size_t *rigid_tried,const size_t *required,int selected,int rigid_first,int *rigid)
{return apf_next_policy(run,anchors,tried,rigid_tried,required,NULL,selected,rigid_first,apf_closure_first,rigid);}

static size_t apf_next(const AsmRun *run,const size_t *anchors,const size_t *tried,
                       const size_t *rigid_tried,int selected,int rigid_first,int *rigid)
{return apf_next_ordered(run,anchors,tried,rigid_tried,NULL,selected,rigid_first,rigid);}

static void apf_anchors(const AsmRun *run,size_t *anchors,size_t *required,int required_only)
{
    memset(anchors,0,run->n_charts*sizeof *anchors);
    if(required)memset(required,0,run->n_charts*sizeof *required);
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!apa_source(r))continue;
        int obligation=apa_required_source(r);if(required_only && !obligation)continue;
        int a=AsmChart_registered(run->charts+r->a),b=AsmChart_registered(run->charts+r->b);
        if(a!=b){size_t c=(size_t)(a?r->b:r->a);anchors[c]++;if(required && obligation)required[c]++;}
    }
}

/* The source component can extend through missing charts to distant pieces.
 * A focused pass advances only from the chosen represented piece and its
 * accepted successors, never from an optional anchor on another piece. */
static void apf_scope_support(const AsmRun *run,const uint8_t *targets,uint8_t *supported)
{
    memset(supported,0,run->n_charts);
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!apa_required_source(r))continue;
        int a=AsmChart_registered(run->charts+r->a),b=AsmChart_registered(run->charts+r->b);
        if(a!=b && targets[a?r->a:r->b])supported[a?r->b:r->a]=1;
    }
}

/* owners, when supplied, packs each chart with its certified frame
 * (anp_pack_layout); NULL groups charts by the seams they satisfy. */
static int apf_pack_mode_until(AsmRun *run,AsmField *field,const char *dir,int align,double deadline,const size_t *owners,
                               AnpStats *result)
{
    char path[2048];ves_mkdir(dir);snprintf(path,sizeof path,"%s/region_pack.csv",dir);
    FILE *file=fopen(path,"wb");if(!file)return 0;AnpStats packed;memset(&packed,0,sizeof packed);
    int okay=owners?anp_pack_layout(run,field,512,deadline,&packed,file,align,NULL,owners,NULL,NULL):
        align?anp_pack_mode(run,field,512,deadline,&packed,file,1):anp_pack(run,field,512,deadline,&packed,file);
    if(fclose(file))okay=0;
    snprintf(path,sizeof path,"%s/region_pack.json",dir);file=fopen(path,"wb");if(!file)return 0;
    if(fprintf(file,"{\"kept\":%s,\"reason\":\"%s\",\"first_bad_chart\":%d,\"regions\":%zu,\"charts\":%zu,\"faces\":%zu,"
        "\"passing_before\":%zu,\"passing_after\":%zu,\"gap\":%.17g,\"width\":%.17g,\"height\":%.17g,\"seconds\":%.17g,\"scan_z_aligned\":%s}\n",
        packed.kept?"true":"false",packed.reason,packed.first_bad_chart,packed.regions,packed.charts,packed.faces,packed.passing_before,packed.passing_after,
        packed.gap,packed.width,packed.height,packed.seconds,align?"true":"false")<0)okay=0;
    if(result)*result=packed;
    if(fclose(file))okay=0;return okay;
}

static int apf_pack_mode(AsmRun *run,AsmField *field,const char *dir,int align)
{return apf_pack_mode_until(run,field,dir,align,ves_clock_sec()+60,NULL,NULL);}

static int apf_pack(AsmRun *run,AsmField *field,const char *dir)
{return apf_pack_mode(run,field,dir,0);}

/* A fresh diagnostic uses the checkpoint as a chart inventory. Keep source
 * geometry, intrinsic maps, exclusions and all obligations; discard only
 * its previous placement. The input file and installed strategy stay intact. */
static size_t apf_clear_placement(AsmRun *run)
{
    size_t before=0;
    for(size_t c=0;c<run->n_charts;c++){
        AsmChart *ch=run->charts+c;before+=AsmChart_registered(ch)!=0;
        ch->placed=0;ch->placement_state=ASM_PLACE_NONE;ch->placed_uv=NULL;
        ch->placement_parent=-1;ch->placement_support=0;ch->placement_rms=0;
        ch->pose_x=ch->pose_y=ch->pose_theta=0;
    }
    return before;
}

static int apf_run_scoped(const char *input,const char *dir,double seconds,int iterations,int selected,int policy,int clearance_method,double seed_minimum_area,double growth_gap,
                   AsmRun *shared,double shared_deadline,ApaFailureCache *cache,int seed_mode,int threads,const uint8_t *targets)
{
    if(seed_mode<0 || seed_mode>2 || (seed_mode==2 && shared) || threads<0 || threads>128)return -1;
    int seed_required=seed_mode!=0,required_growth=seed_required || targets!=NULL;
    if((!input && !shared) || !dir || !(seconds>0) || !isfinite(seconds) || iterations<0 || iterations>256 || selected<-1 || policy<0 || policy>8 || clearance_method<0 || clearance_method>3)return -1;
    double started=ves_clock_sec();Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
    int rc=-1;FILE *log=NULL,*trace=NULL;ApaOverlay overlay={0};overlay.arena=arena;overlay.batched=1;
    overlay.query_scaled_budget=policy>=7;
    if(shared)run=*shared;else if(AsmStore_read_run(input,&run))goto done;
    if(!run.continuity_ready)goto done;
    size_t reset_registered=seed_mode==2?apf_clear_placement(&run):0;
    size_t nc=run.n_charts;
    if(selected>=0 && ((size_t)selected>=nc || AsmChart_registered(run.charts+selected)))goto done;
    for(size_t i=0;i<run.n_rels;i++)if(run.rels[i].a<0 || run.rels[i].b<0 ||
        (size_t)run.rels[i].a>=nc || (size_t)run.rels[i].b>=nc)goto done;
    /* Zero is a region worker: its caller sets the shared field build
     * policy once before starting workers. Never write that policy here. */
    if(threads)AsmField_threads(threads);
    AnsStats seeds={0};int pack_after=seed_minimum_area>0 && growth_gap>0;
    if(seed_minimum_area>0){
        char seed_path[2048];ves_mkdir(dir);snprintf(seed_path,sizeof seed_path,"%s/source_seeds.csv",dir);
        FILE *seed_log=fopen(seed_path,"wb");if(!seed_log)goto done;
        double seed_deadline=ves_clock_sec()+60;if(shared_deadline>0)seed_deadline=fmin(seed_deadline,shared_deadline);
        int seed_rc=ans_seed_mode(&run,seed_minimum_area,pack_after?growth_gap:512,seed_deadline,seed_required,&seeds,seed_log);
        if(fclose(seed_log))seed_rc=-1;if(seed_rc)goto done;
    }
    AsmField *incumbent=policy==6 && !pack_after?AsmField_new_local(arena,&run,NULL,NULL):AsmField_new(arena,&run);if(!incumbent)goto done;
    if(policy==6 && !pack_after && (!apf_pack(&run,incumbent,dir) || AsmField_build_contacts(incumbent)))goto done;
    AsmChart *original=ARENA_ALLOC(arena,nc*sizeof *original);memcpy(original,run.charts,nc*sizeof *original);
    AsmContacts_threads(incumbent->contacts,threads?threads:1);
    /* These UVs never change. Reuse their certified boxes for each exterior
     * query instead of rescanning the complete crop for every candidate. */
    if(AsmContacts_refit(incumbent->contacts,incumbent->uv))goto done;
    ApaBox *boxes=ARENA_ALLOC(arena,nc*sizeof *boxes);apa_chart_boxes(&run,boxes);
    uint8_t *core=ARENA_CALLOC(arena,nc,1);
    uint8_t *supported=targets?ARENA_CALLOC(arena,nc,1):NULL;
    size_t *anchors=ARENA_CALLOC(arena,nc,sizeof *anchors),*tried=ARENA_ALLOC(arena,nc*sizeof *tried);
    size_t *rigid_tried=ARENA_ALLOC(arena,nc*sizeof *rigid_tried);
    size_t *required=policy==8?ARENA_CALLOC(arena,nc,sizeof *required):NULL;
    size_t *since=apf_compact?ARENA_ALLOC(arena,nc*sizeof *since):NULL;   /* first candidacy, in attempts */
    for(size_t c=0;c<nc;c++){tried[c]=rigid_tried[c]=SIZE_MAX;if(since)since[c]=SIZE_MAX;}
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.compact=1;opts.threads=threads?threads:1;
    opts.admission_failure_cache=cache;
    opts.iterations=iterations;opts.clearance_iterations=opts.closure_iterations=0;opts.admission_rounds=1;
    if(policy>=3){opts.clearance_iterations=iterations;opts.clearance_method=clearance_method;}
    opts.regional=opts.source_trials=0;opts.patch_seconds=selected>=0?seconds:5;
    double search_start=ves_clock_sec();opts.deadline=search_start+seconds;
    if(shared_deadline>0)opts.deadline=fmin(opts.deadline,shared_deadline);
    if(!threads)opts.admission_solver_deadline=opts.deadline;
    AsmRepairStats stats={0};size_t attempts=0,rigid_attempts=0,rigid_admitted=0;double added_area=0,rigid_seconds=0,rigid_area=0,solver_seconds=0,solver_wait_seconds=0;
    char path[2048];ves_mkdir(dir);snprintf(path,sizeof path,"%s/frontier_admission.csv",dir);
    log=fopen(path,"wb");if(!log)goto done;
    if(fputs("chart,area,known_source_relations,accepted,reason,context_charts,field_faces,seconds,anchor_relation,schedule,cache_hit,solver_seconds,solver_wait_seconds\n",log)<0)goto done;
    snprintf(path,sizeof path,"%s/frontier_admission_trace.jsonl",dir);
    trace=fopen(path,"wb");if(!trace)goto done;
    while(!apr_expired(&opts)){
        if(selected>=0 && attempts && policy<4)break;
        /* Independent required frames grow through their own obligations.
         * An optional hop must not start a second piece inside such a frame. */
        apf_anchors(&run,anchors,required,required_growth);
        /* Scope only target selection. Every exterior chart remains in the
         * immutable incumbent and in the original source obligations. */
        if(targets){
            apf_scope_support(&run,targets,supported);
            for(size_t c=0;c<nc;c++)if(!targets[c] || !supported[c])tried[c]=rigid_tried[c]=anchors[c];
        }
        if(since)for(size_t c=0;c<nc;c++)if(anchors[c] && since[c]==SIZE_MAX)since[c]=attempts;
        int rigid=0;
        size_t best=apf_next_policy(&run,anchors,tried,rigid_tried,required,since,selected,policy>=4,apf_closure_first,&rigid);
        if(best==SIZE_MAX)break;
        if(rigid)rigid_tried[best]=anchors[best];else tried[best]=anchors[best];
        core[best]=1;
        AsmRepairOpts local=opts;local.deadline=fmin(opts.deadline,ves_clock_sec()+opts.patch_seconds);
        /* Drain complete rigid admission attempts before spending time on
         * deformation. An admitted chart exposes new cheap continuations,
         * which take priority immediately, even during the repair phase. */
        if(rigid)local.iterations=local.clearance_iterations=local.closure_iterations=0;
        size_t choice=policy>=2?apa_next_frontier_anchor(&run,core,SIZE_MAX):SIZE_MAX;
        do{
            size_t fixed=0;const char *reason="";ApaReport report={0};
            long long relation=choice==SIZE_MAX?-1LL:(long long)choice;
            const char *schedule=rigid?"rigid":"repair";
            fprintf(trace,"{\"phase\":\"begin\",\"chart\":%zu,\"known_source_relations\":%zu,\"anchor_relation\":%lld,\"schedule\":\"%s\"}\n",best,anchors[best],relation,schedule);
            int frontier=!rigid && policy>=3?(policy>=5?4:3):policy?2:1;
            int accepted=apa_attempt_anchor(&run,&local,core,&fixed,&stats,&reason,trace,boxes,incumbent,&overlay,&report,frontier,choice);
            solver_seconds+=report.solver_seconds;solver_wait_seconds+=report.solver_wait_seconds;
            attempts++;
            if(rigid){rigid_attempts++;rigid_seconds+=report.sec;if(accepted){rigid_admitted++;rigid_area+=run.charts[best].area3d;}}
            if(accepted){added_area+=run.charts[best].area3d;apa_chart_box(run.charts+best,boxes+best);}
            fprintf(stderr,"[admission frontier] chart %zu: %s; %zu accepted, %.3f s\n",best,reason,stats.admitted_charts,report.sec);
            if(fprintf(log,"%zu,%.17g,%zu,%d,%s,%zu,%zu,%.9g,%lld,%s,%d,%.9g,%.9g\n",best,run.charts[best].area3d,anchors[best],accepted,reason,
                       report.context_charts,report.field_faces,report.sec,relation,schedule,report.cache_hit,report.solver_seconds,report.solver_wait_seconds)<0 || fflush(log))goto done;
            if(fprintf(trace,"{\"phase\":\"result\",\"chart\":%zu,\"accepted\":%s,\"reason\":\"%s\",\"seconds\":%.17g}\n",
                       best,accepted?"true":"false",reason,report.sec)<0 || fflush(trace))goto done;
            if(accepted || choice==SIZE_MAX || policy<2)break;
            choice=apa_next_frontier_anchor(&run,core,choice);
        }while(choice!=SIZE_MAX && !apr_expired(&local));
        core[best]=0;
    }
    double search_seconds=ves_clock_sec()-search_start;
    int expired=apr_expired(&opts);
    if(fclose(log)){log=NULL;goto done;}log=NULL;
    if(fclose(trace)){trace=NULL;goto done;}trace=NULL;
    for(size_t c=0;c<nc;c++)if(AsmChart_registered(original+c) && memcmp(original+c,run.charts+c,sizeof *original)){
        fprintf(stderr,"[admission frontier] fixed chart %zu changed; output refused\n",c);goto done;
    }
    int produce=selected<0 || stats.admitted_charts>0, audited=produce && !shared;
    AsmAuditStats audit={0};
    if(produce){
        /* Growing components need free space around their roots. Pack their
         * completed footprints only after growth, preserving every required
         * path and passing seam under the same translation certificate. */
        if(pack_after){
            AsmField *final=AsmField_new_local(arena,&run,NULL,NULL);
            if(!final || !apf_pack(&run,final,dir))goto done;
        }
    }
    if(audited){
        snprintf(path,sizeof path,"%s/proposal.asr",dir);if(AsmStore_write_run(path,&run))goto done;
        if(AsmAudit_checkpoint(&run,dir,&audit))goto done;
        AsmChart *display=ARENA_ALLOC(arena,nc*sizeof *display);memcpy(display,run.charts,nc*sizeof *display);
        for(size_t c=0;c<nc;c++){display[c].placed=AsmChart_registered(display+c);display[c].component=0;}
        snprintf(path,sizeof path,"%s/proposal.png",dir);
        if(AsmReport_layout_png(arena,path,display,nc,NULL,0,1,8192,1))goto done;
    }
    snprintf(path,sizeof path,"%s/frontier_admission.json",dir);FILE *summary=fopen(path,"wb");if(!summary)goto done;
    int okay=fprintf(summary,"{\"schema\":\"original-chart-admission-frontier-v1\",\"diagnostic_only\":true,"
        "\"attempts\":%zu,\"admitted_charts\":%zu,\"added_chart_area\":%.17g,\"iterations\":%d,"
        "\"search_budget_seconds\":%.17g,\"search_seconds\":%.17g,\"budget_exhausted\":%s,"
        "\"overlay_batched\":true,\"overlay_build_seconds\":%.17g,\"overlay_rebuilds\":%zu,\"overlay_rebuilt_faces\":%zu,\"query_scaled_budget\":%s,"
        "\"selected_chart\":%d,\"obligation_policy\":\"%s\",\"clearance_method\":%d,"
        "\"schedule\":\"%s\",\"required_first\":%s,\"contact_polish\":%s,\"region_packing\":%s,\"rigid_attempts\":%zu,\"rigid_admitted\":%zu,\"rigid_seconds\":%.17g,\"rigid_added_area\":%.17g,"
        "\"seeded_charts\":%zu,\"seeded_area\":%.17g,\"seed_regions\":%zu,\"seed_minimum_region_area\":%.17g,\"seed_seconds\":%.17g,\"seed_deadline_reached\":%s,\"growth_gap\":%.17g,\"packing_after_growth\":%s,\"seed_deferred_regions\":%zu,"
        "\"seed_required_components\":%s,\"required_only_growth\":%s,\"restarted_placement\":%s,\"reset_registered_charts\":%zu,"
        "\"solver_seconds\":%.17g,\"solver_wait_seconds\":%.17g,\"serialized_solver_only\":%s,"
        "\"audit_performed\":%s,\"wall_seconds\":%.17g,\"geometry_qualified\":%s}\n",attempts,stats.admitted_charts,added_area,iterations,
        seconds,search_seconds,expired?"true":"false",overlay.build_seconds,overlay.rebuilds,overlay.rebuilt_faces,overlay.query_scaled_budget?"true":"false",
        selected,policy>=3?"obstacles":policy==2?"alternatives":policy?"selected":"all",opts.clearance_method,
        policy>=4?"rigid_first":"single_phase",required?"true":"false",policy>=5?"true":"false",policy==6 || pack_after?"true":"false",rigid_attempts,rigid_admitted,rigid_seconds,rigid_area,
        seeds.seeds,seeds.seeded_area,seeds.regions,seed_minimum_area,seeds.seconds,seeds.expired?"true":"false",growth_gap,pack_after?"true":"false",seeds.deferred_regions,
        seed_required?"true":"false",required_growth?"true":"false",seed_mode==2?"true":"false",reset_registered,
        solver_seconds,solver_wait_seconds,opts.admission_solver_deadline>0?"true":"false",
        audited?"true":"false",ves_clock_sec()-started,audit.geometry_qualified?"true":"false")>=0;
    if(fclose(summary))okay=0;if(okay){rc=0;if(shared)*shared=run;}
done:
    if(log)fclose(log);if(trace)fclose(trace);apa_overlay_clear(&overlay);Arena_dispose(&arena);return rc;
}

static int apf_run(const char *input,const char *dir,double seconds,int iterations,int selected,int policy,int clearance_method,double seed_minimum_area,double growth_gap,
                   AsmRun *shared,double shared_deadline,ApaFailureCache *cache,int seed_mode,int threads)
{ return apf_run_scoped(input,dir,seconds,iterations,selected,policy,clearance_method,seed_minimum_area,growth_gap,
                        shared,shared_deadline,cache,seed_mode,threads,NULL); }

int AsmRepair_frontier_case(const char *input,const char *dir,double seconds,int iterations,int selected,int policy,int clearance_method)
{ return apf_run(input,dir,seconds,iterations,selected,policy,clearance_method,0,0,NULL,0,NULL,0,24); }

int AsmRepair_seed_frontier_case(const char *input,const char *dir,double seconds,double minimum_area,double growth_gap)
{
    if(!(minimum_area>0) || !isfinite(minimum_area) || growth_gap<0 || !isfinite(growth_gap))return -1;
    return apf_run(input,dir,seconds,2,-1,6,2,minimum_area,growth_gap,NULL,0,NULL,0,24);
}

int AsmRepair_required_seed_frontier_case(const char *input,const char *dir,double seconds,double minimum_area,double growth_gap)
{
    if(!(minimum_area>0) || !isfinite(minimum_area) || !(growth_gap>0) || !isfinite(growth_gap))return -1;
    return apf_run(input,dir,seconds,2,-1,8,2,minimum_area,growth_gap,NULL,0,NULL,1,24);
}

int AsmRepair_required_layout_case(const char *input,const char *dir,double seconds,double minimum_area,double growth_gap)
{
    if(!(minimum_area>0) || !isfinite(minimum_area) || !(growth_gap>0) || !isfinite(growth_gap))return -1;
    return apf_run(input,dir,seconds,2,-1,8,2,minimum_area,growth_gap,NULL,0,NULL,2,24);
}

/* Rebuild the saved admission sequence without repeating placement, repair
 * or a full-field audit. This measures only the geometry bookkeeping; it
 * neither generates a new sheet nor qualifies the input checkpoint. */
int AsmRepair_overlay_case(const char *input,const char *ledger,const char *output,int batched)
{
    if(!input || !ledger || !output || batched<0 || batched>1)return -1;
    double started=ves_clock_sec();Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
    int rc=-1;FILE *rows=NULL;size_t accepted=0;ApaOverlay overlay={0};overlay.arena=arena;overlay.batched=batched;
    if(AsmStore_read_run(input,&run))goto done;
    rows=fopen(ledger,"rb");if(!rows)goto done;
    char line[2048];
    const char header[]="chart,area,known_source_relations,accepted,";
    if(!fgets(line,sizeof line,rows) || strncmp(line,header,sizeof header-1))goto done;
    uint8_t *core=ARENA_CALLOC(arena,run.n_charts,1),*seen=ARENA_CALLOC(arena,run.n_charts,1);
    while(fgets(line,sizeof line,rows)){
        size_t chart=0,anchors=0;double area=0;int keep=0;
        if(sscanf(line,"%zu,%lf,%zu,%d,",&chart,&area,&anchors,&keep)!=4 || chart>=run.n_charts || (keep!=0 && keep!=1))goto done;
        if(!keep)continue;
        if(seen[chart] || !AsmChart_registered(run.charts+chart))goto done;
        core[chart]=1;
        if(apa_overlay_add(&overlay,&run,core))goto done;
        core[chart]=0;seen[chart]=1;accepted++;
    }
    if(ferror(rows) || !accepted)goto done;
    FILE *report=fopen(output,"wb");if(!report)goto done;
    int okay=fprintf(report,"{\"schema\":\"admission-overlay-profile-v1\",\"method\":\"%s\","
        "\"charts\":%zu,\"faces\":%zu,\"vertices\":%zu,\"build_seconds\":%.17g,"
        "\"rebuilds\":%zu,\"rebuilt_faces\":%zu,\"wall_seconds\":%.17g}\n",
        batched?"batched":"whole",accepted,overlay.nf,overlay.nv,overlay.build_seconds,overlay.rebuilds,overlay.rebuilt_faces,ves_clock_sec()-started)>=0;
    if(fclose(report))okay=0;if(okay)rc=0;
done:
    if(rows)fclose(rows);apa_overlay_clear(&overlay);Arena_dispose(&arena);return rc;
}
