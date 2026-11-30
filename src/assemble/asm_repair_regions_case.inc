/* Build independent REQUIRED source regions with private placement state.
 * The inventory and physical observations are borrowed read-only. Rigid
 * admissions run concurrently; apf_run serializes the legacy deformation
 * solver. Publish disjoint original-chart owners, pack, then audit once. */
#include "asm_repair_region_delta.inc"

/* ASM_REGION_RESEED through a variable: a constant loop guard is a warning. */
static const int agr_reseed_enabled=ASM_REGION_RESEED;

static int agr_one(const AsmRun *source,const size_t *group,const AnsRegion *region,
                   const char *dir,double deadline,Arena_T retained,AsmChart *placed,
                   uint32_t *continuity,AgrResult *out)
{
    double started=ves_clock_sec();memset(out,0,sizeof *out);out->root=region->root;out->area=region->area;
    out->status=1;for(int d=0;d<2;d++){out->lo[d]=DBL_MAX;out->hi[d]=-DBL_MAX;}
    if(ves_clock_sec()>=deadline){out->status=2;return 0;}
    Arena_T arena=Arena_new();AsmRun trial=*source;trial.arena=arena;int rc=-1;
    trial.charts=ARENA_ALLOC(arena,source->n_charts*sizeof *trial.charts);
    memcpy(trial.charts,source->charts,source->n_charts*sizeof *trial.charts);
    trial.rels=ARENA_ALLOC(arena,source->n_rels*sizeof *trial.rels);
    memcpy(trial.rels,source->rels,source->n_rels*sizeof *trial.rels);
    /* Only the private seed inventory is masked. Required growth cannot
     * cross this graph component, including paths through excluded charts. */
    for(size_t c=0;c<source->n_charts;c++)if(group[c]!=region->root)trial.charts[c].flags|=ASM_CHART_EXTRAS;
    char path[2048];ves_mkdir(dir);snprintf(path,sizeof path,"%s/source_seeds.csv",dir);
    FILE *seed_log=fopen(path,"wb");if(!seed_log)goto done;
    AnsStats seeded={0};int seed_rc=ans_seed_mode(&trial,1,512,deadline,1,&seeded,seed_log);
    if(fclose(seed_log))seed_rc=-1;if(seed_rc)goto done;
    out->seeds=seeded.seeds;
    if(!seeded.seeds){out->status=seeded.expired?2:3;rc=0;goto done;}
    if(seeded.seeds!=1)goto done;
    if(apf_run(NULL,dir,fmax(.001,deadline-ves_clock_sec()),2,-1,8,2,0,0,&trial,deadline,NULL,1,0))goto done;
    /* Opt-in (ASM_REGION_RESEED): once the frontier is exhausted, the
     * largest unplaced remainder of the region gets its own seed, beyond the
     * placed material, and grows in its own directory.  The pieces share one
     * region frame; their mutual seams stay unsatisfied, like any refusal. */
    for(int piece=1;agr_reseed_enabled && piece<ASM_REGION_RESEED_MAX_PIECES && ves_clock_sec()<deadline;piece++){
        char piece_dir[2048];
        if(snprintf(piece_dir,sizeof piece_dir,"%s/piece_%d",dir,piece)>=(int)sizeof piece_dir)goto done;
        ves_mkdir(piece_dir);snprintf(path,sizeof path,"%s/source_seeds.csv",piece_dir);
        FILE *piece_log=fopen(path,"wb");if(!piece_log)goto done;
        AnsStats more={0};int more_rc=ans_reseed(&trial,ASM_REGION_RESEED_MIN_AREA,512,deadline,&more,piece_log);
        if(fclose(piece_log))more_rc=-1;if(more_rc)goto done;
        if(!more.seeds)break;
        out->seeds+=more.seeds;
        if(apf_run(NULL,piece_dir,fmax(.001,deadline-ves_clock_sec()),2,-1,8,2,0,0,&trial,deadline,NULL,1,0))goto done;
    }
    /* Preserve every existing source observation and obligation. New
     * intrachart cuts and remapped endpoints require independent validation. */
    if(agr_publish(source,&trial,group,region->root,retained,placed,continuity,out))goto done;
    out->status=0;rc=0;
done:
    out->seconds=ves_clock_sec()-started;Arena_dispose(&arena);return rc;
}

static int agr_work(AsmRun *run,const char *dir,double minimum_area,int workers,double deadline,
                    Arena_T *retained,FILE *ledger,size_t *regions,size_t *completed,size_t *skipped,double *potential)
{
    if(workers<1 || workers>32 || !(minimum_area>0) || !isfinite(minimum_area))return -1;
    size_t nc=run->n_charts;Arena_T arena=run->arena;
    for(size_t c=0;c<nc;c++)if(AsmChart_registered(run->charts+c))return -1;
    size_t *group=ARENA_ALLOC(arena,nc*sizeof *group);double *area=ARENA_CALLOC(arena,nc,sizeof *area);
    for(size_t c=0;c<nc;c++)group[c]=c;
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc)return -1;
        if(apa_required_source(r)){size_t a=apr_root(group,r->a),b=apr_root(group,r->b);group[a>b?a:b]=a<b?a:b;}
    }
    for(size_t c=0;c<nc;c++)group[c]=apr_root(group,c);
    for(size_t c=0;c<nc;c++)if(AsmChart_in_layout(run->charts+c))area[group[c]]+=run->charts[c].area3d;
    AnsRegion *order=ARENA_ALLOC(arena,nc*sizeof *order);*regions=*completed=*skipped=0;*potential=0;
    for(size_t c=0;c<nc;c++)if(group[c]==c && area[c]>=minimum_area){order[(*regions)++]=(AnsRegion){c,area[c]};*potential+=area[c];}
    if(!*regions || *regions>(size_t)INT_MAX)return -1;
    qsort(order,*regions,sizeof *order,ans_region_order);
    AgrResult *result=ARENA_CALLOC(arena,*regions,sizeof *result);
    AsmChart *placed=ARENA_ALLOC(arena,nc*sizeof *placed);memcpy(placed,run->charts,nc*sizeof *placed);
    uint32_t *continuity=ARENA_ALLOC(arena,run->n_rels*sizeof *continuity);
    for(size_t i=0;i<run->n_rels;i++)continuity[i]=run->rels[i].continuity;
    int bad=0,k=0,count=(int)*regions;AsmField_threads(1);
    if(ledger && fputs("region,eligible_area,seeds,charts,represented_area,status,seconds\n",ledger)<0)return -1;
    /* Assign one retained arena per worker, avoiding one 64-MB arena per
     * small source region. Every published chart has exactly one owner. */
#pragma omp parallel for schedule(dynamic,1) num_threads(workers) reduction(|:bad)
    for(k=0;k<count;k++){
        int worker=0;
#ifdef _OPENMP
        worker=omp_get_thread_num();
#endif
        char path[2048];int okay=snprintf(path,sizeof path,"%s/region_%zu",dir,order[k].root)<(int)sizeof path;
        if(!okay || agr_one(run,group,order+k,path,deadline,retained[worker],placed,continuity,result+k))bad=1;
#pragma omp critical(asm_region_ledger)
        {
            const AgrResult *r=result+k;
            if(ledger && (fprintf(ledger,"%zu,%.17g,%zu,%zu,%.17g,%d,%.17g\n",r->root,r->area,r->seeds,r->charts,r->represented_area,r->status,r->seconds)<0 || fflush(ledger)))bad=1;
            fprintf(stderr,"[required region] %zu: %zu charts, %.3f / %.3f area, status %d, %.3f s\n",r->root,r->charts,r->represented_area,r->area,r->status,r->seconds);
        }
    }
    AsmField_threads(24);if(bad)return -1;
    /* Space whole private frames before asking the existing packer to
     * preserve passing relations. Coincident temporary origins must not
     * manufacture an optional passing seam between unrelated regions. */
    double cursor=0;
    for(size_t k=0;k<*regions;k++){
        const AgrResult *r=result+k;if(r->status){(*skipped)++;continue;}(*completed)++;
        double shift[2]={cursor-r->lo[0],-r->lo[1]};cursor+=r->hi[0]-r->lo[0]+65536;
        for(size_t c=0;c<nc;c++)if(group[c]==r->root && AsmChart_registered(placed+c)){
            AsmChart *ch=placed+c;
            for(size_t v=0;v<ch->nv;v++)for(int d=0;d<2;d++)ch->placed_uv[2*v+d]+=shift[d];
            ch->pose_x+=shift[0];ch->pose_y+=shift[1];
        }
    }
    AsmRun merged;
    if(!agr_merge(run,run->arena,placed,continuity,group,result,*regions,NULL,&merged)) return -1;
    *run=merged;
    return 0;
}

/* Measured finalization, on the budget's own clock (seconds since `started`).
 *
 * The total budget ends at `seconds`; ASM_REPAIR_SEQUENCE_FINALIZE_SEC is the
 * last slice of it, so component joining must stop at
 * join_deadline = seconds - reserve.  Whole-field construction runs BEFORE
 * joining and spends join-window time, not reserve time.  What the reserve
 * has to hold is whatever joining leaves past its deadline plus the
 * uninterruptible tail: packing, writing the proposal, the full audit and the
 * layout report.  An overrun therefore has two separable causes, and these
 * helpers keep them apart instead of charging everything to the reserve. */
typedef struct AgrFinalizeTiming {
    double seconds,reserve;          /* the budget and its final slice */
    double join_end;                 /* when joining returned, since `started` */
    double field,pack,store,audit,report;
    size_t source_faces,represented_faces;
} AgrFinalizeTiming;

/* The uninterruptible work after joining: what the reserve exists to cover. */
static double agr_finalize_tail(const AgrFinalizeTiming *t)
{ return t->pack+t->store+t->audit+t->report; }

/* Seconds joining (or anything before it) ran past its own deadline. */
static double agr_join_overrun(const AgrFinalizeTiming *t)
{ return fmax(0.0,t->join_end-(t->seconds-t->reserve)); }

/* Positive = the reserve is too small for the tail alone, however promptly
 * joining stopped. */
static double agr_reserve_deficit(const AgrFinalizeTiming *t)
{ return agr_finalize_tail(t)-t->reserve; }

/* Seconds of tail per million represented faces. Zero faces measure nothing. */
static double agr_finalize_rate(const AgrFinalizeTiming *t)
{
    double mfaces=(double)t->represented_faces/1.0e6;
    return mfaces>0?agr_finalize_tail(t)/mfaces:0.0;
}

/* Seconds of tail per million SOURCE faces.  The audit accounts every original
 * face whether or not it was placed; which of the two rates prices a reserve
 * for another rung is an open measurement, so both are reported. */
static double agr_finalize_source_rate(const AgrFinalizeTiming *t)
{
    double mfaces=(double)t->source_faces/1.0e6;
    return mfaces>0?agr_finalize_tail(t)/mfaces:0.0;
}

static int agr_finish(AsmRun *run,const char *dir,double started,double seconds,double minimum_area,int workers,
                      size_t reset,size_t regions,size_t completed,size_t skipped,double potential,
                      double load_seconds,double work_seconds,const char *execution,int align)
{
    double finalize_started=ves_clock_sec();Arena_T arena=run->arena;char path[2048];
    /* The reserve is regime-bound: every phase below is measured and reported
     * on the budget's clock (see AgrFinalizeTiming). */
    double field_started=ves_clock_sec();
    AsmField *field=AsmField_new_local(arena,run,NULL,NULL);if(!field)return -1;
    double field_seconds=ves_clock_sec()-field_started;
    /* Joining is part of normal finalization, with the same overall deadline.
     * Whole-field construction and final auditing are shared across joins. */
    AcfStats joins={0};double join_started=ves_clock_sec(),join_deadline=started+seconds-ASM_REPAIR_SEQUENCE_FINALIZE_SEC;
    if(ves_clock_sec()<join_deadline){
        AnpStats separated;int ready=anp_pack(run,field,ASM_REPAIR_COMPONENT_FRAME_GAP,join_deadline,&separated,NULL);
        if(!ready && strcmp(separated.reason,"deadline"))return -1;
        if(ready && ves_clock_sec()<join_deadline){
            if(AsmField_build_contacts(field) || AsmContacts_refit(field->contacts,field->uv))return -1;
            AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.patch_faces=ASM_REPAIR_COMPONENT_PATCH_FACES;
            opts.patch_field_faces=ASM_REPAIR_COMPONENT_FIELD_FACES;
            opts.patch_bytes=ASM_REPAIR_COMPONENT_PATCH_BYTES;
            opts.patch_seconds=ASM_REPAIR_COMPONENT_PATCH_SEC;opts.deadline=join_deadline;
            snprintf(path,sizeof path,"%s/component_frontier.csv",dir);FILE *ledger=fopen(path,"wb");if(!ledger)return -1;
            int okay=!acf_solve(run,field,&opts,&joins,ledger);if(fclose(ledger))okay=0;if(!okay)return -1;
        }
    }
    double join_seconds=ves_clock_sec()-join_started,join_end=ves_clock_sec()-started;field->contacts=NULL;
    double pack_started=ves_clock_sec();
    if(!apf_pack_mode(run,field,dir,align))return -1;
    double pack_seconds=ves_clock_sec()-pack_started,store_started=ves_clock_sec();
    snprintf(path,sizeof path,"%s/proposal.asr",dir);AsmAuditStats audit={0};
    if(AsmStore_write_run(path,run))return -1;
    double store_seconds=ves_clock_sec()-store_started,audit_started=ves_clock_sec();
    if(AsmAudit_checkpoint(run,dir,&audit))return -1;
    double audit_seconds=ves_clock_sec()-audit_started,report_started=ves_clock_sec();
    AsmChart *display=ARENA_ALLOC(arena,run->n_charts*sizeof *display);memcpy(display,run->charts,run->n_charts*sizeof *display);
    for(size_t c=0;c<run->n_charts;c++){display[c].placed=AsmChart_registered(display+c);display[c].component=0;}
    snprintf(path,sizeof path,"%s/proposal.png",dir);if(AsmReport_layout_png(arena,path,display,run->n_charts,NULL,0,1,8192,1))return -1;
    double report_seconds=ves_clock_sec()-report_started;
    AgrFinalizeTiming timing={seconds,(double)ASM_REPAIR_SEQUENCE_FINALIZE_SEC,join_end,
                              field_seconds,pack_seconds,store_seconds,audit_seconds,report_seconds,
                              audit.source_faces,audit.represented_faces};
    double source_mfaces=(double)audit.source_faces/1.0e6;
    snprintf(path,sizeof path,"%s/required_regions.json",dir);FILE *report=fopen(path,"wb");if(!report)return -1;
    double wall=ves_clock_sec()-started;
    int okay=fprintf(report,"{\"schema\":\"native-independent-required-regions-v1\",\"diagnostic_only\":true,\"restarted_placement\":true,"
        "\"reset_registered_charts\":%zu,\"regions\":%zu,\"completed_regions\":%zu,\"skipped_regions\":%zu,\"workers\":%d,"
        "\"execution\":\"%s\",\"minimum_region_area\":%.17g,\"eligible_region_potential_area\":%.17g,\"total_budget_seconds\":%.17g,"
        "\"finalize_reserve_seconds\":%.17g,\"load_seconds\":%.17g,\"work_seconds\":%.17g,\"finalize_seconds\":%.17g,"
        "\"component_join_attempts\":%zu,\"component_joins\":%zu,\"component_join_seconds\":%.17g,"
        "\"field_seconds\":%.17g,\"join_deadline_seconds\":%.17g,\"join_end_seconds\":%.17g,\"join_overrun_seconds\":%.17g,"
        "\"pack_seconds\":%.17g,\"store_seconds\":%.17g,\"audit_seconds\":%.17g,\"report_seconds\":%.17g,"
        "\"finalize_tail_seconds\":%.17g,\"reserve_deficit_seconds\":%.17g,"
        "\"source_faces\":%zu,\"represented_faces\":%zu,"
        "\"finalize_tail_seconds_per_source_mface\":%.17g,\"finalize_tail_seconds_per_represented_mface\":%.17g,"
        "\"reserve_contract\":\"joining ends by join_deadline_seconds; the reserve then holds pack+store+audit+report (finalize_tail_seconds). Field construction precedes joining and is not charged to the reserve. join_overrun_seconds and reserve_deficit_seconds are the two separable causes of an overrun\","
        "\"wall_seconds\":%.17g,\"within_total_budget\":%s,\"full_audits\":1,\"geometry_qualified\":%s,"
        "\"scope\":\"Placement and intrinsic recovery from saved source charts; excludes initial source-intrinsic creation and CT baking\"}\n",
        reset,regions,completed,skipped,workers,execution,minimum_area,potential,seconds,(double)ASM_REPAIR_SEQUENCE_FINALIZE_SEC,
        load_seconds,work_seconds,ves_clock_sec()-finalize_started,joins.attempts,joins.joined,join_seconds,
        field_seconds,seconds-(double)ASM_REPAIR_SEQUENCE_FINALIZE_SEC,join_end,agr_join_overrun(&timing),
        pack_seconds,store_seconds,audit_seconds,report_seconds,
        agr_finalize_tail(&timing),agr_reserve_deficit(&timing),audit.source_faces,audit.represented_faces,
        agr_finalize_source_rate(&timing),agr_finalize_rate(&timing),
        wall,wall<=seconds?"true":"false",audit.geometry_qualified?"true":"false")>=0;
    if(fclose(report))okay=0;
    fprintf(stderr,"[assemble finalize] field %.1f s; joins %zu of %zu in %.1f s, ending at %.1f of a %.1f s deadline (overrun %.1f s); "
            "tail %.1f s against a %.0f s reserve (pack %.1f, store %.1f, audit %.1f, report %.1f; deficit %.1f s); "
            "%.2f s per source Mface over %.2f Mfaces; wall %.1f of %.0f s%s\n",
            field_seconds,joins.joined,joins.attempts,join_seconds,join_end,seconds-(double)ASM_REPAIR_SEQUENCE_FINALIZE_SEC,
            agr_join_overrun(&timing),agr_finalize_tail(&timing),(double)ASM_REPAIR_SEQUENCE_FINALIZE_SEC,
            pack_seconds,store_seconds,audit_seconds,report_seconds,agr_reserve_deficit(&timing),
            agr_finalize_source_rate(&timing),source_mfaces,wall,seconds,wall<=seconds?"":" OVER BUDGET");
    return okay?0:-1;
}

int AsmRepair_required_regions_case(const char *input,const char *dir,double seconds,double minimum_area,int workers)
{
    if(!input || !dir || !(seconds>ASM_REPAIR_SEQUENCE_FINALIZE_SEC) || !isfinite(seconds) ||
       !(minimum_area>0) || !isfinite(minimum_area) || workers<1 || workers>32)return -1;
    double started=ves_clock_sec();Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
    Arena_T retained[32]={0};int rc=-1;FILE *ledger=NULL;char path[2048];
    if(AsmStore_read_run(input,&run) || !run.continuity_ready)goto done;
    size_t reset=apf_clear_placement(&run),regions=0,completed=0,skipped=0;double potential=0;
    double load_seconds=ves_clock_sec()-started,deadline=acf_growth_deadline(started,seconds);
    for(int w=0;w<workers;w++)retained[w]=Arena_new();
    ves_mkdir(dir);snprintf(path,sizeof path,"%s/regions.csv",dir);ledger=fopen(path,"wb");if(!ledger)goto done;
    double work_started=ves_clock_sec();
    if(agr_work(&run,dir,minimum_area,workers,deadline,retained,ledger,&regions,&completed,&skipped,&potential))goto done;
    if(fclose(ledger)){ledger=NULL;goto done;}ledger=NULL;
    rc=agr_finish(&run,dir,started,seconds,minimum_area,workers,reset,regions,completed,skipped,potential,
                  load_seconds,ves_clock_sec()-work_started,"private_threads",0);
done:
    if(ledger)fclose(ledger);for(int w=0;w<workers;w++)if(retained[w])Arena_dispose(retained+w);
    AsmField_threads(24);Arena_dispose(&arena);return rc;
}
