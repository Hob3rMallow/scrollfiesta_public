/* Explicit diagnostic replay in one native process. Plan lines are either
 * joint CHART MOVING_CSV|none SECONDS ITERATIONS METHOD
 * frontier SECONDS ITERATIONS POLICY METHOD
 * neighborhoods SECONDS
 * where POLICY is polished-first, query-budget or required-first.
 * Each step owns a fresh field: accepted old-chart motion cannot leave a
 * stale tree in the next step. Only the final state gets a complete audit. */
enum { AGS_MAX_STEPS=32 };
typedef struct AgsStep {
    int joint,chart,iterations,policy,method;
    double seconds;
    char moving[128];
} AgsStep;
typedef struct AgsStats { size_t completed;double seconds;int expired; } AgsStats;

static int ags_integer(const char *word,int upper,int *value)
{
    char *end=NULL;long parsed=strtol(word,&end,10);
    if(end==word || *end || parsed<0 || parsed>upper)return 0;
    *value=(int)parsed;return 1;
}

static int ags_line(const char *line,AgsStep *step)
{
    char word[7][128];memset(step,0,sizeof *step);
    int count=sscanf(line,"%127s %127s %127s %127s %127s %127s %127s",
        word[0],word[1],word[2],word[3],word[4],word[5],word[6]);
    if(count<=0)return 0;
    int offset=0;
    if(!strcmp(word[0],"joint") && count==6){
        step->joint=1;
        if(!ags_integer(word[1],INT_MAX-1,&step->chart))return 0;
        memcpy(step->moving,word[2],strlen(word[2])+1);offset=3;
        if(strcmp(step->moving,"none")){
            const char *at=step->moving;
            for(;;){
                char *end=NULL;long c=strtol(at,&end,10);
                if(end==at || c<0 || c>=INT_MAX || c==step->chart)return 0;
                if(!*end)break;if(*end!=',')return 0;at=end+1;
            }
        }
    }else if(!strcmp(word[0],"neighborhoods") && count==2){
        char *end=NULL;step->seconds=strtod(word[1],&end);step->joint=2;
        return end!=word[1] && !*end && step->seconds>0 && isfinite(step->seconds);
    }else if(!strcmp(word[0],"frontier") && count==5){
        step->policy=!strcmp(word[3],"polished-first")?5:!strcmp(word[3],"query-budget")?7:!strcmp(word[3],"required-first")?8:-1;
        if(step->policy<0)return 0;offset=1;
    }else return 0;
    char *end=NULL;step->seconds=strtod(word[offset],&end);
    if(end==word[offset] || *end || !(step->seconds>0) || !isfinite(step->seconds))return 0;
    return ags_integer(word[offset+1],256,&step->iterations) &&
        ags_integer(word[step->joint?5:4],3,&step->method);
}

static int ags_read(const char *path,AgsStep *steps,size_t *count)
{
    FILE *file=fopen(path,"rb");if(!file)return -1;
    char line[1024];int okay=1;*count=0;
    while(fgets(line,sizeof line,file)){
        if(!strchr(line,'\n') && !feof(file)){okay=0;break;}
        const char *at=line;while(*at==' ' || *at=='\t')at++;
        if(!*at || *at=='#' || *at=='\r' || *at=='\n')continue;
        if(*count==AGS_MAX_STEPS || !ags_line(at,steps+*count)){okay=0;break;}
        (*count)++;
    }
    if(ferror(file))okay=0;if(fclose(file))okay=0;
    return okay && *count?0:-1;
}

static int ags_work(AsmRun *run,const char *dir,const AgsStep *steps,size_t count,double deadline,FILE *ledger,AgsStats *out,ApaFailureCache *cache)
{
    memset(out,0,sizeof *out);double started=ves_clock_sec();int rc=0;
    if(ledger && fputs("step,kind,registered_before,registered_after,seconds\n",ledger)<0)return -1;
    for(size_t i=0;i<count;i++){
        if(deadline>0 && ves_clock_sec()>=deadline)break;
        char path[2048];if(snprintf(path,sizeof path,"%s/step_%02zu",dir,i)>=(int)sizeof path){rc=-1;break;}
        size_t before=0,after=0;
        for(size_t c=0;c<run->n_charts;c++)before+=AsmChart_registered(run->charts+c)!=0;
        double step_started=ves_clock_sec();const AgsStep *s=steps+i;
        const char *kind=s->joint==2?"neighborhoods":s->joint?"joint":"frontier";
        if(s->joint==2){
            ves_mkdir(path);
            AsmRepairOpts policy;AsmRepair_defaults(&policy);policy.compact=1;policy.threads=24;
            policy.deadline=fmin(deadline,ves_clock_sec()+s->seconds);AsmRepairStats stats={0};
            /* The sequence owns its final checkpoint, mesh and audit. */
            AsmField_threads(policy.threads);rc=apr_run(run,&policy,path,&stats,1);
        }else if(s->joint)rc=ajf_run(NULL,path,s->chart,s->moving,s->seconds,s->iterations,s->method,run,deadline,0);
        else rc=apf_run(NULL,path,s->seconds,s->iterations,-1,s->policy,s->method,0,0,run,deadline,cache,0,24);
        if(rc)break;
        for(size_t c=0;c<run->n_charts;c++)after+=AsmChart_registered(run->charts+c)!=0;
        out->completed++;
        if(ledger && (fprintf(ledger,"%zu,%s,%zu,%zu,%.17g\n",i,kind,before,after,ves_clock_sec()-step_started)<0 || fflush(ledger))){rc=-1;break;}
        fprintf(stderr,"[repair sequence] step %zu/%zu: %s, %zu -> %zu charts, %.3f seconds\n",i+1,count,kind,before,after,ves_clock_sec()-step_started);
    }
    out->seconds=ves_clock_sec()-started;out->expired=deadline>0 && ves_clock_sec()>=deadline;return rc;
}

int AsmRepair_sequence_case(const char *input,const char *dir,const char *plan,double seconds,int failure_cache)
{
    if(!input || !dir || !plan || !isfinite(seconds) || !(seconds>ASM_REPAIR_SEQUENCE_FINALIZE_SEC) || failure_cache<0 || failure_cache>1)return -1;
    double started=ves_clock_sec();Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
    AgsStep *steps=ARENA_ALLOC(arena,AGS_MAX_STEPS*sizeof *steps);size_t count=0;
    FILE *ledger=NULL,*report=NULL;char path[2048];int rc=-1;
    if(ags_read(plan,steps,&count) || AsmStore_read_run(input,&run) || !run.continuity_ready)goto done;
    size_t input_resume_bytes=run.repair_resume_size;
    double load_seconds=ves_clock_sec()-started;
    ApaFailureCache cache={0};if(failure_cache)afc_init(&cache,arena,ASM_ADMISSION_FAILURE_CACHE_ENTRIES);
    ves_mkdir(dir);if(snprintf(path,sizeof path,"%s/sequence.csv",dir)>=(int)sizeof path)goto done;
    ledger=fopen(path,"wb");if(!ledger)goto done;
    /* This reserve is measured on the 10x10x10. It is not an interruptible
     * audit or a guarantee: the report records actual total wall time. */
    double deadline=started+seconds-ASM_REPAIR_SEQUENCE_FINALIZE_SEC;AgsStats stats;
    if(ags_work(&run,dir,steps,count,deadline,ledger,&stats,failure_cache?&cache:NULL))goto done;
    if(fclose(ledger)){ledger=NULL;goto done;}ledger=NULL;
    double finalize_started=ves_clock_sec();AsmAuditStats audit={0};
    snprintf(path,sizeof path,"%s/proposal.asr",dir);
    if(AsmStore_write_run(path,&run) || AsmAudit_checkpoint(&run,dir,&audit))goto done;
    AsmChart *display=ARENA_ALLOC(arena,run.n_charts*sizeof *display);memcpy(display,run.charts,run.n_charts*sizeof *display);
    for(size_t c=0;c<run.n_charts;c++){display[c].placed=AsmChart_registered(display+c);display[c].component=0;}
    snprintf(path,sizeof path,"%s/proposal.png",dir);
    if(AsmReport_layout_png(arena,path,display,run.n_charts,NULL,0,1,8192,1))goto done;
    double wall=ves_clock_sec()-started;
    snprintf(path,sizeof path,"%s/sequence.json",dir);report=fopen(path,"wb");if(!report)goto done;
    int okay=fprintf(report,"{\"schema\":\"native-repair-sequence-v1\",\"diagnostic_only\":true,\"planned_steps\":%zu,\"executed_steps\":%zu,"
        "\"all_steps_executed\":%s,\"work_deadline_reached\":%s,\"total_budget_seconds\":%.17g,\"finalize_reserve_seconds\":%.17g,"
        "\"load_seconds\":%.17g,\"work_seconds\":%.17g,\"finalize_seconds\":%.17g,\"wall_seconds\":%.17g,\"within_total_budget\":%s,"
        "\"failure_cache\":%s,\"cache_entries\":%zu,\"cache_probes\":%zu,\"cache_hits\":%zu,\"cache_full\":%zu,\"cache_hash_seconds\":%.17g,\"cached_previous_work_seconds\":%.17g,"
        "\"input_continuation_bytes\":%zu,\"output_continuation_bytes\":%zu,"
        "\"full_audits\":1,\"geometry_qualified\":%s,\"whole_scroll_qualified\":false,\"scope\":\"Continuation from the supplied checkpoint; excludes earlier generation\"}\n",
        count,stats.completed,stats.completed==count?"true":"false",stats.expired?"true":"false",seconds,(double)ASM_REPAIR_SEQUENCE_FINALIZE_SEC,
        load_seconds,stats.seconds,ves_clock_sec()-finalize_started,wall,wall<=seconds?"true":"false",failure_cache?"true":"false",
        cache.count,cache.probes,cache.hits,cache.full,cache.hash_seconds,cache.previous_work_seconds,
        input_resume_bytes,run.repair_resume_size,audit.geometry_qualified?"true":"false")>=0;
    if(fclose(report))okay=0;report=NULL;if(okay)rc=0;
done:
    if(ledger)fclose(ledger);if(report)fclose(report);Arena_dispose(&arena);return rc;
}
