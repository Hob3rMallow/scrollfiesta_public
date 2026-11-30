/* Native process isolation for the legacy sparse solver. Every worker owns
 * disjoint required regions over an immutable source inventory. Transport
 * carries placed UVs, recovered intrinsic maps and validated source-cut deltas. */
typedef struct AgpPlan {
    size_t *group,*index,count;
    AnsRegion *order;
    int *owner,workers;
    double potential;
} AgpPlan;
typedef struct AgpHeader {
    uint64_t magic,chart_size,charts,relations,regions,placed;
    int32_t worker,workers;
    char source_sha256[65];
} AgpHeader;

/* has_uv, when given, stands in for the charts' UV pointers in
 * AsmChart_in_layout: a graph read carries no arrays, but the file says which
 * charts have a UV map, and the plan must be the one the full run gives. */
static int agp_plan_uv(AsmRun *run,const uint8_t *has_uv,double minimum,int workers,AgpPlan *p);
static int agp_plan(AsmRun *run,double minimum,int workers,AgpPlan *p){return agp_plan_uv(run,NULL,minimum,workers,p);}
static int agp_plan_uv(AsmRun *run,const uint8_t *has_uv,double minimum,int workers,AgpPlan *p)
{
    if(!run || !p || !run->n_charts || !(minimum>0) || !isfinite(minimum) || workers<1 || workers>32)return -1;
    memset(p,0,sizeof *p);p->workers=workers;Arena_T arena=run->arena;size_t nc=run->n_charts;
    p->group=ARENA_ALLOC(arena,nc*sizeof *p->group);p->index=ARENA_ALLOC(arena,nc*sizeof *p->index);
    double *area=ARENA_CALLOC(arena,nc,sizeof *area),load[32]={0};
    for(size_t c=0;c<nc;c++){if(AsmChart_registered(run->charts+c))return -1;p->group[c]=c;p->index[c]=SIZE_MAX;}
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc)return -1;
        if(apa_required_source(r)){size_t a=apr_root(p->group,r->a),b=apr_root(p->group,r->b);p->group[a>b?a:b]=a<b?a:b;}
    }
    for(size_t c=0;c<nc;c++){
        p->group[c]=apr_root(p->group,c);
        int in_layout=has_uv?(run->charts[c].flags&ASM_CHART_EXCLUDED_MASK)==0u && has_uv[c]:AsmChart_in_layout(run->charts+c);
        if(in_layout)area[p->group[c]]+=run->charts[c].area3d;
    }
    p->order=ARENA_ALLOC(arena,nc*sizeof *p->order);p->owner=ARENA_ALLOC(arena,nc*sizeof *p->owner);
    for(size_t c=0;c<nc;c++)if(p->group[c]==c && area[c]>=minimum){p->order[p->count++]=(AnsRegion){c,area[c]};p->potential+=area[c];}
    if(!p->count)return -1;qsort(p->order,p->count,sizeof *p->order,ans_region_order);
    for(size_t k=0;k<p->count;k++){
        int worker=0;for(int w=1;w<workers;w++)if(load[w]<load[worker])worker=w;
        p->owner[k]=worker;load[worker]+=p->order[k].area;p->index[p->order[k].root]=k;
    }
    return 0;
}

static int agp_hash_file(const char *path,char hash[65])
{
    FILE *file=fopen(path,"rb");if(!file)return -1;VesSha256 digest;VesSha256_init(&digest);
    unsigned char data[65536];size_t n=0;
    while((n=fread(data,1,sizeof data,file))!=0)VesSha256_update(&digest,data,n);
    int okay=!ferror(file);if(fclose(file))okay=0;if(!okay)return -1;VesSha256_hex(&digest,hash);return 0;
}

/* All pointers in the transport record are zero. Restore parent arrays
 * before reading any replacement payload; never dereference a worker pointer. */
static void agp_geometry(AsmChart *dst,const AsmChart *src)
{
    dst->vid=src?src->vid:NULL;dst->xyz=src?src->xyz:NULL;dst->nrm=src?src->nrm:NULL;
    dst->uv=src?src->uv:NULL;dst->faces=src?src->faces:NULL;dst->boundary=src?src->boundary:NULL;
    dst->repaired=src?src->repaired:NULL;dst->placed_uv=NULL;
}

#include "asm_repair_region_transport.inc"

static int agp_write(const char *path,const AsmRun *run,const AgpPlan *p,int worker,const char hash[65],
                     const AsmChart *placed,const uint32_t *continuity,const AgrResult *result)
{
    AgpHeader head={0};head.magic=UINT64_C(0x325655504752414e);head.chart_size=sizeof(AsmChart);
    head.charts=run->n_charts;head.relations=run->n_rels;head.worker=worker;head.workers=p->workers;
    memcpy(head.source_sha256,hash,65);
    for(size_t k=0;k<p->count;k++)head.regions+=p->owner[k]==worker;
    for(size_t c=0;c<run->n_charts;c++)head.placed+=AsmChart_registered(placed+c)!=0;
    FILE *file=fopen(path,"wb");if(!file)return -1;int okay=fwrite(&head,sizeof head,1,file)==1;
    for(size_t k=0;k<p->count && okay;k++)if(p->owner[k]==worker)okay=agp_write_result(file,result+k);
    if(okay)okay=fwrite(continuity,sizeof *continuity,run->n_rels,file)==run->n_rels;
    for(size_t c=0;c<run->n_charts && okay;c++)if(AsmChart_registered(placed+c)){
        okay=agp_write_chart(file,c,run->charts+c,placed+c);
    }
    if(fclose(file))okay=0;return okay?0:-1;
}

static int agp_read(const char *path,AsmRun *run,const AgpPlan *p,int worker,const char hash[65],
                    AsmChart *placed,uint32_t *continuity,AgrResult *result)
{
    FILE *file=fopen(path,"rb");if(!file)return -1;Arena_T arena=run->arena;Arena_Mark mark=Arena_save(arena);
    AgpHeader head={0};size_t count=0,extra_bytes=0;int rc=-1;
    for(size_t k=0;k<p->count;k++)count+=p->owner[k]==worker;
    if(fread(&head,sizeof head,1,file)!=1 || head.magic!=UINT64_C(0x325655504752414e) || head.chart_size!=sizeof(AsmChart) ||
       head.charts!=run->n_charts || head.relations!=run->n_rels || head.worker!=worker || head.workers!=p->workers ||
       head.regions!=count || head.placed>run->n_charts || memcmp(head.source_sha256,hash,65))goto done;
    AgrResult *part=ARENA_CALLOC(arena,p->count,sizeof *part);
    AsmChart *charts=ARENA_ALLOC(arena,run->n_charts*sizeof *charts);memcpy(charts,run->charts,run->n_charts*sizeof *charts);
    uint32_t *relations=ARENA_ALLOC(arena,run->n_rels*sizeof *relations);
    for(size_t k=0;k<p->count;k++)if(p->owner[k]==worker){
        AgrResult *r=part+k;
        if(!agp_read_result(file,arena,run,r,&extra_bytes) || r->root!=p->order[k].root || r->status<0 || r->status>3 || r->status==1 ||
           !isfinite(r->seconds) || r->seconds<0 || !isfinite(r->area) ||
           fabs(r->area-p->order[k].area)>1e-10*fmax(1,r->area) ||
           (!r->status?(r->seeds<1 || (!agr_reseed_enabled && r->seeds!=1) || !r->charts):(r->seeds || r->charts || r->delta)))goto done;
    }
    if(fread(relations,sizeof *relations,run->n_rels,file)!=run->n_rels)goto done;
    for(size_t i=0;i<run->n_rels;i++){
        AsmRelation check=run->rels[i];size_t k=p->index[p->group[check.a]];
        if(relations[i]!=check.continuity){
            if(k==SIZE_MAX || p->owner[k]!=worker || p->group[check.a]!=p->group[check.b] ||
               !apa_required_source(&check) || relations[i]!=(check.continuity|ASM_CONT_REQUIRED))goto done;
        }
    }
    for(uint64_t n=0;n<head.placed;n++){
        uint64_t c=0;AsmChart record={0};
        if(fread(&c,sizeof c,1,file)!=1 || c>=run->n_charts || fread(&record,sizeof record,1,file)!=1)goto done;
        size_t k=p->index[p->group[c]];
        if(k==SIZE_MAX || p->owner[k]!=worker || part[k].status || AsmChart_registered(charts+c) || AsmChart_registered(placed+c))goto done;
        if(!agp_read_chart(file,arena,run->charts+c,&record,&extra_bytes))goto done;
        charts[c]=record;
    }
    if(fgetc(file)!=EOF || ferror(file))goto done;
    for(size_t k=0;k<p->count;k++)if(p->owner[k]==worker){
        size_t nc=0;double area=0,lo[2]={DBL_MAX,DBL_MAX},hi[2]={-DBL_MAX,-DBL_MAX};
        for(size_t c=0;c<run->n_charts;c++)if(p->group[c]==p->order[k].root && AsmChart_registered(charts+c)){
            const AsmChart *ch=charts+c;nc++;area+=ch->area3d;
            for(size_t v=0;v<ch->nv;v++)for(int d=0;d<2;d++){double x=ch->placed_uv[2*v+d];lo[d]=fmin(lo[d],x);hi[d]=fmax(hi[d],x);}
        }
        if(nc!=part[k].charts || !isfinite(part[k].represented_area) || fabs(area-part[k].represented_area)>1e-10*fmax(1,area))goto done;
        if(nc)for(int d=0;d<2;d++)if(!isfinite(part[k].lo[d]) || !isfinite(part[k].hi[d]) ||
            fabs(lo[d]-part[k].lo[d])>1e-10*fmax(1,fabs(lo[d])) || fabs(hi[d]-part[k].hi[d])>1e-10*fmax(1,fabs(hi[d])))goto done;
    }
    if(!agp_validate_delta(run,p,worker,charts,relations,part))goto done;
    if(fclose(file)){file=NULL;goto done;}file=NULL;
    /* A complete, reconciled worker is committed atomically to disjoint owners. */
    for(size_t c=0;c<run->n_charts;c++)if(AsmChart_registered(charts+c))placed[c]=charts[c];
    for(size_t k=0;k<p->count;k++)if(p->owner[k]==worker)result[k]=part[k];
    for(size_t i=0;i<run->n_rels;i++)continuity[i]|=relations[i];
    rc=0;
done:
    if(file)fclose(file);if(rc)Arena_restore(arena,mark);return rc;
}

static int agp_worker(const char *input,const char *dir,double deadline,double minimum,int workers,int worker,int refine)
{
    if(!input || !dir || !isfinite(deadline) || !(deadline>0) || workers<1 || workers>32 || worker<0 || worker>=workers)return -1;
    Arena_T arena=Arena_new(),retained=Arena_new();AsmRun run={0};run.arena=arena;AgpPlan plan={0};char hash[65],path[2048];int rc=-1;
    /* Plan from the graph alone, then read geometry only for this worker's
     * regions. Every region's charts are its own required-source component,
     * and every other chart is masked as extras before any work, so no other
     * chart's arrays are touched. At 21x21x21 each worker holding the whole
     * inventory would cost ~20 GB. The subset read still verifies the file. */
    uint8_t *keep=NULL,*has_uv=NULL;
    {
        /* Regions depend only on relations, flags, areas and which charts
         * have a UV map, so this plan is exactly the parent's plan of the
         * full file; it is kept for the subset run, never recomputed there
         * (a chart without loaded arrays is not AsmChart_in_layout). */
        AsmRun graph={0};graph.arena=arena;
        if(AsmStore_read_run_graph(input,&graph,&has_uv) || !graph.continuity_ready)goto done;
        apf_clear_placement(&graph);
        if(agp_plan_uv(&graph,has_uv,minimum,workers,&plan))goto done;
        keep=ARENA_CALLOC(arena,graph.n_charts?graph.n_charts:1,1);
        for(size_t c=0;c<graph.n_charts;c++){
            size_t k=plan.index[plan.group[c]];
            if(k!=SIZE_MAX && plan.owner[k]==worker)keep[c]=1;
        }
    }
    if(agp_hash_file(input,hash) || AsmStore_read_run_subset(input,&run,keep) || !run.continuity_ready)goto done;
    apf_clear_placement(&run);ves_mkdir(dir);AsmField_threads(1);
    AsmChart *placed=ARENA_ALLOC(arena,run.n_charts*sizeof *placed);memcpy(placed,run.charts,run.n_charts*sizeof *placed);
    uint32_t *continuity=ARENA_ALLOC(arena,run.n_rels*sizeof *continuity);AgrResult *result=ARENA_CALLOC(arena,plan.count,sizeof *result);
    for(size_t i=0;i<run.n_rels;i++)continuity[i]=run.rels[i].continuity;
    for(size_t k=0;k<plan.count;k++)if(plan.owner[k]==worker){
        if(snprintf(path,sizeof path,"%s/region_%zu",dir,plan.order[k].root)>=(int)sizeof path ||
           agr_one(&run,plan.group,plan.order+k,path,deadline,retained,placed,continuity,result+k))goto done;
        fprintf(stderr,"[required process %d] region %zu: %zu charts, %.3f area, status %d, %.3f s\n",worker,
            result[k].root,result[k].charts,result[k].represented_area,result[k].status,result[k].seconds);
    }
    /* Give every assigned region its baseline before spending spare time on
     * harder branches. A refinement never removes baseline source material. */
    if(refine){
        uint8_t *tried=ARENA_CALLOC(arena,plan.count,1);
        while(ves_clock_sec()<deadline){
            size_t best=SIZE_MAX;double missing=0,waiting=0;
            for(size_t k=0;k<plan.count;k++)if(plan.owner[k]==worker && !result[k].status && !tried[k]){
                double gap=result[k].area-result[k].represented_area;
                if(gap<ASM_REGION_REFINE_MIN_BRANCH_AREA)continue;
                waiting+=gap;
                if(best==SIZE_MAX || gap>missing){best=k;missing=gap;}
            }
            if(best==SIZE_MAX)break;tried[best]=1;
            double seconds=arr_refine_seconds(arr_spare_share,deadline-ves_clock_sec(),missing,waiting);
            if(snprintf(path,sizeof path,"%s/region_%zu/refine",dir,plan.order[best].root)>=(int)sizeof path ||
               arr_region(&run,plan.group,plan.order+best,path,deadline,seconds,retained,placed,continuity,result+best,ASM_REGION_REFINE_MIN_BRANCH_AREA))goto done;
        }
    }
    if(snprintf(path,sizeof path,"%s/worker_%d.uvbin",dir,worker)>=(int)sizeof path ||
       agp_write(path,&run,&plan,worker,hash,placed,continuity,result))goto done;rc=0;
done:
    AsmField_threads(24);Arena_dispose(&retained);Arena_dispose(&arena);return rc;
}

/* The seed cutoff describes potential source area. A final selection uses
 * recovered area and omits only complete regions, retaining every source
 * face in the inventory and the original coverage denominator. */
static int agp_select_regions(const AsmRun *source,const AgpPlan *plan,const AgrResult *result,
                              AsmChart *placed,const char *dir,double minimum,uint8_t *keep)
{
    if(!source || !plan || !result || !placed || !dir || !keep || !(minimum>0) || !isfinite(minimum))return -1;
    for(size_t c=0;c<source->n_charts;c++)if(AsmChart_registered(source->charts+c))return -1;
    char path[2048];if(snprintf(path,sizeof path,"%s/final_region_selection.csv",dir)>=(int)sizeof path)return -1;
    FILE *ledger=fopen(path,"wb");if(!ledger)return -1;
    int okay=fputs("region,recovered_charts,recovered_area,retained,reason\n",ledger)>=0;
    size_t retained=0,omitted=0,charts=0,faces=0;double area=0;
    for(size_t k=0;k<plan->count;k++){
        const AgrResult *r=result+k;size_t count=0,nf=0;double recovered=0;
        for(size_t c=0;c<source->n_charts;c++)if(plan->group[c]==r->root && AsmChart_registered(placed+c)){
            count++;nf+=placed[c].nf;recovered+=placed[c].area3d;
        }
        if(count!=r->charts || !isfinite(r->represented_area) ||
           fabs(recovered-r->represented_area)>1e-10*fmax(1,recovered) || (r->status && count))okay=0;
        keep[k]=(uint8_t)(!r->status && recovered>=minimum);
        const char *reason=r->status?"generation_incomplete":keep[k]?"retained":"recovered_area_below_minimum";
        if(keep[k])retained++;
        else if(!r->status){omitted++;charts+=count;faces+=nf;area+=recovered;}
        if(fprintf(ledger,"%zu,%zu,%.17g,%d,%s\n",r->root,count,recovered,keep[k],reason)<0)okay=0;
    }
    if(fclose(ledger))okay=0;if(!okay)return -1;
    snprintf(path,sizeof path,"%s/final_region_selection.json",dir);FILE *report=fopen(path,"wb");if(!report)return -1;
    okay=fprintf(report,"{\"schema\":\"native-final-region-selection-v1\",\"minimum_recovered_region_area\":%.17g,"
        "\"candidate_regions\":%zu,\"retained_regions\":%zu,\"omitted_small_regions\":%zu,"
        "\"omitted_charts\":%zu,\"omitted_original_faces\":%zu,\"omitted_original_area\":%.17g,"
        "\"omission_policy\":\"Whole source regions become unrepresented; source inventory and denominator are unchanged\"}\n",
        minimum,plan->count,retained,omitted,charts,faces,area)>=0;
    if(fclose(report))okay=0;if(!okay)return -1;
    for(size_t c=0;c<source->n_charts;c++)if(AsmChart_registered(placed+c)){
        size_t k=plan->index[plan->group[c]];if(k==SIZE_MAX || k>=plan->count)return -1;
        if(!keep[k])placed[c]=source->charts[c];
    }
    return 0;
}

static int agp_case(const char *exe,const char *input,const char *dir,double seconds,double minimum,int workers,int refine)
{
    if(!exe || !input || !dir || !(seconds>ASM_REPAIR_SEQUENCE_FINALIZE_SEC) || !isfinite(seconds) ||
       !(minimum>0) || !isfinite(minimum) || workers<1 || workers>32)return -1;
    double started=ves_clock_sec(),deadline=acf_growth_deadline(started,seconds);
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;AgpPlan plan={0};char hash[65],path[2048];int rc=-1,bad=0,w=0;
    /* Plan from the graph alone, exactly as every worker does (agp_worker),
     * and read the geometry only once the workers are done: the parent no
     * longer holds the whole inventory idle for the length of the run (~22 GB
     * committed at 21x21x21 while 32 workers need the machine). */
    AsmRun graph={0};graph.arena=arena;uint8_t *has_uv=NULL;
    if(agp_hash_file(input,hash) || AsmStore_read_run_graph(input,&graph,&has_uv) || !graph.continuity_ready)goto done;
    apf_clear_placement(&graph);if(agp_plan_uv(&graph,has_uv,minimum,workers,&plan))goto done;
    ves_mkdir(dir);double loaded=ves_clock_sec()-started,work_started=ves_clock_sec();
#pragma omp parallel for schedule(static) num_threads(workers) reduction(|:bad)
    for(w=0;w<workers;w++){
        char end[64],area[64],count[32],owner[32],log[2048];
        snprintf(end,sizeof end,"%.17g",deadline);snprintf(area,sizeof area,"%.17g",minimum);
        snprintf(count,sizeof count,"%d",workers);snprintf(owner,sizeof owner,"%d",w);
        const char *args[]={exe,refine?"--required-region-refine-worker":"--required-region-worker",input,dir,end,area,count,owner,NULL};
        double left=started+seconds-30-ves_clock_sec();
        if(!(left>0) || snprintf(log,sizeof log,"%s/worker_%d.log",dir,w)>=(int)sizeof log ||
           ves_run_subprocess_logged(exe,args,left,log))bad=1;
    }
    if(bad)goto done;
    double reading=ves_clock_sec();
    if(AsmStore_read_run(input,&run) || !run.continuity_ready || run.n_charts!=graph.n_charts || run.n_rels!=graph.n_rels)goto done;
    size_t reset=apf_clear_placement(&run);
    double read_seconds=ves_clock_sec()-reading;loaded+=read_seconds;
    AsmChart *placed=ARENA_ALLOC(arena,run.n_charts*sizeof *placed);memcpy(placed,run.charts,run.n_charts*sizeof *placed);
    uint32_t *continuity=ARENA_ALLOC(arena,run.n_rels*sizeof *continuity);AgrResult *result=ARENA_CALLOC(arena,plan.count,sizeof *result);
    for(size_t i=0;i<run.n_rels;i++)continuity[i]=run.rels[i].continuity;
    for(int worker=0;worker<workers;worker++){
        if(snprintf(path,sizeof path,"%s/worker_%d.uvbin",dir,worker)>=(int)sizeof path ||
           agp_read(path,&run,&plan,worker,hash,placed,continuity,result))goto done;
    }
    uint8_t *keep=ARENA_CALLOC(arena,plan.count,1);
    if(refine && agp_select_regions(&run,&plan,result,placed,dir,minimum,keep))goto done;
    snprintf(path,sizeof path,"%s/regions.csv",dir);FILE *ledger=fopen(path,"wb");if(!ledger)goto done;
    int okay=fputs("region,eligible_area,seeds,charts,represented_area,status,seconds\n",ledger)>=0;
    size_t completed=0,skipped=0;double cursor=0;
    for(size_t k=0;k<plan.count;k++){
        const AgrResult *r=result+k;
        if(fprintf(ledger,"%zu,%.17g,%zu,%zu,%.17g,%d,%.17g\n",r->root,r->area,r->seeds,r->charts,r->represented_area,r->status,r->seconds)<0)okay=0;
        if(r->status){skipped++;continue;}completed++;
        if(refine && !keep[k])continue;
        double shift[2]={cursor-r->lo[0],-r->lo[1]};cursor+=r->hi[0]-r->lo[0]+65536;
        for(size_t c=0;c<run.n_charts;c++)if(plan.group[c]==r->root && AsmChart_registered(placed+c)){
            AsmChart *ch=placed+c;for(size_t v=0;v<ch->nv;v++)for(int d=0;d<2;d++)ch->placed_uv[2*v+d]+=shift[d];
            ch->pose_x+=shift[0];ch->pose_y+=shift[1];
        }
    }
    if(fclose(ledger))okay=0;if(!okay)goto done;
    AsmRun merged;
    if(!agr_merge(&run,arena,placed,continuity,plan.group,result,plan.count,refine?keep:NULL,&merged))goto done;
    run=merged;
    AsmField_threads(24);
    rc=agr_finish(&run,dir,started,seconds,minimum,workers,reset,plan.count,completed,skipped,plan.potential,
                  loaded,ves_clock_sec()-work_started-read_seconds,refine>1?"private_processes_refined_aligned":refine?"private_processes_refined":"private_processes",refine>1);
done:
    AsmField_threads(24);Arena_dispose(&arena);return rc;
}

int AsmRepair_region_worker(const char *input,const char *dir,double deadline,double minimum,int workers,int worker)
{return agp_worker(input,dir,deadline,minimum,workers,worker,0);}

int AsmRepair_region_refine_worker(const char *input,const char *dir,double deadline,double minimum,int workers,int worker)
{return agp_worker(input,dir,deadline,minimum,workers,worker,1);}

int AsmRepair_required_processes_case(const char *exe,const char *input,const char *dir,double seconds,double minimum,int workers)
{return agp_case(exe,input,dir,seconds,minimum,workers,0);}

int AsmRepair_required_processes_refine_case(const char *exe,const char *input,const char *dir,double seconds,double minimum,int workers)
{return agp_case(exe,input,dir,seconds,minimum,workers,1);}

int AsmRepair_required_processes_aligned_case(const char *exe,const char *input,const char *dir,double seconds,double minimum,int workers)
{return agp_case(exe,input,dir,seconds,minimum,workers,2);}
