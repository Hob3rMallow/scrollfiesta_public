/* A frontier cannot enter a source component with no placed neighbor.
 * Seed only substantial, wholly unrepresented eligible components. Required
 * paths through unusable charts still forbid an independent seed frame. */
typedef struct AnsRegion { size_t root;double area; } AnsRegion;
typedef struct AnsStats {
    size_t regions,attempts,seeds,faces,deferred_regions;
    double potential_area,seeded_area,seconds;
    int expired;
} AnsStats;

static int ans_region_order(const void *a,const void *b)
{
    const AnsRegion *x=a,*y=b;if(x->area!=y->area)return x->area>y->area?-1:1;
    return x->root<y->root?-1:x->root>y->root;
}

/* Place chart `best` as an independent seed at u = *cursor: its intrinsic
 * map must pass the chart metric and have no self-contact once shifted, and
 * the cursor lies beyond every placed chart, so nothing else can overlap it.
 * Returns 1 when placed (and advances the cursor), 0 when refused. */
static int ans_place_seed(AsmRun *run,Arena_T arena,size_t best,double *cursor,double gap,double deadline,const char **reason)
{
    int kept=0;*reason="intrinsic_metric_failed";
    AsmChart candidate=run->charts[best];candidate.id=0;candidate.placed=1;candidate.placement_state=ASM_PLACE_ROOT;
    candidate.placed_uv=NULL;candidate.pose_x=candidate.pose_y=candidate.pose_theta=0;
    AsmRun one={0};one.arena=arena;one.charts=&candidate;one.n_charts=1;
    AsmField *f=AsmField_new(arena,&one);
    if(f && apa_chart_metric(f,0)){
        double lo[2]={DBL_MAX,DBL_MAX},hi=-DBL_MAX;
        for(size_t v=0;v<f->nv;v++){lo[0]=fmin(lo[0],f->uv[2*v]);lo[1]=fmin(lo[1],f->uv[2*v+1]);hi=fmax(hi,f->uv[2*v]);}
        double shift[2]={*cursor-lo[0],-lo[1]};
        for(size_t v=0;v<f->nv;v++)for(int d=0;d<2;d++)f->uv[2*v+d]+=shift[d];
        AsmContactStats contacts={0};*reason="seed_contact_or_metric_failed";
        if(apa_chart_metric(f,0) && !AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&contacts) && !contacts.pairs){
            if(deadline>0 && ves_clock_sec()>=deadline)*reason="deadline";
            else{
                AsmChart *ch=run->charts+best;double *uv=ARENA_ALLOC(run->arena,2*ch->nv*sizeof(double));memcpy(uv,f->uv,2*ch->nv*sizeof(double));
                ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;ch->placement_parent=-1;ch->placement_support=0;ch->placement_rms=0;
                ch->pose_theta=0;ch->pose_x=shift[0];ch->pose_y=shift[1];ch->placed_uv=uv;
                *cursor+=hi-lo[0]+gap;kept=1;*reason="kept";
            }
        }
    }
    return kept;
}

static int ans_seed_mode(AsmRun *run,double minimum_area,double gap,double deadline,int required_only,AnsStats *out,FILE *ledger)
{
    memset(out,0,sizeof *out);double started=ves_clock_sec();int rc=-1;
    Arena_T arena=Arena_new();size_t nc=run->n_charts;
    if(!(minimum_area>0) || !isfinite(minimum_area) || !(gap>0) || !isfinite(gap) || !nc || required_only<0 || required_only>1)goto done;
    if(deadline>0 && ves_clock_sec()>=deadline){rc=0;goto done;}
    size_t *group=ARENA_ALLOC(arena,nc*sizeof *group),*required=ARENA_ALLOC(arena,nc*sizeof *required);
    uint8_t *eligible=ARENA_CALLOC(arena,nc,1),*covered=ARENA_CALLOC(arena,nc,1),*required_covered=ARENA_CALLOC(arena,nc,1),*tried=ARENA_CALLOC(arena,nc,1);
    double *area=ARENA_CALLOC(arena,nc,sizeof *area);double right=0;
    for(size_t c=0;c<nc;c++){
        group[c]=required[c]=c;const AsmChart *ch=run->charts+c;
        eligible[c]=(uint8_t)(AsmChart_in_layout(ch) && ch->xyz && ch->faces && ch->nv && ch->nf);
        if(AsmChart_registered(ch))for(size_t v=0;v<ch->nv;v++){
            double p[2];AsmChart_point(ch,v,p);if(!isfinite(p[0]) || !isfinite(p[1]))goto done;right=fmax(right,p[0]);
        }
    }
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc)goto done;
        if(apa_required_source(r)){size_t a=apr_root(required,r->a),b=apr_root(required,r->b);required[a>b?a:b]=a<b?a:b;}
        if(!apa_source(r) || r->corr_count<=0 || !eligible[r->a] || !eligible[r->b] ||
           (!apa_required_source(r) && (r->flags&(ASM_REL_DROPPED|ASM_REL_CONTACT|ASM_REL_CROSSWRAP))))continue;
        size_t a=apr_root(group,r->a),b=apr_root(group,r->b);group[a>b?a:b]=a<b?a:b;
    }
    /* Optional placement evidence cannot reserve an independent required
     * frame. Include required paths through excluded charts in this graph;
     * any represented endpoint still forbids a second seed in that frame. */
    if(required_only)memcpy(group,required,nc*sizeof *group);
    for(size_t c=0;c<nc;c++)if(AsmChart_registered(run->charts+c))required_covered[apr_root(required,c)]=1;
    for(size_t c=0;c<nc;c++)if(eligible[c]){
        size_t g=apr_root(group,c);area[g]+=run->charts[c].area3d;
        if(AsmChart_registered(run->charts+c) || required_covered[apr_root(required,c)])covered[g]=1;
    }
    AnsRegion *regions=ARENA_ALLOC(arena,nc*sizeof *regions);
    for(size_t c=0;c<nc;c++)if(group[c]==c && !covered[c] && area[c]>=minimum_area){
        regions[out->regions++]=(AnsRegion){c,area[c]};out->potential_area+=area[c];
    }
    qsort(regions,out->regions,sizeof *regions,ans_region_order);
    if(ledger && fputs("region,region_area,chart,chart_area,faces,kept,reason,seconds\n",ledger)<0)goto done;
    double cursor=right+gap;
    for(size_t i=0;i<out->regions && !(deadline>0 && ves_clock_sec()>=deadline);i++){
        /* Two otherwise eligible components can share a required path
         * through an unusable chart. The first successful seed reserves
         * every required frame touched by that whole source component. */
        int reserved=0;
        for(size_t c=0;c<nc && !reserved;c++)if(eligible[c] && apr_root(group,c)==regions[i].root)
            reserved=required_covered[apr_root(required,c)]!=0;
        if(reserved){
            out->deferred_regions++;
            if(ledger && (fprintf(ledger,"%zu,%.17g,-1,0,0,0,required_path_reserved,0\n",regions[i].root,regions[i].area)<0 || fflush(ledger)))goto done;
            continue;
        }
        for(;;){
            if(deadline>0 && ves_clock_sec()>=deadline)break;
            size_t best=SIZE_MAX;
            for(size_t c=0;c<nc;c++)if(eligible[c] && !tried[c] && apr_root(group,c)==regions[i].root &&
                (best==SIZE_MAX || run->charts[c].area3d>run->charts[best].area3d))best=c;
            if(best==SIZE_MAX)break;
            tried[best]=1;out->attempts++;double candidate_started=ves_clock_sec();
            const char *reason="intrinsic_metric_failed";Arena_Mark mark=Arena_save(arena);
            int kept=ans_place_seed(run,arena,best,&cursor,gap,deadline,&reason);
            if(kept){
                const AsmChart *ch=run->charts+best;
                out->seeds++;out->faces+=ch->nf;out->seeded_area+=ch->area3d;
                for(size_t c=0;c<nc;c++)if(eligible[c] && apr_root(group,c)==regions[i].root)required_covered[apr_root(required,c)]=1;
            }
            if(ledger && (fprintf(ledger,"%zu,%.17g,%zu,%.17g,%zu,%d,%s,%.17g\n",regions[i].root,regions[i].area,best,
                run->charts[best].area3d,run->charts[best].nf,kept,reason,ves_clock_sec()-candidate_started)<0 || fflush(ledger)))goto done;
            Arena_restore(arena,mark);if(kept)break;
        }
    }
    rc=0;
done:
    out->seconds=ves_clock_sec()-started;out->expired=deadline>0 && ves_clock_sec()>=deadline;Arena_dispose(&arena);return rc;
}

static int ans_seed(AsmRun *run,double minimum_area,double gap,double deadline,AnsStats *out,FILE *ledger)
{return ans_seed_mode(run,minimum_area,gap,deadline,0,out,ledger);}

/* One more seed inside an already represented region whose frontier is
 * exhausted (ASM_REGION_RESEED).  The unplaced eligible charts are grouped
 * by required-source joins among themselves only, so a remainder that hangs
 * on the placed piece solely through refused charts is its own group; the
 * largest group of at least minimum_area gets one seed, placed beyond every
 * placed chart.  ans_seed_mode's rule that a represented required frame is
 * one sheet is exactly what this lifts, which is why it is opt-in. */
static int ans_reseed(AsmRun *run,double minimum_area,double gap,double deadline,AnsStats *out,FILE *ledger)
{
    memset(out,0,sizeof *out);double started=ves_clock_sec();int rc=-1;
    Arena_T arena=Arena_new();size_t nc=run->n_charts;
    if(!(minimum_area>0) || !isfinite(minimum_area) || !(gap>0) || !isfinite(gap) || !nc)goto done;
    if(deadline>0 && ves_clock_sec()>=deadline){rc=0;goto done;}
    size_t *group=ARENA_ALLOC(arena,nc*sizeof *group);uint8_t *eligible=ARENA_CALLOC(arena,nc,1);
    double *area=ARENA_CALLOC(arena,nc,sizeof *area);double right=0;
    for(size_t c=0;c<nc;c++){
        group[c]=c;const AsmChart *ch=run->charts+c;
        if(AsmChart_registered(ch)){
            for(size_t v=0;v<ch->nv;v++){double p[2];AsmChart_point(ch,v,p);if(!isfinite(p[0]) || !isfinite(p[1]))goto done;right=fmax(right,p[0]);}
            continue;
        }
        eligible[c]=(uint8_t)(AsmChart_in_layout(ch) && ch->xyz && ch->faces && ch->nv && ch->nf);
    }
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc)goto done;
        if(!apa_required_source(r) || !eligible[r->a] || !eligible[r->b])continue;
        size_t a=apr_root(group,r->a),b=apr_root(group,r->b);group[a>b?a:b]=a<b?a:b;
    }
    size_t top=SIZE_MAX;
    for(size_t c=0;c<nc;c++)if(eligible[c])area[apr_root(group,c)]+=run->charts[c].area3d;
    for(size_t c=0;c<nc;c++)if(eligible[c] && group[c]==c && area[c]>=minimum_area && (top==SIZE_MAX || area[c]>area[top]))top=c;
    if(top!=SIZE_MAX){out->regions=1;out->potential_area=area[top];}
    if(ledger && fputs("region,region_area,chart,chart_area,faces,kept,reason,seconds\n",ledger)<0)goto done;
    double cursor=right+gap;uint8_t *tried=ARENA_CALLOC(arena,nc,1);
    while(top!=SIZE_MAX && !(deadline>0 && ves_clock_sec()>=deadline)){
        size_t best=SIZE_MAX;
        for(size_t c=0;c<nc;c++)if(eligible[c] && !tried[c] && apr_root(group,c)==top &&
            (best==SIZE_MAX || run->charts[c].area3d>run->charts[best].area3d))best=c;
        if(best==SIZE_MAX)break;
        tried[best]=1;out->attempts++;double candidate_started=ves_clock_sec();
        const char *reason="intrinsic_metric_failed";Arena_Mark mark=Arena_save(arena);
        int kept=ans_place_seed(run,arena,best,&cursor,gap,deadline,&reason);
        if(kept){out->seeds++;out->faces+=run->charts[best].nf;out->seeded_area+=run->charts[best].area3d;}
        if(ledger && (fprintf(ledger,"%zu,%.17g,%zu,%.17g,%zu,%d,%s,%.17g\n",top,area[top],best,
            run->charts[best].area3d,run->charts[best].nf,kept,reason,ves_clock_sec()-candidate_started)<0 || fflush(ledger)))goto done;
        Arena_restore(arena,mark);if(kept)break;
    }
    rc=0;
done:
    out->seconds=ves_clock_sec()-started;out->expired=deadline>0 && ves_clock_sec()>=deadline;Arena_dispose(&arena);return rc;
}
