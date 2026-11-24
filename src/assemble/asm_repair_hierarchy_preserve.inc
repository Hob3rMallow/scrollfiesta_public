/* Recovery starts from certified connected pieces. A proposal may move and
 * deform them, but may not replace an existing seam by a tear or an ejection.
 * The streamed seam audit includes the complete union, including seams outside
 * the correction's local band. No coordinates are published before it passes. */
typedef struct AhbPreserveRead {
    const AhbState *state;
    const AhbPlan *plan;
    const size_t *global;
    double *const *override;
} AhbPreserveRead;

static int ahb_preserve_read(void *context,size_t local,Arena_T arena,AsmChart *out)
{
    const AhbPreserveRead *r=context;size_t c=r->global[local];
    if(ahb_read_current(arena,r->state,c,out))return -1;
    out->id=(int32_t)local;
    int core=r->state->owner[c]==r->plan->core;
    if(r->override && r->override[c])out->placed_uv=r->override[c];
    else if(core){
        double *uv=ARENA_ALLOC(arena,2*out->nv*sizeof *uv);
        for(size_t v=0;v<out->nv;v++)ahb_move(&r->plan->motion,out->placed_uv+2*v,uv+2*v);
        out->placed_uv=uv;
    }
    if(core && r->plan->motion.reflect)out->flags^=ASM_CHART_MIRROR;
    return 0;
}

static int ahb_preserve_proposal(const AhbState *s,const AhbPlan *p,const AhbFix *fix,AhbPublish *pub,
                                 size_t **lock,size_t *locks)
{
    *lock=NULL;*locks=0;
    if(fix && (fix->out.best.removed || fix->out.best.components!=1 || !fix->out.best.complete))return 0;
    Arena_T a=pub->scratch;const AsmRun *run=s->run;size_t nc=run->n_charts;
    size_t n=s->node[p->anchor].charts+s->node[p->core].charts;
    size_t *chart=ARENA_ALLOC(a,n*sizeof *chart),*local=ARENA_ALLOC(a,nc*sizeof *local);
    size_t count=ahb_node_charts(s,p->anchor,chart);count+=ahb_node_charts(s,p->core,chart+count);
    if(count!=n)return 0;
    qsort(chart,n,sizeof *chart,ahb_index_order);
    for(size_t c=0;c<nc;c++)local[c]=SIZE_MAX;
    for(size_t k=0;k<n;k++)local[chart[k]]=k;
    if(fix)for(size_t k=0;k<fix->U.charts;k++)pub->override[fix->U.chart[k]]=fix->uv[k];
    AsmRun trial={0};trial.arena=a;trial.continuity_ready=1;trial.corr=run->corr;trial.n_corr=run->n_corr;
    trial.n_charts=n;trial.charts=ARENA_ALLOC(a,n*sizeof *trial.charts);
    size_t cap=0;
    for(size_t k=0;k<n;k++){
        size_t c=chart[k];trial.charts[k]=run->charts[c];trial.charts[k].id=(int32_t)k;
        if(s->owner[c]==p->core && p->motion.reflect)trial.charts[k].flags^=ASM_CHART_MIRROR;
        cap+=s->rel_first[c+1]-s->rel_first[c]+s->cut_first[c+1]-s->cut_first[c];
    }
    trial.rels=ARENA_ALLOC(a,(cap?cap:1)*sizeof *trial.rels);
    size_t *relation=ARENA_ALLOC(a,(cap?cap:1)*sizeof *relation);
    for(size_t k=0;k<n;k++){
        size_t c=chart[k];
        for(int cut=0;cut<2;cut++){
            const size_t *first=cut?s->cut_first:s->rel_first,*list=cut?s->cut_rel:s->rel_list;
            for(size_t j=first[c];j<first[c+1];j++){
                size_t id=list[j];AsmRelation r=run->rels[id];size_t other=ahb_other(&r,c);
                if(other<c || local[other]==SIZE_MAX)continue;
                r.a=(int32_t)local[(size_t)r.a];r.b=(int32_t)local[(size_t)r.b];
                relation[trial.n_rels]=id;trial.rels[trial.n_rels++]=r;
            }
        }
    }
    AsmSeamMeasure *m=ARENA_CALLOC(a,trial.n_rels?trial.n_rels:1,sizeof *m);
    AhbPreserveRead reader={s,p,chart,fix?pub->override:NULL};
    int okay=!AsmField_measure_source_seams_reader(&trial,NULL,ahb_preserve_read,&reader,m);
    *lock=ARENA_ALLOC(a,(trial.n_rels?trial.n_rels:1)*sizeof **lock);
    for(size_t i=0;i<trial.n_rels && okay;i++){
        size_t id=relation[i];int soft=s->join_marked && s->join_marked[id];
        if(!soft && !m[i].pass)okay=0;
        if(soft && m[i].pass)(*lock)[(*locks)++]=id;
    }
    if(fix)for(size_t k=0;k<fix->U.charts;k++)pub->override[fix->U.chart[k]]=NULL;
    return okay;
}
