/* A disconnected component has a free binary orientation gauge. Resolve it
 * from original boundary parity before attempting a proper rigid join. All
 * required source paths and all already passing seams move together. */
typedef struct AgpParity {
    size_t charts,represented,boundaries;
    const char *reason;
} AgpParity;

static int agp_component_parity(AsmRun *run,size_t relation,size_t moving,AgpParity *out)
{
    memset(out,0,sizeof *out);out->reason="invalid_parity_seed";
    if(!run || relation>=run->n_rels || moving>=run->n_charts)return 0;
    const AsmRelation *target=run->rels+relation;size_t nc=run->n_charts;
    if(target->a<0 || target->b<0 || (size_t)target->a>=nc || (size_t)target->b>=nc ||
       !AsmChart_registered(run->charts+target->a) || !AsmChart_registered(run->charts+target->b) ||
       !AsmChart_registered(run->charts+moving))return 0;
    int mismatch=!!((run->charts[target->a].flags^run->charts[target->b].flags)&ASM_CHART_MIRROR) !=
                 !!(target->flags&ASM_REL_PARITY);
    if(!mismatch){out->reason="already_consistent";return 1;}
    if(!apa_source(target) || target->flags&(ASM_REL_DROPPED|ASM_REL_CONTACT|ASM_REL_CROSSWRAP)){
        out->reason="parity_source_veto";return 0;
    }
    Arena_T scratch=Arena_new();Arena_Mark mark=Arena_save(run->arena);int okay=0,changed=0;
    AsmChart *saved=ARENA_ALLOC(scratch,nc*sizeof *saved);memcpy(saved,run->charts,nc*sizeof *saved);
    size_t *group=ARENA_ALLOC(scratch,nc*sizeof *group);
    AsmSeamMeasure *before=ARENA_CALLOC(scratch,run->n_rels,sizeof *before);
    AsmSeamMeasure *after=ARENA_CALLOC(scratch,run->n_rels,sizeof *after);
    if(AsmField_measure_source_seams(run,before)){out->reason="parity_source_measure_failed";goto done;}
    for(size_t c=0;c<nc;c++)group[c]=c;
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;
        if(!apa_required_source(r) && !before[i].pass)continue;
        size_t a=apr_root(group,(size_t)r->a),b=apr_root(group,(size_t)r->b);group[a>b?a:b]=a<b?a:b;
    }
    size_t a=apr_root(group,(size_t)target->a),b=apr_root(group,(size_t)target->b),root=apr_root(group,moving);
    if(a==b){out->reason="parity_inside_protected_component";goto done;}
    if(root!=a && root!=b){out->reason="parity_component_not_incident";goto done;}
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;
        if(!apa_source(r) || r->flags&(ASM_REL_DROPPED|ASM_REL_CONTACT|ASM_REL_CROSSWRAP) ||
           !AsmChart_registered(run->charts+r->a) || !AsmChart_registered(run->charts+r->b))continue;
        size_t ga=apr_root(group,(size_t)r->a),gb=apr_root(group,(size_t)r->b);
        if(!((ga==a && gb==b) || (ga==b && gb==a)))continue;
        out->boundaries++;
        if(!!((run->charts[r->a].flags^run->charts[r->b].flags)&ASM_CHART_MIRROR)==!!(r->flags&ASM_REL_PARITY)){
            out->reason="contradictory_component_parity";goto done;
        }
    }
    double lo=DBL_MAX,hi=-DBL_MAX;
    for(size_t c=0;c<nc;c++)if(apr_root(group,c)==root && AsmChart_registered(run->charts+c))
        for(size_t v=0;v<run->charts[c].nv;v++){
            double p[2];AsmChart_point(run->charts+c,v,p);lo=fmin(lo,p[0]);hi=fmax(hi,p[0]);
        }
    double center=lo+.5*(hi-lo);
    if(!isfinite(center)){out->reason="nonfinite_component_reflection";goto done;}
    changed=1;
    for(size_t c=0;c<nc;c++)if(apr_root(group,c)==root){
        AsmChart *chart=run->charts+c;
        if(AsmChart_registered(chart)){
            double *uv=ARENA_ALLOC(run->arena,2*chart->nv*sizeof *uv);
            for(size_t v=0;v<chart->nv;v++){
                double p[2];AsmChart_point(chart,v,p);uv[2*v]=center-(p[0]-center);uv[2*v+1]=p[1];
                if(!isfinite(uv[2*v]) || !isfinite(uv[2*v+1])){out->reason="nonfinite_component_reflection";goto done;}
            }
            chart->placed_uv=uv;out->represented++;
        }
        chart->flags^=ASM_CHART_MIRROR;out->charts++;
    }
    if(AsmField_measure_source_seams(run,after)){out->reason="reflected_source_measure_failed";goto done;}
    for(size_t i=0;i<run->n_rels;i++)if(before[i].pass && !after[i].pass){out->reason="reflection_lost_passing_seam";goto done;}
    out->reason="reflected_protected_component";okay=1;
done:
    if(!okay){if(changed)memcpy(run->charts,saved,nc*sizeof *saved);Arena_restore(run->arena,mark);}
    Arena_dispose(&scratch);return okay;
}
