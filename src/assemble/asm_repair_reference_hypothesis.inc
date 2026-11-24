/* A raw rotation veto is a hypothesis, not a successful join. In this private
 * trial only, require every eligible source seam across the requested pair,
 * then use the existing complete-component transaction. The raw veto remains
 * in the ledger even when the complete geometry proves a join. Recorded tears,
 * contact/layer cuts and withdrawn reconstructions are never reopened here. */
static int hbs_hypothesis_relation(const AhbState *s,const AsmRelation *r,size_t a,size_t b)
{
    uint32_t protected_flags=ASM_REL_TORN|ASM_REL_CONTACT|ASM_REL_DROPPED|ASM_REL_LAYER_CUT|ASM_REL_RECON_GATED;
    if(!r || !(r->flags&ASM_REL_CROSSWRAP) || (r->flags&protected_flags) ||
       !(r->continuity&(ASM_CONT_SOURCE|ASM_CONT_CUT|ASM_CONT_VERIFIED)) ||
       AsmField_relation_required(r) || r->corr_count<=0 || r->a<0 || r->b<0 || r->a==r->b ||
       (size_t)r->a>=s->run->n_charts || (size_t)r->b>=s->run->n_charts)return 0;
    size_t x=s->owner[r->a],y=s->owner[r->b];
    return (x==a && y==b) || (x==b && y==a);
}

static int hbs_hypothesis(AhbState *s,size_t a,size_t b,const AsmWindingChartSpan *span,
                           double seconds,int threads,HbsRow *row)
{
    memset(row,0,sizeof *row);row->a=a;row->b=b;row->parent=SIZE_MAX;row->status=2;
    row->reason="no_eligible_source_hypothesis";
    if(a==b || !ahb_active(s,a) || !ahb_active(s,b) || !s->winding || !span)return -1;
    Arena_T arena=Arena_new();size_t nr=s->run->n_rels,count=0;int rc=0;
    size_t *changed=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *changed);
    uint32_t *before=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *before);
    size_t *rel_first=s->rel_first,*rel_list=s->rel_list,*cut_first=s->cut_first,*cut_rel=s->cut_rel;
    for(size_t i=0;i<nr;i++){
        AsmRelation *r=s->run->rels+i;
        if(!hbs_hypothesis_relation(s,r,a,b))continue;
        changed[count]=i;before[count++]=r->continuity;r->continuity|=ASM_CONT_REQUIRED;
    }
    if(!count)goto done;
    ahb_index(s);
    rc=hbs_attempt(s,a,b,span,9,seconds,threads,row);
    row->hypothesis_seams=count;
    if(!row->accepted){
        for(size_t k=0;k<count;k++)s->run->rels[changed[k]].continuity=before[k];
        s->rel_first=rel_first;s->rel_list=rel_list;s->cut_first=cut_first;s->cut_rel=cut_rel;
        row->hypothesis_rolled_back=1;
    }
    fprintf(stderr,"[source hypothesis] %zu + %zu: %zu source seams, %s; raw vetoes retained\n",
        a,b,count,row->accepted?"complete certified join":"refused; obligations restored");
done:
    Arena_dispose(&arena);return rc;
}
