/* A sampled opposite-normal band can span several adjacent mesh charts.
 * Keep the exact first-crossing witness as the anchor. Its connected band
 * contains only seams observed in the opposite half-turn, in the supplied
 * lifted frame. Cutting those seams (not every chart they touch) must separate
 * the two end charts. Any unmeasured or non-band bypass keeps the conflict. */
static int aw_fold_band_edge(const AsmWinding *w,const AsmRun *run,size_t r,size_t c,
    const size_t *pos,size_t n,const double *off,const size_t *comp,const double *gp,
    const size_t *root,size_t group,double av,double bv,double vv,size_t *other)
{
    if(r>=run->n_rels || r>=w->n_rels)return 0;
    const AsmRelation *rel=run->rels+r;
    if(rel->a<0 || rel->b<0 || ((size_t)rel->a!=c && (size_t)rel->b!=c))return 0;
    size_t o=(size_t)rel->a==c?(size_t)rel->b:(size_t)rel->a;
    if(o>=run->n_charts || pos[o]>=n)return 0;*other=o;
    if(!w->cross[r].valid)return 0;
    const AsmWindingCross *cross=w->cross+r;
    size_t ka=pos[rel->a],kb=pos[rel->b];
    if(ka>=n || kb>=n || comp[ka]==SIZE_MAX || comp[kb]==SIZE_MAX ||
       root[comp[ka]]!=group || root[comp[kb]]!=group)return 0;
    double angle[2]={off[ka]+gp[comp[ka]]+cross->lift_a,
                     off[kb]+gp[comp[kb]]+cross->lift_b};
    for(int k=0;k<2;k++){
        double ta=angle[k]-av,tb=angle[k]-bv;
        if(!isfinite(angle[k]) || (ta>0)!=(vv-av>0) || (tb>0)!=(vv-bv>0) ||
           fabs(ta)<ASM_WINDING_FUSED_RAD || fabs(ta)>=3*ASM_WINDING_FUSED_RAD ||
           fabs(tb)<ASM_WINDING_FUSED_RAD || fabs(tb)>=3*ASM_WINDING_FUSED_RAD)return 0;
    }
    return 1;
}

static int aw_fold_band_certified(const AsmWinding *w,const AsmRun *run,const AsmWindingPair *p,
    Arena_T scratch,const size_t *chart,size_t n,const size_t *pos,const double *off,
    const size_t *comp,const double *gp,const size_t *root,const size_t *first,const size_t *list,
    size_t *queue,uint8_t **seen)
{
    size_t nc=run->n_charts;
    if(!p->via_valid || p->via<0 || (size_t)p->via>=nc || p->via==p->a || p->via==p->b)return 0;
    size_t a=pos[p->a],b=pos[p->b],v=pos[p->via];
    if(a>=n || b>=n || v>=n || comp[v]==SIZE_MAX || root[comp[v]]!=root[comp[a]])return 0;
    double av=off[a]+gp[comp[a]]+p->lift_a,bv=off[b]+gp[comp[b]]+p->lift_b;
    double vv=off[v]+gp[comp[v]]+p->lift_via,ta=vv-av,tb=vv-bv;
    if(!isfinite(ta) || !isfinite(tb) || (ta>0)!=(tb>0) ||
       fabs(ta)<ASM_WINDING_FUSED_RAD || fabs(ta)>=3*ASM_WINDING_FUSED_RAD ||
       fabs(tb)<ASM_WINDING_FUSED_RAD || fabs(tb)>=3*ASM_WINDING_FUSED_RAD)return 0;
    Arena_Mark mark=Arena_save(scratch);uint8_t *band=ARENA_CALLOC(scratch,n,1);
    size_t head=0,tail=0;queue[tail++]=v;band[v]=1;
    while(head<tail){
        size_t k=queue[head++],c=chart[k];
        for(size_t j=first[c];j<first[c+1];j++){
            size_t o=SIZE_MAX;
            if(!aw_fold_band_edge(w,run,list[j],c,pos,n,off,comp,gp,root,root[comp[a]],av,bv,vv,&o))continue;
            size_t q=pos[o];if(q!=a && q!=b && !band[q]){band[q]=1;queue[tail++]=q;}
        }
    }
    /* Scratch for reachability is reusable, but must outlive this arena mark. */
    (void)seen;uint8_t *reached=ARENA_CALLOC(scratch,n,1);
    head=tail=0;queue[tail++]=a;reached[a]=1;int separated=1;
    while(head<tail && separated){
        size_t k=queue[head++],c=chart[k];
        for(size_t j=first[c];j<first[c+1];j++){
            size_t r=list[j],o=SIZE_MAX;
            int opposite=aw_fold_band_edge(w,run,r,c,pos,n,off,comp,gp,root,root[comp[a]],av,bv,vv,&o);
            if(o==SIZE_MAX || o==(size_t)p->via)continue;
            size_t q=pos[o];
            if(opposite && (band[k] || band[q]))continue;
            if(q==b){separated=0;break;}
            if(!reached[q]){reached[q]=1;queue[tail++]=q;}
        }
    }
    Arena_restore(scratch,mark);return separated;
}
