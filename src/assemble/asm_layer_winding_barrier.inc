/* A graph-cut diagnostic for cancelling folds without a first hit on the
 * exact same ray. Both endpoints have nearly the same lifted normal. If
 * EVERY source path between them must cross an observed opposite-normal
 * seam, the path must turn away and return. This is a material fold, even
 * when the ray misses its middle sheet. Unknown seams remain possible
 * bypasses. No chart is removed, and no geometry/admission policy changes. */
static int aw_fold_barrier_certified(const AsmWinding *w,const AsmRun *run,const AsmWindingPair *p,
    Arena_T scratch,const size_t *chart,size_t n,const size_t *pos,const double *off,
    const size_t *comp,const double *gp,const size_t *root,const size_t *first,const size_t *list,
    size_t *queue,uint8_t **seen)
{
    size_t a=pos[p->a],b=pos[p->b];
    if(a>=n || b>=n || a==b || comp[a]==SIZE_MAX || comp[b]==SIZE_MAX || root[comp[a]]!=root[comp[b]])return 0;
    double av=off[a]+gp[comp[a]]+p->lift_a,bv=off[b]+gp[comp[b]]+p->lift_b;
    if(!isfinite(av) || !isfinite(bv) || fabs(bv-av)>=ASM_WINDING_FUSED_RAD)return 0;
    if(!*seen)*seen=ARENA_ALLOC(scratch,n);
    /* Try each direction separately; do not combine unrelated positive and
     * negative excursions to manufacture an opposite-normal separator. */
    for(int direction=-1;direction<=1;direction+=2){
        double vv=av+direction*AW_PI;size_t head=0,tail=0,cut=0;
        memset(*seen,0,n);queue[tail++]=a;(*seen)[a]=1;int reaches=0;
        while(head<tail && !reaches){
            size_t k=queue[head++],c=chart[k];
            for(size_t j=first[c];j<first[c+1];j++){
                size_t o=SIZE_MAX;
                int opposite=aw_fold_band_edge(w,run,list[j],c,pos,n,off,comp,gp,root,root[comp[a]],av,bv,vv,&o);
                if(o==SIZE_MAX)continue;
                if(opposite){cut++;continue;}
                size_t q=pos[o];if(q==b){reaches=1;break;}
                if(!(*seen)[q]){(*seen)[q]=1;queue[tail++]=q;}
            }
        }
        if(!reaches && cut)return 1;
    }
    return 0;
}

/* Unlike the representative-seam screen above, remove a chart only when
 * EVERY directly observed vertex and geometric face normal is opposite.
 * Collapsing all points of any other chart to one graph node can add bypasses,
 * never hide one. Unknown relations and charts remain traversable. */
static int aw_chart_barrier_certified(const AsmWinding *w,const AsmRun *run,const AsmWindingPair *p,
    Arena_T scratch,const size_t *chart,size_t n,const size_t *pos,const double *off,
    const size_t *comp,const double *gp,const size_t *root,const size_t *first,const size_t *list,
    size_t *queue,uint8_t **seen,const AsmWindingChartSpan *spans)
{
    (void)w;size_t a=pos[p->a],b=pos[p->b];
    if(!spans || a>=n || b>=n || a==b || comp[a]==SIZE_MAX || comp[b]==SIZE_MAX || root[comp[a]]!=root[comp[b]])return 0;
    double av=off[a]+gp[comp[a]]+p->lift_a,bv=off[b]+gp[comp[b]]+p->lift_b;
    if(!isfinite(av) || !isfinite(bv) || fabs(bv-av)>=ASM_WINDING_FUSED_RAD)return 0;
    if(!*seen)*seen=ARENA_ALLOC(scratch,n);
    for(int direction=-1;direction<=1;direction+=2){
        size_t head=0,tail=0,cut=0;memset(*seen,0,n);queue[tail++]=a;(*seen)[a]=1;int reaches=0;
        while(head<tail && !reaches){
            size_t k=queue[head++],c=chart[k];
            for(size_t j=first[c];j<first[c+1];j++){
                size_t r=list[j];if(r>=run->n_rels)continue;const AsmRelation *rel=run->rels+r;
                if(rel->a<0 || rel->b<0 || ((size_t)rel->a!=c && (size_t)rel->b!=c))continue;
                size_t o=(size_t)rel->a==c?(size_t)rel->b:(size_t)rel->a;
                if(o>=run->n_charts || pos[o]>=n)continue;
                size_t q=pos[o];if(q==b){reaches=1;break;}if((*seen)[q])continue;
                int opposite=q!=a && spans[o].valid && comp[q]!=SIZE_MAX && root[comp[q]]==root[comp[a]];
                if(opposite){
                    double bounds[2]={off[q]+gp[comp[q]]+spans[o].lower,off[q]+gp[comp[q]]+spans[o].upper};
                    for(int d=0;d<2;d++){
                        double ta=direction*(bounds[d]-av),tb=direction*(bounds[d]-bv);
                        if(!isfinite(ta) || !isfinite(tb) || ta<ASM_WINDING_FUSED_RAD || ta>=3*ASM_WINDING_FUSED_RAD ||
                           tb<ASM_WINDING_FUSED_RAD || tb>=3*ASM_WINDING_FUSED_RAD)opposite=0;
                    }
                }
                (*seen)[q]=1;
                if(opposite){cut++;continue;}
                queue[tail++]=q;
            }
        }
        if(!reaches && cut)return 1;
    }
    return 0;
}
