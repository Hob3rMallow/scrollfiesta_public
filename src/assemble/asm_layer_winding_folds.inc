/* A zero net normal turn does not distinguish an accordion fold from a
 * shortcut. Retain a measured intermediate crossing and require it to be a
 * separator of the actual source relation graph before recognizing the fold.
 * Missing, ambiguous, outside-subset or bypassed witnesses keep the conflict.
 * This first certificate covers two opposite half-turns; higher-order stacks
 * retain their original verdict until their full crossing chain is checked. */
static int aw_fold_ray_order(const AwHit *a,const AwHit *b)
{
    if(a->a!=b->a)return a->a<b->a?-1:1;
    if(a->va!=b->va)return a->va<b->va?-1:1;
    return a->side<b->side?-1:a->side>b->side;
}

static int aw_fold_hit_order(const void *a,const void *b)
{
    const AwHit *x=*(const AwHit *const *)a,*y=*(const AwHit *const *)b;
    int order=aw_fold_ray_order(x,y);
    return order?order:aw_hit_order(x,y);
}

static const AwHit **aw_fold_first_hits(Arena_T arena,const AwHit *hit,size_t n,size_t *count)
{
    size_t nr=0;
    for(size_t i=0;i<n;i++)nr+=(size_t)(hit[i].order==1);
    const AwHit **r=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *r);
    size_t next=0;
    for(size_t i=0;i<n;i++)if(hit[i].order==1)r[next++]=hit+i;
    qsort(r,nr,sizeof *r,aw_fold_hit_order);*count=nr;return r;
}

static const AwHit *aw_fold_first_hit(const AwHit *const *first,size_t n,const AwHit *hit)
{
    if(hit->order!=2 || (hit->side!=1 && hit->side!=-1) ||
       !isfinite(hit->distance) || !(hit->distance>0) || !isfinite(hit->l0) || !isfinite(hit->l1) ||
       hit->l0<0 || hit->l1<0 || (double)hit->l0+hit->l1>1.0+4.0*FLT_EPSILON)return NULL;
    size_t lo=0,hi=n;
    while(lo<hi){size_t mid=lo+(hi-lo)/2;if(aw_fold_ray_order(first[mid],hit)<0)lo=mid+1;else hi=mid;}
    if(lo==n || aw_fold_ray_order(first[lo],hit))return NULL;
    const AwHit *q=first[lo];
    if(q->b==hit->a || q->b==hit->b || !isfinite(q->distance) ||
       !(q->distance>0 && q->distance<hit->distance))return NULL;
    /* A retained ray can appear more than once in a table. Only identical
     * observations may collapse; conflicting first hits are not a witness. */
    for(size_t i=lo+1;i<n && !aw_fold_ray_order(first[i],hit);i++){
        const AwHit *r=first[i];
        if(r->b!=q->b || r->fb!=q->fb || memcmp(&r->l0,&q->l0,sizeof r->l0) ||
           memcmp(&r->l1,&q->l1,sizeof r->l1) || memcmp(&r->distance,&q->distance,sizeof r->distance))return NULL;
    }
    return q;
}

static int32_t aw_fold_hit_vertex(const AsmChart *ch,int32_t face,float l0,float l1)
{
    if(face<0 || !ch->faces || (size_t)face>=ch->nf || !aw_face_ok(ch,(size_t)face) ||
       !isfinite(l0) || !isfinite(l1) || l0<0 || l1<0 || (double)l0+l1>1.0+4.0*FLT_EPSILON)return -1;
    double bw[3]={l0,l1,1.0-(double)l0-l1};int k=0;
    for(int d=1;d<3;d++)if(bw[d]>bw[k])k=d;
    return ch->faces[3*(size_t)face+(size_t)k];
}

static int aw_fold_certified(const AsmWinding *w,const AsmRun *run,const AsmWindingPair *p,
                             Arena_T scratch,const size_t *chart,size_t n_chart,const size_t *pos,
                             const double *off,const size_t *comp,const double *gp,const size_t *root,
                             const size_t *rel_first,const size_t *rel_list,size_t *queue,uint8_t **seen)
{
    size_t nc=run->n_charts;
    if(!p->via_valid || p->via<0 || (size_t)p->via>=nc || p->via==p->a || p->via==p->b)return 0;
    size_t a=pos[p->a],b=pos[p->b],v=pos[p->via];
    if(a>=n_chart || b>=n_chart || v>=n_chart || comp[v]==SIZE_MAX || root[comp[v]]!=root[comp[a]])return 0;
    double av=off[a]+gp[comp[a]]+p->lift_a,bv=off[b]+gp[comp[b]]+p->lift_b;
    double vv=off[v]+gp[comp[v]]+p->lift_via,t1=vv-av,t2=bv-vv;
    if(!isfinite(t1) || !isfinite(t2) || (t1>0)==(t2>0) ||
       fabs(t1)<ASM_WINDING_FUSED_RAD || fabs(t1)>=3.0*ASM_WINDING_FUSED_RAD ||
       fabs(t2)<ASM_WINDING_FUSED_RAD || fabs(t2)>=3.0*ASM_WINDING_FUSED_RAD)return 0;
    /* A legitimate fold path is insufficient if a shortcut can bypass it.
     * Remove the intermediate chart and ask whether ANY source path survives.
     * Use every valid supplied relation, including minority interface seams;
     * do not silently disregard a possible shortcut to manufacture a rescue. */
    if(!*seen)*seen=ARENA_ALLOC(scratch,n_chart);
    memset(*seen,0,n_chart);size_t head=0,tail=0;queue[tail++]=a;(*seen)[a]=1;
    while(head<tail){
        size_t k=queue[head++],c=chart[k];
        for(size_t j=rel_first[c];j<rel_first[c+1];j++){
            size_t r=rel_list[j];
            if(r>=w->n_rels || r>=run->n_rels || !w->cross[r].valid)continue;
            const AsmRelation *rel=run->rels+r;
            if(rel->a<0 || rel->b<0 || ((size_t)rel->a!=c && (size_t)rel->b!=c))continue;
            size_t o=(size_t)rel->a==c?(size_t)rel->b:(size_t)rel->a;
            if(o>=nc || o==(size_t)p->via || pos[o]>=n_chart)continue;
            size_t next=pos[o];if(next==b)return 0;
            if(!(*seen)[next]){(*seen)[next]=1;queue[tail++]=next;}
        }
    }
    return 1;
}
