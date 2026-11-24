/* A seam certificate needs two charts, not a concatenation of every UV in
 * the scroll. Pair order improves locality; each relation retains exactly its
 * original witness order and floating-point reduction. The source boundary
 * cache is bounded too, including opened cuts and their material aliases. */
typedef struct AfsChart {
    Arena_T arena;
    size_t id;
    AsmChart chart,source;
    int32_t *material;
    AsmBoundaryLoops *loops;
} AfsChart;
typedef struct AfsOrder {size_t a,b,relation;} AfsOrder;

static int afs_order(const void *a,const void *b)
{
    const AfsOrder *x=a,*y=b;
    if(x->a!=y->a)return x->a<y->a?-1:1;
    if(x->b!=y->b)return x->b<y->b?-1:1;
    return x->relation<y->relation?-1:x->relation>y->relation;
}

static int afs_present(const AsmRun *run,const uint8_t *present,size_t c)
{return present?present[c]!=0:AsmChart_registered(run->charts+c);}

static int afs_load(AfsChart *slot,const AsmRun *run,size_t c,const size_t *first,const size_t *cuts,
                    AsmFieldChartReader reader,void *context)
{
    if(slot->id==c)return 0;
    Arena_free(slot->arena);slot->id=SIZE_MAX;slot->material=NULL;slot->loops=NULL;
    if(reader){if(reader(context,c,slot->arena,&slot->chart))return -1;}
    else slot->chart=run->charts[c];
    AsmChart *ch=&slot->chart;const AsmChart *meta=run->charts+c;
    if(ch->id!=(int32_t)c || ch->nv!=meta->nv || ch->nf!=meta->nf || !ch->nv || !ch->nf ||
       ch->nv>INT32_MAX || ch->nf>SIZE_MAX/96 || !ch->xyz || !ch->faces || (!ch->uv && !ch->placed_uv))return -1;
    for(size_t v=0;v<ch->nv;v++){
        double point[2];AsmChart_point(ch,v,point);if(!isfinite(point[0]) || !isfinite(point[1]))return -1;
    }
    slot->source=*ch;
    for(size_t k=first[c];k<first[c+1];k++){
        const AsmRelation *r=run->rels+cuts[k];const AsmCorr *corr=run->corr+r->corr_first;double weights[2];
        if(!aff_cut_weights(ch,r,corr,weights))continue;
        if(!slot->material){
            slot->material=ARENA_ALLOC(slot->arena,ch->nv*sizeof *slot->material);
            for(size_t v=0;v<ch->nv;v++)slot->material[v]=(int32_t)v;
        }
        for(int j=0;j<2;j++){
            int32_t a=aff_material_root(slot->material,corr[j].va),b=aff_material_root(slot->material,corr[j].vb);
            slot->material[a>b?a:b]=a<b?a:b;
        }
    }
    if(slot->material){
        for(size_t v=0;v<ch->nv;v++)slot->material[v]=aff_material_root(slot->material,(int32_t)v);
        slot->source.faces=ARENA_ALLOC(slot->arena,3*ch->nf*sizeof(int32_t));
        for(size_t k=0;k<3*ch->nf;k++){
            if(ch->faces[k]<0 || (size_t)ch->faces[k]>=ch->nv)return -1;
            slot->source.faces[k]=slot->material[ch->faces[k]];
        }
    }
    slot->id=c;return 0;
}

static int afs_weights(Arena_T arena,AfsChart *a,AfsChart *b,const AsmCorr *corr,size_t n,double *weights)
{
    if(!a->loops)a->loops=AsmBoundary_loops(a->arena,&a->source);
    if(!b->loops)b->loops=AsmBoundary_loops(b->arena,&b->source);
    const AsmCorr *samples=corr;
    if(a->material || b->material){
        AsmCorr *mapped=ARENA_ALLOC(arena,n*sizeof *mapped);memcpy(mapped,corr,n*sizeof *mapped);samples=mapped;
        for(size_t k=0;k<n;k++){
            if(corr[k].va<0 || corr[k].vb<0 || (size_t)corr[k].va>=a->chart.nv || (size_t)corr[k].vb>=b->chart.nv)return -1;
            if(a->material)mapped[k].va=a->material[corr[k].va];
            if(b->material)mapped[k].vb=b->material[corr[k].vb];
        }
    }
    return AsmBoundary_weights_loops(arena,&a->source,a->loops,&b->source,b->loops,samples,n,weights);
}

static int afs_measure(const AsmRun *run,const uint8_t *present,const uint8_t *measure,int validate_all,
    AsmFieldChartReader reader,void *context,AsmSeamMeasure *out)
{
    if(!run || (run->n_rels && !out))return -1;
    if(!run->n_rels)return 0;
    if(!run->n_charts || run->n_charts>INT32_MAX || !run->charts || !run->rels)return -1;
    memset(out,0,run->n_rels*sizeof *out);
    Arena_T arena=Arena_new(),scratch=Arena_new();AfsChart cache[2]={{0}};int rc=-1;
    for(int i=0;i<2;i++){cache[i].arena=Arena_new_sized((size_t)1<<20);cache[i].id=SIZE_MAX;}
    size_t nc=run->n_charts,nr=run->n_rels,*first=ARENA_CALLOC(arena,nc+1,sizeof *first);
    uint8_t *cut=ARENA_CALLOC(arena,nr,1),*seen=ARENA_CALLOC(arena,nc,1);
    AfsOrder *order=ARENA_ALLOC(arena,nr*sizeof *order);size_t ns=0;
    for(size_t i=0;i<nr;i++){
        const AsmRelation *r=run->rels+i;
        int range=r->corr_count>=0 && (!r->corr_count || (run->corr && r->corr_first>=0 &&
            (size_t)r->corr_first<=run->n_corr && (size_t)r->corr_count<=run->n_corr-(size_t)r->corr_first));
        int endpoints=r->a>=0 && r->b>=0 && (size_t)r->a<nc && (size_t)r->b<nc;
        if(aff_obligation(r)){
            if(!range || !endpoints || (r->a==r->b && !(r->continuity&ASM_CONT_INTRACHART_CUT)))goto done;
            if(!measure || measure[i]){size_t a=(size_t)r->a,b=(size_t)r->b;order[ns++]=(AfsOrder){a<b?a:b,a<b?b:a,i};}
        }
        if(range && endpoints && r->a==r->b && (r->continuity&ASM_CONT_INTRACHART_CUT) &&
           r->corr_count==2 && afs_present(run,present,(size_t)r->a)){
            cut[i]=1;first[(size_t)r->a+1]++;
        }
    }
    for(size_t c=0;c<nc;c++)first[c+1]+=first[c];
    size_t *fill=ARENA_ALLOC(arena,nc*sizeof *fill),*cuts=ARENA_ALLOC(arena,(first[nc]?first[nc]:1)*sizeof *cuts);
    memcpy(fill,first,nc*sizeof *fill);
    for(size_t i=0;i<nr;i++)if(cut[i])cuts[fill[run->rels[i].a]++]=i;
    qsort(order,ns,sizeof *order,afs_order);
    for(size_t n=0;n<ns;n++){
        const AsmRelation *r=run->rels+order[n].relation;AsmSeamMeasure *m=out+order[n].relation;
        AsmFieldSeam s={0};s.count=(size_t)r->corr_count;s.original_cut=!!(r->continuity&ASM_CONT_INTRACHART_CUT);
        s.parity=!!((run->charts[r->a].flags^run->charts[r->b].flags)&ASM_CHART_MIRROR)==!!(r->flags&ASM_REL_PARITY);
        s.source_run=!!(r->continuity&(ASM_CONT_SOURCE|ASM_CONT_CUT|ASM_CONT_VERIFIED));s.required=AsmField_relation_required(r);
        if(!s.count || !s.parity || !afs_present(run,present,(size_t)r->a) || !afs_present(run,present,(size_t)r->b)){
            m->invalid=s.count;aff_seam_finish(&s,m);continue;
        }
        /* Keep the low endpoint pinned across all its partners. No callback
         * can invalidate the other chart's arena. */
        if(afs_load(cache,run,order[n].a,first,cuts,reader,context))goto done;seen[order[n].a]=1;
        if(order[n].b!=order[n].a && afs_load(cache+1,run,order[n].b,first,cuts,reader,context))goto done;seen[order[n].b]=1;
        AfsChart *a=(size_t)r->a==order[n].a?cache:cache+1,*b=(size_t)r->b==order[n].a?cache:cache+1;
        const AsmCorr *corr=run->corr+r->corr_first;double *weights=ARENA_ALLOC(scratch,s.count*sizeof *weights);
        s.complete=s.original_cut?aff_cut_weights(&a->chart,r,corr,weights):!afs_weights(scratch,a,b,corr,s.count,weights);
        if(!s.complete)m->invalid=s.count;
        else for(size_t k=0;k<s.count;k++){
            const AsmCorr *c=corr+k;AsmWitness w={0};double points[16];int32_t va[3],vb[3];w.weight=weights[k];
            if(!aff_trim(&a->chart,c->va,&c->trim_a,c->gap_a,1,0,va,w.coefficient[0]) ||
               !aff_trim(&b->chart,c->vb,&c->trim_b,c->gap_b,-1,0,vb,w.coefficient[1])){
                s.complete=0;m->invalid++;continue;
            }
            for(int j=0;j<3;j++){
                AsmChart_point(&a->chart,(size_t)va[j],points+2*j);
                AsmChart_point(&b->chart,(size_t)vb[j],points+2*(j+4));
            }
            AsmChart_point(&b->chart,(size_t)c->vb,points+6);AsmChart_point(&a->chart,(size_t)c->va,points+14);
            for(int j=0;j<4;j++){w.vertex[0][j]=j;w.vertex[1][j]=j+4;}w.valid=1;
            aff_seam_add(&w,points,m);
        }
        aff_seam_finish(&s,m);Arena_free(scratch);
    }
    /* Match the field's rejection of nonfinite registered geometry even if
     * a chart has no measured seam. This is one bounded validation read. */
    if(validate_all)for(size_t c=0;c<nc;c++)if(afs_present(run,present,c) && !seen[c] && afs_load(cache,run,c,first,cuts,reader,context))goto done;
    rc=0;
done:
    for(int i=0;i<2;i++)Arena_dispose(&cache[i].arena);
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

int AsmField_measure_source_seams_reader(const AsmRun *run,const uint8_t *present,
    AsmFieldChartReader reader,void *context,AsmSeamMeasure *out)
{return afs_measure(run,present,NULL,1,reader,context,out);}

int AsmField_measure_source_seams_subset(const AsmRun *run,const uint8_t *present,const uint8_t *measure,
    AsmFieldChartReader reader,void *context,AsmSeamMeasure *out)
{return afs_measure(run,present,measure,0,reader,context,out);}
