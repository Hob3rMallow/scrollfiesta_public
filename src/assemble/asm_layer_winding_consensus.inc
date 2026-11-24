/* A diagnostic alternative to ownership-dependent breadth-first forests.
 * Observed seam offsets are integral half-turns. Solve all supplied source
 * relations together, weighted by measured support length. Ownership selects
 * which layer pairs to report; it never chooses their normal-angle frame. */
static int aw_consensus_frame(const AsmWinding *w,const AsmRun *run,Arena_T arena,
    const size_t *chart,size_t n,const size_t *pos,const size_t *first,const size_t *list,
    double *off,size_t *comp,double *gp,size_t *root,size_t capacity,size_t *cycles)
{
    if(n>INT32_MAX)return -1;
    size_t edges=0;
    for(size_t k=0;k<n;k++){
        if(chart[k]>=run->n_charts)return -1;
        size_t count=first[chart[k]+1]-first[chart[k]];
        if(count>SIZE_MAX-edges)return -1;edges+=count;
    }
    if(edges>INT32_MAX || edges>SIZE_MAX/(3*sizeof(int32_t)))return -1;
    int32_t *a=ARENA_ALLOC(arena,(edges?edges:1)*sizeof *a);
    int32_t *b=ARENA_ALLOC(arena,(edges?edges:1)*sizeof *b);
    int32_t *target=ARENA_ALLOC(arena,(edges?edges:1)*sizeof *target);
    double *weight=ARENA_ALLOC(arena,(edges?edges:1)*sizeof *weight);
    int32_t *label=ARENA_ALLOC(arena,(n?n:1)*sizeof *label);
    size_t *parent=ARENA_ALLOC(arena,(n?n:1)*sizeof *parent),m=0;
    double capacity_sum=0,max_target=0;
    for(size_t k=0;k<n;k++)parent[k]=k;
    for(size_t k=0;k<n;k++){
        size_t c=chart[k];
        for(size_t at=first[c];at<first[c+1];at++){
            size_t r=list[at];if(r>=run->n_rels || r>=w->n_rels || !w->cross[r].valid)continue;
            const AsmRelation *p=run->rels+r;
            if(p->a<0 || p->b<0 || (size_t)p->a!=c || (size_t)p->b>=run->n_charts || pos[p->b]>=n)continue;
            const AsmWindingCross *cross=w->cross+r;
            double turns=((double)cross->lift_a+cross->cross-cross->lift_b)/AW_PI;
            double rounded=round(turns);
            if(!isfinite(turns) || fabs(turns-rounded)>1e-4 || rounded<INT32_MIN || rounded>INT32_MAX)return -1;
            if(!isfinite(p->seam_len))return -1;
            double support=p->seam_len>0?p->seam_len:1.,quantized=floor(1000.*support+.5);
            if(!isfinite(quantized) || quantized>(double)INT64_MAX/4)return -1;
            /* L1Sync omits sub-unit capacities. Its connectivity and ours
             * must agree: omitted support cannot align two components. */
            if(quantized<1)continue;
            capacity_sum+=quantized;max_target=fmax(max_target,fabs(rounded));
            size_t q=pos[p->b];a[m]=(int32_t)k;b[m]=(int32_t)q;target[m]=(int32_t)rounded;
            weight[m]=support;m++;
            size_t x=k,y=q;while(parent[x]!=x)x=parent[x];while(parent[y]!=y)y=parent[y];
            if(x!=y){if(x>y){size_t t=x;x=y;y=t;}parent[y]=x;}
        }
    }
    /* Bound both gauge labels and the integer primal/dual accumulators before
     * entering the solver; malformed support must fail closed. */
    if(max_target*(double)n>INT32_MAX/2. ||
       capacity_sum*fmax(1.,(2.*n+1.)*max_target)>(double)INT64_MAX/4)return -1;
    L1SyncStats stats={0};
    if(L1Sync_solve((int32_t)n,(int32_t)m,a,b,target,weight,1000.,label,NULL,&stats))return -1;
    size_t *index=ARENA_ALLOC(arena,(n?n:1)*sizeof *index),components=0;
    for(size_t k=0;k<n;k++)index[k]=SIZE_MAX;
    for(size_t k=0;k<n;k++){
        size_t r=k;while(parent[r]!=r)r=parent[r];
        if(index[r]==SIZE_MAX){if(components>=capacity)return -1;index[r]=components++;}
        comp[k]=index[r];off[k]=(double)label[k]*AW_PI;
    }
    for(size_t k=0;k<components;k++){gp[k]=0;root[k]=k;}
    *cycles=(size_t)stats.violated;return 0;
}

static int aw_consensus_selftest(void)
{
    Arena_T arena=Arena_new();AsmChart charts[3]={0};AsmRelation rel[3]={0};
    rel[0].a=rel[1].a=0;rel[0].b=rel[2].a=1;rel[1].b=rel[2].b=2;
    rel[0].seam_len=1;rel[1].seam_len=rel[2].seam_len=100;
    AsmWindingCross cross[3]={0};for(int k=0;k<3;k++)cross[k].valid=1;
    cross[1].lift_a=(float)(2*AW_PI);
    AsmWindingPair pair={0};pair.a=0;pair.b=1;pair.wall=pair.valid=1;pair.via=-1;
    size_t first[]={0,2,4,6},list[]={0,1,0,2,1,2},pf[]={0,1,2,2},pl[]={0,0};
    size_t order[]={0,1,2},reverse[]={2,1,0},split[]={0,1,1},whole[]={0,0,0};
    AsmRun run={0};run.charts=charts;run.n_charts=3;run.rels=rel;run.n_rels=3;
    AsmWinding w={0};w.n_charts=w.n_rels=3;w.n_pairs=1;w.cross=cross;w.pair=&pair;w.pair_first=pf;w.pair_list=pl;
    AsmWindingVerdict before={0},after={0},left={0},right={0};
    int bad=AsmWinding_union(&w,&run,arena,order,3,split,0,1,first,list,&before) ||
        AsmWinding_union(&w,&run,arena,order,3,whole,0,0,first,list,&after) || before.fused || after.fused!=1;
    bad|=AsmWinding_union_consensus(&w,&run,arena,order,3,split,0,1,first,list,&left) ||
        AsmWinding_union_consensus(&w,&run,arena,order,3,whole,0,0,first,list,&right) ||
        left.fused || right.fused || left.tested!=1 || right.tested!=1 || left.turns!=1 || right.turns!=1 ||
        left.cycles!=1 || right.cycles!=1;
    bad|=AsmWinding_union_consensus(&w,&run,arena,reverse,3,split,0,1,first,list,&after) || after.fused || after.turns!=1;
    cross[1].lift_a=0;
    bad|=AsmWinding_union_consensus(&w,&run,arena,order,3,split,0,1,first,list,&after) || after.fused!=1;
    cross[1].lift_a=.3f;
    bad|=AsmWinding_union_consensus(&w,&run,arena,order,3,split,0,1,first,list,&after)!=-1;
    cross[1].lift_a=0;
    for(int k=0;k<3;k++)rel[k].seam_len=1e-8;
    bad|=AsmWinding_union_consensus(&w,&run,arena,order,3,split,0,1,first,list,&after) ||
        after.tested || after.unreached!=1;
    rel[0].seam_len=NAN;
    bad|=AsmWinding_union_consensus(&w,&run,arena,order,3,split,0,1,first,list,&after)!=-1;
    Arena_dispose(&arena);fprintf(stderr,"  winding consensus ownership, graph order and real conflict controls: %s\n",bad?"FAIL":"passed");
    return bad;
}
