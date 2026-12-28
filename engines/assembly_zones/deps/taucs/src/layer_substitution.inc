/* Each cut is an interval in the original
 * postorder. Each descendant owns its own diagonal, and updates to a row
 * outside the cut are replayed one by one in the exact original order. */
typedef struct {
    int sn, first, part, external;
} AtlasSolveStep;

typedef struct {
    int start, end;
    size_t count, used;
    int *row;
    double *value;
} AtlasSolvePart;

typedef struct {
    supernodal_factor_matrix *L;
    int n, count, jobs, maxfront, limit, lanes;
    AtlasSolveStep *steps;
    unsigned char *owner;
    AtlasSolvePart parts[ATLAS_CUT_LIMIT];
    double *y,*tmp;
    size_t pending, held;
} AtlasSolveWork;

void taucs_datlas_free_solve(void *ptr)
{
    AtlasSolveWork *p=ptr;
    if (!p) return;
    for (int j=0;j<p->jobs;++j) {
        if (p->parts[j].row) taucs_free(p->parts[j].row);
        if (p->parts[j].value) taucs_free(p->parts[j].value);
    }
    if (p->steps) taucs_free(p->steps);
    if (p->owner) taucs_free(p->owner);
    if (p->y) taucs_free(p->y);
    if (p->tmp) taucs_free(p->tmp);
    size_t held=p->held;
    taucs_free(p);
    atlas_give(held);
}

/* atlas_measure has already checked depth, repeated visits, front sizes
 * and all numeric block pointers. Use substitution rather than factor costs
 * when cutting this tree. */
static double atlas_solve_weight(supernodal_factor_matrix *L,AtlasForest *p,int sn)
{
    double w=L->sn_size[sn],n=L->sn_up_size[sn];
    double weight=w*n+4.*n+30.;
    for (int c=L->first_child[sn];c!=-1;c=L->next_child[c])
        weight+=atlas_solve_weight(L,p,c);
    p->info[sn].peak=0;
    return p->info[sn].weight=weight;
}

static int atlas_solve_index(AtlasSolveWork *p,int sn,int *node,int *col)
{
    supernodal_factor_matrix *L=p->L;
    int start=p->count;
    for (int c=L->first_child[sn];c!=-1;c=L->next_child[c])
        if (atlas_solve_index(p,c,node,col)) return -1;
    int pos=p->count++,w=L->sn_size[sn],n=L->sn_up_size[sn];
    if (n>p->maxfront) p->maxfront=n;
    if (pos>=p->limit) return -1;
    node[sn]=pos;
    AtlasSolveStep *s=&p->steps[pos];
    s->sn=sn;
    s->first=start;
    s->part=s->external=0;
    for (int k=0;k<w;++k) {
        int r=L->sn_struct[sn][k];
        if (r<0 || r>=L->n || col[r]!=-1) return -1;
        col[r]=pos;
    }
    return 0;
}

int taucs_datlas_plan_solve(void *matrix,void **out)
{
    supernodal_factor_matrix *L=matrix;
    if (!L || !out || *out || !atlas_slots_fit(L->n,L->n_sn) || !L->first_child ||
        !L->next_child || !L->sn_blocks || !L->up_blocks || !L->sn_size ||
        !L->sn_up_size || !L->sn_struct || !L->sn_blocks_ld || !L->up_blocks_ld) return -1;
    AtlasForest forest={0};
    double total=0.;
    int *node=NULL,*col=NULL;
    int n=L->n,ns=L->n_sn;
    forest.solve_only=1;
    size_t bound=(size_t)ns;
    if (bound>ATLAS_LIVE_LIMIT) bound=ATLAS_LIVE_LIMIT;
    size_t meta=(size_t)ns*sizeof(AtlasSubtree);
    size_t maps=(size_t)ns*sizeof(int)+(size_t)n*sizeof(int);
    size_t ybytes=(size_t)n*sizeof(double);
    size_t planbytes=bound*sizeof(AtlasSolveStep)+(size_t)n*sizeof(unsigned char)+
                     (maps>ybytes?maps:ybytes);
    size_t held=sizeof(AtlasSolveWork)+(meta>planbytes?meta:planbytes);
    int declined=-1;
    /* A busy peer can release workspace before the next step. */
    if (!atlas_take(held)) return -2;
    AtlasSolveWork *p=taucs_malloc(sizeof *p);
    if (!p) { atlas_give(held); return -1; }
    memset(p,0,sizeof *p);
    p->held=held;
    p->L=L;p->n=n;
    forest.info=taucs_malloc((size_t)ns*sizeof *forest.info);
    if (!forest.info) goto done;
    memset(forest.info,0,(size_t)ns*sizeof *forest.info);
    for (int c=L->first_child[ns];c!=-1;c=L->next_child[c]) {
        if (atlas_measure(L,c,&forest,0)) goto done;
        total+=atlas_solve_weight(L,&forest,c);
    }
    if (!forest.count || forest.count>(size_t)ns) goto done;
    forest.low=total/(ATLAS_CUT_LIMIT-1);
    forest.high=total/16.;
    for (int c=L->first_child[ns];c!=-1;c=L->next_child[c])
        if (atlas_divide(L,c,&forest)) goto done;
    if (forest.tasks<4 || forest.tasks>ATLAS_CUT_LIMIT) goto done;
    p->jobs=forest.tasks;
    p->lanes=n>=1000000?12:4;
    if(p->lanes>p->jobs)p->lanes=p->jobs;
    taucs_free(forest.info);forest.info=NULL;
    p->limit=(int)forest.count;
    p->steps=taucs_malloc(forest.count*sizeof *p->steps);
    p->owner=taucs_malloc((size_t)n);
    col=taucs_malloc((size_t)n*sizeof *col);
    node=taucs_malloc((size_t)ns*sizeof *node);
    if (!p->steps || !p->owner || !col || !node) goto done;
    for (int i=0;i<n;++i) col[i]=-1;
    for (int c=L->first_child[ns];c!=-1;c=L->next_child[c])
        if (atlas_solve_index(p,c,node,col)) goto done;
    if (p->count!=(int)forest.count) goto done;
    for (int j=0;j<p->jobs;++j) {
        AtlasSolvePart *q=p->parts+j;
        int end=node[forest.cuts[j].root];
        q->start=p->steps[end].first;
        q->end=end+1;
        for (int a=q->start;a<q->end;++a) {
            if (p->steps[a].part) goto done;
            p->steps[a].part=j+1;
        }
    }
    for (int i=0;i<n;++i) {
        if (col[i]<0) goto done;
        p->owner[i]=(unsigned char)p->steps[col[i]].part;
    }
    /* Every update row must belong to a strict ancestor. In particular a
     * task never reads a sibling's output, even on disconnected factors. */
    for (int a=0;a<p->count;++a) {
        AtlasSolveStep *s=&p->steps[a];
        int sn=s->sn,part=s->part;
        for (int k=L->sn_size[sn];k<L->sn_up_size[sn];++k) {
            int r=L->sn_struct[sn][k];
            if (r<0 || r>=n || col[r]<=a || p->steps[col[r]].first>a) goto done;
            if (p->owner[r]!=part) {
                if (!part || p->owner[r]) goto done;
                p->parts[part-1].count++;
                s->external=1;
                if (++p->pending>48u*1024u*1024u) goto done;
            }
        }
    }
    taucs_free(node);node=NULL;
    taucs_free(col);col=NULL;
    /* Release the maps and unused step allowance only after their last use.
     * Keep the y allocation reserved even though it is allocated below. */
    size_t retained=sizeof *p+forest.count*sizeof *p->steps+
                    (size_t)n*(sizeof *p->owner+sizeof *p->y);
    if (retained>p->held) goto done;
    atlas_give(p->held-retained);
    p->held=retained;
    size_t extra=p->pending*(sizeof(double)+sizeof(int))+
                 (size_t)p->lanes*p->maxfront*sizeof(double);
    if (!atlas_take(extra)) { declined=-2;goto done; }
    p->held+=extra;
    for (int j=0;j<p->jobs;++j) {
        AtlasSolvePart *q=p->parts+j;
        if (!q->count) continue;
        q->row=taucs_malloc(q->count*sizeof *q->row);
        q->value=taucs_malloc(q->count*sizeof *q->value);
        if (!q->row || !q->value) goto done;
    }
    p->y=taucs_malloc((size_t)n*sizeof(double));
    p->tmp=taucs_malloc((size_t)p->lanes*p->maxfront*sizeof(double));
    if (!p->y || !p->tmp) goto done;
    *out=p;
    return 0;
done:
    if (node) taucs_free(node);
    if (col) taucs_free(col);
    if (forest.info) taucs_free(forest.info);
    taucs_datlas_free_solve(p);
    return declined;
}

static int atlas_solve_lower(AtlasSolveWork *p,AtlasSolveStep *s,double *b,double *t)
{
    supernodal_factor_matrix *L=p->L;
    int one=1,sn=s->sn,w=L->sn_size[sn],u=L->sn_up_size[sn]-w;
    int *st=L->sn_struct[sn];
    double *update=t+w;
    for (int i=0;i<w;++i) t[i]=b[st[i]];
    for (int i=0;i<u;++i) update[i]=taucs_zero;
    taucs_trsm("Left","Lower","No Conjugate","No unit diagonal",&w,&one,&taucs_one_const,
               L->sn_blocks[sn],&L->sn_blocks_ld[sn],t,&w);
    if (u) taucs_gemm("No Conjugate","No Conjugate",&u,&one,&w,&taucs_one_const,
                      L->up_blocks[sn],&L->up_blocks_ld[sn],t,&w,&taucs_zero_const,update,&u);
    for (int i=0;i<w;++i) p->y[st[i]]=t[i];
    if (!s->external) {
        for (int i=0;i<u;++i) {
            int r=st[w+i];
            b[r]=taucs_sub(b[r],update[i]);
        }
    } else {
        AtlasSolvePart *q=p->parts+s->part-1;
        for (int i=0;i<u;++i) {
            int r=st[w+i];
            if (p->owner[r]==s->part) b[r]=taucs_sub(b[r],update[i]);
            else {
                if (q->used>=q->count) return -1;
                q->row[q->used]=r;
                q->value[q->used++]=update[i];
            }
        }
    }
    return 0;
}

static int atlas_solve_spine(AtlasSolveWork *p,double *x,double *b,double *t)
{
    for (int a=0;a<p->count;) {
        AtlasSolveStep *s=p->steps+a;
        if (s->part) {
            AtlasSolvePart *q=p->parts+s->part-1;
            if (q->used!=q->count || a!=q->start) return -1;
            for (size_t j=0;j<q->used;++j) {
                int r=q->row[j];
                b[r]=taucs_sub(b[r],q->value[j]);
            }
            a=q->end;
        } else {
            if (atlas_solve_lower(p,s,b,t)) return -1;
            ++a;
        }
    }
    for (int a=p->count-1;a>=0;) {
        AtlasSolveStep *s=p->steps+a;
        if (s->part) a=p->parts[s->part-1].start-1;
        else {
            need_supernodal_solve_lt_one(s->sn,p->L,x,p->y,t);
            --a;
        }
    }
    return 0;
}



typedef struct {
    AtlasSolveWork *p;
    double *x,*b;
    int lower[12],upper[12],fail[12];
} AtlasLendSweep;

static void atlas_lend_lower(void *ctx,size_t start,size_t end,int id)
{
    AtlasLendSweep *v=ctx;
    AtlasSolveWork *p=v->p;
    double *t=p->tmp+id*p->maxfront;
    for (size_t j=start;j<end;++j) {
        AtlasSolvePart *q=p->parts+j;
        v->lower[id]++;
        q->used=0;
        for (int a=q->start;a<q->end;++a)
            if (atlas_solve_lower(p,p->steps+a,v->b,t)) { v->fail[id]=1;return; }
    }
}

static void atlas_lend_upper(void *ctx,size_t start,size_t end,int id)
{
    AtlasLendSweep *v=ctx;
    AtlasSolveWork *p=v->p;
    double *t=p->tmp+id*p->maxfront;
    for (size_t j=start;j<end;++j) {
        AtlasSolvePart *q=p->parts+j;
        v->upper[id]++;
        for (int a=q->end-1;a>=q->start;--a)
            need_supernodal_solve_lt_one(p->steps[a].sn,p->L,v->x,p->y,t);
    }
}

int taucs_datlas_solve_four(void *matrix,void *plan,double *x,double *b)
{
    AtlasSolveWork *p=plan;
    if (!p || p->L!=matrix || p->L->n!=p->n || !x || !b || x==b) return -1;
    AtlasLendSweep v={0};
    v.p=p;v.x=x;v.b=b;
    if(p->lanes<1 || p->lanes>12)return -1;
    int front=VesPool_run(p->jobs,1,atlas_lend_lower,&v,p->lanes-1);
    if(front<1 || front>p->lanes)return -1;
    for(int i=0;i<p->lanes;i++)if(v.fail[i])return -1;
    if(atlas_solve_spine(p,x,b,p->tmp))return -1;
    int back=VesPool_run(p->jobs,1,atlas_lend_upper,&v,p->lanes-1);
    if(back<1 || back>p->lanes)return -1;
    if(p->n>=4000000)
        fprintf(stderr,"[layer substitution] n=%d tasks=%d lower=%d upper=%d bytes=%zu pending=%zu\n",
                p->n,p->jobs,front,back,p->held,p->pending);
    int a=0,c=0;
    for (int i=0;i<p->lanes;++i) {
        if ((i>=front && v.lower[i]) || (i>=back && v.upper[i])) return -1;
        a+=v.lower[i];c+=v.upper[i];
    }
    if (a!=p->jobs || c!=p->jobs) return -1;
    return 0;
}
