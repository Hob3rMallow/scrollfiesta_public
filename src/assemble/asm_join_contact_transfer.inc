/* Exact layout-contact acceptance over complete affected groups. The query
 * owns copies of every retained face/UV, including generated material. It
 * never cuts a mesh into convenient patches or drops a contacting face.
 * Before a join, the two groups have independent coordinate frames; after
 * transport every face is tested in the common frame. Original intra-chart
 * cut aliases use precisely the field/audit reconstruction. */
typedef struct AgjContactHit { size_t a,b; double area; } AgjContactHit;
typedef struct AgjContactStats {
    size_t before,after,new_pairs,worsened,unmeasured;
    double area_before,area_after;
    int invalid;
} AgjContactStats;
typedef struct AgjContactTransfer {
    Arena_T arena;
    size_t nv,nf,n_charts,*offset;
    int32_t *faces,*frames;
    double *before,*trial;
    AsmContacts *query;
    AgjContactHit *hits;
    size_t n_hits,capacity;
    AsmContactStats baseline;
    AgjContactStats *checking;
    int invalid;
    uint8_t *moving;                        /* (join_fast_v1) the active mask (agj_contact_new_opt's moving_two), or NULL */
    double t_copy,t_map,t_tree,t_base;      /* (join_fast_v1) its build's parts: copies, material map, tree, baseline walk */
} AgjContactTransfer;

/* (2026-10-27, join_fast_v1) a transaction's options.  moving_two: only the second list moves (a rigid join: b by its
 * motion) -- both walks keep only the pairs with a face of it (AsmContacts_active_faces); the first list's own pairs lie
 * bit for bit the same before and after, so they were never new and never worse, and the verdict is the full
 * transaction's (the walk budget then counts the kept pairs).  threads: the tree's and the walks' team (1 inside a
 * parallel wave).  cut_start / cut_list: the run's intrachart cuts by chart (CSR), so the material map reads the listed
 * charts' cuts (AsmField_material_map_rels) and not every relation of the run -- the same map. */
typedef struct AgjContactOpt { int moving_two, threads; const size_t *cut_start, *cut_list; } AgjContactOpt;

static int agj_contact_hit_order(const void *a,const void *b)
{
    const AgjContactHit *x=a,*y=b;
    return x->a<y->a?-1:x->a>y->a?1:x->b<y->b?-1:x->b>y->b;
}

static void agj_contact_record(void *context,size_t a,size_t b,double area)
{
    AgjContactTransfer *c=context;
    if(a>b){size_t swap=a;a=b;b=swap;}
    if(c->n_hits==c->capacity){
        size_t capacity=c->capacity?2*c->capacity:64;
        if(capacity<c->capacity || capacity>SIZE_MAX/sizeof *c->hits){c->invalid=1;return;}
        AgjContactHit *next=ARENA_ALLOC(c->arena,capacity*sizeof *next);
        if(c->n_hits)memcpy(next,c->hits,c->n_hits*sizeof *next);
        c->hits=next;c->capacity=capacity;
    }
    c->hits[c->n_hits++]=(AgjContactHit){a,b,area};
}

/* Bound arithmetic roundoff from the two triangle coordinate/edge scales,
 * rather than adding a physical overlap allowance to an existing pair. */
static double agj_contact_area_roundoff(const AgjContactTransfer *c,size_t a,size_t b)
{
    double scale=1,perimeter=1;
    const size_t pair[2]={a,b};
    for(int state=0;state<2;state++){
        const double *uv=state?c->trial:c->before;
        for(int q=0;q<2;q++){
            const int32_t *f=c->faces+3*pair[q];
            for(int k=0;k<3;k++){
                const double *x=uv+2*(size_t)f[k],*y=uv+2*(size_t)f[(k+1)%3];
                scale=fmax(scale,fmax(fabs(x[0]),fabs(x[1])));
                perimeter+=fabs(y[0]-x[0])+fabs(y[1]-x[1]);
            }
        }
    }
    return 256*DBL_EPSILON*scale*perimeter;
}

static void agj_contact_compare(void *context,size_t a,size_t b,double area)
{
    AgjContactTransfer *c=context;AgjContactStats *s=c->checking;
    if(a>b){size_t swap=a;a=b;b=swap;}
    size_t lo=0,hi=c->n_hits;
    while(lo<hi){size_t m=lo+(hi-lo)/2;const AgjContactHit *h=c->hits+m;
        if(h->a<a || (h->a==a && h->b<b))lo=m+1;else hi=m;}
    if(lo==c->n_hits || c->hits[lo].a!=a || c->hits[lo].b!=b)s->new_pairs++;
    else if(area>c->hits[lo].area+agj_contact_area_roundoff(c,a,b))s->worsened++;
}

/* The caller owns BOTH groups for this transaction, excluding concurrent UV
 * writers. Missing/duplicated charts or incomplete native walks refuse the
 * transaction explicitly; arena allocation failures follow ARENA_ALLOC. */
static int agj_contact_new_opt(Arena_T arena,const AsmRun *run,const size_t *one,size_t n_one,
                               const size_t *two,size_t n_two,const AgjContactOpt *opt,AgjContactTransfer *out)
{
    memset(out,0,sizeof *out);out->arena=arena;
    if(!arena || !run || (n_one && !one) || (n_two && !two) || run->n_charts>SIZE_MAX/sizeof(size_t))return -1;
    double t0=ves_clock_sec();
    out->n_charts=run->n_charts;
    out->offset=ARENA_ALLOC(arena,(run->n_charts?run->n_charts:1)*sizeof *out->offset);
    for(size_t k=0;k<run->n_charts;k++)out->offset[k]=SIZE_MAX;
    for(int side=0;side<2;side++){
        const size_t *list=side?two:one;size_t n=side?n_two:n_one;
        for(size_t k=0;k<n;k++){
            size_t id=list[k];if(id>=run->n_charts || out->offset[id]!=SIZE_MAX)return -1;
            const AsmChart *ch=run->charts+id;
            if(!AsmChart_registered(ch) || !ch->placed_uv || (ch->nf && !ch->faces) ||
               ch->nv>INT32_MAX-out->nv || ch->nf>SIZE_MAX/(3*sizeof(int32_t))-out->nf)return -1;
            out->offset[id]=out->nv;out->nv+=ch->nv;out->nf+=ch->nf;
        }
    }
    if(!out->nv || !out->nf)return 0;
    out->faces=ARENA_ALLOC(arena,3*out->nf*sizeof *out->faces);
    out->frames=ARENA_ALLOC(arena,out->nf*sizeof *out->frames);
    out->before=ARENA_ALLOC(arena,2*out->nv*sizeof *out->before);
    out->trial=ARENA_ALLOC(arena,2*out->nv*sizeof *out->trial);
    size_t at=0,nf_one=0;
    for(int side=0;side<2;side++){
        const size_t *list=side?two:one;size_t n=side?n_two:n_one;
        if(side)nf_one=at;
        for(size_t k=0;k<n;k++){
            size_t id=list[k],base=out->offset[id];const AsmChart *ch=run->charts+id;
            memcpy(out->before+2*base,ch->placed_uv,2*ch->nv*sizeof(double));
            for(size_t t=0;t<ch->nf;t++,at++){
                out->frames[at]=side;
                for(int d=0;d<3;d++){
                    int source=(ch->flags&ASM_CHART_MIRROR) && d?3-d:d;
                    int32_t v=ch->faces[3*t+source];if(v<0 || (size_t)v>=ch->nv)return -1;
                    out->faces[3*at+d]=(int32_t)(base+(size_t)v);
                }
            }
        }
    }
    memcpy(out->trial,out->before,2*out->nv*sizeof *out->trial);
    out->t_copy=ves_clock_sec()-t0;t0=ves_clock_sec();
    int32_t *material=NULL;
    if(opt && opt->cut_start){
        size_t n_cut=0,*rels=NULL;
        for(int side=0;side<2;side++){
            const size_t *list=side?two:one;size_t n=side?n_two:n_one;
            for(size_t k=0;k<n;k++)n_cut+=opt->cut_start[list[k]+1]-opt->cut_start[list[k]];
        }
        if(n_cut){
            rels=ARENA_ALLOC(arena,n_cut*sizeof *rels);n_cut=0;
            for(int side=0;side<2;side++){
                const size_t *list=side?two:one;size_t n=side?n_two:n_one;
                for(size_t k=0;k<n;k++)
                    for(size_t j=opt->cut_start[list[k]];j<opt->cut_start[list[k]+1];j++)rels[n_cut++]=opt->cut_list[j];
            }
        }
        if(AsmField_material_map_rels(arena,run,out->offset,out->nv,rels,n_cut,&material))return -1;
    }else if(AsmField_material_map(arena,run,out->offset,out->nv,&material))return -1;
    out->t_map=ves_clock_sec()-t0;t0=ves_clock_sec();
    out->query=AsmContacts_new_source(arena,out->nv,out->faces,out->nf,out->before,
                                     AsmContacts_material_tolerance(),opt && opt->threads>1?opt->threads:1,material);
    if(!out->query)return -1;
    out->t_tree=ves_clock_sec()-t0;t0=ves_clock_sec();
    if(opt && opt->moving_two){
        out->moving=ARENA_ALLOC(arena,out->nf);
        memset(out->moving,0,nf_one);memset(out->moving+nf_one,1,out->nf-nf_one);
        AsmContacts_no_memo(out->query);AsmContacts_active_faces(out->query,out->moving);
    }
    AsmContacts_separate_frames(out->query,out->frames);
    int result=AsmContacts_measure(out->query,out->before,NULL,agj_contact_record,out,&out->baseline);
    AsmContacts_separate_frames(out->query,NULL);
    out->invalid|=result!=0 || !out->baseline.complete || out->baseline.unmeasured!=0 || out->n_hits!=out->baseline.pairs;
    if(out->n_hits)qsort(out->hits,out->n_hits,sizeof *out->hits,agj_contact_hit_order);
    out->t_base=ves_clock_sec()-t0;
    return 0;
}

static int agj_contact_new(Arena_T arena,const AsmRun *run,const size_t *one,size_t n_one,
                           const size_t *two,size_t n_two,AgjContactTransfer *out)
{
    return agj_contact_new_opt(arena,run,one,n_one,two,n_two,NULL,out);
}

static int agj_contact_chart(AgjContactTransfer *c,size_t chart,const double *uv,size_t nv)
{
    if(!c || !uv || chart>=c->n_charts || c->offset[chart]==SIZE_MAX || nv>c->nv-c->offset[chart])return -1;
    memcpy(c->trial+2*c->offset[chart],uv,2*nv*sizeof *uv);return 0;
}

static int agj_contact_check(AgjContactTransfer *c,AgjContactStats *s)
{
    memset(s,0,sizeof *s);s->before=c->baseline.pairs;s->area_before=c->baseline.area;
    s->invalid=c->invalid;s->unmeasured=c->baseline.unmeasured;
    if(s->invalid)return 1;
    if(!c->query)return 0;
    AsmContactStats after={0};c->checking=s;
    int result=AsmContacts_measure(c->query,c->trial,NULL,agj_contact_compare,c,&after);
    c->checking=NULL;s->after=after.pairs;s->area_after=after.area;s->unmeasured+=after.unmeasured;
    s->invalid|=result!=0 || !after.complete || after.unmeasured!=0;
    return s->invalid || s->new_pairs || s->worsened;
}

static void agj_contact_report(const char *phase,const AgjContactStats *s)
{
#pragma omp critical(agj_fine_log)
    fprintf(stderr,"[fine contact] %s: %zu -> %zu material pairs, %.9g -> %.9g area, %zu new, %zu worsened, %zu unmeasured, invalid %d; transaction refused, all faces retained\n",
        phase,s->before,s->after,s->area_before,s->area_after,s->new_pairs,s->worsened,s->unmeasured,s->invalid);
}

static int agj_contact_group(AgjContactTransfer *context,const AsmRun *run,const size_t *charts,size_t n,
                             size_t n_source,int source_moves,const AgjMotion *motion,const AgjProxy *px)
{
    for(size_t k=0;k<n;k++){
        size_t id=charts[k];const AsmChart *ch=run->charts+id;
        double *trial=context->trial+2*context->offset[id];
        for(size_t v=0;v<ch->nv;v++){
            const double *p=ch->placed_uv+2*v;double q[2]={p[0],p[1]},d[2]={0,0};
            if(motion)agj_apply(motion,p,q);
            if(px && (source_moves || id>=n_source))agj_proxy_disp(px,p,d);
            trial[2*v]=q[0]+d[0];trial[2*v+1]=q[1]+d[1];
        }
        if(px && (source_moves || id>=n_source))agj_fine_ovr_apply(px,id,trial);   /* (flex2 / flex4) the polished vertices */
    }
    return 0;
}
