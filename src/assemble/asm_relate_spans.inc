/* Opt-in source-identity span measurement. This changes sampling,
 * never the isometry, angular, bridge or corroboration thresholds. */
typedef struct ArSpanKey {
    int32_t va, vb;
    size_t index;
} ArSpanKey;

typedef struct ArSpanStats {
    double iso, unimodal;
    size_t tried, checked, agree;
} ArSpanStats;

static int ar_span_key_cmp(const void *aa, const void *bb)
{
    const ArSpanKey *a=aa,*b=bb;
    if(a->va!=b->va)return a->va<b->va?-1:1;
    return a->vb==b->vb?0:(a->vb<b->vb?-1:1);
}

static int ar_span_id_cmp(const void *aa,const void *bb)
{
    int64_t a=*(const int64_t *)aa,b=*(const int64_t *)bb;
    return a==b?0:(a<b?-1:1);
}

static int ar_span_options_valid(Arena_T arena,const AsmRun *run,const AsmRelateOpts *o)
{
    if(!o||!run)return 0;
    if(!o->span_sampling_model)return 1;
    if(o->span_sampling_model!=1||!o->span_source_ids||o->span_source_count!=run->n_charts)return 0;
    Arena_Mark mark=Arena_save(arena);
    int64_t *ids=ARENA_ALLOC(arena,(run->n_charts?run->n_charts:1)*sizeof *ids);
    memcpy(ids,o->span_source_ids,run->n_charts*sizeof *ids);
    qsort(ids,run->n_charts,sizeof *ids,ar_span_id_cmp);
    int valid=1;
    for(size_t k=0;k<run->n_charts;k++)if(ids[k]<0||(k&&ids[k]==ids[k-1])){valid=0;break;}
    Arena_restore(arena,mark);
    return valid;
}

static uint64_t ar_span_hash(uint64_t x)
{
    x=(x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    x=(x^(x>>27))*UINT64_C(0x94d049bb133111eb);
    return x^(x>>31);
}

static int ar_span_statistics(Arena_T scratch,const AsmChart *A,const AsmChart *B,
                              const AsmRelateOpts *o,const double *qa,const double *qb,
                              ArSpanKey *keys,size_t n,double raw_theta,ArSpanStats *out)
{
    memset(out,0,sizeof *out);out->unimodal=-1;
    if(!n)return -1;
    const double *a=qa,*b=qb;
    uint32_t seed=(uint32_t)(0x9E3779B9u*(uint32_t)(A->id*131+B->id)+1u);
    int complete=0;
    if(o->span_sampling_model){
        if(o->span_sampling_model!=1||!o->span_source_ids||!keys||A->id<0||B->id<0||
           (size_t)A->id>=o->span_source_count||(size_t)B->id>=o->span_source_count)return -1;
        int64_t ia=o->span_source_ids[A->id],ib=o->span_source_ids[B->id];
        if(ia<0||ib<0||ia==ib)return -1;
        int reversed=ia>ib;
        if(reversed)for(size_t k=0;k<n;k++){int32_t t=keys[k].va;keys[k].va=keys[k].vb;keys[k].vb=t;}
        qsort(keys,n,sizeof *keys,ar_span_key_cmp);
        double *ca=ARENA_ALLOC(scratch,2*n*sizeof *ca),*cb=ARENA_ALLOC(scratch,2*n*sizeof *cb);
        for(size_t k=0;k<n;k++)for(int d=0;d<2;d++){
            size_t i=keys[k].index;
            ca[2*k+d]=(reversed?qb:qa)[2*i+d];
            cb[2*k+d]=(reversed?qa:qb)[2*i+d];
        }
        /* A-side normalization remains asymmetric, as in the original policy,
         * but A now means the smaller immutable source identity. Canonical
         * correspondence order also makes the raw fit independent of input
         * correspondence order. Placement still uses the original chart order. */
        a=ca;b=cb;double tx=0,ty=0,rms=0;
        if(AsmRelate_rigid_fit(a,b,NULL,n,&raw_theta,&tx,&ty,&rms))return -1;
        uint64_t lo=(uint64_t)(reversed?ib:ia),hi=(uint64_t)(reversed?ia:ib);
        uint64_t h=ar_span_hash(lo+UINT64_C(0x9e3779b97f4a7c15))^ar_span_hash(hi+UINT64_C(0xd1b54a32d192ed03));
        seed=(uint32_t)(h^(h>>32));if(!seed)seed=0x9e3779b9u;
        complete=n<=23; /* n*(n-1)/2 <= the existing 256-draw work budget. */
    }
    size_t trials=complete?n*(n-1)/2:(n*4>256?256:n*4);
    float *disc=ARENA_ALLOC(scratch,(trials?trials:1)*sizeof *disc);
    for(int phase=0;phase<2;phase++){
        size_t pi=0,pj=1;
        for(size_t t=0;t<trials;t++){
            size_t i,j;
            if(complete){i=pi;j=pj;if(++pj==n){pi++;pj=pi+1;}}
            else{i=ar_rng(&seed)%n;j=ar_rng(&seed)%n;}
            if(i==j)continue;
            double da=hypot(a[i*2]-a[j*2],a[i*2+1]-a[j*2+1]);
            if(da<8.0)continue;
            if(!phase){
                double db=hypot(b[i*2]-b[j*2],b[i*2+1]-b[j*2+1]);
                disc[out->tried++]=(float)(fmax(0.0,fabs(da-db)-o->seam_noise_vox)/da);
            }else{
                double ang=atan2(a[i*2+1]-a[j*2+1],a[i*2]-a[j*2])-atan2(b[i*2+1]-b[j*2+1],b[i*2]-b[j*2]);
                double diff=ang-raw_theta;
                while(diff>AR_PI)diff-=2.0*AR_PI;
                while(diff< -AR_PI)diff+=2.0*AR_PI;
                out->checked++;
                if(fabs(diff)<0.05+o->seam_noise_vox/da)out->agree++;
            }
        }
    }
    out->iso=out->tried?ar_median_f(disc,out->tried,scratch):0.0;
    out->unimodal=out->checked?(double)out->agree/(double)out->checked:-1.0;
    return 0;
}
