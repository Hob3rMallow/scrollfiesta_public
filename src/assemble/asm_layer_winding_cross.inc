/* Recover a seam whose middle witness has no directly observed azimuth.
 * Keep the existing within-chart lift, and inspect the seam's actual other
 * correspondences. Contradictory or wholly axial support stays unmeasured;
 * no seam or material is deleted, and no inherited angle becomes evidence. */
typedef struct AwCrossSample {float lift_a,lift_b,raw_a,raw_b;} AwCrossSample;

static int aw_recover_crosses(const AsmRun *run,AsmWinding *w,AsmWindingChartReader reader,
                              void *context,Arena_T scratch)
{
    Arena_Mark mark=Arena_save(scratch);size_t nr=run->n_rels,nc=run->n_charts,count=0;int rc=-1;
    size_t *first=ARENA_CALLOC(scratch,nr+1,sizeof *first);
    for(size_t r=0;r<nr;r++){
        const AsmRelation *p=run->rels+r;first[r]=count;
        if(w->cross[r].valid || p->a<0 || p->b<0 || p->a==p->b || (size_t)p->a>=nc || (size_t)p->b>=nc ||
           p->corr_first<0 || p->corr_count<=0 || (size_t)p->corr_first+(size_t)p->corr_count>run->n_corr)continue;
        if((size_t)p->corr_count>SIZE_MAX-count)goto done;count+=(size_t)p->corr_count;
    }
    first[nr]=count;
    if(!count){rc=0;goto done;}
    if(count>SIZE_MAX/(2*sizeof(AwReq)) || count>SIZE_MAX/sizeof(AwCrossSample))goto done;
    AwCrossSample *sample=ARENA_ALLOC(scratch,count*sizeof *sample);
    AwReq *req=ARENA_ALLOC(scratch,2*count*sizeof *req);size_t nq=0;
    for(size_t r=0;r<nr;r++){
        const AsmRelation *p=run->rels+r;
        for(size_t j=first[r];j<first[r+1];j++){
            const AsmCorr *q=run->corr+(size_t)p->corr_first+j-first[r];AwCrossSample *s=sample+j;
            s->lift_a=s->lift_b=s->raw_a=s->raw_b=NAN;
            req[nq++]=(AwReq){p->a,q->va,&s->lift_a,&s->raw_a};
            req[nq++]=(AwReq){p->b,q->vb,&s->lift_b,&s->raw_b};
        }
    }
    qsort(req,nq,sizeof *req,aw_req_order);
    double next_progress=ves_clock_sec()+30.0;
    for(size_t i=0;i<nq;){
        size_t j=i+1;while(j<nq && req[j].chart==req[i].chart)j++;
        Arena_Mark keep=Arena_save(scratch);AsmChart loaded;const AsmChart *ch=run->charts+req[i].chart;
        if(reader){
            if(reader(context,(size_t)req[i].chart,scratch,&loaded) || loaded.nv!=ch->nv || loaded.nf!=ch->nf)goto done;
            ch=&loaded;
        }
        aw_lift_chart(w,ch,req+i,j-i,scratch);Arena_restore(scratch,keep);i=j;
        if(ves_clock_sec()>=next_progress){
            fprintf(stderr,"[orch] status Observed seam support: %zu/%zu samples checked\n",i,nq);
            next_progress=ves_clock_sec()+30.0;
        }
    }
    size_t recovered=0,unsupported=0,mixed=0;
    for(size_t r=0;r<nr;r++){
        if(first[r]==first[r+1])continue;
        size_t best=SIZE_MAX,distance=SIZE_MAX,mid=(first[r+1]-first[r])/2;double low=DBL_MAX,high=-DBL_MAX;
        for(size_t j=first[r];j<first[r+1];j++){
            const AwCrossSample *s=sample+j;
            if(!isfinite(s->lift_a) || !isfinite(s->lift_b) || !isfinite(s->raw_a) || !isfinite(s->raw_b))continue;
            double cross=aw_wrap_half((double)s->raw_b-s->raw_a),off=(double)s->lift_a+cross-s->lift_b;
            low=fmin(low,off);high=fmax(high,off);
            size_t at=j-first[r],d=at<mid?mid-at:at-mid;
            if(d<distance){best=j;distance=d;}
        }
        if(best==SIZE_MAX){unsupported++;continue;}
        if(high-low>ASM_WINDING_FUSED_RAD){mixed++;continue;}
        const AwCrossSample *s=sample+best;AsmWindingCross *c=w->cross+r;
        c->lift_a=s->lift_a;c->lift_b=s->lift_b;c->cross=(float)aw_wrap_half((double)s->raw_b-s->raw_a);c->valid=1;
        recovered++;
    }
    fprintf(stderr,"[winding seam support] %zu recovered from observed normals, %zu without support, %zu ambiguous\n",
        recovered,unsupported,mixed);rc=0;
done:
    Arena_restore(scratch,mark);return rc;
}

int AsmWinding_remeasure_crosses(Arena_T arena,const AsmRun *run,const AsmWinding *source,
                                AsmWindingChartReader reader,void *context,AsmWinding *out,
                                AsmWindingStats *stats)
{
    if(!arena || !run || !source || !out || source==out || !stats ||
       source->n_charts!=run->n_charts || source->n_rels!=run->n_rels ||
       (run->n_rels && (!run->rels || !source->cross)) || (run->n_charts && !run->charts) ||
       (run->n_corr && !run->corr))return -1;
    size_t nr=run->n_rels,nc=run->n_charts;
    if(nr>SIZE_MAX/(2*sizeof(AwReq)) || nr>SIZE_MAX/(2*sizeof(float)) ||
       nr>SIZE_MAX/sizeof(AsmWindingCross))return -1;
    double frame[9];memcpy(frame,source->axis,3*sizeof(double));
    memcpy(frame+3,source->e1,3*sizeof(double));memcpy(frame+6,source->e2,3*sizeof(double));
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){
        double dot=0;for(int d=0;d<3;d++)dot+=frame[3*i+d]*frame[3*j+d];
        if(!isfinite(dot) || fabs(dot-(i==j?1.:0.))>1e-6)return -1;
    }
    Arena_Mark mark=Arena_save(arena);Arena_T scratch=Arena_new();int rc=-1;
    double started=ves_clock_sec(),next_progress=started+30.0;
    AsmWinding result=*source;AsmWindingStats st={0};size_t nq=0;
    result.cross=ARENA_CALLOC(arena,nr?nr:1,sizeof *result.cross);
    float *raw=ARENA_ALLOC(scratch,(nr?2*nr:1)*sizeof *raw);
    AwReq *req=ARENA_ALLOC(scratch,(nr?2*nr:1)*sizeof *req);
    for(size_t r=0;r<nr;r++){
        AsmWindingCross *c=result.cross+r;const AsmRelation *p=run->rels+r;
        c->lift_a=c->lift_b=c->cross=raw[2*r]=raw[2*r+1]=NAN;
        if(p->a<0 || p->b<0 || p->a==p->b || (size_t)p->a>=nc || (size_t)p->b>=nc ||
           p->corr_first<0 || p->corr_count<=0 || (size_t)p->corr_first+(size_t)p->corr_count>run->n_corr)continue;
        const AsmCorr *q=run->corr+(size_t)p->corr_first+(size_t)p->corr_count/2;
        req[nq++]=(AwReq){p->a,q->va,&c->lift_a,raw+2*r};
        req[nq++]=(AwReq){p->b,q->vb,&c->lift_b,raw+2*r+1};
    }
    qsort(req,nq,sizeof *req,aw_req_order);
    fprintf(stderr,"[orch] stage winding_remeasure: Rechecking %zu seam witnesses in the preserved global frame\n",nr);
    for(size_t i=0;i<nq;){
        size_t j=i+1;while(j<nq && req[j].chart==req[i].chart)j++;
        Arena_Mark keep=Arena_save(scratch);AsmChart loaded;const AsmChart *ch=run->charts+req[i].chart;
        if(reader){
            if(reader(context,(size_t)req[i].chart,scratch,&loaded) || loaded.nv!=ch->nv || loaded.nf!=ch->nf)goto done;
            ch=&loaded;
        }
        aw_lift_chart(&result,ch,req+i,j-i,scratch);Arena_restore(scratch,keep);i=j;st.charts_lifted++;
        if(ves_clock_sec()>=next_progress){
            fprintf(stderr,"[orch] status Seam remeasurement: %zu/%zu endpoint samples checked\n",i,nq);
            next_progress=ves_clock_sec()+30.0;
        }
    }
    for(size_t r=0;r<nr;r++){
        AsmWindingCross *c=result.cross+r;
        if(!isfinite(c->lift_a) || !isfinite(c->lift_b) || !isfinite(raw[2*r]) || !isfinite(raw[2*r+1]))continue;
        c->cross=(float)aw_wrap_half((double)raw[2*r+1]-raw[2*r]);c->valid=1;
    }
    if(aw_recover_crosses(run,&result,reader,context,scratch))goto done;
    for(size_t r=0;r<nr;r++)st.rels_valid+=(size_t)(result.cross[r].valid!=0);
    st.seconds=ves_clock_sec()-started;*out=result;*stats=st;rc=0;
done:
    Arena_dispose(&scratch);if(rc)Arena_restore(arena,mark);return rc;
}
