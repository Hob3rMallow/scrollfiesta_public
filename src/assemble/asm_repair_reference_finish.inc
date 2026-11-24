/* Final selection and packing over immutable geometry references. The output
 * is a small, sealed layout, not another full copy of the scroll. A chart is
 * evaluated in the same order as the dense finisher: its current placement,
 * selection's reflection, then the presentation frame and shelf shift. Do
 * not collapse these operations into one matrix: the face certificate must
 * judge exactly the coordinates a later reader will produce. */
typedef struct HbfPlan {
    AhbState *state;
    AsmRun run;
    uint8_t *present,*reflection;
    size_t *frame,*index;
    AnpRegion *region;
    AhbFinish finish;
    AnpStats pack;
    size_t regions,drops;
    int packed;
    double minimum;
} HbfPlan;

static int hbf_chart(void *context,size_t c,Arena_T arena,AsmChart *out)
{
    HbfPlan *p=context;AsmChart source;
    if(ahb_read_current(arena,p->state,c,&source))return -1;
    *out=p->run.charts[c];out->vid=source.vid;out->xyz=source.xyz;out->nrm=source.nrm;out->uv=source.uv;
    out->faces=source.faces;out->boundary=source.boundary;out->repaired=source.repaired;out->placed_uv=NULL;
    if(p->present[c]){
        if(!source.placed_uv)return -1;
        if(!p->reflection[c] && !p->packed)out->placed_uv=source.placed_uv;
        else{
            out->placed_uv=ARENA_ALLOC(arena,2*out->nv*sizeof(double));
            for(size_t v=0;v<out->nv;v++){
                double point[2]={source.placed_uv[2*v],source.placed_uv[2*v+1]};
                if(p->reflection[c])point[0]=-point[0];
                if(p->packed){
                    const AnpRegion *r=p->region+p->index[c];double moved[2];anp_frame(r,point,moved);
                    point[0]=moved[0]+r->shift[0];point[1]=moved[1]+r->shift[1];
                }
                memcpy(out->placed_uv+2*v,point,sizeof point);
            }
        }
    }
    return 0;
}

static void hbf_init(Arena_T arena,AhbState *state,HbfPlan *p)
{
    memset(p,0,sizeof *p);p->state=state;p->run=*state->run;p->run.arena=arena;
    p->run.repair_resume=NULL;p->run.repair_resume_size=0;
    size_t nc=p->run.n_charts,nr=p->run.n_rels;
    p->run.charts=ARENA_ALLOC(arena,nc*sizeof *p->run.charts);memcpy(p->run.charts,state->run->charts,nc*sizeof *p->run.charts);
    p->run.rels=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *p->run.rels);memcpy(p->run.rels,state->run->rels,nr*sizeof *p->run.rels);
    p->present=ARENA_CALLOC(arena,nc,1);p->reflection=ARENA_CALLOC(arena,nc,1);
    p->frame=ARENA_ALLOC(arena,nc*sizeof *p->frame);p->index=ARENA_ALLOC(arena,nc*sizeof *p->index);
    p->region=ARENA_CALLOC(arena,nc,sizeof *p->region);
    for(size_t c=0;c<nc;c++){
        p->present[c]=(uint8_t)(state->owner[c]!=SIZE_MAX && ahb_registered(state,c));
        if(!p->present[c])ahb_unregister(p->run.charts+c);
        p->index[c]=SIZE_MAX;
    }
}

/* Distinct certified roots have unrelated coordinates. Their accidental UV
 * coincidence cannot affect selection or packing. Missing endpoints cannot
 * pass either. Required cross-frame edges are rejected explicitly by the pack
 * before using these rows; tears carry no obligation. Avoid loading geometry
 * for these irrelevant measurements. Every kept chart is still visited by
 * the subsequent original-face certificate. */
static int hbf_measure(HbfPlan *p,const size_t *owner,AsmSeamMeasure *out)
{
    Arena_T arena=Arena_new();size_t nr=p->run.n_rels;
    uint8_t *measure=ARENA_CALLOC(arena,nr?nr:1,1);
    for(size_t i=0;i<nr;i++){
        const AsmRelation *r=p->run.rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=p->run.n_charts || (size_t)r->b>=p->run.n_charts){Arena_dispose(&arena);return -1;}
        measure[i]=(uint8_t)(p->present[r->a] && p->present[r->b] && owner[r->a]==owner[r->b]);
    }
    int rc=AsmField_measure_source_seams_subset(&p->run,p->present,measure,hbf_chart,p,out);
    Arena_dispose(&arena);return rc;
}

static int hbf_select(HbfPlan *p,const AsmRelation *base,double minimum)
{
    Arena_T scratch=Arena_new();size_t nc=p->run.n_charts,nr=p->run.n_rels;AhbState *s=p->state;int rc=-1;
    uint8_t *layout=ARENA_CALLOC(scratch,nc,1);AsmSeamMeasure *m=ARENA_ALLOC(scratch,(nr?nr:1)*sizeof *m);
    for(size_t n=0;n<s->nodes;n++)p->finish.roots+=(size_t)ahb_active(s,n);
    for(size_t c=0;c<nc;c++){
        p->finish.registered+=p->present[c];
        layout[c]=(uint8_t)(s->has_uv[c] && !(p->run.charts[c].flags&ASM_CHART_EXCLUDED_MASK));
    }
    if(hbf_measure(p,s->owner,m) ||
       ahb_select_measured(scratch,&p->run,base,minimum,s->input_mirror,s->incumbent,s->owner,
           ASM_REPAIR_HIERARCHY_TEARS,m,p->present,layout,p->reflection,&p->finish))goto done;
    for(size_t c=0;c<nc;c++)p->present[c]=(uint8_t)(p->present[c] && p->run.charts[c].placed &&
        p->run.charts[c].placement_state!=ASM_PLACE_NONE);
    p->minimum=minimum;rc=p->finish.kept_charts?0:-1;
done:
    Arena_dispose(&scratch);return rc;
}

/* Same scan-Z-aligned shelf layout as ahb_finish (axis=NULL). Reading-order
 * ribbon reflow remains a later presentation operation, as in the dense path.
 * Only chart metadata and per-region reductions survive each geometry read. */
static int hbf_pack(HbfPlan *p)
{
    size_t nc=p->run.n_charts,nr=p->run.n_rels;AsmRun *run=&p->run;AnpStats *out=&p->pack;
    double started=ves_clock_sec();memset(out,0,sizeof *out);out->gap=512;out->first_bad_chart=-1;out->reason="invalid_input";
    p->packed=0;p->regions=0;memset(p->region,0,nc*sizeof *p->region);
    Arena_T scratch=Arena_new(),chart_arena=Arena_new();int rc=-1;
    size_t *first=ARENA_ALLOC(scratch,(p->state->nodes?p->state->nodes:1)*sizeof *first);
    size_t *index=ARENA_ALLOC(scratch,nc*sizeof *index);
    for(size_t n=0;n<p->state->nodes;n++)first[n]=SIZE_MAX;
    for(size_t c=0;c<nc;c++){
        p->frame[c]=c;p->index[c]=index[c]=SIZE_MAX;
        if(!p->present[c])continue;
        size_t n=p->state->owner[c];if(n==SIZE_MAX || n>=p->state->nodes)goto done;
        if(first[n]==SIZE_MAX)first[n]=c;p->frame[c]=first[n];
    }
    AsmSeamMeasure *before=ARENA_CALLOC(scratch,nr?nr:1,sizeof *before),*after=ARENA_CALLOC(scratch,nr?nr:1,sizeof *after);
    if(hbf_measure(p,p->frame,before)){out->reason="seam_read_failed";goto done;}
    for(size_t i=0;i<nr;i++){
        const AsmRelation *r=run->rels+i;int same=p->frame[r->a]==p->frame[r->b];
        if(!same && AsmField_relation_required(r) && p->present[r->a] && p->present[r->b]){out->reason="required_cross_frame";goto done;}
        out->passing_before+=same && before[i].pass;
    }
    for(size_t c=0;c<nc;c++)if(p->present[c]){
        AsmChart ch;if(hbf_chart(p,c,chart_arena,&ch)){out->reason="chart_read_failed";goto done;}
        size_t root=p->frame[c],at=index[root];
        if(at==SIZE_MAX){
            at=index[root]=p->regions++;AnpRegion *r=p->region+at;r->root=root;r->cosine=1;
            r->turn_lo=DBL_MAX;r->turn_hi=-DBL_MAX;
            for(int d=0;d<2;d++){r->lo[d]=DBL_MAX;r->hi[d]=-DBL_MAX;}
        }
        AnpRegion *r=p->region+at;r->charts++;r->faces+=ch.nf;out->charts++;out->faces+=ch.nf;
        for(size_t v=0;v<ch.nv;v++)for(int d=0;d<2;d++){
            double x=ch.placed_uv[2*v+d];if(!isfinite(x)){out->reason="nonfinite_uv";goto done;}
            r->lo[d]=fmin(r->lo[d],x);r->hi[d]=fmax(r->hi[d],x);
        }
        /* Preserve the dense face order, including each region's sum across
         * chart boundaries. Per-chart subtotaling changes cancellation. */
        for(size_t k=0;k<ch.nf;k++){
            const int32_t *t=ch.faces+3*k;
            for(int j=0;j<3;j++)if(t[j]<0 || (size_t)t[j]>=ch.nv){out->reason="invalid_face";goto done;}
            const double *a=ch.placed_uv+2*(size_t)t[0],*b=ch.placed_uv+2*(size_t)t[1],*s=ch.placed_uv+2*(size_t)t[2];
            double u=b[0]-a[0],v=b[1]-a[1],x=s[0]-a[0],y=s[1]-a[1],det=u*y-v*x;
            double dz=(double)ch.xyz[3*(size_t)t[1]]-ch.xyz[3*(size_t)t[0]],ez=(double)ch.xyz[3*(size_t)t[2]]-ch.xyz[3*(size_t)t[0]];
            if(fabs(det)>1e-20){double sign=det>0?1:-1;r->gradient[0]+=.5*sign*(dz*y-ez*v);r->gradient[1]+=.5*sign*(ez*u-dz*x);}
        }
        Arena_free(chart_arena);
    }
    out->regions=p->regions;if(!p->regions){out->reason="empty_layout";goto done;}
    for(size_t i=0;i<p->regions;i++){
        AnpRegion *r=p->region+i;double length=hypot(r->gradient[0],r->gradient[1]);
        if(!isfinite(length)){out->reason="nonfinite_axis_gradient";goto done;}
        if(length>1e-20){r->cosine=r->gradient[1]/length;r->sine=r->gradient[0]/length;if(r->cosine<0){r->cosine=-r->cosine;r->sine=-r->sine;}}
        for(int d=0;d<2;d++){r->origin[d]=r->lo[d];r->lo[d]=DBL_MAX;r->hi[d]=-DBL_MAX;}
    }
    for(size_t c=0;c<nc;c++)if(p->present[c]){
        AsmChart ch;if(hbf_chart(p,c,chart_arena,&ch)){out->reason="chart_read_failed";goto done;}
        AnpRegion *r=p->region+index[p->frame[c]];
        for(size_t v=0;v<ch.nv;v++){
            double point[2];anp_frame(r,ch.placed_uv+2*v,point);
            for(int d=0;d<2;d++){r->lo[d]=fmin(r->lo[d],point[d]);r->hi[d]=fmax(r->hi[d],point[d]);}
        }
        Arena_free(chart_arena);
    }
    qsort(p->region,p->regions,sizeof *p->region,anp_order);double area=0,wide=0;
    for(size_t i=0;i<p->regions;i++){
        AnpRegion *r=p->region+i;index[r->root]=i;
        double w=r->hi[0]-r->lo[0],h=r->hi[1]-r->lo[1];area+=(w+out->gap)*(h+out->gap);wide=fmax(wide,w);
        if(!isfinite(area)){out->reason="nonfinite_layout";goto done;}
    }
    double limit=fmax(wide,sqrt(area)),x=0,y=0,row_height=0;
    for(size_t i=0;i<p->regions;i++){
        AnpRegion *r=p->region+i;double w=r->hi[0]-r->lo[0],h=r->hi[1]-r->lo[1];
        if(x>0 && x+w>limit){y+=row_height+out->gap;x=0;row_height=0;}
        r->shift[0]=x-r->lo[0];r->shift[1]=y-r->lo[1];
        out->width=fmax(out->width,x+w);out->height=fmax(out->height,y+h);x+=w+out->gap;row_height=fmax(row_height,h);
        if(!isfinite(x) || !isfinite(y) || !isfinite(out->width) || !isfinite(out->height)){out->reason="nonfinite_layout";goto done;}
    }
    for(size_t c=0;c<nc;c++)if(p->present[c])p->index[c]=index[p->frame[c]];
    for(size_t c=0;c<nc;c++)if(p->present[c]){
        AsmChart ch;if(hbf_chart(p,c,chart_arena,&ch)){out->reason="chart_read_failed";goto done;}
        const AnpRegion *r=p->region+p->index[c];double *candidate=ARENA_ALLOC(chart_arena,2*ch.nv*sizeof *candidate);
        for(size_t v=0;v<ch.nv;v++){
            double point[2];anp_frame(r,ch.placed_uv+2*v,point);candidate[2*v]=point[0]+r->shift[0];candidate[2*v+1]=point[1]+r->shift[1];
        }
        AsmMetricFace *metric=ARENA_ALLOC(chart_arena,ch.nf*sizeof *metric);AsmMetricStats old={0},next={0};size_t bad=SIZE_MAX;
        if(AsmMetric_prepare(&ch,metric)){out->reason="source_metric_failed";out->first_bad_chart=(int32_t)c;goto done;}
        AsmMetric_measure_encoded_uv64(&ch,metric,ch.placed_uv,&old);AsmMetric_measure_encoded_uv64(&ch,metric,candidate,&next);
        if(!AsmMetric_preserved(&old,&next) || !AsmMetric_rigid_faces_preserved_parity(&ch,metric,candidate,
            !!(ch.flags&ASM_CHART_MIRROR),&bad)){out->reason="metric_regression";out->first_bad_chart=(int32_t)c;goto done;}
        Arena_free(chart_arena);
    }
    p->packed=1;
    if(hbf_measure(p,p->frame,after)){out->reason="seam_read_failed";goto done;}
    for(size_t i=0;i<nr;i++){
        const AsmRelation *r=run->rels+i;int same=p->frame[r->a]==p->frame[r->b];
        out->passing_after+=same && after[i].pass;
        if((same && before[i].pass && !after[i].pass) || (AsmField_relation_required(r) &&
           (before[i].invalid!=after[i].invalid || after[i].energy>before[i].energy+1e-8*fmax(1,before[i].energy)))){
            out->reason="seam_regression";goto done;
        }
    }
    out->kept=1;out->reason="kept";rc=0;
done:
    if(rc)p->packed=0;
    out->seconds=ves_clock_sec()-started;Arena_dispose(&chart_arena);Arena_dispose(&scratch);return rc;
}

/* No pointers, geometry payloads or mutable path lists in the layout. The
 * preceding reducer chain's checksum identifies all immutable dependencies. */
typedef struct HbfHeader {
    uint64_t version,chart_size,relation_size,region_size,charts,relations,regions,drops,tears;
    char parent[65];double minimum,gap,width,height;
    AhbFinish finish;
} HbfHeader;

static int hbf_write(const char *path,const HbfPlan *p,const char parent[65])
{
    HbfHeader h={0};h.version=1;h.chart_size=sizeof(AsmChart);h.relation_size=sizeof(AsmRelation);h.region_size=sizeof(AnpRegion);
    h.charts=p->run.n_charts;h.relations=p->run.n_rels;h.regions=p->regions;h.drops=p->drops;h.tears=ASM_REPAIR_HIERARCHY_TEARS;
    h.minimum=p->minimum;h.gap=p->pack.gap;h.width=p->pack.width;h.height=p->pack.height;h.finish=p->finish;memcpy(h.parent,parent,65);
    char tmp[2048];if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return -1;
    HbmFile f={0};f.fp=fopen(tmp,"wb");if(!f.fp)return -1;VesSha256_init(&f.sha);int okay=1;
#define HBF_PUT(a,n) do{if(hbm_put(&f,(a),(n))){okay=0;goto finish;}}while(0)
    HBF_PUT("AHBFIN01",8);HBF_PUT(&h,sizeof h);
    for(size_t c=0;c<p->run.n_charts;c++){AsmChart row=p->run.charts[c];hbm_chart_pointers(&row);HBF_PUT(&row,sizeof row);}
    HBF_PUT(p->run.rels,p->run.n_rels*sizeof *p->run.rels);HBF_PUT(p->present,p->run.n_charts);HBF_PUT(p->reflection,p->run.n_charts);
    HBF_PUT(p->index,p->run.n_charts*sizeof *p->index);HBF_PUT(p->region,p->regions*sizeof *p->region);
finish:
    {char digest[65];VesSha256_hex(&f.sha,digest);if(okay && fwrite(digest,1,64,f.fp)!=64)okay=0;}
    return hbm_commit_file(f.fp,okay,tmp,path);
#undef HBF_PUT
}

static int hbf_read(const char *path,AhbState *s,Arena_T arena,const char parent[65],double minimum,HbfPlan *p)
{
    HbmFile f;if(hbm_open_read(path,&f))return -1;HbfHeader h;char magic[8],digest[65];int rc=-1;
    if(hbm_get(&f,magic,8) || memcmp(magic,"AHBFIN01",8) || hbm_get(&f,&h,sizeof h) || h.version!=1 ||
       h.chart_size!=sizeof(AsmChart) || h.relation_size!=sizeof(AsmRelation) || h.region_size!=sizeof(AnpRegion) ||
       h.charts!=s->run->n_charts || h.relations!=s->run->n_rels || !h.regions || h.regions>h.charts ||
       h.drops>ASM_REPAIR_HIERARCHY_PACK_DROPS || h.tears!=ASM_REPAIR_HIERARCHY_TEARS || memcmp(h.parent,parent,65) ||
       !(h.minimum>0) || !isfinite(h.minimum) || (minimum>0 && h.minimum!=minimum) || h.gap!=512 ||
       !isfinite(h.width) || !isfinite(h.height) || h.width<0 || h.height<0)goto done;
    hbf_init(arena,s,p);p->regions=(size_t)h.regions;p->drops=(size_t)h.drops;p->minimum=h.minimum;p->finish=h.finish;
    p->pack.gap=h.gap;p->pack.width=h.width;p->pack.height=h.height;
    for(size_t c=0;c<p->run.n_charts;c++){
        AsmChart row,*ch=p->run.charts+c;
        if(hbm_get(&f,&row,sizeof row) || row.id!=ch->id || row.nv!=ch->nv || row.nf!=ch->nf || row.vid || row.xyz ||
           row.nrm || row.uv || row.placed_uv || row.faces || row.boundary || row.repaired)goto done;*ch=row;
    }
    for(size_t i=0;i<p->run.n_rels;i++){
        AsmRelation row,*r=p->run.rels+i;
        if(hbm_get(&f,&row,sizeof row) || row.a!=r->a || row.b!=r->b || row.corr_first!=r->corr_first || row.corr_count!=r->corr_count)goto done;*r=row;
    }
    if(hbm_get(&f,p->present,p->run.n_charts) || hbm_get(&f,p->reflection,p->run.n_charts) ||
       hbm_get(&f,p->index,p->run.n_charts*sizeof *p->index) || hbm_get(&f,p->region,p->regions*sizeof *p->region) || hbm_verified_end(&f,digest))goto done;
    for(size_t c=0;c<p->run.n_charts;c++){
        if(p->present[c]>1 || p->reflection[c]>1 || (p->present[c] && (p->index[c]>=p->regions || !ahb_registered(s,c))) ||
            (!p->present[c] && p->index[c]!=SIZE_MAX))goto done;
        if(p->present[c]){p->pack.charts++;p->pack.faces+=p->run.charts[c].nf;}
    }
    for(size_t i=0;i<p->regions;i++){
        const AnpRegion *r=p->region+i;
        if(r->root>=p->run.n_charts || !p->present[r->root] || p->index[r->root]!=i || r->mirror ||
           !isfinite(r->cosine) || !isfinite(r->sine) || fabs(r->cosine*r->cosine+r->sine*r->sine-1)>1e-8)goto done;
        for(int d=0;d<2;d++)if(!isfinite(r->origin[d]) || !isfinite(r->shift[d]) || !isfinite(r->lo[d]) ||
            !isfinite(r->hi[d]) || r->lo[d]>r->hi[d])goto done;
    }
    p->pack.regions=p->regions;p->pack.kept=p->packed=1;p->pack.reason="kept";rc=0;
done:
    if(fclose(f.fp))rc=-1;return rc;
}

static int hbf_receipt(const char *layout,const HbfPlan *p,const char parent[65],int converged)
{
    char path[2048],tmp[2048],digest[65];
    if(snprintf(path,sizeof path,"%s.json",layout)>=(int)sizeof path || snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp ||
        hbm_tail(layout,digest))return -1;
    FILE *fp=fopen(tmp,"wb");if(!fp)return -1;
    int okay=fprintf(fp,"{\"schema\":\"assembly-reference-layout-v1\",\"converged\":%s,\"partial\":%s,"
        "\"layout_sha256\":\"%s\",\"parent_sha256\":\"%s\","
        "\"minimum_area\":%.17g,\"charts\":%zu,\"frames\":%zu,\"faces\":%zu,\"packing_drops\":%zu,"
        "\"width\":%.17g,\"height\":%.17g,\"finalize_seconds\":%.17g,\"geometry_copied\":false,"
        "\"face_and_seam_preservation_checked\":true,\"independent_contact_audit\":false}\n",
        converged?"true":"false",converged?"false":"true",
        digest,parent,p->minimum,p->pack.charts,p->regions,p->pack.faces,p->drops,p->pack.width,p->pack.height,p->finish.finalize_seconds)>0;
    return hbm_commit_file(fp,okay,tmp,path);
}

int AsmRepair_reference_finish_case(const char *dir,const char *chain,const char *out,double minimum,int allow_partial)
{
    if(!(minimum>0) || !isfinite(minimum))return -1;
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun run={0};AhbState state={0};HbmResume resume={0};HbrReader reader={0};HbfPlan p={0};
    char parent[65],path[2048];int rc=-1;double started=ves_clock_sec();
    if(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent))goto done;
    if(!hbm_finish_allowed(&resume,allow_partial,"reference finish")){rc=ASM_REPAIR_FINISH_REFUSED;goto done;}
    int converged=hbm_chain_converged(&resume);
    ves_mkdir(out);hbm_path(path,out,"proposal.layout");FILE *exists=fopen(path,"rb");
    if(exists){
        fclose(exists);if(hbf_read(path,&state,arena,parent,minimum,&p))goto done;
        rc=hbf_receipt(path,&p,parent,converged);goto done;
    }
    hbf_init(arena,&state,&p);
    if(hbf_select(&p,resume.base_rels,minimum))goto done;
    for(;;){
        if(!hbf_pack(&p))break;
        if(p.drops>=ASM_REPAIR_HIERARCHY_PACK_DROPS || strcmp(p.pack.reason,"metric_regression") ||
            p.pack.first_bad_chart<0 || (size_t)p.pack.first_bad_chart>=run.n_charts)goto done;
        size_t c=(size_t)p.pack.first_bad_chart;p.present[c]=0;ahb_unregister(p.run.charts+c);p.drops++;
        fprintf(stderr,"[reference finish] packing refused chart %zu; retrying remaining frames\n",c);
    }
    p.finish.finalize_seconds=ves_clock_sec()-started;
    if(reader.failed || hbf_write(path,&p,parent) || hbf_receipt(path,&p,parent,converged))goto done;
    fprintf(stderr,"[reference finish] %zu charts, %zu frames, %zu packing drops; %.3f s; %zu chart reads; geometry remains referenced%s\n",
        p.pack.charts,p.regions,p.drops,p.finish.finalize_seconds,reader.reads,converged?"":"; PARTIAL preview");rc=0;
done:
    if(rc && rc!=ASM_REPAIR_FINISH_REFUSED)fprintf(stderr,"[reference finish] failed%s%s\n",p.pack.reason?": ":"",p.pack.reason?p.pack.reason:"");
    Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}

typedef struct HbfExport {HbfPlan *plan;Arena_T arena;AsmChart chart;} HbfExport;
static int hbf_export_chart(void *context,size_t c,const AsmChart **out)
{
    HbfExport *e=context;Arena_free(e->arena);if(hbf_chart(e->plan,c,e->arena,&e->chart))return -1;*out=&e->chart;return 0;
}

int AsmRepair_reference_proposal_case(const char *dir,const char *chain,const char *layout,const char *output,int allow_partial)
{
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun run={0};AhbState state={0};HbmResume resume={0};HbrReader reader={0};HbfPlan p={0};
    HbfExport e={0};e.plan=&p;e.arena=Arena_new();int rc=-1;char parent[65],path[2048],index[2048];
    hbm_path(path,layout,"proposal.layout");
    if(snprintf(index,sizeof index,"%s.asri",output)>=(int)sizeof index ||
       hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent))goto done;
    if(!hbm_finish_allowed(&resume,allow_partial,"reference proposal export")){rc=ASM_REPAIR_FINISH_REFUSED;goto done;}
    if(hbf_read(path,&state,arena,parent,0,&p) ||
       AsmStore_write_run_indexed(output,index,&p.run,hbf_export_chart,&e) || reader.failed)goto done;
    fprintf(stderr,"[reference proposal export] %zu charts streamed from certified layout\n",p.pack.charts);rc=0;
done:
    Arena_dispose(&e.arena);Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}

typedef struct HbfSelectedExport {HbfPlan *plan;const AsmRun *run;const size_t *global;Arena_T arena;AsmChart chart;} HbfSelectedExport;
static int hbf_selected_chart(void *context,size_t c,const AsmChart **out)
{
    HbfSelectedExport *e=context;AsmChart source;Arena_free(e->arena);
    if(hbf_chart(e->plan,e->global[c],e->arena,&source))return -1;
    e->chart=e->run->charts[c];hbl_chart_arrays(&e->chart,&source);*out=&e->chart;return 0;
}

int AsmRepair_reference_selected_proposal_case(const char *dir,const char *chain,const char *layout,const char *output,int allow_partial)
{
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun run={0},selected={0};selected.arena=arena;
    AhbState state={0};HbmResume resume={0};HbrReader reader={0};HbfPlan p={0};
    HbfSelectedExport e={0};e.plan=&p;e.run=&selected;e.arena=Arena_new();
    char parent[65],layout_key[65],path[2048],index[2048],tmp[2048],digest[65];int rc=-1;size_t *global=NULL;
    hbm_path(path,layout,"proposal.layout");
    if(snprintf(index,sizeof index,"%s.asri",output)>=(int)sizeof index ||
       hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent))goto done;
    if(!hbm_finish_allowed(&resume,allow_partial,"reference selected proposal")){rc=ASM_REPAIR_FINISH_REFUSED;goto done;}
    int converged=hbm_chain_converged(&resume);
    if(hbf_read(path,&state,arena,parent,0,&p) ||
       hbm_tail(path,layout_key) || AsmStore_graph_subset(&p.run,p.present,&selected,&global))goto done;
    e.global=global;
    if(selected.n_charts!=p.pack.charts || AsmStore_write_run_indexed(output,index,&selected,hbf_selected_chart,&e) ||
        reader.failed || hbm_tail(output,digest))goto done;
    if(snprintf(path,sizeof path,"%s.charts.csv",output)>=(int)sizeof path ||
        snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)goto done;
    FILE *fp=fopen(tmp,"wb");if(!fp)goto done;int okay=fputs("chart,source_chart\n",fp)!=EOF;
    for(size_t c=0;c<selected.n_charts && okay;c++)okay=fprintf(fp,"%zu,%zu\n",c,global[c])>0;
    if(hbm_commit_file(fp,okay,tmp,path))goto done;
    if(snprintf(path,sizeof path,"%s.json",output)>=(int)sizeof path ||
        snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)goto done;
    fp=fopen(tmp,"wb");if(!fp)goto done;
    okay=fprintf(fp,"{\"schema\":\"assembly-selected-presentation-v1\",\"converged\":%s,\"partial\":%s,\"payload_sha256\":\"%s\","
        "\"parent_sha256\":\"%s\",\"layout_sha256\":\"%s\",\"charts\":%zu,\"source_charts\":%zu,"
        "\"faces\":%zu,\"regions\":%zu,\"geometry_reads\":%zu,\"scope\":\"sealed-layout-selected-charts\"}\n",
        converged?"true":"false",converged?"false":"true",
        digest,parent,layout_key,selected.n_charts,run.n_charts,p.pack.faces,p.regions,reader.reads)>0;
    if(hbm_commit_file(fp,okay,tmp,path))goto done;
    fprintf(stderr,"[reference selected proposal] %zu/%zu charts streamed, %zu geometry reads; parent retains complete evidence\n",
        selected.n_charts,run.n_charts,reader.reads);rc=0;
done:
    Arena_dispose(&e.arena);Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}
