/* Measure complete charts, never treating a single seam sample as a bound
 * on its full interface. Any axial, missing or ambiguous observation leaves
 * that chart unusable as a normal barrier. Source maps remain untouched. */
int AsmWinding_measure_chart_spans(Arena_T arena,const AsmRun *run,const AsmWinding *source,
    const uint8_t *selected,AsmWindingChartReader reader,void *context,AsmWindingChartSpan **out)
{
    if(!arena || !run || !source || !selected || !out || source->n_charts!=run->n_charts)return -1;
    Arena_Mark mark=Arena_save(arena);Arena_T scratch=Arena_new();int rc=-1;
    AsmWindingChartSpan *span=ARENA_CALLOC(arena,run->n_charts?run->n_charts:1,sizeof *span);
    size_t measured=0,usable=0;double next_progress=ves_clock_sec()+30;
    for(size_t c=0;c<run->n_charts;c++)if(selected[c]){
        Arena_free(scratch);AsmChart loaded;const AsmChart *ch=run->charts+c;
        if(reader){if(reader(context,c,scratch,&loaded) || loaded.nv!=ch->nv || loaded.nf!=ch->nf)goto done;ch=&loaded;}
        measured++;
        if(!ch->nv || ch->nv>INT32_MAX || !ch->xyz || !ch->faces || !ch->nf)continue;
        if(ch->nv>SIZE_MAX/sizeof(AwReq) || ch->nv>SIZE_MAX/(2*sizeof(float)))goto done;
        float *lift=ARENA_ALLOC(scratch,ch->nv*sizeof *lift),*raw=ARENA_ALLOC(scratch,ch->nv*sizeof *raw);
        AwReq *req=ARENA_ALLOC(scratch,ch->nv*sizeof *req);
        for(size_t v=0;v<ch->nv;v++)req[v]=(AwReq){(int32_t)c,(int32_t)v,lift+v,raw+v};
        aw_lift_chart(source,ch,req,ch->nv,scratch);
        double lower=DBL_MAX,upper=-DBL_MAX;int valid=1;
        for(size_t v=0;v<ch->nv;v++){
            if(!isfinite(raw[v]) || !isfinite(lift[v])){valid=0;break;}
            lower=fmin(lower,lift[v]);upper=fmax(upper,lift[v]);
        }
        for(size_t t=0;t<ch->nf && valid;t++){
            if(!aw_face_ok(ch,t)){valid=0;break;}
            const int32_t *f=ch->faces+3*t;double u[3],v[3],normal[3];
            for(int d=0;d<3;d++){u[d]=(double)ch->xyz[3*(size_t)f[1]+d]-ch->xyz[3*(size_t)f[0]+d];
                v[d]=(double)ch->xyz[3*(size_t)f[2]+d]-ch->xyz[3*(size_t)f[0]+d];}
            aw_cross3(u,v,normal);double length=0,axial=0,x=0,y=0;
            for(int d=0;d<3;d++){length+=normal[d]*normal[d];axial+=normal[d]*source->axis[d];
                x+=normal[d]*source->e1[d];y+=normal[d]*source->e2[d];}
            length=sqrt(length);
            if(!(length>0) || !isfinite(length) || fabs(axial)>ASM_WINDING_AXIS_DOT*length){valid=0;break;}
            /* Triangle winding may be opposite to the stored normal line;
             * choose its continuation from each vertex, and require agreement. */
            double angle=atan2(y,x),face=lift[f[0]]+aw_wrap_half(angle-raw[f[0]]);
            for(int k=1;k<3;k++){
                double other=lift[f[k]]+aw_wrap_half(angle-raw[f[k]]);
                if(fabs(other-face)>1e-4){valid=0;break;}
            }
            lower=fmin(lower,face);upper=fmax(upper,face);
        }
        if(valid){
            /* Outward round the stored bounds; rounding cannot invent a cut. */
            span[c].lower=nextafterf((float)lower,-INFINITY);span[c].upper=nextafterf((float)upper,INFINITY);
            span[c].valid=1;usable++;
        }
        if(ves_clock_sec()>=next_progress){
            fprintf(stderr,"[orch] status Full normal bounds: %zu charts measured, %zu usable\n",measured,usable);
            next_progress=ves_clock_sec()+30;
        }
    }
    fprintf(stderr,"[winding normal bounds] %zu source charts measured; %zu fully observed\n",measured,usable);
    *out=span;rc=0;
done:
    Arena_dispose(&scratch);if(rc)Arena_restore(arena,mark);return rc;
}
