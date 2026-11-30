/* A supplied intrinsic metric, fitted on the existing explicit Q1 domain.
 * For S=sqrt(G_ref), the local variable is the nearest orthonormal 3x2 frame
 * to J_X S^-1. Holding those frames fixed gives derivative least squares on
 * the same global masters and exact Dirichlet values as positional fitting.
 * No source coordinates, support, or hidden reference metric are invented. */
static int qf_metric_prepare(QuadField_T f,const QuadFieldMetricSample *sample,
                              double strength,QfMetricTarget *target)
{
    double du[4]={0},dv[4]={0},scale=0,a=0,b=0,c=0,det=0,s=0,factor=0;
    const QfCell *cell=NULL;
    if (sample->cell>=f->nc || !isfinite(sample->u) || !isfinite(sample->v) ||
        !isfinite(sample->weight) || !(sample->weight>0)) return -1;
    cell=f->cell+sample->cell;
    if (cell->element || sample->u<cell->key.x*f->step ||
        sample->u>(cell->key.x+cell->key.size)*f->step || sample->v<cell->key.y*f->step ||
        sample->v>(cell->key.y+cell->key.size)*f->step) return -1;
    for (int k=0;k<3;k++) if (!isfinite(sample->gram[k])) return -1;
    scale=fmax(sample->gram[0],sample->gram[2]);
    if (!(scale>0)) return -1;
    a=sample->gram[0]/scale;b=sample->gram[1]/scale;c=sample->gram[2]/scale;
    det=a*c-b*b;
    if (!(a>0 && c>0 && det>DBL_EPSILON*(a*c+b*b))) return -1;
    s=sqrt(det);
    factor=1/(sqrt(scale)*s*sqrt(a+c+2*s));
    if (!isfinite(factor)) return -1;
    qf_gradient(cell,f->step,sample->u,sample->v,du,dv);
    memset(target,0,sizeof *target);
    target->cell=sample->cell;target->weight=strength*sample->weight;
    if (!(target->weight>0) || !isfinite(target->weight)) return -1;
    for (int k=0;k<4;k++) {
        target->coefficient[0][k]=factor*((c+s)*du[k]-b*dv[k]);
        target->coefficient[1][k]=factor*((a+s)*dv[k]-b*du[k]);
        if (!isfinite(target->coefficient[0][k]) || !isfinite(target->coefficient[1][k])) return -1;
    }
    return 0;
}

/* Thin polar projection via the 2x2 Gram eigenbasis. A rank-deficient input
 * has no determined second tangent; report numerical failure rather than
 * inventing a surface orientation or treating a collapsed map as valid. */
static int qf_metric_frames(QuadField_T f,QfMetricTarget *targets,size_t count,
                             double *energy,double *maximum)
{
    *energy=*maximum=0;
    for (size_t i=0;i<count;i++) {
        QfMetricTarget *t=targets+i;
        const QfCell *cell=f->cell+t->cell;
        double j[2][3]={{0}},a=0,b=0,c=0,angle=0,vx=0,vy=0;
        double left[2][3]={{0}},sigma[2]={0};
        for (int k=0;k<3;k++) for (int n=1;n<4;n++) {
            double difference=f->value[3*(size_t)cell->node[n]+k]-f->value[3*(size_t)cell->node[0]+k];
            j[0][k]+=t->coefficient[0][n]*difference;
            j[1][k]+=t->coefficient[1][n]*difference;
        }
        for (int k=0;k<3;k++) { a+=j[0][k]*j[0][k];b+=j[0][k]*j[1][k];c+=j[1][k]*j[1][k]; }
        angle=.5*atan2(2*b,a-c);vx=cos(angle);vy=sin(angle);
        for (int k=0;k<3;k++) {
            left[0][k]=vx*j[0][k]+vy*j[1][k];
            left[1][k]=-vy*j[0][k]+vx*j[1][k];
            sigma[0]+=left[0][k]*left[0][k];sigma[1]+=left[1][k]*left[1][k];
        }
        sigma[0]=sqrt(sigma[0]);sigma[1]=sqrt(sigma[1]);
        if (!isfinite(sigma[0]) || !isfinite(sigma[1]) ||
            !(sigma[0]>0 && sigma[1]>64*DBL_EPSILON*sigma[0])) return -1;
        for (int k=0;k<3;k++) {
            left[0][k]/=sigma[0];left[1][k]/=sigma[1];
            t->target[0][k]=vx*left[0][k]-vy*left[1][k];
            t->target[1][k]=vy*left[0][k]+vx*left[1][k];
        }
        for (int k=0;k<2;k++) {
            double error=sigma[k]-1;
            *energy+=t->weight*error*error;
            *maximum=fmax(*maximum,fabs(error));
        }
    }
    return isfinite(*energy) ? 0 : -1;
}

static int qf_metric_energy(QuadField_T f,const QuadFieldRegularization *regularization,
                             QfMetricTarget *targets,size_t count,const QuadFieldReport *linear,
                             double *energy,double *maximum)
{
    QfPenalty penalty={0};
    penalty.energy_only=1;
    if (qf_regularization(f,regularization,&penalty)!=0 ||
        qf_metric_frames(f,targets,count,energy,maximum)!=0) return -1;
    *energy+=penalty.energy+linear->rms_error*linear->rms_error*linear->observation_weight;
    return isfinite(*energy) ? 0 : -1;
}

static int qf_metric_log(const double gram[3],double result[3])
{
    double scale=fmax(gram[0],gram[2]),a=0,b=0,c=0,det=0,angle=0,hi=0,lo=0,x=0,y=0;
    if (!(scale>0) || !isfinite(scale)) return -1;
    a=gram[0]/scale;b=gram[1]/scale;c=gram[2]/scale;det=a*c-b*b;
    if (!(a>0 && c>0 && det>DBL_EPSILON*(a*c+b*b))) return -1;
    angle=.5*atan2(2*b,a-c);x=cos(angle);y=sin(angle);
    hi=.5*(a+c+hypot(a-c,2*b));lo=det/hi;
    hi=log(scale)+log(hi);lo=log(scale)+log(lo);
    result[0]=hi*x*x+lo*y*y;result[1]=(hi-lo)*x*y;result[2]=hi*y*y+lo*x*x;
    return isfinite(result[0]) && isfinite(result[1]) && isfinite(result[2]) ? 0 : -1;
}

static int qf_metric_exp(const double value[3],double gram[3])
{
    double angle=.5*atan2(2*value[1],value[0]-value[2]),x=cos(angle),y=sin(angle);
    double delta=hypot(value[0]-value[2],2*value[1]);
    double hi=exp(.5*(value[0]+value[2]+delta)),lo=exp(.5*(value[0]+value[2]-delta));
    if (!(hi>0 && lo>0) || !isfinite(hi) || !isfinite(lo)) return -1;
    gram[0]=hi*x*x+lo*y*y;gram[1]=(hi-lo)*x*y;gram[2]=hi*y*y+lo*x*x;
    return 0;
}

int QuadField_estimate_metric(Arena_T arena,QuadField_T f,const QuadFieldRegularization *smoothing,
                               QuadFieldMetricSample **samples,size_t *count,size_t *known_cells)
{
    static const double gauss[2]={.21132486540518711775,.78867513459481288225};
    Arena_T scratch=NULL;
    QuadField_T reference=NULL;
    QuadFieldReport solved={0};
    QuadFieldCell *cells=NULL;
    QuadFieldMetricSample *result=NULL;
    UnionFind components={0};
    uint8_t *supported=NULL;
    size_t known=0,total=0;
    int rc=-1;
    if (!arena || !f || !smoothing || !samples || !count || !known_cells || !f->nc ||
        !f->fixed || f->ndof>INT32_MAX || f->nc>SIZE_MAX/(4*sizeof *result)) return -1;
    *samples=NULL;*count=*known_cells=0;total=4*f->nc;
    scratch=Arena_new();cells=ARENA_ALLOC(scratch,f->nc*sizeof *cells);
    result=ARENA_CALLOC(scratch,total,sizeof *result);
    components=UF_new(scratch,(int32_t)f->ndof);
    supported=ARENA_CALLOC(scratch,f->ndof,1);
    for (size_t c=0;c<f->nc;c++) {
        const QfCell *cell=f->cell+c;
        int32_t first=f->node[cell->node[0]].basis.id[0];
        if (cell->element) goto done;
        cells[c]=cell->key;
        for (int k=0;k<4;k++) {
            const QfBasis *basis=&f->node[cell->node[k]].basis;
            for (int j=0;j<basis->n;j++) uf_union(&components,first,basis->id[j]);
        }
    }
    if (QuadField_new(scratch,cells,f->nc,f->step,&reference)!=0) goto done;
    for (size_t c=0;c<f->nc;c++) {
        const QfCell *cell=f->cell+c;
        double xyz[4][3]={{0}},h=f->step*cell->key.size;
        int exact=1;
        for (int k=0;k<4;k++) {
            const QfBasis *basis=&f->node[cell->node[k]].basis;
            for (int j=0;j<basis->n;j++) {
                if (!f->fixed[basis->id[j]]) { exact=0;continue; }
                for (int d=0;d<3;d++) xyz[k][d]+=basis->w[j]*f->fixed_value[3*(size_t)basis->id[j]+d];
            }
        }
        if (exact) {
            known++;
            supported[uf_find(&components,f->node[cell->node[0]].basis.id[0])]=1;
        }
        for (int y=0;y<2;y++) for (int x=0;x<2;x++) {
            QuadFieldMetricSample *s=result+4*c+2*(size_t)y+(size_t)x;
            double du[4]={0},dv[4]={0},uvec[3]={0},vvec[3]={0},log_gram[3]={0};
            s->cell=c;s->u=(cell->key.x+gauss[x]*cell->key.size)*f->step;
            s->v=(cell->key.y+gauss[y]*cell->key.size)*f->step;
            if (!exact) continue;
            qf_gradient(cell,f->step,s->u,s->v,du,dv);
            for (int k=1;k<4;k++) for (int d=0;d<3;d++) {
                uvec[d]+=du[k]*(xyz[k][d]-xyz[0][d]);vvec[d]+=dv[k]*(xyz[k][d]-xyz[0][d]);
            }
            for (int d=0;d<3;d++) {
                s->gram[0]+=uvec[d]*uvec[d];s->gram[1]+=uvec[d]*vvec[d];s->gram[2]+=vvec[d]*vvec[d];
            }
            if (qf_metric_log(s->gram,log_gram)!=0) goto done;
            s->weight=.25*h*h*sqrt(s->gram[0]*s->gram[2]-s->gram[1]*s->gram[1]);
            if (QuadField_observe(reference,c,s->u,s->v,log_gram,s->weight)!=0) goto done;
        }
    }
    for (size_t i=0;i<f->ndof;i++) if (!supported[uf_find(&components,(int32_t)i)]) {
        fprintf(stderr,"[quad metric] reference component lacks fully known metric evidence\n");goto done;
    }
    if (QuadField_solve_regularized(reference,NULL,smoothing,&solved)!=0) goto done;
    for (size_t i=0;i<total;i++) {
        QuadFieldMetricSample *s=result+i;
        double value[3]={0},h=f->step*f->cell[s->cell].key.size;
        if (QuadField_evaluate(reference,s->cell,s->u,s->v,value)!=0 || qf_metric_exp(value,s->gram)!=0) goto done;
        s->weight=.25*h*h*sqrt(s->gram[0]*s->gram[2]-s->gram[1]*s->gram[1]);
        if (!(s->weight>0) || !isfinite(s->weight)) goto done;
    }
    *samples=ARENA_ALLOC(arena,total*sizeof **samples);
    memcpy(*samples,result,total*sizeof **samples);*count=total;*known_cells=known;rc=0;
    fprintf(stderr,"[quad metric] estimated %zu metric samples from %zu fully known cells only\n",total,known);fflush(stderr);
done:
    Arena_dispose(&scratch);return rc;
}

int QuadField_solve_metric(QuadField_T f,const QuadFieldRegularization *regularization,
                            const QuadFieldMetricSample *samples,size_t count,
                            const QuadFieldMetricOptions *options,QuadFieldMetricReport *report)
{
    Arena_Mark mark;
    QfMetricTarget *targets=NULL;
    double *previous=NULL,started=ves_clock_sec(),scale=1;
    int rc=-1;
    if (!f || f->solved || !regularization || !samples || !count || !options || !report ||
        !isfinite(options->strength) || !(options->strength>0) ||
        !isfinite(options->relative_tolerance) || !(options->relative_tolerance>0) ||
        !isfinite(options->seconds) || !(options->seconds>0) || !options->maximum_iterations ||
        count>SIZE_MAX/sizeof *targets || f->nn>SIZE_MAX/(3*sizeof(double))) return -1;
    memset(report,0,sizeof *report);
    mark=Arena_save(f->arena);
    targets=ARENA_ALLOC(f->arena,count*sizeof *targets);
    previous=ARENA_ALLOC(f->arena,3*f->nn*sizeof *previous);
    for (size_t i=0;i<count;i++)
        if (qf_metric_prepare(f,samples+i,options->strength,targets+i)!=0) goto done;
    if (qf_solve_regularized(f,NULL,regularization,NULL,0,&report->linear)!=0 ||
        qf_metric_energy(f,regularization,targets,count,&report->linear,
                         &report->initial_energy,&report->maximum_metric_deviation)!=0) goto done;
    report->final_energy=report->initial_energy;
    for (int k=0;k<3;k++) {
        double low=DBL_MAX,high=-DBL_MAX;
        for (size_t i=0;i<f->nn;i++) { low=fmin(low,f->value[3*i+k]);high=fmax(high,f->value[3*i+k]); }
        if (f->nn) scale=fmax(scale,high-low);
    }
    while (report->iterations<options->maximum_iterations && ves_clock_sec()-started<options->seconds) {
        QuadFieldReport saved_linear=report->linear;
        double energy=0,deviation=0,change=0,old=report->final_energy;
        memcpy(previous,f->value,3*f->nn*sizeof *previous);
        f->solved=0;
        if (qf_solve_regularized(f,NULL,regularization,targets,count,&report->linear)!=0 ||
            qf_metric_energy(f,regularization,targets,count,&report->linear,&energy,&deviation)!=0 ||
            energy>old+1e-8*fmax(1,old)) {
            memcpy(f->value,previous,3*f->nn*sizeof *previous);f->solved=1;report->linear=saved_linear;
            fprintf(stderr,"[quad metric] numerical/descent failure; retained previous completed iterate\n");
            goto done;
        }
        for (size_t i=0;i<f->nn;i++) {
            double square=0;
            for (int k=0;k<3;k++) { double d=f->value[3*i+k]-previous[3*i+k];square+=d*d; }
            change=fmax(change,sqrt(square));
        }
        report->iterations++;report->final_energy=energy;report->maximum_change=change;
        report->maximum_metric_deviation=deviation;
        if (report->iterations==1 || report->iterations%10==0) {
            fprintf(stderr,"[quad metric] iteration %zu: energy %.12g, metric deviation %.9g, change %.9g, %.2fs\n",
                report->iterations,energy,deviation,change,ves_clock_sec()-started);fflush(stderr);
        }
        if (fabs(old-energy)<=options->relative_tolerance*fmax(1,old) &&
            change<=sqrt(options->relative_tolerance)*scale) {
            report->converged=1;break;
        }
    }
    rc=report->converged ? 0 : 1;
done:
    report->seconds=ves_clock_sec()-started;
    Arena_restore(f->arena,mark);
    return rc;
}
