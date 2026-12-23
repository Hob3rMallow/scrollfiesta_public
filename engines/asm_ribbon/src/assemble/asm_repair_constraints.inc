/* Native counterparts of c3_seam_constrained_pose, c3_metric_restoring_step
 * and c3_metric_ray_reallocation. Original rows are never changed by a solve. */
enum { APC_RAY=1, APC_DEFORM=2, APC_POSE=3, APC_AREA=4, APC_AFFINE=5, APC_CONTACT_POSE=6 };
enum { APC_WIDTH=4, APC_PAIR_WIDTH=2*APC_WIDTH };
typedef struct ApcPlane {int count,ids[APC_PAIR_WIDTH];double values[APC_PAIR_WIDTH],rhs;} ApcPlane;
typedef struct ApcOrder { size_t id; double error; } ApcOrder;
typedef struct ApcSpace {
    Arena_T arena;
    AprSolver *solver;
    int kind,width,n,*offset,*count;
    double *basis,*center,*pose_scale,*lower,*upper,*rotation,*support_radius,*rms_radius,*caps;
    uint8_t *supported;
    int *rows,*cols,nt;
    double *values,*target,*delta,*unscaled;
    ApcPlane *planes;
    size_t nplanes,capacity;
    double closure_fraction,closure_violation;
    size_t probe_last;   /* (2026-11-02) 1 + the probe item that ended the last infeasible probe (apc_feasible), 0 = none */
} ApcSpace;
static int apc_energy_orthonormalize(ApcSpace *p);

static int apc_contact_kind(int kind)
{ return kind==APC_AREA || kind==APC_CONTACT_POSE; }

static int apc_rotating_kind(int kind)
{ return kind==APC_POSE || kind==APC_CONTACT_POSE; }

static int apc_order(const void *a,const void *b)
{
    const ApcOrder *x=a,*y=b;
    if(x->error!=y->error)return x->error<y->error?-1:1;
    return (x->id>y->id)-(x->id<y->id);
}
static double *apc_basis(ApcSpace *p,size_t v,int q)
{ return p->basis+2*(v*(size_t)p->width+q); }
static void apc_derivative(ApcSpace *p,size_t t,int q,double j[4])
{
    const AsmField *f=p->solver->field;double g[6];apr_gradient_basis(f->metric+t,g);
    memset(j,0,4*sizeof(double));
    for(int k=0;k<3;k++){
        double *b=apc_basis(p,(size_t)f->faces[3*t+k],q);
        j[0]+=g[2*k]*b[0];j[1]+=g[2*k+1]*b[0];j[2]+=g[2*k]*b[1];j[3]+=g[2*k+1]*b[1];
    }
}
static void apc_singular(const double j[4],double *lo,double *hi)
{
    *hi=.5*(hypot(j[0]+j[3],j[2]-j[1])+hypot(j[0]-j[3],j[2]+j[1]));
    *lo=*hi>0?fabs(j[0]*j[3]-j[1]*j[2])/ *hi:0;
}
static double apc_symmetric_min(const double j[4],const double r[4],double v[2])
{
    double a=r[0]*j[0]+r[2]*j[2],c=r[1]*j[1]+r[3]*j[3];
    double b=.5*(r[0]*j[1]+r[2]*j[3]+r[1]*j[0]+r[3]*j[2]);
    double lambda=.5*(a+c)-hypot(.5*(a-c),b);
    if(v){
        if(fabs(b)>fabs(lambda-a)){v[0]=b;v[1]=lambda-a;}
        else{v[0]=lambda-c;v[1]=b;}
        double length=hypot(v[0],v[1]);
        if(length>0){v[0]/=length;v[1]/=length;}else{v[0]=a<=c?1:0;v[1]=a<=c?0:1;}
    }
    return lambda;
}

static int apc_envelope(ApcSpace *p)
{
    AprSolver *s=p->solver;AsmField *f=s->field;size_t nc=f->run->n_charts;
    p->lower=ARENA_ALLOC(p->arena,f->nf*sizeof(double));p->upper=ARENA_ALLOC(p->arena,f->nf*sizeof(double));
    p->rotation=ARENA_ALLOC(p->arena,4*f->nf*sizeof(double));
    ApcOrder *order=ARENA_ALLOC(p->arena,f->nf*sizeof(ApcOrder));
    for(size_t c=0;c<nc;c++)if(p->count[c]){
        size_t start=f->face_offset[c],nf=f->run->charts[c].nf,n=0;
        double ratio=s->opts.connection_metric_ratio;
        double needed=ratio>1?0:fmin(ASM_CHART_WITHIN10_MIN_FRACTION*s->area[c],s->within10[c]),selected=0,threshold=-1;
        for(size_t k=0;k<nf;k++){
            size_t t=start+k;
            if(AsmMetric_within10(s->lo[t],s->hi[t]))order[n++]=(ApcOrder){t,fmax(1-s->lo[t],s->hi[t]-1)};
        }
        qsort(order,n,sizeof *order,apc_order);
        for(size_t k=0;k<n && selected<needed;k++){selected+=f->metric[order[k].id].area;threshold=order[k].error;}
        for(size_t k=0;k<nf;k++){
            size_t t=start+k;double j[4],lo,hi,det,g[6],magnitude[4]={0};
            AsmField_face(f,t,f->uv,j,&lo,&hi,&det);apr_rotation(j,p->rotation+4*t);apr_gradient_basis(f->metric+t,g);
            int tight=AsmMetric_within10(lo,hi) && fmax(1-lo,hi-1)<=threshold;
            double lower=tight?.9:fmin(.75,s->lo[t]),upper=tight?1.1:fmax(1.25,s->hi[t]);
            if(ratio>1){lower=fmin(1/ratio,s->lo[t]);upper=fmax(ratio,s->hi[t]);}
            for(int q=0;q<3;q++){
                size_t v=(size_t)f->faces[3*t+q];
                for(int d=0;d<2;d++)for(int a=0;a<2;a++)magnitude[2*d+a]+=fabs(g[2*q+a]*f->uv[2*v+d]);
            }
            double margin=8*DBL_EPSILON*hypot(hypot(magnitude[0],magnitude[1]),hypot(magnitude[2],magnitude[3]));
            p->lower[t]=fmin(lower+margin,apc_symmetric_min(j,p->rotation+4*t,NULL));
            p->upper[t]=fmax(upper-margin,hi);
        }
    }
    p->supported=ARENA_CALLOC(p->arena,f->n_witness?f->n_witness:1,1);
    p->support_radius=ARENA_CALLOC(p->arena,f->n_witness?f->n_witness:1,sizeof(double));
    p->rms_radius=ARENA_CALLOC(p->arena,f->n_seams?f->n_seams:1,sizeof(double));
    /* The order buffer for faces need not be large enough for seam samples. */
    size_t largest=1;for(size_t i=0;i<f->n_seams;i++)if(f->seams[i].count>largest)largest=f->seams[i].count;
    ApcOrder *samples=ARENA_ALLOC(p->arena,largest*sizeof(ApcOrder));
    if(p->closure_fraction>0)for(size_t i=0;i<f->n_seams;i++){
        const AsmFieldSeam *seam=f->seams+i;const AsmSeamMeasure *m=s->seam+i;
        if(!seam->required || m->pass || !seam->complete || !seam->parity || !seam->source_run ||
           m->invalid || !(m->mass>0) || (!p->count[seam->a] && !p->count[seam->b]))continue;
        for(size_t k=0;k<seam->count;k++)for(int d=0;d<2;d++){
            double r[2];AsmField_residual(f->witness+seam->first+k,d,f->uv,r);
            p->closure_violation=fmax(p->closure_violation,hypot(r[0],r[1])-ASM_SEAM_TOLERANCE_VOX*(1-1e-4));
        }
    }
    for(size_t i=0;i<f->n_seams;i++){
        const AsmFieldSeam *seam=f->seams+i;const AsmSeamMeasure *m=s->seam+i;
        if(!seam->required)continue;
        if(!m->pass){
            if(p->closure_fraction>0 && seam->complete && seam->parity && seam->source_run &&
               !m->invalid && m->mass>0 && (p->count[seam->a] || p->count[seam->b])){
                /* AllBoundarySamples in Python restoration retains both
                 * directions of every failed physical observation. A common
                 * intermediate radius supplies a bounded closure step. */
                double radius=ASM_SEAM_TOLERANCE_VOX*(1-1e-4)+(1-p->closure_fraction)*p->closure_violation;
                for(size_t k=0;k<seam->count;k++){
                    p->supported[seam->first+k]=1;p->support_radius[seam->first+k]=radius;
                }
                p->rms_radius[i]=radius;
            }
            continue;
        }
        for(size_t k=0;k<seam->count;k++){
            size_t at=seam->first+k;double a[2],b[2];
            AsmField_residual(f->witness+at,0,f->uv,a);AsmField_residual(f->witness+at,1,f->uv,b);
            samples[k]=(ApcOrder){at,fmax(hypot(a[0],a[1]),hypot(b[0],b[1]))};
        }
        qsort(samples,seam->count,sizeof *samples,apc_order);double mass=0,threshold=0;
        for(size_t k=0;k<seam->count && mass<.9*m->mass;k++){mass+=f->witness[samples[k].id].weight;threshold=samples[k].error;}
        if(threshold>ASM_SEAM_TOLERANCE_VOX)return 0;
        for(size_t k=0;k<seam->count;k++)if(samples[k].error<=threshold){
            p->supported[samples[k].id]=1;p->support_radius[samples[k].id]=fmax(ASM_SEAM_TOLERANCE_VOX*(1-1e-4),samples[k].error);
        }
        p->rms_radius[i]=fmax(ASM_SEAM_TOLERANCE_VOX*(1-1e-4),m->rms);
    }
    return 1;
}

static void apc_intrinsic_direction(AprSolver *s,Arena_T arena,double *direction)
{
    /* A qualified original intrinsic chart supplies a shape-recovery
     * direction even when the local ARAP gradient is nearly stationary.
     * Fit only its proper rigid pose. Never fit to an accepted sheet. */
    AsmField *f=s->field;size_t bytes=2*f->nv*sizeof(double);
    double *target=ARENA_ALLOC(arena,bytes);memcpy(target,f->uv,bytes);memset(direction,0,bytes);
    for(size_t c=0;c<f->run->n_charts;c++)if(f->vertex_offset[c]!=SIZE_MAX){
        const AsmChart *chart=f->run->charts+c;size_t first=f->vertex_offset[c];
        if(!chart->uv || (s->opts.fixed_charts && s->opts.fixed_charts[c]))continue;
        double source[2]={0},world[2]={0},mass=0,cosine=0,sine=0,sign=(chart->flags&ASM_CHART_MIRROR)?-1:1;
        int finite=1;
        for(size_t k=0;k<chart->nv;k++){
            size_t v=first+k;double x=sign*chart->uv[2*k],y=chart->uv[2*k+1],w=f->mass[v];
            if(!isfinite(x) || !isfinite(y)){finite=0;break;}
            mass+=w;source[0]+=w*x;source[1]+=w*y;world[0]+=w*f->uv[2*v];world[1]+=w*f->uv[2*v+1];
        }
        if(!finite || !(mass>0))continue;
        for(int d=0;d<2;d++){source[d]/=mass;world[d]/=mass;}
        for(size_t k=0;k<chart->nv;k++){
            size_t v=first+k;double x=sign*chart->uv[2*k]-source[0],y=chart->uv[2*k+1]-source[1];
            double u=f->uv[2*v]-world[0],w=f->uv[2*v+1]-world[1];
            cosine+=f->mass[v]*(x*u+y*w);sine+=f->mass[v]*(x*w-y*u);
        }
        double length=hypot(cosine,sine);if(!(length>0) || !isfinite(length))continue;cosine/=length;sine/=length;
        for(size_t k=0;k<chart->nv;k++){
            size_t v=first+k;if(s->fixed[v])continue;
            double x=sign*chart->uv[2*k]-source[0],y=chart->uv[2*k+1]-source[1];
            target[2*v]=world[0]+cosine*x-sine*y;target[2*v+1]=world[1]+sine*x+cosine*y;
        }
        double area=0,good=0;int valid=1;
        for(size_t k=0;k<chart->nf;k++){
            size_t t=f->face_offset[c]+k;double j[4],lo,hi,det;AsmField_face(f,t,target,j,&lo,&hi,&det);
            if(!UvGuard_positive(target,f->faces+3*t) || !AsmMetric_within25(lo,hi)){valid=0;break;}
            area+=f->metric[t].area;if(AsmMetric_within10(lo,hi))good+=f->metric[t].area;
        }
        if(valid && area>0 && good>=ASM_CHART_WITHIN10_MIN_FRACTION*area-32*DBL_EPSILON*area)
            for(size_t k=0;k<2*chart->nv;k++)direction[2*first+k]=target[2*first+k]-f->uv[2*first+k];
    }
}

static int apc_space(ApcSpace *p,AprSolver *s,Arena_T arena,int kind,const double *ray)
{
    memset(p,0,sizeof *p);p->arena=arena;p->solver=s;p->kind=kind;
    p->width=kind==APC_AREA?2:kind==APC_AFFINE?4:kind==APC_CONTACT_POSE?3:kind;
    p->closure_fraction=s->closure_fraction;
    AsmField *f=s->field;size_t nc=f->run->n_charts,nv=f->nv;
    p->offset=ARENA_ALLOC(arena,nc*sizeof(int));p->count=ARENA_CALLOC(arena,nc,sizeof(int));
    p->basis=ARENA_CALLOC(arena,2*nv*(size_t)p->width,sizeof(double));p->center=ARENA_CALLOC(arena,2*nc,sizeof(double));
    p->pose_scale=ARENA_ALLOC(arena,nc*sizeof(double));
    double *first=NULL,*gradient=NULL;
    if(kind==APC_DEFORM){
        first=ARENA_ALLOC(arena,2*nv*sizeof(double));memcpy(first,s->direction,2*nv*sizeof(double));
        gradient=ARENA_ALLOC(arena,2*nv*sizeof(double));memcpy(gradient,s->gradient,2*nv*sizeof(double));
        memset(s->gradient,0,2*nv*sizeof(double));
        for(size_t at=0;at<(s->active_faces?s->n_active:f->nf);at++){
            size_t t=s->active_faces?s->active_faces[at]:at;
            double j[4],r[4],g[6],lo,hi,det;AsmField_face(f,t,f->uv,j,&lo,&hi,&det);apr_rotation(j,r);apr_gradient_basis(f->metric+t,g);
            for(int k=0;k<3;k++){size_t v=(size_t)f->faces[3*t+k];if(s->fixed[v])continue;
                for(int d=0;d<2;d++)s->gradient[2*v+d]+=2*f->metric[t].area*((j[2*d]-r[2*d])*g[2*k]+(j[2*d+1]-r[2*d+1])*g[2*k+1]);}
        }
        int recovered=apr_linear(s);memcpy(s->gradient,gradient,2*nv*sizeof(double));
        if(!recovered)memset(s->direction,0,2*nv*sizeof(double));
    }
    if(kind==APC_AFFINE){
        first=ARENA_ALLOC(arena,2*nv*sizeof(double));memcpy(first,s->direction,2*nv*sizeof(double));
        apc_intrinsic_direction(s,arena,s->direction);
    }
    for(size_t c=0;c<nc;c++){
        p->offset[c]=-1;size_t start=f->vertex_offset[c];if(start==SIZE_MAX)continue;
        if((apc_rotating_kind(kind) || kind==APC_AREA) && s->rigid_fixed[c])continue;
        size_t count=f->run->charts[c].nv;double mass=0;
        for(size_t k=0;k<count;k++){size_t v=start+k;mass+=f->mass[v];for(int d=0;d<2;d++)p->center[2*c+d]+=f->mass[v]*f->uv[2*v+d];}
        if(!(mass>0))continue;for(int d=0;d<2;d++)p->center[2*c+d]/=mass;
        if(apc_rotating_kind(kind) || kind==APC_AREA){
            double radius=0;
            for(size_t k=0;k<count;k++){size_t v=start+k;double x=f->uv[2*v]-p->center[2*c],y=f->uv[2*v+1]-p->center[2*c+1];radius+=f->mass[v]*(x*x+y*y);}
            p->pose_scale[c]=fmax(1,sqrt(radius/mass));
            p->count[c]=p->width;
            for(size_t k=0;k<count;k++){size_t v=start+k;apc_basis(p,v,0)[0]=1;apc_basis(p,v,1)[1]=1;
                if(apc_rotating_kind(kind)){apc_basis(p,v,2)[0]=-(f->uv[2*v+1]-p->center[2*c+1])/p->pose_scale[c];apc_basis(p,v,2)[1]=(f->uv[2*v]-p->center[2*c])/p->pose_scale[c];}}
        }else for(int q=0;q<p->width;q++){
            double norm=0;int slot=p->count[c];
            for(size_t k=0;k<count;k++){
                size_t v=start+k;double *b=apc_basis(p,v,slot);
                if(s->fixed[v])continue;
                if(kind==APC_AFFINE && q<3){
                    double x=f->uv[2*v]-p->center[2*c],y=f->uv[2*v+1]-p->center[2*c+1];
                    b[0]=q==0?x:q==2?y:0;b[1]=q==1?y:q==2?x:0;
                }else for(int d=0;d<2;d++)b[d]=kind==APC_RAY?ray[2*v+d]:q? s->direction[2*v+d]:first[2*v+d];
                for(int d=0;d<2;d++)norm+=b[d]*b[d];
            }
            if(!(norm>0)){
                for(size_t k=0;k<count;k++)memset(apc_basis(p,start+k,slot),0,2*sizeof(double));continue;
            }
            p->count[c]++;
        }
        if(p->count[c]){p->offset[c]=p->n;p->n+=p->count[c];}
    }
    if(first)memcpy(s->direction,first,2*nv*sizeof(double));
    if((kind==APC_DEFORM || kind==APC_AFFINE) && !apc_energy_orthonormalize(p))return 0;
    return p->n>0 && apc_envelope(p);
}

static void apc_entry(ApcSpace *p,int row,int col,double value)
{
    if(!value)return;
    if(row<col){int temp=row;row=col;col=temp;}
    p->rows[p->nt]=row;p->cols[p->nt]=col;p->values[p->nt++]=value;
}
static int apc_witness(ApcSpace *p,const AsmWitness *w,int side,int ids[APC_PAIR_WIDTH],double bx[APC_PAIR_WIDTH],double by[APC_PAIR_WIDTH])
{
    const AsmField *f=p->solver->field;int n=0;
    for(int k=0;k<4;k++){
        size_t v=(size_t)w->vertex[side][k],chart=(size_t)f->vertex_chart[v];
        for(int q=0;q<p->count[chart];q++){
            int id=p->offset[chart]+q,at=0;while(at<n && ids[at]!=id)at++;
            if(at==n){ids[n]=id;bx[n]=by[n]=0;n++;}
            double *b=apc_basis(p,v,q);bx[at]+=w->coefficient[side][k]*b[0];by[at]+=w->coefficient[side][k]*b[1];
        }
    }
    return n;
}
static int apc_normal(ApcSpace *p)
{
    AprSolver *s=p->solver;AsmField *f=s->field;size_t nc=f->run->n_charts;
    size_t capacity=10*nc+72*f->n_witness+36*s->local_count+(size_t)p->n;
    if(capacity>INT_MAX || capacity>SIZE_MAX/sizeof(double))return 0;
    p->rows=ARENA_ALLOC(p->arena,capacity*sizeof(int));p->cols=ARENA_ALLOC(p->arena,capacity*sizeof(int));
    p->values=ARENA_ALLOC(p->arena,capacity*sizeof(double));p->target=ARENA_CALLOC(p->arena,p->n,sizeof(double));
    p->delta=ARENA_CALLOC(p->arena,p->n,sizeof(double));
    double *block=ARENA_CALLOC(p->arena,APC_WIDTH*APC_WIDTH*nc,sizeof(double));
    for(size_t c=0;c<nc;c++)if(p->count[c]){
        for(size_t k=0;k<f->run->charts[c].nv;k++){size_t v=f->vertex_offset[c]+k;
            for(int q=0;q<p->count[c];q++){double *b=apc_basis(p,v,q);
                const double *gradient=apc_contact_kind(p->kind)?s->contact_gradient:s->gradient;
                p->target[p->offset[c]+q]-=b[0]*gradient[2*v]+b[1]*gradient[2*v+1];}}
    }
    if(apc_contact_kind(p->kind)){
        double mean=0;size_t charts=0;for(size_t c=0;c<nc;c++)if(p->count[c]){mean+=s->area[c];charts++;}
        mean/=charts;double energy=0,largest=0;
        for(size_t c=0;c<nc;c++)if(p->count[c]){
            double mass=s->area[c]/mean,*force=p->target+p->offset[c],square=0;
            for(int q=0;q<p->count[c];q++)square+=force[q]*force[q];
            largest=fmax(largest,sqrt(square)/mass);energy+=square/mass;
        }
        double scale=fmax(largest/2,energy/fmax(1.05*s->contacts.area,DBL_MIN));
        if(!(scale>0) || !isfinite(scale))return 0;
        for(size_t c=0;c<nc;c++)if(p->count[c])for(int q=0;q<p->count[c];q++)apc_entry(p,p->offset[c]+q,p->offset[c]+q,s->area[c]/mean*scale);
        return 1;
    }
    for(size_t t=0;t<f->nf;t++){
        size_t c=(size_t)f->face_chart[t];int n=p->count[c];if(!n)continue;double j[APC_WIDTH][4];
        for(int q=0;q<n;q++)apc_derivative(p,t,q,j[q]);
        for(int a=0;a<n;a++)for(int b=0;b<=a;b++){
            /* Proper rotations preserve source strain exactly. Python's
             * pose system excludes this otherwise artificial stiffness. */
            double value=0;
            if(p->kind!=APC_POSE)for(int d=0;d<2;d++){
                value+=s->face_weight[3*t]*j[a][d]*j[b][d]+
                    s->face_weight[3*t+1]*(j[a][d]*j[b][d+2]+j[a][d+2]*j[b][d])+
                    s->face_weight[3*t+2]*j[a][d+2]*j[b][d+2];
            }
            double mass=s->opts.proximal/(s->opts.proximal_length*s->opts.proximal_length)*f->metric[t].area/6;
            for(int k=0;k<3;k++)for(int l=0;l<3;l++){
                double *ba=apc_basis(p,(size_t)f->faces[3*t+k],a),*bb=apc_basis(p,(size_t)f->faces[3*t+l],b);
                value+=mass*(k==l?2:1)*(ba[0]*bb[0]+ba[1]*bb[1]);
            }
            block[APC_WIDTH*APC_WIDTH*c+APC_WIDTH*a+b]+=value;
        }
    }
    for(size_t c=0;c<nc;c++)for(int a=0;a<p->count[c];a++)for(int b=0;b<=a;b++)apc_entry(p,p->offset[c]+a,p->offset[c]+b,block[APC_WIDTH*APC_WIDTH*c+APC_WIDTH*a+b]);
    for(size_t i=0;i<f->n_witness;i++)if(f->witness[i].valid && f->witness[i].required)for(int side=0;side<2;side++){
        int ids[APC_PAIR_WIDTH];double bx[APC_PAIR_WIDTH],by[APC_PAIR_WIDTH];int n=apc_witness(p,f->witness+i,side,ids,bx,by);
        for(int a=0;a<n;a++)for(int b=0;b<=a;b++)apc_entry(p,ids[a],ids[b],s->seam_scale[2*i+side]*(bx[a]*bx[b]+by[a]*by[b]));
    }
    for(size_t i=0;i<s->local_count;i++){
        const AprContactCopy *contact=s->local_contacts+i;int ids[APC_PAIR_WIDTH],n=0;double bx[6][APC_PAIR_WIDTH]={{0}},by[6][APC_PAIR_WIDTH]={{0}},sx[APC_PAIR_WIDTH]={0},sy[APC_PAIR_WIDTH]={0};
        for(int k=0;k<contact->count;k++){
            size_t v=(size_t)contact->ids[k],c=(size_t)f->vertex_chart[v];
            for(int q=0;q<p->count[c];q++){
                int id=p->offset[c]+q,at=0;while(at<n && ids[at]!=id)at++;if(at==n)ids[n++]=id;
                double *b=apc_basis(p,v,q);bx[k][at]=b[0];by[k][at]=b[1];sx[at]+=b[0];sy[at]+=b[1];
            }
        }
        for(int a=0;a<n;a++)for(int b=0;b<=a;b++){
            /* Absolute copies for proper poses, centered copies for the
             * deformation solve: same merit, different tangent quadratics. */
            double value=p->kind==APC_POSE?0:-(sx[a]*sx[b]+sy[a]*sy[b])/contact->count;
            for(int k=0;k<contact->count;k++)value+=bx[k][a]*bx[k][b]+by[k][a]*by[k][b];
            apc_entry(p,ids[a],ids[b],2*contact->weight*value);
        }
    }
    return 1;
}

static int apc_energy_orthonormalize(ApcSpace *p)
{
    AsmField *f=p->solver->field;size_t nc=f->run->n_charts;
    int width=p->width;size_t stride=(size_t)width*width;
    double *blocks=ARENA_CALLOC(p->arena,stride*nc,sizeof(double));
    Arena_Mark mark=Arena_save(p->arena);
    if(!p->n || !apc_normal(p)){Arena_restore(p->arena,mark);return 0;}
    int *chart=ARENA_ALLOC(p->arena,(size_t)p->n*sizeof(int));
    for(size_t c=0;c<nc;c++)for(int q=0;q<p->count[c];q++)chart[p->offset[c]+q]=(int)c;
    for(int k=0;k<p->nt;k++){
        int c=chart[p->rows[k]];if(c!=chart[p->cols[k]])continue;
        int a=p->rows[k]-p->offset[c],b=p->cols[k]-p->offset[c];
        blocks[stride*c+width*a+b]+=.5*p->values[k];if(a!=b)blocks[stride*c+width*b+a]+=.5*p->values[k];
    }
    Arena_restore(p->arena,mark);p->rows=p->cols=NULL;p->values=p->target=p->delta=NULL;p->nt=0;p->n=0;
    for(size_t c=0;c<nc;c++){
        int old=p->count[c],count=0;double basis[APC_WIDTH][APC_WIDTH]={{0}},*h=blocks+stride*c;
        for(int kind=0;kind<old;kind++){
            double d[APC_WIDTH]={0},original=h[(width+1)*kind];d[kind]=1;if(!(original>0) || !isfinite(original))continue;
            for(int pass=0;pass<2;pass++)for(int q=0;q<count;q++){
                double dot=0;
                for(int a=0;a<width;a++){double hd=0;for(int b=0;b<width;b++)hd+=h[width*a+b]*d[b];dot+=basis[q][a]*hd;}
                for(int j=0;j<width;j++)d[j]-=basis[q][j]*dot;
            }
            double energy=0;
            for(int a=0;a<width;a++){double hd=0;for(int b=0;b<width;b++)hd+=h[width*a+b]*d[b];energy+=d[a]*hd;}
            if(!(energy>1e-12*original))continue;
            for(int j=0;j<width;j++)basis[count][j]=d[j]/sqrt(energy);count++;
        }
        if(old)for(size_t k=0;k<f->run->charts[c].nv;k++){
            size_t v=f->vertex_offset[c]+k;double raw[APC_WIDTH][2]={{0}};
            for(int q=0;q<old;q++)memcpy(raw[q],apc_basis(p,v,q),2*sizeof(double));
            for(int q=0;q<width;q++)for(int d=0;d<2;d++){
                double value=0;for(int component=0;component<width;component++)value+=basis[q][component]*raw[component][d];apc_basis(p,v,q)[d]=value;
            }
        }
        p->count[c]=count;p->offset[c]=count?p->n:-1;p->n+=count;
    }
    return p->n>0;
}

/* (2026-11-02) apc_plane in two parts, so the parallel cut sweep (apc_cut_sweep) can build rows on any thread and
 * append them in the serial order with the serial array growth: apc_plane_row returns 0 when apc_plane returns before
 * growing the array, 1 when it grows it but adds no row, 2 with the row it adds. */
static int apc_plane_row(double closure_fraction,int n,const int ids[APC_PAIR_WIDTH],const double gradient[APC_PAIR_WIDTH],double upper,ApcPlane *out)
{
    if(!n || !isfinite(upper))return 0;
    ApcPlane row={0};double norm=0;
    for(int k=0;k<n;k++)if(gradient[k]){
        row.ids[row.count]=ids[k];row.values[row.count++]=-gradient[k];norm+=gradient[k]*gradient[k];
    }
    if(!row.count || !(norm>0))return 1;
    /* Preservation cones include zero; closure cones deliberately may not.
     * Only preservation gets the subtraction-roundoff allowance. */
    if(closure_fraction>0)row.rhs=-upper;
    else{if(upper < -1e-8)return 1;row.rhs=-fmax(0,upper);}
    *out=row;return 2;
}
static void apc_plane_take(ApcSpace *p,int kind,const ApcPlane *row)
{
    if(!kind)return;
    if(p->nplanes==p->capacity){
        size_t capacity=p->capacity?2*p->capacity:256;
        ApcPlane *rows=ARENA_ALLOC(p->arena,capacity*sizeof *rows);
        if(p->nplanes)memcpy(rows,p->planes,p->nplanes*sizeof *rows);
        p->planes=rows;p->capacity=capacity;
    }
    if(kind==2)p->planes[p->nplanes++]=*row;
}
static void apc_plane(ApcSpace *p,int n,const int ids[APC_PAIR_WIDTH],const double gradient[APC_PAIR_WIDTH],double upper)
{
    ApcPlane row;int kind=apc_plane_row(p->closure_fraction,n,ids,gradient,upper,&row);apc_plane_take(p,kind,&row);
}

static double apc_metric(ApcSpace *p,size_t t,const double *delta,double j[4])
{
    AsmField *f=p->solver->field;size_t c=(size_t)f->face_chart[t];double lo,hi,det;
    AsmField_face(f,t,f->uv,j,&lo,&hi,&det);
    for(int q=0;q<p->count[c];q++){
        double d[4];apc_derivative(p,t,q,d);
        for(int k=0;k<4;k++)j[k]+=delta[p->offset[c]+q]*d[k];
    }
    apc_singular(j,&lo,&hi);
    return fmax(hi-p->upper[t],p->lower[t]-apc_symmetric_min(j,p->rotation+4*t,NULL));
}

/* the arguments apc_metric_plane hands apc_plane (its row's count, ids, coefficients and bound) */
static int apc_metric_plane_args(ApcSpace *p,size_t t,int lower,int ids[APC_PAIR_WIDTH],double row[APC_PAIR_WIDTH],double *bound)
{
    AsmField *f=p->solver->field;size_t c=(size_t)f->face_chart[t];double j[4],gradient[4],v[2],lo,hi;
    apc_metric(p,t,p->delta,j);apc_singular(j,&lo,&hi);
    if(lower){
        const double *r=p->rotation+4*t;apc_symmetric_min(j,r,v);
        double x=r[0]*v[0]+r[1]*v[1],y=r[2]*v[0]+r[3]*v[1];
        gradient[0]=-x*v[0];gradient[1]=-x*v[1];gradient[2]=-y*v[0];gradient[3]=-y*v[1];
    }else{
        double a=j[0]*j[0]+j[2]*j[2],b=j[0]*j[1]+j[2]*j[3],c2=j[1]*j[1]+j[3]*j[3];
        double value=.5*(a+c2)+hypot(.5*(a-c2),b);
        if(fabs(b)>fabs(value-a)){v[0]=b;v[1]=value-a;}else{v[0]=value-c2;v[1]=b;}
        double length=hypot(v[0],v[1]);if(length>0){v[0]/=length;v[1]/=length;}else{v[0]=a>=c2?1:0;v[1]=a>=c2?0:1;}
        double x=(j[0]*v[0]+j[1]*v[1])/hi,y=(j[2]*v[0]+j[3]*v[1])/hi;
        gradient[0]=x*v[0];gradient[1]=x*v[1];gradient[2]=y*v[0];gradient[3]=y*v[1];
    }
    double base[4],det;AsmField_face(f,t,f->uv,base,&lo,&hi,&det);
    double upper=lower?-p->lower[t]:p->upper[t];for(int q=0;q<APC_PAIR_WIDTH;q++)row[q]=0;
    for(int k=0;k<4;k++)upper-=gradient[k]*base[k];
    for(int q=0;q<p->count[c];q++){double d[4];apc_derivative(p,t,q,d);ids[q]=p->offset[c]+q;for(int k=0;k<4;k++)row[q]+=gradient[k]*d[k];}
    *bound=upper;return p->count[c];
}
static void apc_metric_plane(ApcSpace *p,size_t t,int lower)
{
    int ids[APC_PAIR_WIDTH];double row[APC_PAIR_WIDTH],upper=0;
    int n=apc_metric_plane_args(p,t,lower,ids,row,&upper);apc_plane(p,n,ids,row,upper);
}

static double apc_constraints(ApcSpace *p,int planes)
{
    AprSolver *s=p->solver;AsmField *f=s->field;double ratio=0;
    for(int q=0;q<p->n;q++)if(!isfinite(p->delta[q]))return INFINITY;
    for(size_t i=0;i<f->n_seams;i++)if(p->rms_radius[i]>0){
        const AsmFieldSeam *seam=f->seams+i;double rms2=0,gradient[APC_PAIR_WIDTH]={0};int group_ids[APC_PAIR_WIDTH],ng=0;
        for(size_t k=0;k<seam->count;k++){
            size_t at=seam->first+k;const AsmWitness *w=f->witness+at;
            double residual[2][2],bx[2][APC_PAIR_WIDTH],by[2][APC_PAIR_WIDTH],length[2];int ids[2][APC_PAIR_WIDTH],n[2];
            for(int side=0;side<2;side++){
                double base[2];AsmField_residual(w,side,f->uv,base);residual[side][0]=base[0];residual[side][1]=base[1];
                n[side]=apc_witness(p,w,side,ids[side],bx[side],by[side]);
                for(int q=0;q<n[side];q++){residual[side][0]+=bx[side][q]*p->delta[ids[side][q]];residual[side][1]+=by[side][q]*p->delta[ids[side][q]];}
                length[side]=hypot(residual[side][0],residual[side][1]);
                if(p->supported[at]){
                    double excess=length[side]-p->support_radius[at];ratio=fmax(ratio,excess/2e-7);
                    if(planes && excess>2e-7){
                        double ux=residual[side][0]/length[side],uy=residual[side][1]/length[side],row[APC_PAIR_WIDTH];
                        for(int q=0;q<n[side];q++)row[q]=ux*bx[side][q]+uy*by[side][q];
                        apc_plane(p,n[side],ids[side],row,p->support_radius[at]-ux*base[0]-uy*base[1]);
                    }
                }
            }
            int side=length[1]>=length[0]?1:0;double weight=w->weight/s->seam[i].mass;
            rms2+=weight*length[side]*length[side];
            for(int q=0;q<n[side];q++){
                int pos=0;while(pos<ng && group_ids[pos]!=ids[side][q])pos++;if(pos==ng)group_ids[ng++]=ids[side][q];
                gradient[pos]+=weight*(residual[side][0]*bx[side][q]+residual[side][1]*by[side][q]);
            }
        }
        double rms=sqrt(rms2),excess=rms-p->rms_radius[i];ratio=fmax(ratio,excess/2e-7);
        if(planes && excess>2e-7){
            double upper=p->rms_radius[i]-rms;
            for(int q=0;q<ng;q++){gradient[q]/=rms;upper+=gradient[q]*p->delta[group_ids[q]];}
            apc_plane(p,ng,group_ids,gradient,upper);
        }
    }
    if(p->kind==APC_DEFORM || p->kind==APC_RAY || p->kind==APC_AFFINE)for(size_t c=0;c<f->run->n_charts;c++)if(p->count[c]){
        double upper=0,lower=0;
        for(size_t k=0;k<f->run->charts[c].nf;k++){
            size_t t=f->face_offset[c]+k;double j[4],lo,hi;apc_metric(p,t,p->delta,j);apc_singular(j,&lo,&hi);
            double a=hi-p->upper[t],b=p->lower[t]-apc_symmetric_min(j,p->rotation+4*t,NULL);
            upper=fmax(a,upper);lower=fmax(b,lower);
            if(planes && a>1e-9)apc_metric_plane(p,t,0);
            if(planes && b>1e-9)apc_metric_plane(p,t,1);
        }
        ratio=fmax(ratio,fmax(upper,lower)/1e-9);
        if(p->caps){double x=p->delta[p->offset[c]];ratio=fmax(ratio,fmax(-x,x-p->caps[c])/2e-7);}
    }
    return ratio;
}

/* (2026-11-02, vesuvius-c-4c) Feasibility probes: apc_constraints(p,0) <= 1, decided without the full sweep's cost.
 * Every planes-free sweep (the bisection's 48, the checks around it) is only compared with 1, and a maximum is <= 1
 * exactly when no constraint's own ratio exceeds 1. So a probe stops at the first constraint above 1, checking first
 * the one that ended the previous probe, and otherwise evaluates every constraint on cores the other jobs leave idle
 * (VesPool). Each ratio uses apc_constraints' own arithmetic. A chart's max(upper,lower)/1e-9 exceeds 1 exactly when
 * some face's max(a,b,0)/1e-9 does, because rounded division by a positive constant is monotone. So every verdict,
 * and the bisection's result, is the full sweep's bit for bit (VESUVIUS_PROBE_AUDIT=1 or the selftest compares each
 * one with the sweep). On the PHerc1203 core crop, sweeps were 69% of deform-step solve time and the 400k+ face
 * restorations spent half their time in these solves. The cut sweeps, which add planes, run on the same items in
 * apc_cut_sweep below. */
#define APC_PROBE_FACES 2048   /* faces per probe item */
#define APC_PROBE_CHUNK 8      /* items per pool chunk */
#define APC_PROBE_SLOTS 64
#define APC_PROBE_COUNTS 8
#ifdef _WIN32
static void apc_count(volatile long long *c,long long d){_InterlockedExchangeAdd64((volatile __int64 *)c,d);}
static void apc_flag_set(volatile long *f){_InterlockedExchange(f,1);}
#else
static void apc_count(volatile long long *c,long long d){__sync_fetch_and_add(c,d);}
static void apc_flag_set(volatile long *f){__sync_lock_test_and_set(f,1);}
#endif
static volatile long long apc_probe_n[APC_PROBE_COUNTS];   /* probes, last-violator exits, pooled runs, audited, audit mismatches; cut sweeps, cut sweeps audited, cut audit mismatches */
static int apc_probe_audit=-1;              /* -1 = read VESUVIUS_PROBE_AUDIT once */
static int apc_probe_seam(ApcSpace *p,size_t i)
{
    if(!(p->rms_radius[i]>0))return 0;
    AprSolver *s=p->solver;AsmField *f=s->field;const AsmFieldSeam *seam=f->seams+i;double rms2=0;
    for(size_t k=0;k<seam->count;k++){
        size_t at=seam->first+k;const AsmWitness *w=f->witness+at;
        double residual[2][2],bx[2][APC_PAIR_WIDTH],by[2][APC_PAIR_WIDTH],length[2];int ids[2][APC_PAIR_WIDTH],n[2];
        for(int side=0;side<2;side++){
            double base[2];AsmField_residual(w,side,f->uv,base);residual[side][0]=base[0];residual[side][1]=base[1];
            n[side]=apc_witness(p,w,side,ids[side],bx[side],by[side]);
            for(int q=0;q<n[side];q++){residual[side][0]+=bx[side][q]*p->delta[ids[side][q]];residual[side][1]+=by[side][q]*p->delta[ids[side][q]];}
            length[side]=hypot(residual[side][0],residual[side][1]);
            if(p->supported[at]){double excess=length[side]-p->support_radius[at];if(excess/2e-7>1)return 1;}
        }
        int side=length[1]>=length[0]?1:0;double weight=w->weight/s->seam[i].mass;
        rms2+=weight*length[side]*length[side];
    }
    double rms=sqrt(rms2),excess=rms-p->rms_radius[i];
    return excess/2e-7>1;
}
/* item k: a seam (k < seams), a block of APC_PROBE_FACES field faces (k < seams + blocks), else a chart's caps */
static int apc_probe_item(ApcSpace *p,size_t k,size_t seams,size_t blocks)
{
    AsmField *f=p->solver->field;
    if(k<seams)return apc_probe_seam(p,k);
    k-=seams;
    if(k<blocks){
        size_t t0=k*APC_PROBE_FACES,t1=t0+APC_PROBE_FACES<f->nf?t0+APC_PROBE_FACES:f->nf;
        for(size_t t=t0;t<t1;t++){
            if(!p->count[f->face_chart[t]])continue;
            double j[4],lo,hi;apc_metric(p,t,p->delta,j);apc_singular(j,&lo,&hi);
            double a=hi-p->upper[t],b=p->lower[t]-apc_symmetric_min(j,p->rotation+4*t,NULL);
            if(fmax(fmax(a,b),0)/1e-9>1)return 1;
        }
        return 0;
    }
    size_t c=k-blocks;if(!p->count[c])return 0;
    double x=p->delta[p->offset[c]];return fmax(-x,x-p->caps[c])/2e-7>1;
}
typedef struct ApcProbe {ApcSpace *p;size_t seams,blocks;volatile long stop;size_t hit[APC_PROBE_SLOTS];} ApcProbe;
static void apc_probe_run(void *ctx,size_t begin,size_t end,int slot)
{
    ApcProbe *r=(ApcProbe *)ctx;
    for(size_t k=begin;k<end;k++){
        if(r->stop)return;
        if(apc_probe_item(r->p,k,r->seams,r->blocks)){r->hit[slot]=k+1;apc_flag_set(&r->stop);return;}
    }
}
static int apc_feasible_body(ApcSpace *p)
{
    for(int q=0;q<p->n;q++)if(!isfinite(p->delta[q]))return 0;
    AsmField *f=p->solver->field;
    int metric=p->kind==APC_DEFORM || p->kind==APC_RAY || p->kind==APC_AFFINE;
    size_t seams=f->n_seams,blocks=metric?(f->nf+APC_PROBE_FACES-1)/APC_PROBE_FACES:0,caps=metric && p->caps?f->run->n_charts:0;
    size_t items=seams+blocks+caps;
    if(p->probe_last && p->probe_last<=items && apc_probe_item(p,p->probe_last-1,seams,blocks)){apc_count(apc_probe_n+1,1);return 0;}
    ApcProbe r;memset(&r,0,sizeof r);r.p=p;r.seams=seams;r.blocks=blocks;
    int helpers=VesPool_share();if(helpers>APC_PROBE_SLOTS-1)helpers=APC_PROBE_SLOTS-1;
    if(VesPool_run(items,APC_PROBE_CHUNK,apc_probe_run,&r,helpers)>1)apc_count(apc_probe_n+2,1);
    if(!r.stop)return 1;
    for(int k=0;k<APC_PROBE_SLOTS;k++)if(r.hit[k]){p->probe_last=r.hit[k];break;}
    return 0;
}
static double apc_constraints(ApcSpace *p,int planes);
static int apc_feasible(ApcSpace *p)
{
    if(apc_probe_audit<0){const char *e=getenv("VESUVIUS_PROBE_AUDIT");apc_probe_audit=e && *e && *e!='0';}
    apc_count(apc_probe_n,1);int feasible=apc_feasible_body(p);
    if(apc_probe_audit){
        int sweep=apc_constraints(p,0)<=1;apc_count(apc_probe_n+3,1);
        if(sweep!=feasible){apc_count(apc_probe_n+4,1);fprintf(stderr,"[assemble qp] PROBE MISMATCH: probe %d, sweep %d (kind %d)\n",feasible,sweep,p->kind);}
        return sweep;
    }
    return feasible;
}
void AsmRepair_probe_counts(long long out[APC_PROBE_COUNTS]){for(int k=0;k<APC_PROBE_COUNTS;k++)out[k]=apc_probe_n[k];}

/* (2026-11-02, vesuvius-c-4c) The cut sweep, apc_constraints(p,1), on the probe items and idle VesPool cores. Each item
 * computes its terms with apc_constraints' arithmetic and records every apc_plane call it would make (the row, or that
 * the call only grew the array) in its slot's buffer. The records are then replayed in item order, which is the serial
 * order (field faces are laid out chart by chart), with the serial array growth. The ratio is a maximum, so the order
 * it is taken in does not matter. Per-block metric terms max(0,a,b)/1e-9 give the per-chart maximum exactly (rounded
 * division by a positive constant is monotone). Rows, their order and the ratio therefore equal the serial sweep's.
 * VESUVIUS_PROBE_AUDIT=1 and the selftests compare both, row by row. If a buffer cannot grow, the serial sweep runs. */
typedef struct ApcCutEntry {size_t item;int kind;ApcPlane row;} ApcCutEntry;
typedef struct ApcCutSlot {ApcCutEntry *e;size_t n,cap;double ratio;int failed;} ApcCutSlot;
typedef struct ApcCutRun {ApcSpace *p;size_t seams,blocks;int *chunk_slot;size_t *chunk_begin,*chunk_end;ApcCutSlot slot[APC_PROBE_SLOTS];} ApcCutRun;
static void apc_cut_note(ApcCutSlot *s,size_t item,int kind,const ApcPlane *row)
{
    if(!kind || s->failed)return;
    if(s->n==s->cap){
        size_t cap=s->cap?2*s->cap:1024;ApcCutEntry *e=(ApcCutEntry *)realloc(s->e,cap*sizeof *e);
        if(!e){s->failed=1;return;}
        s->e=e;s->cap=cap;
    }
    ApcCutEntry *x=s->e+s->n++;x->item=item;x->kind=kind;if(kind==2)x->row=*row;
}
static void apc_cut_seam(ApcSpace *p,size_t i,ApcCutSlot *out)
{
    if(!(p->rms_radius[i]>0))return;
    AprSolver *s=p->solver;AsmField *f=s->field;double ratio=out->ratio;ApcPlane made;
    const AsmFieldSeam *seam=f->seams+i;double rms2=0,gradient[APC_PAIR_WIDTH]={0};int group_ids[APC_PAIR_WIDTH],ng=0;
    for(size_t k=0;k<seam->count;k++){
        size_t at=seam->first+k;const AsmWitness *w=f->witness+at;
        double residual[2][2],bx[2][APC_PAIR_WIDTH],by[2][APC_PAIR_WIDTH],length[2];int ids[2][APC_PAIR_WIDTH],n[2];
        for(int side=0;side<2;side++){
            double base[2];AsmField_residual(w,side,f->uv,base);residual[side][0]=base[0];residual[side][1]=base[1];
            n[side]=apc_witness(p,w,side,ids[side],bx[side],by[side]);
            for(int q=0;q<n[side];q++){residual[side][0]+=bx[side][q]*p->delta[ids[side][q]];residual[side][1]+=by[side][q]*p->delta[ids[side][q]];}
            length[side]=hypot(residual[side][0],residual[side][1]);
            if(p->supported[at]){
                double excess=length[side]-p->support_radius[at];ratio=fmax(ratio,excess/2e-7);
                if(excess>2e-7){
                    double ux=residual[side][0]/length[side],uy=residual[side][1]/length[side],row[APC_PAIR_WIDTH];
                    for(int q=0;q<n[side];q++)row[q]=ux*bx[side][q]+uy*by[side][q];
                    int kind=apc_plane_row(p->closure_fraction,n[side],ids[side],row,p->support_radius[at]-ux*base[0]-uy*base[1],&made);
                    apc_cut_note(out,i,kind,&made);
                }
            }
        }
        int side=length[1]>=length[0]?1:0;double weight=w->weight/s->seam[i].mass;
        rms2+=weight*length[side]*length[side];
        for(int q=0;q<n[side];q++){
            int pos=0;while(pos<ng && group_ids[pos]!=ids[side][q])pos++;if(pos==ng)group_ids[ng++]=ids[side][q];
            gradient[pos]+=weight*(residual[side][0]*bx[side][q]+residual[side][1]*by[side][q]);
        }
    }
    double rms=sqrt(rms2),excess=rms-p->rms_radius[i];ratio=fmax(ratio,excess/2e-7);
    if(excess>2e-7){
        double upper=p->rms_radius[i]-rms;
        for(int q=0;q<ng;q++){gradient[q]/=rms;upper+=gradient[q]*p->delta[group_ids[q]];}
        int kind=apc_plane_row(p->closure_fraction,ng,group_ids,gradient,upper,&made);apc_cut_note(out,i,kind,&made);
    }
    out->ratio=ratio;
}
static void apc_cut_item(ApcSpace *p,size_t k,size_t seams,size_t blocks,ApcCutSlot *out)
{
    AsmField *f=p->solver->field;size_t item=k;
    if(k<seams){apc_cut_seam(p,k,out);return;}
    k-=seams;
    if(k<blocks){
        size_t t0=k*APC_PROBE_FACES,t1=t0+APC_PROBE_FACES<f->nf?t0+APC_PROBE_FACES:f->nf;double m=0;ApcPlane made;
        for(size_t t=t0;t<t1;t++){
            if(!p->count[f->face_chart[t]])continue;
            double j[4],lo,hi;apc_metric(p,t,p->delta,j);apc_singular(j,&lo,&hi);
            double a=hi-p->upper[t],b=p->lower[t]-apc_symmetric_min(j,p->rotation+4*t,NULL);
            m=fmax(a,m);m=fmax(b,m);
            for(int lower=0;lower<2;lower++)if(lower?b>1e-9:a>1e-9){
                int ids[APC_PAIR_WIDTH];double row[APC_PAIR_WIDTH],bound=0;
                int n=apc_metric_plane_args(p,t,lower,ids,row,&bound);
                int kind=apc_plane_row(p->closure_fraction,n,ids,row,bound,&made);apc_cut_note(out,item,kind,&made);
            }
        }
        out->ratio=fmax(out->ratio,m/1e-9);
        return;
    }
    size_t c=k-blocks;if(!p->count[c])return;
    double x=p->delta[p->offset[c]];out->ratio=fmax(out->ratio,fmax(-x,x-p->caps[c])/2e-7);
}
static void apc_cut_run(void *ctx,size_t begin,size_t end,int slot)
{
    ApcCutRun *r=(ApcCutRun *)ctx;ApcCutSlot *s=r->slot+slot;size_t chunk=begin/APC_PROBE_CHUNK;
    r->chunk_slot[chunk]=slot;r->chunk_begin[chunk]=s->n;
    for(size_t k=begin;k<end;k++)apc_cut_item(r->p,k,r->seams,r->blocks,s);
    r->chunk_end[chunk]=s->n;
}
static double apc_cut_sweep(ApcSpace *p)
{
    for(int q=0;q<p->n;q++)if(!isfinite(p->delta[q]))return INFINITY;
    AsmField *f=p->solver->field;
    int metric=p->kind==APC_DEFORM || p->kind==APC_RAY || p->kind==APC_AFFINE;
    size_t seams=f->n_seams,blocks=metric?(f->nf+APC_PROBE_FACES-1)/APC_PROBE_FACES:0,caps=metric && p->caps?f->run->n_charts:0;
    size_t items=seams+blocks+caps,chunks=(items+APC_PROBE_CHUNK-1)/APC_PROBE_CHUNK;
    if(!items)return 0;
    ApcCutRun *r=(ApcCutRun *)calloc(1,sizeof *r);
    int *chunk_slot=(int *)malloc(chunks*sizeof *chunk_slot);
    size_t *chunk_begin=(size_t *)malloc(chunks*sizeof *chunk_begin),*chunk_end=(size_t *)malloc(chunks*sizeof *chunk_end);
    double ratio=0;int failed=!r || !chunk_slot || !chunk_begin || !chunk_end;
    if(!failed){
        for(size_t k=0;k<chunks;k++)chunk_slot[k]=-1;
        r->p=p;r->seams=seams;r->blocks=blocks;r->chunk_slot=chunk_slot;r->chunk_begin=chunk_begin;r->chunk_end=chunk_end;
        int helpers=VesPool_share();if(helpers>APC_PROBE_SLOTS-1)helpers=APC_PROBE_SLOTS-1;
        VesPool_run(items,APC_PROBE_CHUNK,apc_cut_run,r,helpers);
        for(int k=0;k<APC_PROBE_SLOTS;k++)failed|=r->slot[k].failed;
    }
    if(!failed){
        for(size_t k=0;k<chunks;k++)if(chunk_slot[k]>=0){
            const ApcCutSlot *s=r->slot+chunk_slot[k];
            for(size_t e=chunk_begin[k];e<chunk_end[k];e++)apc_plane_take(p,s->e[e].kind,&s->e[e].row);
        }
        for(int k=0;k<APC_PROBE_SLOTS;k++)ratio=fmax(ratio,r->slot[k].ratio);
    }
    if(r)for(int k=0;k<APC_PROBE_SLOTS;k++)free(r->slot[k].e);
    free(r);free(chunk_slot);free(chunk_begin);free(chunk_end);
    return failed?apc_constraints(p,1):ratio;
}
static int apc_plane_same(const ApcPlane *a,const ApcPlane *b)
{
    if(a->count!=b->count || memcmp(&a->rhs,&b->rhs,sizeof a->rhs))return 0;
    for(int k=0;k<a->count;k++)if(a->ids[k]!=b->ids[k] || memcmp(a->values+k,b->values+k,sizeof *a->values))return 0;
    return 1;
}
/* the cut sweep apc_solve_space runs: apc_cut_sweep, compared with apc_constraints(p,1) under the audit */
static double apc_cuts(ApcSpace *p)
{
    if(apc_probe_audit<0){const char *e=getenv("VESUVIUS_PROBE_AUDIT");apc_probe_audit=e && *e && *e!='0';}
    apc_count(apc_probe_n+5,1);
    if(!apc_probe_audit)return apc_cut_sweep(p);
    size_t n0=p->nplanes;double serial=apc_constraints(p,1);size_t n1=p->nplanes;
    ApcPlane *rows=n1>n0?(ApcPlane *)malloc((n1-n0)*sizeof *rows):NULL;
    if(n1>n0 && !rows)return serial;
    if(rows)memcpy(rows,p->planes+n0,(n1-n0)*sizeof *rows);
    p->nplanes=n0;double pooled=apc_cut_sweep(p);size_t n2=p->nplanes;
    int same=n2==n1 && !memcmp(&serial,&pooled,sizeof serial);
    for(size_t k=0;same && k<n1-n0;k++)same=apc_plane_same(rows+k,p->planes+n0+k);
    apc_count(apc_probe_n+6,1);
    if(!same){
        apc_count(apc_probe_n+7,1);fprintf(stderr,"[assemble qp] CUT SWEEP MISMATCH: %zu vs %zu rows, ratio %.17g vs %.17g (kind %d)\n",n1-n0,n2-n0,serial,pooled,p->kind);
        /* the audited run keeps the serial sweep's rows, so it follows the serial engine */
        p->nplanes=n0;for(size_t k=0;k<n1-n0;k++)apc_plane_take(p,2,rows+k);
        free(rows);return serial;
    }
    free(rows);
    return pooled;
}

static double apc_model(const ApcSpace *p)
{
    double result=0;for(int q=0;q<p->n;q++)result-=p->target[q]*p->delta[q];
    for(int k=0;k<p->nt;k++)result+=(p->rows[k]==p->cols[k]?.5:1)*p->values[k]*p->delta[p->rows[k]]*p->delta[p->cols[k]];
    return result;
}

static void apc_ray_caps(ApcSpace *p)
{
    AsmField *f=p->solver->field;p->caps=ARENA_CALLOC(p->arena,f->run->n_charts,sizeof(double));
    for(size_t c=0;c<f->run->n_charts;c++)if(p->count[c]){
        int id=p->offset[c];double cap=1;
        for(size_t k=0;k<f->run->charts[c].nf;k++){
            size_t t=f->face_offset[c]+k;double j[4];p->delta[id]=cap;
            if(apc_metric(p,t,p->delta,j)<=0)continue;
            double lo=0,hi=cap;
            for(int b=0;b<36;b++){double mid=.5*(lo+hi);p->delta[id]=mid;if(apc_metric(p,t,p->delta,j)<=0)lo=mid;else hi=mid;}
            cap=.995*lo;
        }
        p->delta[id]=0;p->caps[c]=cap;
        double a[APC_PAIR_WIDTH]={1};int ids[APC_PAIR_WIDTH]={id};apc_plane(p,1,ids,a,cap);a[0]=-1;apc_plane(p,1,ids,a,0);
    }
}

static int apc_project(ApcSpace *p)
{
    if(!p->nplanes && !p->closure_fraction)return AsmContinuity_project_step(p->arena,p->n,p->nt,p->rows,p->cols,p->values,p->target,p->delta,NULL,0);
    if(p->nplanes>INT_MAX/APC_PAIR_WIDTH)return 0;
    /* Sized to this projection's rows (plus slack), not the 64 MB default chunk: every
     * worker thread projects many times per correction, and on 2026-10-05 two runs died
     * at this allocation when the shared machine's commit ran out. */
    size_t max=APC_PAIR_WIDTH*p->nplanes;
    Arena_T arena=Arena_new_sized(max*(2*sizeof(int)+sizeof(double))+p->nplanes*sizeof(double)+4096);
    int *rows=ARENA_ALLOC(arena,max*sizeof(int)),*cols=ARENA_ALLOC(arena,max*sizeof(int)),n=0;
    double *values=ARENA_ALLOC(arena,max*sizeof(double)),*upper=ARENA_ALLOC(arena,p->nplanes*sizeof(double));
    for(size_t r=0;r<p->nplanes;r++){
        const ApcPlane *row=p->planes+r;upper[r]=-row->rhs;
        for(int k=0;k<row->count;k++){rows[n]=(int)r;cols[n]=row->ids[k];values[n++]=-row->values[k];}
    }
    /* A few coefficients per moving chart under many planes: the exact dense
     * dual active set (DenseQp); OSQP when the step is wider or the dense
     * solve does not apply (E17, 2026-10-05: one PHerc1203 cand1 deformation
     * step carried 14 unknowns and 55,685 planes -- 8.9 s in nine OSQP
     * projections, 82 of the 113 s its run's first 163 deformation steps took). */
    int ok=-1;
    if(p->n<=ASM_REPAIR_DENSE_QP_MAX_N){
        Arena_T dense=Arena_new_sized(DenseQp_bytes(p->n,(int)p->nplanes,n));
        ok=DenseQp_solve(dense,p->n,p->nt,p->rows,p->cols,p->values,p->target,(int)p->nplanes,n,rows,cols,values,upper,p->delta);
        Arena_dispose(&dense);
    }
    if(ok<0)ok=ConvexQp_solve(p->n,p->nt,p->rows,p->cols,p->values,p->target,(int)p->nplanes,n,rows,cols,values,upper,p->delta);
    Arena_dispose(&arena);return ok;
}

/* (2026-11-02) one constraint solve's time: projections (apc_project), cut sweeps (apc_constraints(p,1)), probes */
typedef struct ApcTiming {double project,cut,probe,bisect_lo;int cuts,bisected,probes;} ApcTiming;
/* (2026-11-03) bisections whose feasible scale did not end feasible: always 0 unless the solve is broken */
static volatile long long apc_bisect_broken=0;
long long AsmRepair_bisect_broken(void){return apc_bisect_broken;}
#define APC_SLOW_QP_SEC 0.25   /* a solve this long prints its split for every kind ([assemble qp slow]) */
static int apc_solve_space_body(ApcSpace *p,ApcTiming *tm);
static int apc_solve_space(ApcSpace *p)
{
    double started=ves_clock_sec();ApcTiming tm;memset(&tm,0,sizeof tm);
    int ok=apc_solve_space_body(p,&tm);double total=ves_clock_sec()-started;
    if(p->kind==APC_DEFORM)fprintf(stderr,"[assemble qp] deform: %d unknowns, %zu planes, %d cuts, %s; %.3f s: projections %.3f s, constraint sweeps %.3f s -> %s\n",
        p->n,p->nplanes,tm.cuts,tm.bisected?"bisected":"not bisected",total,tm.project,tm.cut+tm.probe,ok?"ok":"refused");
    if(total>=APC_SLOW_QP_SEC)fprintf(stderr,"[assemble qp slow] kind %d%s: %d unknowns, %zu planes, %zu faces, %d cuts, %s, %d probes; %.3f s: "
        "projections %.3f s, cut sweeps %.3f s, probes %.3f s -> %s\n",p->kind,p->closure_fraction>0?" closure":"",p->n,p->nplanes,
        p->solver->field->nf,tm.cuts,tm.bisected?"bisected":"not bisected",tm.probes,total,tm.project,tm.cut,tm.probe,ok?"ok":"refused");
    return ok;
}
static int apc_solve_space_body(ApcSpace *p,ApcTiming *tm)
{
    double t=0;
    if(p->kind==APC_RAY)apc_ray_caps(p);
    t=ves_clock_sec();int first=apc_project(p);tm->project+=ves_clock_sec()-t;
    if(!first)return 0;
    for(int cut=0;cut<16;cut++){
        size_t before=p->nplanes;t=ves_clock_sec();double violation=apc_cuts(p);tm->cut+=ves_clock_sec()-t;
        if(violation<=1)break;
        if(before==p->nplanes)break;
        /* The same objective with more planes: start from the last projection. */
        t=ves_clock_sec();ConvexQp_warm_start(p->delta,p->n);int projected=apc_project(p);ConvexQp_warm_start(NULL,0);tm->project+=ves_clock_sec()-t;
        tm->cuts++;
        if(!projected)break;
    }
    /* A closure cone need not contain zero. Scaling toward zero would undo
     * its purpose, and energy descent is not a closure certificate. Retain
     * only a finite proposal; the caller measures actual seam progress and
     * all original geometry before accepting it. */
    if(p->closure_fraction>0)return isfinite(apc_model(p));
    /* (2026-11-02) planes-free sweeps are compared with 1 only: apc_feasible decides that exactly, faster */
    t=ves_clock_sec();int feasible=apc_feasible(p);tm->probe+=ves_clock_sec()-t;tm->probes++;
    if(!feasible){
        double *raw=ARENA_ALLOC(p->arena,p->n*sizeof(double));memcpy(raw,p->delta,p->n*sizeof(double));
        p->unscaled=raw;tm->bisected=1;
        for(int q=0;q<p->n;q++)if(!isfinite(raw[q]))return 0;
        double lo=0,hi=1;
        t=ves_clock_sec();
        for(int k=0;k<48;k++){
            double mid=.5*(lo+hi);for(int q=0;q<p->n;q++)p->delta[q]=mid*raw[q];
            if(apc_feasible(p))lo=mid;else hi=mid;
        }
        tm->probe+=ves_clock_sec()-t;tm->probes+=48;
        /* the largest feasible scale (restored 2026-11-03: d9eb53d dropped this line, so the step stayed at the last
         * scale tried -- infeasible whenever the last probe failed -- and the final check refused a step p12 takes) */
        for(int q=0;q<p->n;q++)p->delta[q]=lo*raw[q];
        tm->bisect_lo=lo;
    }
    t=ves_clock_sec();int final=apc_feasible(p);tm->probe+=ves_clock_sec()-t;tm->probes++;
    /* invariant: a bisection that found a feasible scale ends feasible (counted; the selftests require none broken) */
    if(tm->bisected && tm->bisect_lo>0 && !final)apc_count(&apc_bisect_broken,1);
    return final && isfinite(apc_model(p)) && apc_model(p)<0;
}

static void apc_field(ApcSpace *p,double *direction)
{
    AsmField *f=p->solver->field;memset(direction,0,2*f->nv*sizeof(double));
    for(size_t c=0;c<f->run->n_charts;c++)if(p->count[c])for(size_t k=0;k<f->run->charts[c].nv;k++){
        size_t v=f->vertex_offset[c]+k;
        for(int q=0;q<p->count[c];q++){double *b=apc_basis(p,v,q);for(int d=0;d<2;d++)direction[2*v+d]+=b[d]*p->delta[p->offset[c]+q];}
    }
}

static double apr_direction_model(AprSolver *s,const double *direction,double *work)
{
    apr_matrix(s,direction,work);return .5*apr_dot(direction,work,2*s->field->nv)+apr_dot(direction,s->gradient,2*s->field->nv);
}

static int apr_constrained_body(AprSolver *s,int kind);
static int apr_constrained(AprSolver *s,int kind){double started=ves_clock_sec();int r=apr_constrained_body(s,kind);apr_prof(s,kind==APC_POSE?APR_PROF_POSE_QP:kind==APC_DEFORM?APR_PROF_DEFORM_QP:APR_PROF_OTHER_QP,started);return r;}
static int apr_constrained_body(AprSolver *s,int kind)
{
    if(apr_expired(&s->opts))return 0;
    Arena_T arena=Arena_new();ApcSpace p;int ok=0;AsmField *f=s->field;
    double step=ves_clock_sec();int built=apc_space(&p,s,arena,kind,NULL);apr_prof(s,APR_PROF_QP_SPACE,step);if(!built)goto done;
    step=ves_clock_sec();built=apc_normal(&p);apr_prof(s,APR_PROF_QP_NORMAL,step);if(!built)goto done;
    step=ves_clock_sec();built=apc_solve_space(&p);apr_prof(s,APR_PROF_QP_SOLVE,step);if(!built)goto done;
    apc_field(&p,s->direction);
    if(kind==APC_DEFORM || kind==APC_AFFINE){
        if(kind==APC_DEFORM && !s->closure_fraction){
        /* As in metric_ray_reallocation: keep the common ray unless a
         * coupled chart allocation gives a lower value of the SAME model. */
        double *common=ARENA_ALLOC(arena,2*f->nv*sizeof(double));memcpy(common,s->direction,2*f->nv*sizeof(double));
        double *raw=common;
        if(p.unscaled){
            raw=ARENA_ALLOC(arena,2*f->nv*sizeof(double));double *saved=p.delta;p.delta=p.unscaled;apc_field(&p,raw);p.delta=saved;
        }
        double *work=ARENA_ALLOC(arena,2*f->nv*sizeof(double));double before=apr_direction_model(s,common,work);
        double ray_started=ves_clock_sec();Arena_T ray_arena=Arena_new();ApcSpace ray;
        if(apc_space(&ray,s,ray_arena,APC_RAY,raw) && apc_normal(&ray) && apc_solve_space(&ray)){
            apc_field(&ray,s->direction);double after=apr_direction_model(s,s->direction,work);
            if(!isfinite(after) || after>=before)memcpy(s->direction,common,2*f->nv*sizeof(double));
        }
        Arena_dispose(&ray_arena);apr_prof(s,APR_PROF_RAY,ray_started);
        }
        s->rigid=0;
    }else{
        double cap=1;
        for(size_t c=0;c<f->run->n_charts;c++)if(p.count[c]){
            const double *x=p.delta+p.offset[c];double length=hypot(x[0],x[1]);
            if(kind==APC_CONTACT_POSE)length=hypot(length,x[2]);
            if(apc_contact_kind(kind) && length>2)cap=fmin(cap,2/length);
            if(apc_rotating_kind(kind)){double angle=fabs(x[2])/p.pose_scale[c];if(angle>1.5707963267948966)cap=fmin(cap,1.5707963267948966/angle);}
        }
        memset(s->rigid_motion,0,5*f->run->n_charts*sizeof(double));s->rigid=1;
        for(size_t c=0;c<f->run->n_charts;c++)if(p.count[c]){
            const double *x=p.delta+p.offset[c];double *m=s->rigid_motion+5*c;
            m[0]=p.center[2*c];m[1]=p.center[2*c+1];m[2]=cap*x[0];m[3]=cap*x[1];m[4]=apc_rotating_kind(kind)?cap*x[2]/p.pose_scale[c]:0;
        }
        apr_trial(s,1);for(size_t v=0;v<2*f->nv;v++)s->direction[v]=s->trial[v]-f->uv[v];
    }
    s->stats->constrained_steps++;ok=1;
done:
    Arena_dispose(&arena);return ok;
}
