/* Physical derivative energies for the supplied Q1 domain. No support is
 * inferred here: only already shared edges in the same chart are coupled. */
typedef struct {
    int *row,*col;
    double *value,*diag;
    size_t count,capacity;
    double *rhs;
    size_t stride;
    int energy_only;
    double energy;
} QfPenalty;

typedef struct {
    size_t cell;
    double coefficient[2][4],target[2][3],weight;
} QfMetricTarget;

static int qf_penalty_row(QuadField_T f,QfPenalty *out,const int32_t *node,
                          const double *coefficient,int count,double weight,const double *target)
{
    int32_t master[256]={0};
    double w[256]={0};
    int n=0;
    size_t add=0;
    if (!(weight>0) || !isfinite(weight)) return -1;
    if (out->energy_only) {
        for (int k=0;k<3;k++) {
            double value=target ? -target[k] : 0;
            for (int i=1;i<count;i++) value+=coefficient[i]*
                (f->value[3*(size_t)node[i]+k]-f->value[3*(size_t)node[0]+k]);
            out->energy+=weight*value*value;
        }
        return isfinite(out->energy) ? 0 : -1;
    }
    for (int i=0;i<count;i++) {
        const QfBasis *basis=&f->node[node[i]].basis;
        for (int j=0;j<basis->n;j++) {
            int at=0;
            double value=coefficient[i]*basis->w[j];
            if (value==0) continue;
            while (at<n && master[at]!=basis->id[j]) at++;
            if (at==256) return -1;
            if (at==n) master[n++]=basis->id[j];
            w[at]+=value;
        }
    }
    if (!n) return 0;
    /* Constant XYZ fields are exactly in the null space, also after hanging
     * node elimination. This guards translated, distant source coordinates. */
    w[0]=0;
    for (int i=1;i<n;i++) w[0]-=w[i];
    add=(size_t)n*(size_t)(n+1)/2;
    if (out->count>(size_t)INT_MAX-add) return -1;
    if (!out->row) { out->count+=add; return 0; }
    if (out->count>out->capacity || add>out->capacity-out->count) return -1;
    if (target && out->rhs) for (int i=0;i<n;i++) for (int k=0;k<3;k++)
        out->rhs[(size_t)k*out->stride+(size_t)master[i]]+=weight*w[i]*target[k];
    for (int i=0;i<n;i++) for (int j=0;j<=i;j++) {
        int a=master[i],b=master[j];
        double value=weight*w[i]*w[j];
        if (!isfinite(value)) return -1;
        out->row[out->count]=a>b ? a : b;
        out->col[out->count]=a>b ? b : a;
        out->value[out->count++]=value;
        if (a==b) out->diag[a]+=value;
    }
    return 0;
}

static void qf_gradient(const QfCell *cell,double step,double u,double v,
                          double du[4],double dv[4])
{
    double h=step*cell->key.size;
    double x=(u/step-cell->key.x)/cell->key.size;
    double y=(v/step-cell->key.y)/cell->key.size;
    du[0]=-(1-y)/h;du[1]=(1-y)/h;du[2]=y/h;du[3]=-y/h;
    dv[0]=-(1-x)/h;dv[1]=-x/h;dv[2]=x/h;dv[3]=(1-x)/h;
}

static int qf_regularization(QuadField_T f,const QuadFieldRegularization *options,QfPenalty *out)
{
    /* Two-point Gauss quadrature exactly integrates squared Q1 derivatives
     * and squared linear derivative jumps on each edge-overlap segment. */
    static const double gauss[2]={0.21132486540518711775,0.78867513459481288225};
    if (options->membrane==0 && options->bending==0) return 0;
    for (size_t c=0;c<f->nc;c++) {
        const QfCell *cell=f->cell+c;
        double h=f->step*cell->key.size;
        if (options->membrane>0) for (int y=0;y<2;y++) for (int x=0;x<2;x++) {
            double du[4]={0},dv[4]={0};
            double u=(cell->key.x+gauss[x]*cell->key.size)*f->step;
            double v=(cell->key.y+gauss[y]*cell->key.size)*f->step;
            double weight=options->membrane*h*h*.25;
            qf_gradient(cell,f->step,u,v,du,dv);
            if (qf_penalty_row(f,out,cell->node,du,4,weight,NULL)!=0 ||
                qf_penalty_row(f,out,cell->node,dv,4,weight,NULL)!=0) return -1;
        }
        if (options->bending>0) {
            double mixed[4]={1/(h*h),-1/(h*h),1/(h*h),-1/(h*h)};
            if (qf_penalty_row(f,out,cell->node,mixed,4,2*options->bending*h*h,NULL)!=0) return -1;
        }
    }
    if (options->bending==0) return 0;
    for (size_t i=0;i<4*f->nc;i++) {
        const QfEdge *a=f->edges+i;
        for (size_t j=i+1;j<4*f->nc;j++) {
            const QfEdge *b=f->edges+j;
            int32_t lo=0,hi=0;
            if (a->chart!=b->chart || a->axis!=b->axis || a->line!=b->line || b->start>=a->end) break;
            lo=a->start>b->start ? a->start : b->start;
            hi=a->end<b->end ? a->end : b->end;
            if (lo>=hi || a->cell==b->cell) continue;
            for (int q=0;q<2;q++) {
                const QfCell *ca=f->cell+a->cell,*cb=f->cell+b->cell;
                int32_t nodes[8]={0};
                double weights[8]={0},au[4]={0},av[4]={0},bu[4]={0},bv[4]={0};
                double along=(lo+gauss[q]*(hi-lo))*f->step,normal=a->line*f->step;
                double u=a->axis==0 ? along : normal,v=a->axis==0 ? normal : along;
                double dual_width=.5*f->step*(ca->key.size+cb->key.size);
                double weight=options->bending*(hi-lo)*f->step/(2*dual_width);
                qf_gradient(ca,f->step,u,v,au,av);qf_gradient(cb,f->step,u,v,bu,bv);
                for (int k=0;k<4;k++) {
                    nodes[k]=ca->node[k];nodes[k+4]=cb->node[k];
                    weights[k]=a->axis==0 ? av[k] : au[k];
                    weights[k+4]=-(a->axis==0 ? bv[k] : bu[k]);
                }
                if (qf_penalty_row(f,out,nodes,weights,8,weight,NULL)!=0) return -1;
            }
        }
    }
    return 0;
}

static int qf_metric_rows(QuadField_T f,const QfMetricTarget *targets,size_t count,QfPenalty *out)
{
    for (size_t i=0;i<count;i++) for (int k=0;k<2;k++) {
        const QfMetricTarget *t=targets+i;
        if (qf_penalty_row(f,out,f->cell[t->cell].node,t->coefficient[k],4,t->weight,t->target[k])!=0)
            return -1;
    }
    return 0;
}
