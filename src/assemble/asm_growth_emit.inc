/* Adaptive growth emission over the recorded fine surface. Coarsening must
 * retain the existing growth metric/fit budgets. A refused coarse cell is
 * refined, never erased. Neighbouring levels share every hanging edge vertex.
 * Source/held coordinates and the recorded evidence are read-only. */
typedef struct AlfGrowthCell {
    size_t node[17], nv, nf;
    float xyz[51];
    double uv[34];
    int32_t face[48];
} AlfGrowthCell;

static unsigned alf_growth_level(const AgGeo *geo,const AgLayer *level,long i,long j)
{
    if(i<0 || j<0 || (size_t)i+1>=geo->W || (size_t)j+1>=geo->H)return 0;
    return ag_u8(level,ag_at(geo,(size_t)i,(size_t)j));
}

static int alf_growth_edge_vertex(const AgGeo *geo,const AgLayer *level,size_t i,size_t j,size_t step,int edge,size_t t)
{
    long x[2],y[2];size_t coordinate;
    if(edge==0){x[0]=(long)(i+t-1);x[1]=(long)(i+t);y[0]=y[1]=(long)j-1;coordinate=i+t;}
    else if(edge==1){x[0]=x[1]=(long)(i+step);y[0]=(long)(j+t-1);y[1]=(long)(j+t);coordinate=j+t;}
    else if(edge==2){x[0]=(long)(i+step-t);x[1]=x[0]-1;y[0]=y[1]=(long)(j+step);coordinate=i+step-t;}
    else {x[0]=x[1]=(long)i-1;y[0]=(long)(j+step-t);y[1]=y[0]-1;coordinate=j+step-t;}
    for(int side=0;side<2;side++){
        unsigned s=alf_growth_level(geo,level,x[side],y[side]);
        if(s && coordinate%s==0)return 1;
    }
    return 0;
}

static int alf_growth_cell(const ApgGrown *g,const AgGeo *geo,const AgLayer *at,const AgLayer *level,
                           size_t i,size_t j,size_t step,AlfGrowthCell *cell)
{
    memset(cell,0,sizeof *cell);
    for(int edge=0;edge<4;edge++)for(size_t t=0;t<step;t++){
        if(t && !alf_growth_edge_vertex(geo,level,i,j,step,edge,t))continue;
        size_t x=i,y=j;
        if(edge==0)x+=t;
        else if(edge==1){x+=step;y+=t;}
        else if(edge==2){x+=step-t;y+=step;}
        else y+=step-t;
        cell->node[cell->nv++]=ag_at(geo,x,y);
    }
    if(cell->nv==4){
        const int32_t faces[6]={0,1,2,0,2,3};memcpy(cell->face,faces,sizeof faces);cell->nf=2;
    }else{
        size_t boundary=cell->nv;
        if(step<2 || boundary>16)return -1;
        cell->node[cell->nv++]=ag_at(geo,i+step/2,j+step/2);
        for(size_t k=0;k<boundary;k++){
            cell->face[3*k]=(int32_t)boundary;cell->face[3*k+1]=(int32_t)k;
            cell->face[3*k+2]=(int32_t)((k+1)%boundary);
        }
        cell->nf=boundary;
    }
    for(size_t v=0;v<cell->nv;v++){
        int32_t e=ag_i32(at,cell->node[v]);if(e<0 || (size_t)e>=g->n)return -1;
        memcpy(cell->xyz+3*v,g->xyz+3*(size_t)e,3*sizeof(float));
        cell->uv[2*v]=(double)(ag_ci(geo,cell->node[v])-i)*g->h;
        cell->uv[2*v+1]=(double)(ag_cj(geo,cell->node[v])-j)*g->h;
    }
    return 0;
}

static int alf_growth_cell_fits(const ApgGrown *g,const AgGeo *geo,const AgLayer *at,
                                size_t i,size_t j,size_t step,const AlfGrowthCell *cell)
{
    AsmChart chart={0};AsmMetricFace metric[16];AsmMetricStats measured;
    chart.nv=cell->nv;chart.nf=cell->nf;chart.xyz=(float *)cell->xyz;chart.faces=(int32_t *)cell->face;
    if(AsmMetric_prepare(&chart,metric))return 0;
    AsmMetric_measure_encoded_uv64(&chart,metric,cell->uv,&measured);
    if(measured.invalid || !AsmMetric_in_band(measured.minimum,measured.maximum,1.0/ASM_GROW_STRETCH,ASM_GROW_STRETCH))return 0;
    /* The coarse triangle at every retained fine grid point must still lie
     * within the same positional fit budget used to accept that growth. */
    for(size_t b=0;b<=step;b++)for(size_t a=0;a<=step;a++){
        int32_t e=ag_i32(at,ag_at(geo,i+a,j+b));if(e<0 || (size_t)e>=g->n)return 0;
        double x=(double)a*g->h,y=(double)b*g->h;int found=0;
        for(size_t t=0;t<cell->nf && !found;t++){
            const int32_t *f=cell->face+3*t;
            const double *p=cell->uv+2*(size_t)f[0],*q=cell->uv+2*(size_t)f[1],*r=cell->uv+2*(size_t)f[2];
            double det=(q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0]);
            double l1=((x-p[0])*(r[1]-p[1])-(y-p[1])*(r[0]-p[0]))/det;
            double l2=((q[0]-p[0])*(y-p[1])-(q[1]-p[1])*(x-p[0]))/det,l0=1-l1-l2;
            if(l0 < -64*DBL_EPSILON || l1 < -64*DBL_EPSILON || l2 < -64*DBL_EPSILON)continue;
            double d2=0;
            for(int d=0;d<3;d++){
                double v=l0*cell->xyz[3*(size_t)f[0]+d]+l1*cell->xyz[3*(size_t)f[1]+d]+l2*cell->xyz[3*(size_t)f[2]+d];
                double delta=v-g->xyz[3*(size_t)e+d];d2+=delta*delta;
            }
            if(d2>ASM_GROW_FIT_TOL*ASM_GROW_FIT_TOL)return 0;
            found=1;
        }
        if(!found)return 0;
    }
    return 1;
}

static void alf_growth_set_level(const AgGeo *geo,AgLayer *level,size_t i,size_t j,size_t step,unsigned value)
{
    for(size_t b=0;b<step;b++)for(size_t a=0;a<step;a++)ag_set_u8(level,ag_at(geo,i+a,j+b),(uint8_t)value);
}

static int alf_growth_enqueue(const AgGeo *geo,const AgLayer *level,AgLayer *queued,ApgNodes *queue,long i,long j)
{
    unsigned step=alf_growth_level(geo,level,i,j);if(step<=1)return 0;
    size_t x=(size_t)i/step*step,y=(size_t)j/step*step,k=ag_at(geo,x,y);
    if(ag_u8(queued,k))return 0;
    if(apg_nodes_push(queue,k))return -1;
    ag_set_u8(queued,k,1);return 0;
}

static int alf_emit_growth(const ApgGrown *g,const AgGeo *geo,const AgLayer *at,const AgLayer *state,
                           AgLayer *level,AgLayer *queued,AgLayer *vid,AlfOut *out,ApgStats *stats)
{
    ApgNodes queue={0};size_t head=0;int rc=-1;AlfGrowthCell cell;
    /* Enumerate only recorded nodes; empty bounding-box pages do no work. */
    for(size_t step=4;step;step/=2)for(size_t e=0;e<g->n;e++){
        size_t i=g->node[e]%g->W,j=g->node[e]/g->W;
        if(i%step || j%step || i+step>=g->W || j+step>=g->H || ag_u8(level,ag_at(geo,i,j)))continue;
        int all_grown=1,any_grown=0,all_known=1;
        for(size_t b=0;b<=step && (step==1 || all_grown);b++)for(size_t a=0;a<=step;a++){
            uint8_t s=ag_u8(state,ag_at(geo,i+a,j+b));all_grown &= s==5;any_grown |= s==5;all_known &= s!=0;
        }
        if(step>1?!all_grown:!(any_grown && all_known))continue;
        if(alf_growth_cell(g,geo,at,level,i,j,step,&cell))goto done;
        if(step>1 && !alf_growth_cell_fits(g,geo,at,i,j,step,&cell))continue;
        alf_growth_set_level(geo,level,i,j,step,(unsigned)step);
    }
    for(size_t e=0;e<g->n;e++)ag_set_u8(queued,ag_at(geo,g->node[e]%g->W,g->node[e]/g->W),0);
    for(size_t e=0;e<g->n;e++)if(alf_growth_enqueue(geo,level,queued,&queue,(long)(g->node[e]%g->W),(long)(g->node[e]/g->W)))goto done;
    /* Refining a neighbour can add hanging vertices and change this cell's
     * fan. Recheck affected leaves until every actual emitted triangle fits. */
    while(head<queue.n){
        size_t k=queue.v[head++],i=ag_ci(geo,k),j=ag_cj(geo,k);ag_set_u8(queued,k,0);
        unsigned step=ag_u8(level,k);
        if(step<=1 || i%step || j%step)continue;
        if(alf_growth_cell(g,geo,at,level,i,j,step,&cell))goto done;
        if(alf_growth_cell_fits(g,geo,at,i,j,step,&cell))continue;
        unsigned half=step/2;alf_growth_set_level(geo,level,i,j,step,half);
        for(unsigned b=0;b<2;b++)for(unsigned a=0;a<2;a++)
            if(alf_growth_enqueue(geo,level,queued,&queue,(long)(i+a*half),(long)(j+b*half)))goto done;
        for(unsigned t=0;t<step;t++){
            if(alf_growth_enqueue(geo,level,queued,&queue,(long)i-1,(long)(j+t)) ||
               alf_growth_enqueue(geo,level,queued,&queue,(long)(i+step),(long)(j+t)) ||
               alf_growth_enqueue(geo,level,queued,&queue,(long)(i+t),(long)j-1) ||
               alf_growth_enqueue(geo,level,queued,&queue,(long)(i+t),(long)(j+step)))goto done;
        }
    }
    /* Preserve coarse-first/source-grid order where no refinement is needed. */
    for(size_t step=4;step;step/=2)for(size_t e=0;e<g->n;e++){
        size_t i=g->node[e]%g->W,j=g->node[e]/g->W,k=ag_at(geo,i,j);
        if(i%step || j%step || ag_u8(level,k)!=step)continue;
        if(alf_growth_cell(g,geo,at,level,i,j,step,&cell) || alf_reserve(out,cell.nv,cell.nf))goto done;
        for(size_t v=0;v<cell.nv;v++)if(ag_i32(vid,cell.node[v])<0){
            size_t to=out->nv++,from=(size_t)ag_i32(at,cell.node[v]);ag_set_i32(vid,cell.node[v],(int32_t)to);
            memcpy(out->xyz+3*to,g->xyz+3*from,3*sizeof(float));
            out->uv[2*to]=g->u0+(double)ag_ci(geo,cell.node[v])*g->h;
            out->uv[2*to+1]=g->v0+(double)ag_cj(geo,cell.node[v])*g->h;out->chart[to]=g->owner[from];
        }
        for(size_t t=0;t<cell.nf;t++){
            for(int q=0;q<3;q++)out->faces[3*out->nf+q]=ag_i32(vid,cell.node[cell.face[3*t+q]]);
            out->nf++;
        }
        stats->faces+=cell.nf;
    }
    rc=0;
done:
    apg_nodes_free(&queue);return rc;
}
