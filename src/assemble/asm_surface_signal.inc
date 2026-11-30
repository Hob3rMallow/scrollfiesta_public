/* Fit only proposed, previously uncovered nodes to an observed CT sheet.
 * The sampler must distinguish missing storage from measured dark material.
 * Source DATA, topology and state are immutable here; the caller applies the
 * returned per-node evidence states only after the geometry transaction. */
enum { ALF_SIGNAL_MEASURED=0, ALF_SIGNAL_UNKNOWN, ALF_SIGNAL_DARK, ALF_SIGNAL_UNSUPPORTED };
typedef int (*AlfSignalSample)(void *,const double[3],double *);
typedef struct AlfSignalSource { AlfSignalSample sample; void *context; double reference; } AlfSignalSource;
typedef struct AlfSignalStats {
    size_t measured,unknown,dark,unsupported,geometry_refused,halvings;
    double max_shift,max_residual;
} AlfSignalStats;

/* A fine emitted quad couples diagonal unknown corners as well as grid
 * edges. Such corners must share one validation transaction even though the
 * continuation energy itself uses the four-neighbor Laplacian. */
static int alf_cell_neighbors(const AgGeo *g,size_t node,size_t neighbors[8])
{
    size_t i=ag_ci(g,node),j=ag_cj(g,node);int n=0;
    for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
        if((!x&&!y)||(x<0&&!i)||(x>0&&i+1>=g->W)||(y<0&&!j)||(y>0&&j+1>=g->H))continue;
        size_t a=x<0?i-1:x>0?i+1:i,b=y<0?j-1:y>0?j+1:j;
        neighbors[n++]=ag_at(g,a,b);
    }
    return n;
}

static int alf_signal_zarr(void *context,const double p[3],double *value)
{
    ZarrU8 *z=context;long at[3];
    if(!z)return 0;
    for(int d=0;d<3;d++){
        if(!isfinite(p[d]) || p[d]<0 || p[d]>(double)LONG_MAX-2)return 0;
        at[d]=(long)floor(p[d]);
    }
    for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int c=0;c<2;c++)
        if(!ZarrU8_present(z,at[0]+a,at[1]+b,at[2]+c))return 0;
    *value=apg_tri(z,p);return isfinite(*value);
}

static int alf_signal_profile(const AlfSignalSource *s,const double p[3],const double normal[3],double *shift)
{
    if(!s || !s->sample || !(s->reference>0) || !isfinite(s->reference))return ALF_SIGNAL_UNKNOWN;
    double v[APG_CT_K],peak=0;
    for(int k=0;k<APG_CT_K;k++){
        double x[3],o=-ASM_GROW_CT_BAND_SEARCH_VOX+k*ASM_GROW_STEP_VOX;
        for(int d=0;d<3;d++)x[d]=p[d]+o*normal[d];
        if(!s->sample(s->context,x,v+k) || !isfinite(v[k]))return ALF_SIGNAL_UNKNOWN;
        peak=fmax(peak,v[k]);
    }
    if(peak<ASM_GROW_CT_BAND_FRAC*s->reference)return ALF_SIGNAL_DARK;
    return apg_ct_band_profile(v,s->reference,shift)?ALF_SIGNAL_MEASURED:ALF_SIGNAL_UNSUPPORTED;
}

/* Reference brightness comes from actual retained triangles, including a
 * one-column raster whose grid stencil cannot supply two tangents. Missing
 * volume chunks are excluded from the observation, never measured as zero. */
static double alf_signal_reference(ZarrU8 *ct,const AgGeo *g,const AgLayer *P,const AgLayer *state,
                                   const AlfSurfaceRefs *refs,double *scratch)
{
    size_t count=0,seen=0,n=0;
    for(size_t p=0;p<g->npages;p++){
        size_t first=0,m=ag_page_nodes(g,p,&first);if(!ag_own(state,p))continue;
        for(size_t k=0;k<m;k++)count+=ag_u8(state,first+k)==1;
    }
    size_t step=count>ASM_SOLID_CT_SAMPLES?count/ASM_SOLID_CT_SAMPLES:1;
    for(size_t p=0;p<g->npages&&n<=ASM_SOLID_CT_SAMPLES;p++){
        size_t first=0,m=ag_page_nodes(g,p,&first);if(!ag_own(state,p))continue;
        for(size_t k=0;k<m&&n<=ASM_SOLID_CT_SAMPLES;k++){
            size_t node=first+k;if(ag_u8(state,node)!=1 || seen++%step)continue;
            double J[2][3],normal[3];if(alf_surface_frame(refs,node,J)||!alf_surface_rank(J,normal))continue;
            double length=sqrt(normal[0]*normal[0]+normal[1]*normal[1]+normal[2]*normal[2]);
            for(int d=0;d<3;d++)normal[d]/=length;
            const float *at=ag_p3(P,node);double peak=0;int observed=1;
            for(int offset=-(int)ASM_SOLID_CT_REACH_VOX;offset<=(int)ASM_SOLID_CT_REACH_VOX;offset++){
                double point[3],value;for(int d=0;d<3;d++)point[d]=at[d]+offset*normal[d];
                if(!alf_signal_zarr(ct,point,&value)){observed=0;break;}peak=fmax(peak,value);
            }
            if(observed)scratch[n++]=peak;
        }
    }
    if(!n)return -1;qsort(scratch,n,sizeof *scratch,alf_double_cmp);return scratch[n/2];
}

/* Native generated-material [1/2,2] bound, both singular directions and the
 * actual emitted diagonal. No corner-edge surrogate and no majority winding.
 * Only complete cells made of measured unknowns and immutable DATA can emit. */
static int alf_signal_geometry(const AgGeo *g,const AgLayer *P,const AgLayer *state,
                               const uint8_t held[256],const size_t *nodes,size_t n,
                               const size_t *sorted,const float *trial,const uint8_t *status,double h)
{
    for(size_t q=0;q<n;q++){
        size_t i=ag_ci(g,nodes[q]),j=ag_cj(g,nodes[q]);
        for(int oy=0;oy<2;oy++)for(int ox=0;ox<2;ox++){
            if((ox&&!i)||(oy&&!j))continue;
            size_t x=i-(size_t)ox,y=j-(size_t)oy;if(x+1>=g->W||y+1>=g->H)continue;
            size_t a=ag_at(g,x,y),cell[4]={a,a+1,a+g->Ws+1,a+g->Ws},first=n;
            long local[4];int complete=1;double p[4][3],before[4][3];
            for(int k=0;k<4;k++){
                local[k]=alf_surface_find(sorted,n,cell[k]);
                if(local[k]>=0){
                    if((size_t)local[k]<first)first=(size_t)local[k];
                    if(status[local[k]]!=ALF_SIGNAL_MEASURED)complete=0;
                }else if(!held[ag_u8(state,cell[k])])complete=0;
                const float *old=ag_p3(P,cell[k]),*next=local[k]<0?old:trial+3*(size_t)local[k];
                for(int d=0;d<3;d++){p[k][d]=next[d];before[k][d]=old[d];}
            }
            if(!complete||first!=q)continue;
            for(int t=0;t<2;t++){
                double J[2][3],oldJ[2][3],normal[3],oldnormal[3];
                for(int d=0;d<3;d++){
                    J[0][d]=(t?p[2][d]-p[3][d]:p[1][d]-p[0][d])/h;
                    J[1][d]=(t?p[3][d]-p[0][d]:p[2][d]-p[1][d])/h;
                    oldJ[0][d]=(t?before[2][d]-before[3][d]:before[1][d]-before[0][d])/h;
                    oldJ[1][d]=(t?before[3][d]-before[0][d]:before[2][d]-before[1][d])/h;
                }
                if(!alf_surface_rank(J,normal)||!alf_surface_rank(oldJ,oldnormal))return 1;
                double aa=0,bb=0,ab=0,det=0,dot=0;
                for(int d=0;d<3;d++){aa+=J[0][d]*J[0][d];bb+=J[1][d]*J[1][d];ab+=J[0][d]*J[1][d];det+=normal[d]*normal[d];dot+=normal[d]*oldnormal[d];}
                double hi=.5*(aa+bb+hypot(aa-bb,2*ab)),lo=det/hi;
                if(!(dot>0)||!AsmMetric_in_band(sqrt(lo),sqrt(hi),1.0/ASM_SOLID_FILL_SIGMA,ASM_SOLID_FILL_SIGMA))return 1;
            }
        }
    }
    return 0;
}

/* Returns -1 on allocation/API failure, otherwise per-node outcomes. No P
 * writes until a complete float32 trial has passed geometry and measured fit.
 * A missing/ambiguous sample cannot count as a successful dark measurement. */
static int alf_signal_fit(const AgGeo *g,AgLayer *P,const AgLayer *state,const uint8_t held[256],
                          const size_t *nodes,size_t n,double h,const AlfSignalSource *source,
                          uint8_t *status,AlfSignalStats *st)
{
    memset(st,0,sizeof *st);if(!n)return 0;
    if(!status||!nodes||!g||!P||!state||!held||!(h>0)||!isfinite(h)||n>SIZE_MAX/(3*sizeof(double)))return -1;
    double *normal=malloc(3*n*sizeof *normal),*shift=calloc(n,sizeof *shift);
    float *trial=malloc(3*n*sizeof *trial);size_t *sorted=malloc(2*n*sizeof *sorted);
    if(!normal||!shift||!trial||!sorted){free(normal);free(shift);free(trial);free(sorted);return -1;}
    for(size_t q=0;q<n;q++){
        if(nodes[q]>=g->N||ag_ci(g,nodes[q])>=g->W||held[ag_u8(state,nodes[q])]||!ag_own(P,nodes[q]>>P->psh)){
            free(normal);free(shift);free(trial);free(sorted);return -1;
        }
        sorted[2*q]=nodes[q];sorted[2*q+1]=q;
        const float *p=ag_p3(P,nodes[q]);double point[3]={p[0],p[1],p[2]};
        status[q]=ag_normal(g,P,state,nodes[q],normal+3*q)?ALF_SIGNAL_UNKNOWN:
                  (uint8_t)alf_signal_profile(source,point,normal+3*q,shift+q);
    }
    qsort(sorted,n,2*sizeof *sorted,alf_surface_pair_cmp);
    for(size_t q=1;q<n;q++)if(sorted[2*q]==sorted[2*q-2]){free(normal);free(shift);free(trial);free(sorted);return -1;}
    int accepted=0;double alpha=1;
    for(int back=0;back<=12;back++,alpha*=.5){
        double residual=0;
        for(size_t q=0;q<n;q++){
            const float *p=ag_p3(P,nodes[q]);double offset=status[q]==ALF_SIGNAL_MEASURED?alpha*shift[q]:0;
            for(int d=0;d<3;d++)trial[3*q+(size_t)d]=status[q]==ALF_SIGNAL_MEASURED?
                (float)(p[d]+offset*normal[3*q+(size_t)d]):p[d];
            if(status[q]==ALF_SIGNAL_MEASURED){
                double projected=0;for(int d=0;d<3;d++)projected+=((double)trial[3*q+(size_t)d]-p[d])*normal[3*q+(size_t)d];
                residual=fmax(residual,fabs(shift[q]-projected));
            }
        }
        if(residual>ASM_GROW_FIT_TOL+ASM_METRIC_ROUNDOFF)break;
        if(!alf_signal_geometry(g,P,state,held,nodes,n,sorted,trial,status,h)){
            accepted=1;st->halvings=(size_t)back;st->max_residual=residual;break;
        }
    }
    for(size_t q=0;q<n;q++){
        if(status[q]==ALF_SIGNAL_MEASURED){
            if(!accepted){status[q]=ALF_SIGNAL_UNSUPPORTED;st->geometry_refused++;}
            else{memcpy(ag_p3w(P,nodes[q]),trial+3*q,3*sizeof(float));st->max_shift=fmax(st->max_shift,fabs(alpha*shift[q]));}
        }
        if(status[q]==ALF_SIGNAL_MEASURED)st->measured++;
        else if(status[q]==ALF_SIGNAL_UNKNOWN)st->unknown++;
        else if(status[q]==ALF_SIGNAL_DARK)st->dark++;
        else st->unsupported++;
    }
    free(normal);free(shift);free(trial);free(sorted);return 0;
}
