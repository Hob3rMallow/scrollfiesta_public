/* Fixed-world fibre observations for a proposed fine-mesh UV transaction.
 *
 * The SD2 samples are taken once at the original vertices and face centroids,
 * before any trial. A proxy's interpolation or a trial UV raster never changes
 * which material supplies the evidence. Four observations per face have equal
 * physical-area quadrature. The perpendicular arm is the papyrus cross model,
 * not a second independently measured SD2 direction.
 *
 * Both UV arrays MUST already use one fixed reading frame. There is no fitted
 * rotation inside this check: independently seeded charts need a common gauge
 * first, and a later whole-piece turn is itself a transaction to check. Known
 * scroll geometry chooses the lengthwise family; an ambiguous or absent scroll
 * frame only preserves the baseline family assignment, never certifies it.
 *
 * Every observed arm must retain or improve its angle to its assigned axis.
 * This is a no-regression contract, not a new absolute angle threshold. A good
 * average cannot pay for bending another observed patch. Missing, low-presence
 * or transverse evidence stays UNKNOWN; passing this guard alone is not a
 * whole-surface alignment, material, metric, contact, or coverage certificate.
 * The caller keeps all source material on refusal and declines/cuts the optional
 * connection. Existing source topology and required-seam checks remain active.
 */
typedef struct AftSample { uint8_t presence, nx, ny, available; } AftSample;
typedef struct AftEvidence { ZarrU8 *presence, *nx, *ny; const AsmAxis *axis; } AftEvidence;
typedef struct AftChart {
    const AsmChart *chart;
    const AsmAxis *axis;
    AftSample *sample;             /* [nv + nf], then one centroid per face */
} AftChart;
typedef struct AftStats {
    size_t faces, observations, measured, unknown_missing, unknown_presence, unknown_tangent;
    size_t family_from_axis, family_from_baseline, family_ambiguous;
    size_t invalid_geometry, invalid_uv, regressed, faces_regressed;
    double measured_area, unknown_area, angle2_before, angle2_after;
    double cross_angle2_before, cross_angle2_after, cross_max_before, cross_max_after;
    double max_before, max_after, max_increase, max_roundoff;
} AftStats;

/* A present channel is distinct from the zero fill returned for a missing or
 * short chunk. In particular presence>0 with missing nx/ny is not a direction. */
static AftSample aft_sample(const AftEvidence *ev,const double p[3])
{
    AftSample out={0};
    if(!ev || !ev->presence || !ev->nx || !ev->ny)return out;
    long q[3];
    for(int d=0;d<3;d++){
        if(!isfinite(p[d]) || p[d]<0 || p[d]>(double)LONG_MAX-1)return out;
        q[d]=(long)floor(p[d]+.5);
    }
    if(!ZarrU8_present(ev->presence,q[0],q[1],q[2]) ||
       !ZarrU8_present(ev->nx,q[0],q[1],q[2]) ||
       !ZarrU8_present(ev->ny,q[0],q[1],q[2]))return out;
    out.presence=ZarrU8_get(ev->presence,q[0],q[1],q[2]);
    out.nx=ZarrU8_get(ev->nx,q[0],q[1],q[2]);
    out.ny=ZarrU8_get(ev->ny,q[0],q[1],q[2]);out.available=1;
    return out;
}

/* Scratch belongs to the caller's transaction arena. No production-global
 * cache or failure hook: independent workers use their own evidence handles. */
static int aft_prepare(Arena_T arena,const AsmChart *chart,const AftEvidence *ev,AftChart *out)
{
    memset(out,0,sizeof *out);
    if(!chart || (chart->nv && !chart->xyz) || (chart->nf && !chart->faces) ||
       chart->nv>SIZE_MAX-chart->nf || chart->nv+chart->nf>SIZE_MAX/sizeof(AftSample))return -1;
    out->chart=chart;out->axis=ev?ev->axis:NULL;
    out->sample=ARENA_CALLOC(arena,chart->nv+chart->nf?chart->nv+chart->nf:1,sizeof *out->sample);
    for(size_t v=0;v<chart->nv;v++){
        double p[3];for(int d=0;d<3;d++)p[d]=chart->xyz[3*v+(size_t)d];
        out->sample[v]=aft_sample(ev,p);
    }
    for(size_t t=0;t<chart->nf;t++){
        const int32_t *f=chart->faces+3*t;double p[3]={0};
        for(int k=0;k<3;k++){
            if(f[k]<0 || (size_t)f[k]>=chart->nv)return -1;
            for(int d=0;d<3;d++)p[d]+=(double)chart->xyz[3*(size_t)f[k]+(size_t)d]/3;
        }
        out->sample[chart->nv+t]=aft_sample(ev,p);
    }
    return 0;
}

static int aft_basis(const AsmChart *ch,const int32_t *f,AsmMetricFace *r,double e1[3],double e2[3],double normal[3])
{
    double e[3],g[3],dot=0,l2=0,a2=0;
    for(int k=0;k<3;k++)if(f[k]<0 || (size_t)f[k]>=ch->nv)return 0;
    for(int d=0;d<3;d++){
        e[d]=(double)ch->xyz[3*(size_t)f[1]+(size_t)d]-ch->xyz[3*(size_t)f[0]+(size_t)d];
        g[d]=(double)ch->xyz[3*(size_t)f[2]+(size_t)d]-ch->xyz[3*(size_t)f[0]+(size_t)d];
        dot+=e[d]*g[d];l2+=e[d]*e[d];
    }
    for(int d=0;d<3;d++){
        normal[d]=e[(d+1)%3]*g[(d+2)%3]-e[(d+2)%3]*g[(d+1)%3];a2+=normal[d]*normal[d];
    }
    double length=sqrt(l2),twice=sqrt(a2);
    if(!(length>0) || !(twice>0) || !isfinite(length) || !isfinite(twice))return 0;
    *r=(AsmMetricFace){length,dot/length,twice/length,.5*twice};
    for(int d=0;d<3;d++){e1[d]=e[d]/length;normal[d]/=twice;}
    for(int d=0;d<3;d++)e2[d]=normal[(d+1)%3]*e1[(d+2)%3]-normal[(d+2)%3]*e1[(d+1)%3];
    return isfinite(r->along) && isfinite(r->height) && r->height>0;
}

/* Edge differences retain translation invariance. err bounds the arithmetic
 * error in each J entry from stored coordinates (not uncertainty in the SD2
 * model). The only acceptance slack below is propagated floating-point error. */
static int aft_jacobian(const double *uv,const int32_t *f,const AsmMetricFace *r,double j[4],double err[4])
{
    const double *p=uv+2*(size_t)f[0],*q=uv+2*(size_t)f[1],*s=uv+2*(size_t)f[2];
    for(int d=0;d<2;d++){
        double e=q[d]-p[d],g=s[d]-p[d],a=e/r->length,b=(g-r->along*a)/r->height;
        double ea=8*DBL_EPSILON*(fabs(q[d])+fabs(p[d])+fabs(e))/r->length;
        double eb=(8*DBL_EPSILON*(fabs(s[d])+fabs(p[d])+fabs(g)+fabs(r->along*a))+
                   fabs(r->along)*ea)/r->height;
        j[2*d]=a;j[2*d+1]=b;err[2*d]=ea;err[2*d+1]=eb;
        if(!isfinite(a) || !isfinite(b) || !isfinite(ea) || !isfinite(eb))return 0;
    }
    return 1;
}

static int aft_arm(const double j[4],const double err[4],double x,double y,int target,double *angle,double *roundoff)
{
    double u=j[0]*x+j[1]*y,v=j[2]*x+j[3]*y,length=hypot(u,v);
    double eu=err[0]*fabs(x)+err[1]*fabs(y)+8*DBL_EPSILON*(fabs(j[0]*x)+fabs(j[1]*y));
    double ev=err[2]*fabs(x)+err[3]*fabs(y)+8*DBL_EPSILON*(fabs(j[2]*x)+fabs(j[3]*y));
    double e=hypot(eu,ev);
    if(!(length>e) || !isfinite(length) || !isfinite(e))return 0;
    *angle=target?atan2(fabs(u),fabs(v)):atan2(fabs(v),fabs(u));
    *roundoff=asin(fmin(1,e/length))+8*DBL_EPSILON;
    return isfinite(*angle) && isfinite(*roundoff);
}

/* The first observed arm's target axis. Geometry decides only away from the
 * established lengthwise/main tie band. Otherwise retain one BASELINE joint
 * assignment and label it unproved; do not relabel arms to improve each trial. */
static int aft_family(const AftChart *ctx,size_t t,const double normal[3],const double e1[3],const double e2[3],
                      double x,double y,const double j[4],AftStats *stats)
{
    if(ctx->axis){
        const AsmChart *ch=ctx->chart;const int32_t *f=ch->faces+3*t;
        double p[3]={0},ax[3],lengthwise[3],ln=0,lh=0,lv=0;
        for(int k=0;k<3;k++)for(int d=0;d<3;d++)p[d]+=(double)ch->xyz[3*(size_t)f[k]+(size_t)d]/3;
        AsmAxis_project(ctx->axis,p,NULL,NULL,ax,NULL);
        for(int d=0;d<3;d++){
            lengthwise[d]=normal[(d+1)%3]*ax[(d+2)%3]-normal[(d+2)%3]*ax[(d+1)%3];
            ln+=lengthwise[d]*lengthwise[d];
            lh+=(x*e1[d]+y*e2[d])*lengthwise[d];lv+=(-y*e1[d]+x*e2[d])*lengthwise[d];
        }
        if(ln>64*DBL_EPSILON && isfinite(ln)){
            double angle=atan2(fabs(lv),fabs(lh))*57.29577951308232;
            if(fabs(angle-45)>ASM_FIBRE_TIE_DEG){stats->family_from_axis++;return angle<45?0:1;}
        }
        stats->family_ambiguous++;
    }
    stats->family_from_baseline++;
    double hu=j[0]*x+j[1]*y,hv=j[2]*x+j[3]*y,vu=-j[0]*y+j[1]*x,vv=-j[2]*y+j[3]*x;
    double a=atan2(fabs(hv),fabs(hu)),b=atan2(fabs(vu),fabs(vv));
    double c=atan2(fabs(hu),fabs(hv)),d=atan2(fabs(vv),fabs(vu));
    return fmax(a,b)<=fmax(c,d)?0:1;
}

/* No allocation, I/O, mutation or proxy sampling during a trial. stats may be
 * shared across sequential chart checks, never concurrently without reduction. */
static int aft_check(const AftChart *ctx,const double *before,const double *trial,AftStats *stats)
{
    if(!ctx || !ctx->chart || !ctx->sample || !before || !trial || !stats)return -1;
    const AsmChart *ch=ctx->chart;size_t refused=0;
    for(size_t t=0;t<ch->nf;t++){
        const int32_t *f=ch->faces+3*t;AsmMetricFace r;double e1[3],e2[3],n[3],j0[4],j1[4],err0[4],err1[4];
        stats->faces++;
        if(!aft_basis(ch,f,&r,e1,e2,n)){stats->invalid_geometry++;refused++;continue;}
        int uv0=aft_jacobian(before,f,&r,j0,err0),uv1=aft_jacobian(trial,f,&r,j1,err1),bad_face=0;
        for(int k=0;k<4;k++){
            const AftSample *s=ctx->sample+(k==3?ch->nv+t:(size_t)f[k]);
            stats->observations++;
            if(!s->available){stats->unknown_missing++;stats->unknown_area+=r.area/4;continue;}
            double presence=(double)s->presence/255;
            if(presence<ASM_GROW_FIBRE_MIN){stats->unknown_presence++;stats->unknown_area+=r.area/4;continue;}
            double dx=((double)s->nx-128)/127,dy=((double)s->ny-128)/127;
            double world[3]={sqrt(fmax(0,1-dx*dx-dy*dy)),dy,dx},x=0,y=0,full=0;
            for(int d=0;d<3;d++){x+=world[d]*e1[d];y+=world[d]*e2[d];full+=world[d]*world[d];}
            double tangent=hypot(x,y);
            if(!(tangent*tangent>64*DBL_EPSILON*full) || !isfinite(tangent)){
                stats->unknown_tangent++;stats->unknown_area+=r.area/4;continue;
            }
            x/=tangent;y/=tangent;stats->measured++;
            if(!uv0 || !uv1){stats->invalid_uv++;bad_face=1;continue;}
            int family=aft_family(ctx,t,n,e1,e2,x,y,j0,stats);
            double a[2],b[2],ea[2],eb[2];
            if(!aft_arm(j0,err0,x,y,family,a,ea) || !aft_arm(j0,err0,-y,x,1-family,a+1,ea+1) ||
               !aft_arm(j1,err1,x,y,family,b,eb) || !aft_arm(j1,err1,-y,x,1-family,b+1,eb+1)){
                stats->invalid_uv++;bad_face=1;continue;
            }
            double w=r.area/4;int regressed=0;stats->measured_area+=w;
            /* Report unordered-cross error separately from a family assignment
             * inferred from the scroll frame. A 90-degree family mismatch must
             * not be described as 90 degrees of material bending. */
            {
                const double half_pi=1.57079632679489661923;
                double old_a=a[0]*a[0]+a[1]*a[1],old_b=(half_pi-a[0])*(half_pi-a[0])+(half_pi-a[1])*(half_pi-a[1]);
                double new_a=b[0]*b[0]+b[1]*b[1],new_b=(half_pi-b[0])*(half_pi-b[0])+(half_pi-b[1])*(half_pi-b[1]);
                stats->cross_angle2_before+=.5*w*fmin(old_a,old_b);stats->cross_angle2_after+=.5*w*fmin(new_a,new_b);
                stats->cross_max_before=fmax(stats->cross_max_before,old_a<=old_b?fmax(a[0],a[1]):half_pi-fmin(a[0],a[1]));
                stats->cross_max_after=fmax(stats->cross_max_after,new_a<=new_b?fmax(b[0],b[1]):half_pi-fmin(b[0],b[1]));
            }
            for(int arm=0;arm<2;arm++){
                double roundoff=ea[arm]+eb[arm];
                stats->angle2_before+=.5*w*a[arm]*a[arm];stats->angle2_after+=.5*w*b[arm]*b[arm];
                stats->max_before=fmax(stats->max_before,a[arm]);stats->max_after=fmax(stats->max_after,b[arm]);
                stats->max_increase=fmax(stats->max_increase,b[arm]-a[arm]);stats->max_roundoff=fmax(stats->max_roundoff,roundoff);
                regressed|=b[arm]>a[arm]+roundoff;
            }
            stats->regressed+=(size_t)regressed;bad_face|=regressed;
        }
        if(bad_face){stats->faces_regressed++;refused++;}
    }
    return refused?1:0;
}
