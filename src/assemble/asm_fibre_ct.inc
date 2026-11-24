/* Fine-face CT arms measured on fixed physical tangent patches. The caller
 * prepares these directions once, before a UV trial, with the qualified CT
 * measurement interface. Both arms are actual inverse-lifted patch directions;
 * do not replace the second arm by a perpendicular in a distorted UV map.
 * This separate evidence source neither lowers the SD2 presence threshold nor
 * turns unsupported texture into a direction. No best-fit trial rotation. */
typedef struct AfcChart {
    const AsmChart *chart;
    const SlimRefineDirection *direction; /* [nf], physical z,y,x, zero = unknown */
} AfcChart;
typedef struct AfcStats {
    size_t faces,measured,unknown,invalid_geometry,invalid_uv,regressed;
    double area,measured_area,angle2_before,angle2_after,max_before,max_after;
    double cross_angle2_before,cross_angle2_after,cross_max_before,cross_max_after;
    double max_increase,max_roundoff;
} AfcStats;

static int afc_arms(const SlimRefineDirection *d,const double e1[3],const double e2[3],double x[2],double y[2])
{
    if(!d || !(d->weight>0) || !isfinite(d->weight))return 0;
    for(int k=0;k<2;k++){
        const double *world=k?d->v:d->h;double full=0;x[k]=y[k]=0;
        for(int q=0;q<3;q++){x[k]+=world[q]*e1[q];y[k]+=world[q]*e2[q];full+=world[q]*world[q];}
        double length=hypot(x[k],y[k]);
        if(!(length*length>64*DBL_EPSILON*full) || !isfinite(length))return 0;
        x[k]/=length;y[k]/=length;
    }
    return 1;
}

static int afc_family(const double j[4],const double x[2],const double y[2])
{
    double a[2],b[2];
    for(int k=0;k<2;k++){
        double u=j[0]*x[k]+j[1]*y[k],v=j[2]*x[k]+j[3]*y[k];
        a[k]=k?atan2(fabs(u),fabs(v)):atan2(fabs(v),fabs(u));
        b[k]=1.57079632679489661923-a[k];
    }
    return fmax(a[0],a[1])<=fmax(b[0],b[1])?0:1;
}

/* Return 1 for an observed regression or invalid geometry, -1 for API misuse.
 * Axis family is fixed by the baseline reading frame; an unordered CT cross
 * alone cannot certify which family is lengthwise. */
static int afc_check(const AfcChart *ctx,const double *before,const double *trial,AfcStats *stats)
{
    if(!ctx || !ctx->chart || !ctx->direction || !before || !trial || !stats)return -1;
    const AsmChart *ch=ctx->chart;int refused=0;
    for(size_t t=0;t<ch->nf;t++){
        const int32_t *f=ch->faces+3*t;AsmMetricFace r;double e1[3],e2[3],n[3],x[2],y[2];stats->faces++;
        if(!aft_basis(ch,f,&r,e1,e2,n)){stats->invalid_geometry++;refused=1;continue;}
        stats->area+=r.area;
        if(!afc_arms(ctx->direction+t,e1,e2,x,y)){stats->unknown++;continue;}
        double j0[4],j1[4],err0[4],err1[4];stats->measured++;
        if(!aft_jacobian(before,f,&r,j0,err0) || !aft_jacobian(trial,f,&r,j1,err1)){
            stats->invalid_uv++;refused=1;continue;
        }
        int family=afc_family(j0,x,y),okay=1;double a[2],b[2],ea[2],eb[2];
        for(int k=0;k<2;k++)okay &= aft_arm(j0,err0,x[k],y[k],family^k,a+k,ea+k) &&
            aft_arm(j1,err1,x[k],y[k],family^k,b+k,eb+k);
        if(!okay){stats->invalid_uv++;refused=1;continue;}
        stats->measured_area+=r.area;int regressed=0;
        for(int k=0;k<2;k++){
            double roundoff=ea[k]+eb[k];regressed |= b[k]>a[k]+roundoff;
            stats->angle2_before+=.5*r.area*a[k]*a[k];stats->angle2_after+=.5*r.area*b[k]*b[k];
            stats->max_before=fmax(stats->max_before,a[k]);stats->max_after=fmax(stats->max_after,b[k]);
            stats->max_increase=fmax(stats->max_increase,b[k]-a[k]);stats->max_roundoff=fmax(stats->max_roundoff,roundoff);
        }
        const double p=1.57079632679489661923;
        double aa=a[0]*a[0]+a[1]*a[1],ab=(p-a[0])*(p-a[0])+(p-a[1])*(p-a[1]);
        double ba=b[0]*b[0]+b[1]*b[1],bb=(p-b[0])*(p-b[0])+(p-b[1])*(p-b[1]);
        stats->cross_angle2_before+=.5*r.area*fmin(aa,ab);stats->cross_angle2_after+=.5*r.area*fmin(ba,bb);
        stats->cross_max_before=fmax(stats->cross_max_before,aa<=ab?fmax(a[0],a[1]):p-fmin(a[0],a[1]));
        stats->cross_max_after=fmax(stats->cross_max_after,ba<=bb?fmax(b[0],b[1]):p-fmin(b[0],b[1]));
        stats->regressed+=(size_t)regressed;refused |= regressed;
    }
    return refused;
}

/* The CT complements quadrature sites without model support. Confidence is
 * the measured CT coherence. Record both coverages separately: adding a CT
 * observation must never make a contradictory model observation disappear. */
static void afc_gauge(const AfcChart *ctx,const AftChart *model,const double *uv,AfgMoments *out)
{
    memset(out,0,sizeof *out);const AsmChart *ch=ctx->chart;
    for(size_t t=0;t<ch->nf;t++){
        const int32_t *f=ch->faces+3*t;AsmMetricFace r;double e1[3],e2[3],n[3],x[2],y[2],j[4],err[4];
        if(!aft_basis(ch,f,&r,e1,e2,n) || !aft_jacobian(uv,f,&r,j,err) || !afc_arms(ctx->direction+t,e1,e2,x,y))continue;
        int unknown=0;
        for(int k=0;k<4;k++){
            const AftSample *s=model->sample+(k==3?ch->nv+t:(size_t)f[k]);
            if(!s->available || (double)s->presence/255<ASM_GROW_FIBRE_MIN){unknown++;continue;}
            double dx=((double)s->nx-128)/127,dy=((double)s->ny-128)/127;
            double d[3]={sqrt(fmax(0,1-dx*dx-dy*dy)),dy,dx},u=0,v=0,full=0;
            for(int q=0;q<3;q++){u+=d[q]*e1[q];v+=d[q]*e2[q];full+=d[q]*d[q];}
            if(!(u*u+v*v>64*DBL_EPSILON*full) || !isfinite(u*u+v*v))unknown++;
        }
        if(!unknown)continue;
        double w=.25*r.area*unknown*fmin(1,ctx->direction[t].weight),cross[2]={0};int okay=1;
        for(int k=0;k<2;k++){
            double u=j[0]*x[k]+j[1]*y[k],v=j[2]*x[k]+j[3]*y[k],length=u*u+v*v;
            if(!(length>0) || !isfinite(length)){okay=0;break;}
            double a=(u*u-v*v)/length,b=2*u*v/length;
            cross[0]+=.5*(a*a-b*b);cross[1]+=a*b;
        }
        if(okay){
            out->cross[0]+=w*cross[0];out->cross[1]+=w*cross[1];out->weight+=w;
            out->measured_area+=.25*r.area*unknown;out->observed+=(size_t)unknown;
        }
    }
}
