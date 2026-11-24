/* A first rigid reading gauge, measured on fixed fine-source geometry.
 * No vertex displacement is used to align fibres. Fourfold evidence fixes a
 * cross; the known scroll direction breaks its quarter-turn ambiguity where
 * it can. A near-diagonal/weak prior leaves the physical family unresolved.
 * This module reports absolute local errors after the single piece-wide turn;
 * their average never substitutes for the fine transaction guard.
 */
typedef struct AfgMoments {
    double cross[2], line[2], prior[2], weight, prior_weight, area, measured_area;
    size_t faces, observed, missing, weak, transverse, invalid;
} AfgMoments;
typedef struct AfgTurn {
    double radians, coherence, prior_coherence, family_margin_deg;
    int cross_measured, family_established;
} AfgTurn;

static void afg_add(AfgMoments *to,const AfgMoments *from)
{
    for(int d=0;d<2;d++){to->cross[d]+=from->cross[d];to->line[d]+=from->line[d];to->prior[d]+=from->prior[d];}
    to->weight+=from->weight;to->prior_weight+=from->prior_weight;to->area+=from->area;to->measured_area+=from->measured_area;
    to->faces+=from->faces;to->observed+=from->observed;to->missing+=from->missing;
    to->weak+=from->weak;to->transverse+=from->transverse;to->invalid+=from->invalid;
}

static void afg_measure(const AftChart *ctx,const double *uv,AfgMoments *out)
{
    memset(out,0,sizeof *out);const AsmChart *ch=ctx->chart;
    for(size_t t=0;t<ch->nf;t++){
        const int32_t *f=ch->faces+3*t;AsmMetricFace r;double e1[3],e2[3],normal[3],j[4],err[4];out->faces++;
        if(!aft_basis(ch,f,&r,e1,e2,normal) || !aft_jacobian(uv,f,&r,j,err)){out->invalid++;continue;}
        out->area+=r.area;
        if(ctx->axis){
            double p[3]={0},axis[3],lengthwise[3],x=0,y=0;
            for(int k=0;k<3;k++)for(int d=0;d<3;d++)p[d]+=(double)ch->xyz[3*(size_t)f[k]+(size_t)d]/3;
            AsmAxis_project(ctx->axis,p,NULL,NULL,axis,NULL);
            for(int d=0;d<3;d++){
                lengthwise[d]=normal[(d+1)%3]*axis[(d+2)%3]-normal[(d+2)%3]*axis[(d+1)%3];
                x+=lengthwise[d]*e1[d];y+=lengthwise[d]*e2[d];
            }
            double u=j[0]*x+j[1]*y,v=j[2]*x+j[3]*y,q=u*u+v*v;
            if(q>64*DBL_EPSILON && isfinite(q)){
                out->prior[0]+=r.area*(u*u-v*v)/q;out->prior[1]+=r.area*2*u*v/q;out->prior_weight+=r.area;
            }
        }
        for(int k=0;k<4;k++){
            const AftSample *s=ctx->sample+(k==3?ch->nv+t:(size_t)f[k]);
            if(!s->available){out->missing++;continue;}
            double presence=(double)s->presence/255;
            if(presence<ASM_GROW_FIBRE_MIN){out->weak++;continue;}
            double dx=((double)s->nx-128)/127,dy=((double)s->ny-128)/127;
            double d[3]={sqrt(fmax(0,1-dx*dx-dy*dy)),dy,dx},x=0,y=0,full=0;
            for(int q=0;q<3;q++){x+=d[q]*e1[q];y+=d[q]*e2[q];full+=d[q]*d[q];}
            double norm=x*x+y*y;
            if(!(norm>64*DBL_EPSILON*full) || !isfinite(norm)){out->transverse++;continue;}
            double hu=j[0]*x+j[1]*y,hv=j[2]*x+j[3]*y,vu=-j[0]*y+j[1]*x,vv=-j[2]*y+j[3]*x;
            double hn=hu*hu+hv*hv,vn=vu*vu+vv*vv;
            if(!(hn>0) || !(vn>0) || !isfinite(hn) || !isfinite(vn)){out->invalid++;continue;}
            double h2[2]={(hu*hu-hv*hv)/hn,2*hu*hv/hn},v2[2]={(vu*vu-vv*vv)/vn,2*vu*vv/vn};
            double w=.25*r.area*presence*norm;out->weight+=w;out->measured_area+=r.area/4;out->observed++;
            out->line[0]+=w*h2[0];out->line[1]+=w*h2[1];
            out->cross[0]+=.5*w*(h2[0]*h2[0]-h2[1]*h2[1]+v2[0]*v2[0]-v2[1]*v2[1]);
            out->cross[1]+=w*(h2[0]*h2[1]+v2[0]*v2[1]);
        }
    }
}

static void afg_turn(const AfgMoments *m,AfgTurn *out)
{
    memset(out,0,sizeof *out);
    if(!(m->weight>0) || !isfinite(m->weight))return;
    out->coherence=hypot(m->cross[0],m->cross[1])/m->weight;
    if(!isfinite(out->coherence) || out->coherence<ASM_FIBRE_MIN_COHERENCE)return;
    out->radians=-.25*atan2(m->cross[1],m->cross[0]);out->cross_measured=1;
    if(!(m->prior_weight>0))return;
    out->prior_coherence=hypot(m->prior[0],m->prior[1])/m->prior_weight;
    if(!isfinite(out->prior_coherence) || out->prior_coherence<ASM_FIBRE_MIN_COHERENCE)return;
    double angle=.5*atan2(m->prior[1],m->prior[0])+out->radians;
    angle=atan2(sin(angle),cos(angle));
    double to_x=atan2(fabs(sin(angle)),fabs(cos(angle)))*57.29577951308232;
    out->family_margin_deg=fabs(to_x-45);
    if(out->family_margin_deg<=ASM_FIBRE_TIE_DEG)return;
    out->family_established=1;
    if(to_x>45)out->radians+=1.57079632679489661923;
    /* The known scroll fixes a line, not reading direction. Retain the
     * equivalent half-turn nearest the current presentation frame. */
    if(out->radians>1.57079632679489661923)out->radians-=3.14159265358979323846;
}

static void afg_apply(const double *uv,double *trial,size_t nv,const double origin[2],double radians)
{
    double c=cos(radians),s=sin(radians);
    for(size_t v=0;v<nv;v++){
        double x=uv[2*v]-origin[0],y=uv[2*v+1]-origin[1];
        trial[2*v]=origin[0]+c*x-s*y;trial[2*v+1]=origin[1]+s*x+c*y;
    }
}
