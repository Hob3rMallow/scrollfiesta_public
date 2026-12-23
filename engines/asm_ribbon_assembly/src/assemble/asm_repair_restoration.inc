/* Full original-vertex restoration from c3_seam_restoration.restore_support:
 * original-area symmetric Dirichlet, physical Huber seams and a source-scaled
 * boundary barrier. Incremental variables eliminate the immutable source gauge.
 * Original-face/contact guards decide acceptance independently of the QP. */
/* The next QP case number, or 0 once the limit is reached. Restorations may
 * run concurrently (bottom-up parallel corrections), so numbering is serial. */
static int ars_qp_case_number(void)
{
    int number=0;
#pragma omp critical(apr_qp_cases)
    {if(ars_qp_cases<ARS_QP_CASE_LIMIT)number=++ars_qp_cases;}
    return number;
}

typedef struct ArsBoundary ArsBoundary;
typedef struct ArsCoordinates ArsCoordinates;
typedef struct ArsStretch ArsStretch;
typedef struct ArsHash {uint64_t key;int index;} ArsHash;
typedef struct ArsProblem {
    Arena_T arena;AprSolver *s;ArsBoundary *boundary;
    ArsCoordinates *coordinates;ArsHash *hslots;size_t hcapacity;
    ArsStretch *stretch;
    AlqMatrix h,a;int *id,n,m,capacity,derivatives;
    double *gradient,*diagonal,*upper,*answer;
    double bound,energy,violation,stretch_energy;
} ArsProblem;

#include "asm_repair_restoration_coordinates.inc"

static double ars_cross(const double a[2],const double b[2])
{return a[0]*b[1]-a[1]*b[0];}
static void ars_roots(double a,double b,double c,double roots[2])
{
    roots[0]=roots[1]=INFINITY;double scale=fmax(1,fmax(fabs(a),fmax(fabs(b),fabs(c))));
    if(fabs(a)<=16*DBL_EPSILON*scale){if(fabs(b)>16*DBL_EPSILON*scale)roots[0]=-c/b;return;}
    double disc=b*b-4*a*c;if(disc<0)return;
    double q=-.5*(b+(b>=0?1:-1)*sqrt(disc));
    if(q){roots[0]=q/a;roots[1]=c/q;}else roots[0]=-b/(2*a);
}
static void ars_psd4(double h[16])
{
    double v[16]={1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1};
    for(int iteration=0;iteration<96;iteration++){
        int p=0,q=1;double largest=fabs(h[1]),scale=1;
        for(int i=0;i<4;i++){scale=fmax(scale,fabs(h[5*i]));for(int j=i+1;j<4;j++)if(fabs(h[4*i+j])>largest){p=i;q=j;largest=fabs(h[4*i+j]);}}
        if(largest<=8*DBL_EPSILON*scale)break;
        double tau=(h[5*q]-h[5*p])/(2*h[4*p+q]);
        double t=(tau>=0?1:-1)/(fabs(tau)+hypot(1,tau)),c=1/hypot(1,t),s=t*c;
        double app=h[5*p],aqq=h[5*q],apq=h[4*p+q];
        h[5*p]=app-t*apq;h[5*q]=aqq+t*apq;h[4*p+q]=h[4*q+p]=0;
        for(int k=0;k<4;k++){
            if(k!=p && k!=q){double x=h[4*k+p],y=h[4*k+q];h[4*k+p]=h[4*p+k]=c*x-s*y;h[4*k+q]=h[4*q+k]=s*x+c*y;}
            double x=v[4*k+p],y=v[4*k+q];v[4*k+p]=c*x-s*y;v[4*k+q]=s*x+c*y;
        }
    }
    double result[16]={0};
    for(int k=0;k<4;k++)for(int i=0;i<4;i++)for(int j=0;j<4;j++)
        result[4*i+j]+=v[4*i+k]*fmax(h[5*k],1e-7)*v[4*j+k];
    memcpy(h,result,sizeof result);
}
static double ars_sd(const double j[4],double area,double gradient[4],double hessian[16])
{
    double det=j[0]*j[3]-j[1]*j[2],square=0;
    if(!(det>1e-10))return INFINITY;
    for(int k=0;k<4;k++)square+=j[k]*j[k];
    double inv=1/det,d2=inv*inv,d3=d2*inv,d4=d3*inv,c[]={j[3],-j[2],-j[1],j[0]};
    if(gradient)for(int k=0;k<4;k++)gradient[k]=area*(2*j[k]*(1+d2)-2*c[k]*square*d3);
    if(hessian){
        const double hd[16]={0,0,0,1,0,0,-1,0,0,-1,0,0,1,0,0,0};
        for(int i=0;i<4;i++)for(int k=0;k<4;k++)
            hessian[4*i+k]=2*(1+d2)*(i==k)-4*d3*(j[i]*c[k]+c[i]*j[k])+6*square*d4*c[i]*c[k]-2*square*d3*hd[4*i+k];
        ars_psd4(hessian);for(int k=0;k<16;k++)hessian[k]*=area;
    }
    return area*(square*(1+d2)-4);
}

#include "asm_repair_restoration_stretch.inc"
static void ars_h(ArsProblem *p,int row,int col,double value)
{
    if(row<0 || col<0 || row<col || !value)return;
    if(row==col)p->diagonal[row]+=value;
    /* ConvexQp_solve consumes the native doubled normal convention. */
    if(p->coordinates)ars_hashed_entry(p,row,col,2*value);
    else alq_entry(&p->h,row,col,2*value);
}
static int ars_plane(ArsProblem *p,int count,const int *ids,const double *values,double upper)
{
    if(p->m==INT_MAX || !isfinite(upper))return 0;
    if(p->m==p->capacity){
        if(p->capacity>INT_MAX/2)return 0;int capacity=p->capacity?2*p->capacity:1024;
        double *next=realloc(p->upper,(size_t)capacity*sizeof(double));if(!next)return 0;
        p->upper=next;p->capacity=capacity;
    }
    for(int k=0;k<count;k++)if(ids[k]>=0)alq_entry(&p->a,p->m,ids[k],values[k]);
    /* A failed seam needs a nonzero correction: negative upper bounds stay. */
    p->upper[p->m++]=upper;return !p->a.failed;
}
static int ars_incident(const AprSolver *s,const AsmFieldSeam *seam)
{
    return seam->required && seam->complete && (!s->opts.fixed_charts ||
        !s->opts.fixed_charts[seam->a] || !s->opts.fixed_charts[seam->b]);
}

#include "asm_repair_restoration_boundary.inc"

/* (2026-11-02, vesuvius-c-4c; the user: "make sure we don't start with an unpinned model") The restoration's model
 * had only a 1e-8 relative ridge, so a component free to translate and rotate as a whole had almost no curvature
 * there: unconstrained steps of 14,172 vox, model values of -2e15, and active sets that grow by thousands of rows
 * to bound a motion the energy does not see. VES_ASSEMBLY_RESTORE_PROXIMAL=<factor> pins the model with the general
 * phase's own proximal mass (opts.proximal / opts.proximal_length^2, area/3 per vertex) times the factor. The mass
 * changes only the QP's curvature: seams stay hard constraints and acceptance uses the true energy. 0 / unset = off. */
static double ars_proximal_factor(void)
{
    static double factor=-1;
    if(factor<0){const char *e=getenv("VES_ASSEMBLY_RESTORE_PROXIMAL");double v=e && *e?strtod(e,NULL):0;factor=v>0 && isfinite(v)?v:0;}
    return factor;
}
static double ars_energy(ArsProblem *p,const double *uv,int derivatives)
{
    AprSolver *s=p->s;const AsmField *f=s->field;p->derivatives=derivatives;p->energy=p->stretch_energy=0;
    double proximal=derivatives?ars_proximal_factor()*s->opts.proximal/(s->opts.proximal_length*s->opts.proximal_length):0;
    if(s->opts.work_used)*s->opts.work_used+=(double)s->n_active;   /* deterministic work (VES_ASSEMBLY_WORK_ALLOWANCE) */
    if(derivatives){p->h.n=0;p->h.failed=0;if(p->hslots)memset(p->hslots,0,p->hcapacity*sizeof(ArsHash));memset(p->gradient,0,(size_t)p->n*sizeof(double));memset(p->diagonal,0,(size_t)p->n*sizeof(double));}
    for(size_t at=0;at<s->n_active;at++){
        size_t t=s->active_faces[at];const int32_t *face=f->faces+3*t;double j[4],lo,hi,det,gradient[4],hessian[16],g[6];
        if(!UvGuard_positive(uv,face))return INFINITY;
        AsmField_face(f,t,uv,j,&lo,&hi,&det);
        double energy=ars_sd(j,f->metric[t].area,derivatives?gradient:NULL,derivatives?hessian:NULL);
        if(!isfinite(energy))return INFINITY;p->energy+=energy;
        if(p->stretch){
            double sg[4],sh[16],value=ars_stretch_face(p->stretch+at,j,f->metric[t].area,derivatives?sg:NULL,derivatives?sh:NULL);
            if(!isfinite(value))return INFINITY;p->stretch_energy+=value;
            if(derivatives){for(int k=0;k<4;k++)gradient[k]+=sg[k];for(int k=0;k<16;k++)hessian[k]+=sh[k];}
        }
        if(!derivatives)continue;
        apr_gradient_basis(f->metric+t,g);ArsStencil stencil={0};
        for(int a=0;a<3;a++)if(!ars_stencil_add(p,&stencil,face[a],g[2*a],g[2*a+1]))return INFINITY;
        for(int a=0;a<stencil.n;a++)for(int d=0;d<2;d++){
            int row=stencil.id[a]+d,k=2*d;p->gradient[row]+=stencil.x[a]*gradient[k]+stencil.y[a]*gradient[k+1];
            for(int b=0;b<stencil.n;b++)for(int e=0;e<2;e++){
                int col=stencil.id[b]+e,q=2*e;if(row<col)continue;
                double h=stencil.x[a]*(hessian[4*k+q]*stencil.x[b]+hessian[4*k+q+1]*stencil.y[b])+
                         stencil.y[a]*(hessian[4*(k+1)+q]*stencil.x[b]+hessian[4*(k+1)+q+1]*stencil.y[b]);
                ars_h(p,row,col,h);
            }
        }
        if(proximal>0){   /* the pinned model (ars_proximal_factor): lumped mass, area/3 per vertex */
            double mass=proximal*f->metric[t].area/3;
            for(int a=0;a<3;a++){
                ArsStencil vertex={0};if(!ars_stencil_add(p,&vertex,face[a],1,0))return INFINITY;
                for(int i=0;i<vertex.n;i++)for(int j=0;j<vertex.n;j++)for(int d=0;d<2;d++){
                    int row=vertex.id[i]+d,col=vertex.id[j]+d;if(row<col)continue;
                    ars_h(p,row,col,mass*vertex.x[i]*vertex.x[j]);
                }
            }
        }
    }
    for(size_t i=0;i<f->n_seams;i++)if(ars_incident(s,f->seams+i)){
        const AsmFieldSeam *seam=f->seams+i;
        for(size_t at=0;at<seam->count;at++){
            const AsmWitness *w=f->witness+seam->first+at;
            if(!w->valid || !(w->weight>0))return INFINITY;
            for(int side=0;side<2;side++){
                double residual[2],influence;AsmField_residual(w,side,uv,residual);
                p->energy+=16*w->weight*apr_seam_penalty(residual,&influence);
                if(!derivatives)continue;double weight=16*w->weight*influence;ArsStencil stencil={0};
                for(int a=0;a<4;a++)if(!ars_stencil_add(p,&stencil,w->vertex[side][a],w->coefficient[side][a],0))return INFINITY;
                for(int a=0;a<stencil.n;a++)for(int d=0;d<2;d++){
                    int row=stencil.id[a]+d;double ca=stencil.x[a];
                    p->gradient[row]+=weight*ca*residual[d];
                    for(int b=0;b<stencil.n;b++)ars_h(p,row,stencil.id[b]+d,weight*ca*stencil.x[b]);
                }
            }
        }
    }
    /* Match the reference ordering: regularize the material/seam normal before
     * adding the positive boundary Hessian. */
    if(derivatives)for(int i=0;i<p->n;i++)ars_h(p,i,i,1e-8*fmax(p->diagonal[i],1));
    if(!ars_boundary_energy(p,uv) || (derivatives && p->h.failed))return INFINITY;
    return p->energy+p->stretch_energy;
}
static double ars_violation(const ArsProblem *p,const double *uv)
{
    const AprSolver *s=p->s;const AsmField *f=s->field;double violation=0;
    for(size_t i=0;i<f->n_seams;i++)if(ars_incident(s,f->seams+i)){
        const AsmFieldSeam *seam=f->seams+i;
        for(size_t k=0;k<seam->count;k++)for(int side=0;side<2;side++){
            double r[2];AsmField_residual(f->witness+seam->first+k,side,uv,r);
            for(int q=0;q<16;q++){double angle=q*(6.2831853071795864769/16);violation=fmax(violation,cos(angle)*r[0]+sin(angle)*r[1]-p->bound);}
        }
    }
    return violation;
}
static int ars_constraints(ArsProblem *p)
{
    const AprSolver *s=p->s;const AsmField *f=s->field;double maximum=0;
    for(size_t i=0;i<2*f->nv;i++)maximum=fmax(maximum,fabs(f->uv[i]));
    double margin=fmax(1e-4,8*(nextafter(maximum,INFINITY)-maximum));
    if(!(margin<ASM_SEAM_TOLERANCE_VOX))return 0;p->bound=(ASM_SEAM_TOLERANCE_VOX-margin)*cos(3.14159265358979323846/16);
    p->m=0;p->a.n=0;p->a.failed=0;
    for(size_t i=0;i<f->n_seams;i++)if(ars_incident(s,f->seams+i)){
        const AsmFieldSeam *seam=f->seams+i;
        for(size_t k=0;k<seam->count;k++)for(int side=0;side<2;side++){
            const AsmWitness *w=f->witness+seam->first+k;double r[2];AsmField_residual(w,side,f->uv,r);
            ArsStencil stencil={0};
            for(int a=0;a<4;a++)if(!ars_stencil_add(p,&stencil,w->vertex[side][a],w->coefficient[side][a],0))return 0;
            for(int q=0;q<16;q++){
                double angle=q*(6.2831853071795864769/16),normal[]={cos(angle),sin(angle)},value[2*ARS_STENCIL_MAX];int ids[2*ARS_STENCIL_MAX];
                for(int a=0;a<stencil.n;a++)for(int d=0;d<2;d++){
                    ids[2*a+d]=stencil.id[a]+d;value[2*a+d]=stencil.x[a]*normal[d];
                }
                if(!ars_plane(p,2*stencil.n,ids,value,p->bound-normal[0]*r[0]-normal[1]*r[1]))return 0;
            }
        }
    }
    return 1;
}
static double ars_jacobian_limit(const AprSolver *s)
{
    const AsmField *f=s->field;double limit=INFINITY;
    for(size_t at=0;at<s->n_active;at++){
        size_t t=s->active_faces[at];double j[4],dj[4],lo,hi,det,roots[2];
        AsmField_face(f,t,f->uv,j,&lo,&hi,&det);if(!(det>1e-10))return 0;
        AsmField_face(f,t,s->direction,dj,&lo,&hi,&det);
        double a=dj[0]*dj[3]-dj[1]*dj[2],b=dj[0]*j[3]+j[0]*dj[3]-dj[1]*j[2]-j[1]*dj[2];
        ars_roots(a,b,j[0]*j[3]-j[1]*j[2]-1e-10,roots);
        for(int k=0;k<2;k++)if(roots[k]>0 && isfinite(roots[k]))limit=fmin(limit,roots[k]);
    }
    return limit;
}
typedef struct ArsRank {int provisional;size_t bad_faces,bad_seams;double metric,seam,stretch,energy;} ArsRank;
static ArsRank ars_rank(AprSolver *s,double energy)
{
    const AsmField *f=s->field;ArsRank rank={0};rank.energy=energy;apr_checkpoint(s);
    for(size_t at=0;at<s->n_active;at++){
        size_t t=s->active_faces[at];double ratio=s->opts.connection_metric_ratio;
        rank.bad_faces+=ratio>1 ? !AsmMetric_connection_bound(s->lo[t],s->hi[t],ratio) : !AsmMetric_within25(s->lo[t],s->hi[t]);
        rank.stretch=fmax(rank.stretch,fmax((ratio>1?1/ratio:.75)/s->lo[t]-1,s->hi[t]/(ratio>1?ratio:1.25)-1));
    }
    for(size_t c=0;c<f->run->n_charts;c++)if(s->area[c]>0 && (!s->opts.fixed_charts || !s->opts.fixed_charts[c])){
        double failure=s->opts.connection_metric_ratio>1?0:
            fmax(0,ASM_CHART_WITHIN10_MIN_FRACTION-s->within10[c]/s->area[c])+fmax(0,.99-s->within25[c]/s->area[c]);
        rank.metric+=failure;rank.provisional|=failure>0;
    }
    for(size_t i=0;i<f->n_seams;i++)if(ars_incident(s,f->seams+i)){
        const AsmSeamMeasure *m=s->seam+i;rank.provisional|=!m->pass;rank.bad_seams+=!m->pass;
        rank.seam+=m->mass>0?fmax(0,m->rms-ASM_SEAM_TOLERANCE_VOX)+fmax(0,.9-m->support/m->mass):INFINITY;
    }
    return rank;
}
static int ars_better(ArsRank a,ArsRank b,int stretch)
{
    if(a.provisional!=b.provisional)return a.provisional<b.provisional;
    if(a.metric!=b.metric)return a.metric<b.metric;
    if(a.seam!=b.seam)return a.seam<b.seam;
    if(stretch && a.stretch!=b.stretch)return a.stretch<b.stretch;
    return a.energy<b.energy;
}
static int ars_archive_safe(ArsProblem *p,const double *initial)
{
    /* Python restoration explores valid, separated fields before ranking its
     * archive. Applying the local/global metric guard to each Newton step
     * changes that solve and can prevent stretch recovery. The normal C
     * pipeline still retains only an archive that preserves its entry gates.
     * Each accepted segment already passed the continuous source/boundary
     * checks; the straight chord from the entry field is not its trajectory. */
    AprSolver *s=p->s;AsmField *f=s->field;
    double *working=f->uv,*trial=s->trial;f->uv=(double *)initial;s->trial=working;
    apr_checkpoint(s);int safe=apr_guard_mode(s,NULL,0,0);
    f->uv=working;s->trial=trial;return safe;
}
#include "asm_repair_initialization.inc"

typedef struct ArsArchive {
    double *initial,*best;ArsRank best_rank,encoded_rank;
    int initialized,has_encoded;
} ArsArchive;
static int ars_stretch_complete(const ArsArchive *archive)
{
    /* The unseparated entry can have good metrics and seams but contacts.
     * Its infinite energy is not a retained, separated restoration result. */
    const ArsRank *r=&archive->best_rank;
    return archive->initialized && isfinite(r->energy) &&
        !r->provisional && !r->bad_faces && !r->bad_seams;
}
static void ars_remember(ArsProblem *p,ArsArchive *archive,ArsRank rank,ArsRank *level_best,int stretch)
{
    if(ars_better(rank,*level_best,stretch))*level_best=rank;
    /* Preserve Python's area-feasible archive for level/phase decisions. It
     * never bypasses the independent guard on the field C will install. */
    if(!rank.provisional && (!archive->has_encoded || ars_better(rank,archive->encoded_rank,stretch))){
        archive->encoded_rank=rank;archive->has_encoded=1;
    }
    if(ars_better(rank,archive->best_rank,stretch) && ars_archive_safe(p,archive->initial)){
        archive->best_rank=rank;memcpy(archive->best,p->s->field->uv,2*p->s->field->nv*sizeof(double));
    }
}
/* (2026-11-02) The closure ladder's measured pace (opts.restore_progress; ASM_RESTORATION_PROGRESS_*). Records the
 * seam violation after an accepted closure step and reports whether, carried at the geometric pace of the last
 * `window` accepted steps through every closure iteration the ladder has left (all remaining levels at their full
 * budget), it would still exceed `vox`. The last iteration of the ladder is never judged: it ends there anyway. */
static int ars_progress_record(AprSolver *s,double before,double after,int iteration,int budget)
{
    const AsmRepairOpts *o=&s->opts;enum{RING=32};
    if(!s->restore_n){s->restore_viol[0]=before;s->restore_n=1;}
    s->restore_viol[s->restore_n%RING]=after;s->restore_n++;
    if(!(before>1e-6) || !(after>1e-6) || budget<=0)return 0;
    size_t steps=s->restore_n-1,least=(size_t)(o->restore_progress_min_steps>1?o->restore_progress_min_steps:1);
    if(steps<least)return 0;
    size_t window=(size_t)(o->restore_progress_window>1?o->restore_progress_window:1);
    if(window>steps)window=steps;
    if(window>RING-1)window=RING-1;
    double then=s->restore_viol[(s->restore_n-1-window)%RING];
    if(!(then>0) || !isfinite(then) || !isfinite(after))return 0;
    long remaining=(long)(budget-(iteration+1))+(long)budget*(long)(s->restore_levels-1-s->restore_level);
    if(remaining<=0)return 0;
    double pace=pow(after/then,1.0/(double)window);
    return after*pow(pace,(double)remaining)>o->restore_progress_vox;
}
/* (2026-11-05, vesuvius-c-4c; the user via vesuvius-c-28: "Let's pay the damned nanosecond", then "Yes, get things fast,
 * please") Whether a closure QP that the active set refused ends the ladder (opts.restore_work_stop,
 * ASM_RESTORATION_WORK_CAP_STOP): a closure step (not the stretch) whose QP ran to its step-work cap (ASQP_MAX_STEP_WORK,
 * reason ASQP_REASON_TIME while the solve's own deadline has not passed) gets no step, as a stall ends a level. Before, an
 * OSQP fallback solved the same QP and the ladder went on: on the PHerc1203 core crop (32481) one complete-component join
 * restoration (213,650 coordinates) ran six capped QPs of ~1,250 s each, 7,530 s, before its measured pace ended it, and
 * its join was refused (conflicts 1 -> 1). A deadline-stopped solve (reason TIME after the deadline) is unchanged. */
static int ars_work_cap_ends(const AprSolver *s,int stretch,int solved,int reason)
{
    return s->opts.restore_work_stop && !stretch && !solved && reason==ASQP_REASON_TIME && !apr_expired(&s->opts);
}
/* The setting for the bottom-up's restorations (wherever they set opts.restore_progress): ASM_RESTORATION_WORK_CAP_STOP,
 * VES_ASSEMBLY_RESTORE_WORK_STOP=0 the A/B control, =1 on. */
static int ars_work_stop_setting(void)
{
    const char *e=getenv("VES_ASSEMBLY_RESTORE_WORK_STOP");
    return e && *e?*e!='0':ASM_RESTORATION_WORK_CAP_STOP;
}
/* Diagnostic only, default off: VES_ASSEMBLY_RESTORE_QP_STEP_WORK=<steps x coordinates> gives every restoration QP outside a
 * work allowance that smaller step-work cap, so a short run (0358 C4) exercises the capped path the crop meets once in
 * eight hours. It changes results; never set it in a production run. */
static double ars_qp_step_work_test(void)
{
    static double value=-1;
    if(value<0){const char *e=getenv("VES_ASSEMBLY_RESTORE_QP_STEP_WORK");double v=e && *e?strtod(e,NULL):0;value=v>0 && isfinite(v)?v:0;}
    return value;
}
static int ars_level(AprSolver *s,double grid,int budget,int stretch,ArsArchive *archive,ArsRank *level_best)
{
    AsmField *f=s->field;ArsProblem p={0};p.arena=Arena_new();p.s=s;int rc=0;size_t bytes=2*f->nv*sizeof(double);
    if(!ars_coordinates_new(&p,grid)){rc=-1;goto done;}
    if(!p.n)goto done;
    p.gradient=ARENA_ALLOC(p.arena,(size_t)p.n*sizeof(double));p.diagonal=ARENA_ALLOC(p.arena,(size_t)p.n*sizeof(double));
    p.answer=ARENA_ALLOC(p.arena,(size_t)p.n*sizeof(double));double *target=ARENA_ALLOC(p.arena,(size_t)p.n*sizeof(double));
    if(!ars_boundary_new(&p)){rc=-1;goto done;}
    double energy=ars_energy(&p,f->uv,0);
    if(!isfinite(energy)){fprintf(stderr,"[assemble restoration] deferred: initial boundary is not strictly separated\n");rc=1;goto done;}
    *level_best=ars_rank(s,energy);
    if(!archive->initialized){archive->best_rank=*level_best;archive->initialized=1;}
    ars_remember(&p,archive,*level_best,level_best,stretch);
    if(archive->has_encoded && ars_better(archive->encoded_rank,*level_best,stretch))*level_best=archive->encoded_rank;
    if(stretch)p.stretch=ARENA_CALLOC(p.arena,s->n_active,sizeof(ArsStretch));
    ArsPressure pressure={0};pressure.weight=1;
    s->stats->restoration_levels++;
    if(stretch)s->stats->stretch_levels++;
    if((size_t)p.n>s->stats->restoration_max_coordinates)s->stats->restoration_max_coordinates=(size_t)p.n;
    fprintf(stderr,"[assemble restoration] %d coordinates, grid %.9g, %zu original moving faces, phase %s\n",p.n,grid,s->n_active,stretch?"stretch":"closure");
    /* The binding rows of one closure iteration seed the next: the row layout
     * is fixed within a level (seams, witnesses, sides, sixteen angles) and
     * consecutive solves bind nearly the same set. */
    enum { ARS_WARM_CAP=8192 };
    int *warm=ARENA_ALLOC(p.arena,ARS_WARM_CAP*sizeof(int)),nwarm=0,warm_m=-1;
    for(int iteration=0;(budget<=0 || iteration<budget) && !apr_expired(&s->opts);iteration++){
        if(stretch && ars_stretch_complete(archive)){
            fprintf(stderr,"[assemble stretch] retained original faces and required seams pass after %d steps\n",iteration);
            break;
        }
        double stretch_violation=0;
        if(stretch && !ars_stretch_begin(&p,&pressure,&stretch_violation)){rc=-1;break;}
        double before=ars_energy(&p,f->uv,1);
        double base_before=p.energy;
        if(!isfinite(before) || !ars_constraints(&p)){rc=-1;break;}
        for(int i=0;i<p.n;i++)target[i]=-2*p.gradient[i];
        s->stats->restoration_trials++;
        int solved=0;double qp_t0=ves_clock_sec();
        int tr_steps=-1,tr_active=-1;double tr_qp=0; /* diagnostic trace only (apr_trace_on) */
#if ASM_RESTORATION_ACTIVE_SET
        {
            /* The step is the exact optimum of the linearised model on ONE
             * Cholesky factor of H; the cost scales with the binding rows. */
            ActiveSetQpStats qs;ActiveSetQpFactor_T fac=NULL;double model=0;
            int factored=ActiveSetQp_factor(p.n,p.h.n,p.h.row,p.h.col,p.h.value,&fac,&qs);
            int modelled=factored && ActiveSetQp_model(fac,target,&model);
            if(modelled && model< -ASM_RESTORATION_MODEL_LIMIT*fmax(1.0,fabs(base_before))){
                fprintf(stderr,"[assemble restoration] iteration %d: linearised model ill-posed (value %.3g against energy %.6g, ridge %d); level ends\n",iteration+1,model,base_before,qs.ridge_retries);
                ActiveSetQp_free(&fac);break;
            }
            if(factored)ActiveSetQp_limit(fac,ASM_RESTORATION_MODEL_LIMIT*fmax(1.0,fabs(base_before)));
            if(p.m!=warm_m){nwarm=0;warm_m=p.m;}
            int *seed_copy=NULL,seeds=0; /* diagnostic QP dump only (apr_qp_dump_dir) */
            if(apr_qp_dump_dir()){seed_copy=ARENA_ALLOC(p.arena,ARS_WARM_CAP*sizeof(int));seeds=nwarm;memcpy(seed_copy,warm,(size_t)nwarm*sizeof(int));}
            /* (2026-11-02) under a work allowance the QP may spend what remains of it (counted below as steps x n / 2) */
            if(s->opts.work_limit>0 && s->opts.work_used)ActiveSetQp_step_work(2*fmax(s->opts.work_limit-*s->opts.work_used,1.0));
            else if(ars_qp_step_work_test()>0)ActiveSetQp_step_work(ars_qp_step_work_test());   /* diagnostic only (default off) */
            solved=factored && ActiveSetQp_solve_warm(fac,target,p.m,p.a.n,p.a.row,p.a.col,p.a.value,p.upper,p.answer,&qs,warm,&nwarm,ARS_WARM_CAP);
            ActiveSetQp_step_work(0);
            if(!solved)nwarm=0;
            ActiveSetQp_free(&fac);
            if(!solved && qs.reason==ASQP_REASON_ILLPOSED){
                fprintf(stderr,"[assemble restoration] iteration %d: linearised model ill-posed (objective passed %.3g x energy %.6g after %d steps, %.2f s; n %d, rows %d, ridge %d, unconstrained value %.3g); level ends\n",
                    iteration+1,ASM_RESTORATION_MODEL_LIMIT,base_before,qs.iterations,ves_clock_sec()-qp_t0,p.n,p.m,qs.ridge_retries,modelled?model:0.0);
                int number=apr_case_dir?ars_qp_case_number():0;
                if(number){
                    char path[1024];
                    if(snprintf(path,sizeof path,"%s/stage6_qp_illposed_%d.bin",apr_case_dir,number)<(int)sizeof path)
                        fprintf(stderr,"[assemble restoration] QP case %s: %s\n",ActiveSetQp_write_case(path,p.n,p.h.n,p.h.row,p.h.col,p.h.value,target,p.m,p.a.n,p.a.row,p.a.col,p.a.value,p.upper)==0?"written":"NOT written",path);
                }
                break;
            }
            double qp_seconds=ves_clock_sec()-qp_t0;
            tr_steps=qs.iterations;tr_active=qs.active;tr_qp=qp_seconds;
            /* (2026-11-02) deterministic work (VES_ASSEMBLY_WORK_ALLOWANCE): a QP step costs about two triangular solves
             * on p.n coordinates; at n 65k one step took ~20 ms = ~40k evaluated faces, so steps x n / 2 */
            if(s->opts.work_used)*s->opts.work_used+=0.5*(double)(qs.iterations+qs.warm+1)*(double)p.n;
            /* (2026-11-02) refused slow solves are dumped too (file name ..._refused), the cases a progress-based stop
             * must end early, beside the solved ones it must leave alone */
            if(seed_copy && qp_seconds>apr_qp_dump_slow()){
                int number=apr_qp_dump_number();
                if(number){
                    char path[1024],wpath[1100];
                    if(snprintf(path,sizeof path,"%s/qp_%d_n%d%s.bin",apr_qp_dump_dir(),number,p.n,solved?"":"_refused")<(int)sizeof path &&
                       ActiveSetQp_write_case(path,p.n,p.h.n,p.h.row,p.h.col,p.h.value,target,p.m,p.a.n,p.a.row,p.a.col,p.a.value,p.upper)==0){
                        snprintf(wpath,sizeof wpath,"%s.warm",path);FILE *fp=fopen(wpath,"wb");
                        if(fp){fwrite(&seeds,sizeof seeds,1,fp);if(seeds)fwrite(seed_copy,sizeof(int),(size_t)seeds,fp);fclose(fp);}
                        fprintf(stderr,"[assemble restoration] QP dump %s (%d seeds, %.2f s, %s after %d steps)\n",path,seeds,qp_seconds,
                            solved?"solved":"refused",qs.iterations);
                    }
                }
            }
            fprintf(stderr,"[assemble restoration] active-set QP: n %d, nnz %d, rows %d, active %d, warm %d, steps %d, dropped %d, ridge %d, model %.3g, factor %.2f s, solves %.2f s, total %.2f s%s%s\n",
                p.n,p.h.n,p.m,qs.active,qs.warm,qs.iterations,qs.dropped,qs.ridge_retries,modelled?model:0.0,qs.factor_seconds,qs.solve_seconds,qp_seconds,solved?"":" -> REFUSED: ",solved?"":ActiveSetQp_reason(qs.reason));
            /* A refused or slow solve is written out whole, so it can be replayed
             * in seconds (sheet_assemble --qp-case) instead of forty minutes in. */
            int number=(!solved || qp_seconds>ARS_QP_CASE_SLOW_SECONDS) && apr_case_dir?ars_qp_case_number():0;
            if(number){
                char path[1024];
                if(snprintf(path,sizeof path,"%s/stage6_qp_%s_%d.bin",apr_case_dir,solved?"slow":"refused",number)<(int)sizeof path)
                    fprintf(stderr,"[assemble restoration] QP case %s: %s\n",ActiveSetQp_write_case(path,p.n,p.h.n,p.h.row,p.h.col,p.h.value,target,p.m,p.a.n,p.a.row,p.a.col,p.a.value,p.upper)==0?"written":"NOT written",path);
            }
            /* (2026-11-05) a step-work-capped closure QP ends the ladder here (ars_work_cap_ends): no OSQP fallback */
            if(ars_work_cap_ends(s,stretch,solved,qs.reason)){
                fprintf(stderr,"[assemble restoration] iteration %d: the active-set QP reached its step-work cap after %d steps (n %d, %.2f s); the restoration ends\n",
                    iteration+1,qs.iterations,p.n,qp_seconds);
                s->restore_hopeless=1;s->stats->restoration_work_stops++;
                break;
            }
            if(!solved)solved=ConvexQp_solve(p.n,p.h.n,p.h.row,p.h.col,p.h.value,target,p.m,p.a.n,p.a.row,p.a.col,p.a.value,p.upper,p.answer);
        }
#else
        solved=ConvexQp_solve(p.n,p.h.n,p.h.row,p.h.col,p.h.value,target,p.m,p.a.n,p.a.row,p.a.col,p.a.value,p.upper,p.answer);
        fprintf(stderr,"[assemble restoration] OSQP: n %d, nnz %d, rows %d, %.2f s\n",p.n,p.h.n,p.m,ves_clock_sec()-qp_t0);
#endif
        if(!solved){
            fprintf(stderr,"[assemble restoration] iteration %d: QP refused\n",iteration+1);break;
        }
        ars_coordinate_direction(&p,s->direction);double slope=0;
        for(int i=0;i<p.n;i++)slope+=p.gradient[i]*p.answer[i];
        double old_violation=ars_violation(&p,f->uv),limit=fmin(ars_jacobian_limit(s),ars_boundary_limit(&p,f->uv,s->direction));
        double alpha=fmin(1,.8*limit),violation=old_violation,after=before,base_after=base_before;int accepted=0;s->rigid=0;
        for(int backtrack=0;backtrack<30 && alpha>=1e-12;backtrack++,alpha*=.5){
            memcpy(s->trial,f->uv,bytes);
            for(size_t v=0;v<f->nv;v++)if(p.id[v]>=0)for(int d=0;d<2;d++)s->trial[2*v+d]=f->uv[2*v+d]+alpha*s->direction[2*v+d];
            if(!memcmp(s->trial,f->uv,bytes))break;
            violation=ars_violation(&p,s->trial);
            if(old_violation>1e-6?!(violation<old_violation*(1-1e-4*alpha)):violation>1e-6)continue;
            AsmContactStats contacts={0};
            if(AsmContacts_measure(f->contacts,s->trial,NULL,NULL,NULL,&contacts) || contacts.pairs)continue;
            after=ars_energy(&p,s->trial,0);
            if(!isfinite(after) || (old_violation<=1e-6 && !(slope<0 && after<=before+1e-4*alpha*slope)))continue;
            base_after=p.energy;accepted=1;break;
        }
        fprintf(stderr,"[assemble restoration] iteration %d: violation %.9g -> %.9g, objective %.9g -> %.9g, alpha %.9g, accepted %d\n",
            iteration+1,old_violation,accepted?violation:old_violation,base_before,accepted?base_after:base_before,alpha,accepted);
        if(stretch)fprintf(stderr,"[assemble stretch] pressure %.9g, violation %.9g, merit %.9g -> %.9g\n",pressure.weight,stretch_violation,before,accepted?after:before);
        if(apr_trace_on())fprintf(stderr,"[restore trace] %s it stretch %d grid %.9g n %d m %d iter %d viol %.9g %.9g obj %.9g %.9g alpha %.9g limit %.9g acc %d qp_steps %d active %d qp_s %.3f t %.3f\n",
            apr_trace_key,stretch,grid,p.n,p.m,iteration+1,old_violation,accepted?violation:old_violation,base_before,accepted?base_after:base_before,
            alpha,limit,accepted,tr_steps,tr_active,tr_qp,ves_clock_sec());
        if(!accepted){
            if(stretch && old_violation<=1e-6 && ars_pressure_increase(&pressure,stretch_violation)){
                s->stats->stretch_pressure_increases++;continue;
            }
            break;
        }
        memcpy(f->uv,s->trial,bytes);s->stats->restoration_steps++;if(stretch)s->stats->stretch_steps++;
        ArsRank rank=ars_rank(s,base_after);
        if(apr_trace_on())fprintf(stderr,"[restore trace] %s rank iter %d bad_faces %zu bad_seams %zu provisional %d metric %.9g seam %.9g\n",
            apr_trace_key,iteration+1,rank.bad_faces,rank.bad_seams,rank.provisional,rank.metric,rank.seam);
        if(stretch)fprintf(stderr,"[stretch endpoint] %d,%zu,%zu,%.17g,%.17g,%.17g,%d\n",
            iteration+1,rank.bad_faces,rank.bad_seams,rank.metric,rank.seam,rank.stretch,rank.provisional);
        ars_remember(&p,archive,rank,level_best,stretch);
        if(!stretch && s->opts.restore_progress && ars_progress_record(s,old_violation,violation,iteration,budget) &&
           rank.bad_seams && level_best->bad_seams){
            s->restore_hopeless=1;s->stats->restoration_progress_stops++;
            fprintf(stderr,"[assemble restoration] iteration %d: violation %.9g, %zu failing seams after %zu closure steps; at its measured pace the ladder ends above %.3g vox: the restoration ends\n",
                iteration+1,violation,rank.bad_seams,s->restore_n-1,s->opts.restore_progress_vox);
            break;
        }
        if(alpha<ASM_RESTORATION_STALL_ALPHA){
            fprintf(stderr,"[assemble restoration] iteration %d: alpha %.3g is a stall; level ends\n",iteration+1,alpha);break;
        }
        if(!stretch && old_violation>1e-6 && old_violation-violation<ASM_RESTORATION_STALL_PROGRESS*old_violation && !(base_after<base_before)){
            fprintf(stderr,"[assemble restoration] iteration %d: violation %.9g -> %.9g and energy not reduced is a stall; level ends\n",iteration+1,old_violation,violation);break;
        }
    }
    if(archive->has_encoded)*level_best=archive->encoded_rank;
    fprintf(stderr,"[assemble restoration] level retained: area %s, bad faces %zu, failed seams %zu; continuing from last valid iterate\n",
        level_best->provisional?"provisional":"passed",level_best->bad_faces,level_best->bad_seams);
    if(apr_trace_on())fprintf(stderr,"[restore trace] %s level_end stretch %d grid %.9g budget %d provisional %d bad_faces %zu bad_seams %zu t %.3f\n",
        apr_trace_key,stretch,grid,budget,level_best->provisional,level_best->bad_faces,level_best->bad_seams,ves_clock_sec());
done:
    if(p.boundary)free(p.boundary->edges);if(p.coordinates)free(p.coordinates->weights);
    free(p.hslots);alq_free(&p.h);alq_free(&p.a);free(p.upper);Arena_dispose(&p.arena);
    return rc;
}
static int ars_recover_stretch(AprSolver *s,ArsArchive *archive,ArsRank *level_best)
{
    /* Pressure responds to measured violation; work ends at a qualified
     * retained field, a failed/stalled step, or the shared wall deadline.
     * A standalone caller has a finite allowance too. Never extend an outer
     * deadline, and restore both solver deadlines for the remaining phases. */
    double started=ves_clock_sec(),outer=s->opts.deadline;
    if(!s->opts.work_budget && !(outer>0))s->opts.deadline=started+ASM_RESTORATION_STRETCH_SECONDS;
    ConvexQp_deadline(s->opts.deadline);ActiveSetQp_deadline(s->opts.deadline);
    /* A fixed number of numerical steps is independent of disk waits and
     * processor scheduling. Existing feasibility and stall checks end early. */
    int rc=ars_level(s,0,s->opts.work_budget?64:0,1,archive,level_best);
    fprintf(stderr,"[assemble stretch] elapsed %.3f s, retained %s%s\n",ves_clock_sec()-started,
        ars_stretch_complete(archive)?"qualified":"partial",apr_expired(&s->opts)?", deadline":"");
    s->opts.deadline=outer;ConvexQp_deadline(outer);ActiveSetQp_deadline(outer);return rc;
}
static int apr_restore_source(AprSolver *s)
{
    if(!s->opts.iterations || !s->opts.closure_iterations || !s->n_active || apr_expired(&s->opts))return 0;
    int mode=s->opts.restoration_only;
    if(s->contacts.pairs && mode!=0 && mode!=2 && mode!=6){s->stats->restoration_skipped_contacts++;return 0;}
    AsmField *f=s->field;if(f->nv>(size_t)INT_MAX/2)return -1;
    Arena_T arena=Arena_new();size_t bytes=2*f->nv*sizeof(double);ArsArchive archive={0};
    archive.initial=ARENA_ALLOC(arena,bytes);archive.best=ARENA_ALLOC(arena,bytes);
    memcpy(archive.initial,f->uv,bytes);memcpy(archive.best,f->uv,bytes);
    int rc=0,initialized=0;ArsRank level_best={0};
    if(s->contacts.pairs || mode==6){
        /* Discrete separation may temporarily open a protected seam. Keep
         * the original field and its gates outside that initialization. */
        archive.best_rank=ars_rank(s,INFINITY);archive.initialized=1;
        int separated=apr_initialize_retry(s,archive.initial,mode==6);
        if(separated<=0){s->stats->restoration_skipped_contacts++;rc=separated;goto done;}
        initialized=1;
    }
    s->restore_n=0;s->restore_hopeless=0;s->restore_level=0;s->restore_levels=1;
    if(mode==1 || mode==3)rc=ars_level(s,s->opts.restoration_grid_step,s->opts.closure_iterations,mode==3,&archive,&level_best);
    else{
        const double grids[]={8,4,0};
        s->restore_levels=3;
        for(int level=0;level<3 && !apr_expired(&s->opts);level++){
            s->restore_level=level;
            rc=ars_level(s,grids[level],s->opts.closure_iterations,0,&archive,&level_best);
            /* Zero-area border contact can also make the boundary barrier
             * singular. The touching query supplies those initial regions. */
            if(rc==1 && !level && !initialized){
                archive.best_rank=ars_rank(s,INFINITY);archive.initialized=1;
                int separated=apr_initialize_retry(s,archive.initial,0);
                if(separated<=0){rc=separated;goto done;}
                initialized=1;rc=ars_level(s,grids[level],s->opts.closure_iterations,0,&archive,&level_best);
            }
            if(rc || s->restore_hopeless || (!level_best.provisional && !level_best.bad_faces))break;
        }
        /* A ladder its measured pace ended (opts.restore_progress) still has failing seams: no stretch. */
        if(!rc && !s->restore_hopeless && archive.initialized && !level_best.bad_seams && (level_best.provisional || level_best.bad_faces))
            rc=ars_recover_stretch(s,&archive,&level_best);
    }
    /* The finer solve consumes the last valid iterate, while the retained
     * archive is always checked against the immutable outer entry field. */
done:
    memcpy(f->uv,archive.best,bytes);Arena_dispose(&arena);
    /* The retained archive can be far from the temporary separated field.
     * Restore the spatial partition as well as its exact coordinates. */
    if(AsmContacts_rebuild(f->contacts,f->uv))return -1;
    s->energy=apr_objective(s,f->uv,1,&s->contacts);return isfinite(s->energy) && rc>=0?0:-1;
}
