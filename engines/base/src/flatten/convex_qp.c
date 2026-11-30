#include "convex_qp.h"
#include "osqp.h"
#include "../common/ves_platform.h"
#include <math.h>
#ifdef _WIN32
#include <intrin.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct CqpEntry {int row,col;double value;} CqpEntry;
static int cqp_order(const void *a,const void *b)
{
    const CqpEntry *x=a,*y=b;if(x->col!=y->col)return(x->col>y->col)-(x->col<y->col);
    return(x->row>y->row)-(x->row<y->row);
}
static int cqp_csc(OSQPCscMatrix *out,int m,int n,int count,const int *row,const int *col,
                   const double *value,const double *scale,int hessian)
{
    memset(out,0,sizeof *out);out->m=m;out->n=n;out->nz=-1;
    CqpEntry *entries=malloc((size_t)(count?count:1)*sizeof *entries);if(!entries)return 0;
    int ok=0;
    for(int i=0;i<count;i++){
        if(row[i]<0 || row[i]>=m || col[i]<0 || col[i]>=n || !isfinite(value[i]) || (hessian && row[i]<col[i]))goto done;
        /* C's local/global Hessian and target are twice Python's normal. */
        double v=value[i]*scale[col[i]]*(hessian?.5*scale[row[i]]:1);
        if(!isfinite(v))goto done;
        entries[i]=(CqpEntry){hessian?col[i]:row[i],hessian?row[i]:col[i],v};
    }
    qsort(entries,(size_t)count,sizeof *entries,cqp_order);
    out->p=calloc((size_t)n+1,sizeof(OSQPInt));out->i=malloc((size_t)(count?count:1)*sizeof(OSQPInt));out->x=malloc((size_t)(count?count:1)*sizeof(OSQPFloat));
    if(!out->p || !out->i || !out->x)goto done;
    int used=0;
    for(int at=0;at<count;){int end=at+1;double sum=entries[at].value;
        while(end<count && entries[end].col==entries[at].col && entries[end].row==entries[at].row)sum+=entries[end++].value;
        if(!isfinite(sum))goto done;
        if(sum){out->i[used]=entries[at].row;out->x[used++]=sum;out->p[entries[at].col+1]++;}at=end;
    }
    for(int c=1;c<=n;c++)out->p[c]+=out->p[c-1];out->nzmax=used;ok=1;
done:
    free(entries);return ok;
}
static void cqp_free(OSQPCscMatrix *m){free(m->p);free(m->i);free(m->x);}
#ifndef CQP_MAX_ITER
#define CQP_MAX_ITER 1500
#endif
/* Diagnostic A/B (2026-10-12): VES_CQP_MAX_ITER=<n> overrides the non-initialization iteration cap (1..1e6),
 * to measure whether capped clearance solves turn joinable merges into stalled refusals. Read once. */
static int cqp_max_iter(void)
{
    static volatile int cached=0;
    if(!cached){
        const char *e=getenv("VES_CQP_MAX_ITER");long v=e&&*e?strtol(e,NULL,10):0;
        cached=v>0&&v<=1000000?(int)v:CQP_MAX_ITER;
    }
    return cached;
}
/* Iterations of solved (not capped) solves, by bucket: <100, <300, <1000, <2000, more. */
static volatile long long cqp_hist[5];
/* Diagnostic counters (process-wide): solves, ADMM iterations, solves that
 * stopped at max_iter, polished solves, seconds in setup + solve. */
static volatile long long cqp_n_solves,cqp_n_iter,cqp_n_maxiter,cqp_n_polished,cqp_n_usec,cqp_n_setup_usec;
static void cqp_add(volatile long long *p,long long v)
{
#ifdef _WIN32
    _InterlockedExchangeAdd64((volatile __int64 *)p,v);
#else
    __sync_fetch_and_add(p,v);
#endif
}
void ConvexQp_counts(long long out[11])
{
    out[0]=cqp_n_solves;out[1]=cqp_n_iter;out[2]=cqp_n_maxiter;out[3]=cqp_n_polished;out[4]=cqp_n_usec;out[5]=cqp_n_setup_usec;
    for(int k=0;k<5;k++)out[6+k]=cqp_hist[k];
}
/* Per thread: concurrent solves (the bottom-up hierarchy's parallel corrections) each keep their own. */
static VES_THREAD_LOCAL double cqp_time_limit=0;
static VES_THREAD_LOCAL double cqp_deadline=0;
void ConvexQp_deadline(double deadline){cqp_deadline=deadline>0 && isfinite(deadline)?deadline:0;}
/* One-shot primal warm start for the next solve on this thread (NULL clears).
 * The cutting-plane loops re-solve the same objective with a few more rows
 * each round; starting ADMM at the previous round's solution instead of zero
 * saves iterations. The next solve consumes it, used only when its n matches. */
static VES_THREAD_LOCAL const double *cqp_warm_x=NULL;
static VES_THREAD_LOCAL int cqp_warm_n=0;
void ConvexQp_warm_start(const double *x,int n){cqp_warm_x=x;cqp_warm_n=x?n:0;}
void ConvexQp_time_limit(double seconds){cqp_time_limit=seconds>0 && isfinite(seconds)?seconds:0;}
static int cqp_solve(int n,int hn,const int *hr,const int *hc,const double *hv,
    const double *target,int m,int an,const int *ar,const int *ac,const double *av,
    const double *upper,double *result,int initialization)
{
    const double *warm=cqp_warm_n==n?cqp_warm_x:NULL;cqp_warm_x=NULL;cqp_warm_n=0;   /* one-shot: never outlives this call */
    if(cqp_deadline>0 && ves_clock_sec()>=cqp_deadline)return 0;
    if(n<=0 || hn<0 || m<0 || an<0 || !hr || !hc || !hv || !target || !result || (m && !upper) || (an && (!ar || !ac || !av)))return 0;
    double *scale=calloc((size_t)n,sizeof(double)),*q=malloc((size_t)n*sizeof(double));
    double *l=malloc((size_t)(m?m:1)*sizeof(double));OSQPCscMatrix h={0},a={0};OSQPSolver *solver=NULL;int ok=0;
    if(!scale || !q || !l)goto done;
    for(int k=0;k<hn;k++){
        if(hr[k]<0 || hr[k]>=n || hc[k]<0 || hc[k]>hr[k] || !isfinite(hv[k]))goto done;
        if(hr[k]==hc[k])scale[hr[k]]+=.5*hv[k];
    }
    for(int i=0;i<n;i++){if(!(scale[i]>0) || !isfinite(scale[i]) || !isfinite(target[i]))goto done;scale[i]=initialization?1:1/sqrt(scale[i]);q[i]=-.5*scale[i]*target[i];}
    for(int i=0;i<m;i++){if(!isfinite(upper[i]))goto done;l[i]=-OSQP_INFTY;}
    if(!cqp_csc(&h,n,n,hn,hr,hc,hv,scale,1) || !cqp_csc(&a,m,n,an,ar,ac,av,scale,0))goto done;
    OSQPSettings settings;osqp_set_default_settings(&settings);
    settings.verbose=0;settings.polishing=1;settings.time_limit=cqp_time_limit>0?cqp_time_limit:OSQP_TIME_LIMIT;  /* OSQP validates time_limit > 0; its default 1e10 means none */
    if(cqp_deadline>0){double left=cqp_deadline-ves_clock_sec();if(left<=0)goto done;settings.time_limit=fmin(settings.time_limit,left);}
    if(initialization){settings.eps_abs=1e-7;settings.eps_rel=1e-8;settings.max_iter=20000;}
    else{
        settings.eps_abs=1e-6;settings.eps_rel=1e-7;settings.eps_prim_inf=1e-9;settings.eps_dual_inf=1e-9;
        /* 1,500 iterations (was 4,000) since 2026-10-05: on the PHerc1203
         * 8x5x6 bottom-up 32% of 16,630 solves ran to the cap without
         * reaching eps 1e-6/1e-7 -- 21 M of 37 M ADMM iterations, most of
         * 2,234 s of solver time -- and a capped iterate is accepted as the
         * step anyway (OSQP_MAX_ITER_REACHED below). */
        settings.max_iter=cqp_max_iter();settings.adaptive_rho_interval=25;
    }
    double t_setup=ves_clock_sec();
    if(warm && !initialization)settings.warm_starting=1;
    if(osqp_setup(&solver,&h,q,&a,l,upper,m,n,&settings))goto done;
    if(warm && !initialization){
        /* the solver's variables are x / scale (see q above) */
        double *x0=malloc((size_t)n*sizeof(double));int finite=x0!=NULL;
        for(int i=0;finite && i<n;i++){x0[i]=warm[i]/scale[i];finite=isfinite(x0[i]);}
        if(finite)osqp_warm_start(solver,x0,NULL);
        free(x0);
    }
    double t_solve=ves_clock_sec();
    if(osqp_solve(solver) || !solver->solution || !solver->solution->x)goto done;
    cqp_add(&cqp_n_solves,1);cqp_add(&cqp_n_iter,(long long)solver->info->iter);
    cqp_add(&cqp_n_maxiter,solver->info->status_val==OSQP_MAX_ITER_REACHED);cqp_add(&cqp_n_polished,solver->info->status_polish==1);
    if(solver->info->status_val!=OSQP_MAX_ITER_REACHED){
        long long it=(long long)solver->info->iter;
        cqp_add(&cqp_hist[it<100?0:it<300?1:it<1000?2:it<2000?3:4],1);
    }
    cqp_add(&cqp_n_usec,(long long)(1e6*(ves_clock_sec()-t_setup)));cqp_add(&cqp_n_setup_usec,(long long)(1e6*(t_solve-t_setup)));
    int status=solver->info->status_val;
    if(status!=OSQP_SOLVED && status!=OSQP_SOLVED_INACCURATE && (initialization || status!=OSQP_MAX_ITER_REACHED))goto done;
    for(int i=0;i<n;i++){double x=scale[i]*solver->solution->x[i];if(!isfinite(x))goto done;result[i]=x;}
    ok=1;
done:
    if(solver)osqp_cleanup(solver);cqp_free(&h);cqp_free(&a);free(scale);free(q);free(l);return ok;
}
int ConvexQp_solve(int n,int hn,const int *hr,const int *hc,const double *hv,
    const double *target,int m,int an,const int *ar,const int *ac,const double *av,const double *upper,double *result)
{return cqp_solve(n,hn,hr,hc,hv,target,m,an,ar,ac,av,upper,result,0);}
int ConvexQp_translation_seed(int n,int hn,const int *hr,const int *hc,const double *hv,
    const double *target,int m,int an,const int *ar,const int *ac,const double *av,const double *upper,double *result)
{return cqp_solve(n,hn,hr,hc,hv,target,m,an,ar,ac,av,upper,result,1);}
int ConvexQp_selftest(void)
{
    int hr[]={0,1,1},hc[]={0,0,1},ar[]={0,1},ac[]={0,1};
    double hv[]={4,1,2},rhs[]={4,3},av[]={1,1},upper[]={.5,.75},x[2]={0};
    int ok=ConvexQp_solve(2,3,hr,hc,hv,rhs,2,2,ar,ac,av,upper,x) && fabs(x[0]-.5)<1e-6 && fabs(x[1]-.75)<1e-6;
    ConvexQp_deadline(ves_clock_sec()-1);double saved[2]={x[0],x[1]};
    ok=ok && !ConvexQp_solve(2,3,hr,hc,hv,rhs,2,2,ar,ac,av,upper,x) && !memcmp(saved,x,sizeof saved);
    ConvexQp_deadline(0);
    /* A warm start of the right size reaches the same answer; one of another size is
     * ignored; either is consumed by the solve. */
    {
        double xw[2]={0,0},wrong[5]={9,9,9,9,9};
        ConvexQp_warm_start(saved,2);
        ok=ok && ConvexQp_solve(2,3,hr,hc,hv,rhs,2,2,ar,ac,av,upper,xw) && fabs(xw[0]-.5)<1e-6 && fabs(xw[1]-.75)<1e-6 && !cqp_warm_x;
        ConvexQp_warm_start(wrong,5);xw[0]=xw[1]=0;
        ok=ok && ConvexQp_solve(2,3,hr,hc,hv,rhs,2,2,ar,ac,av,upper,xw) && fabs(xw[0]-.5)<1e-6 && fabs(xw[1]-.75)<1e-6 && !cqp_warm_x;
    }
    ok=ok && ConvexQp_translation_seed(2,3,hr,hc,hv,rhs,2,2,ar,ac,av,upper,x) && fabs(x[0]-.5)<1e-7 && fabs(x[1]-.75)<1e-7;
    upper[1]=-1;ac[1]=0;av[1]=-1;
    /* x <= 0.5 and -x <= -1 are contradictory. */
    ok=ok && !ConvexQp_solve(2,3,hr,hc,hv,rhs,2,2,ar,ac,av,upper,x);
    ok=ok && !ConvexQp_translation_seed(2,3,hr,hc,hv,rhs,2,2,ar,ac,av,upper,x);
    fprintf(stderr,"  native OSQP equilibrated bounds, warm start and infeasibility: %s\n",ok?"ok":"FAIL");return ok?0:1;
}
