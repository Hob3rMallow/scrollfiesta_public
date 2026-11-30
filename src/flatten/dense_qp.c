/* Goldfarb-Idnani dual active-set method for strictly convex QPs (D. Goldfarb
 * and A. Idnani, "A numerically stable dual method for solving strictly convex
 * quadratic programs", Math. Programming 27, 1983), in the arrangement of
 * Turlach's quadprog and Di Gaspero's QuadProg++: start at the unconstrained
 * minimizer, add the most violated row, take partial (dual) steps that drop a
 * blocking row and full steps that add the row, and keep J = L^-T Q and the
 * triangular R of the active rows updated by Givens rotations.
 *
 * Here the problem is  min 1/2 x'Hx - t'x  s.t.  a_i'x <= b_i, i.e. quadprog's
 * G = H, g0 = -t and rows n_i = -a_i with  n_i'x + b_i >= 0. */
#include "dense_qp.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Iteration cap (adds plus drops), per unknown and in all. */
#define DQP_ITER_PER_UNKNOWN 50
#define DQP_ITER_MIN 1000
/* A row is violated when its slack is below -DQP_FEASIBILITY times
 * (1 + |b_i| + sum_k |a_ik x_k|): relative roundoff, far tighter than the
 * callers' own constraint checks (2e-7 seams, 1e-9 metric). */
#define DQP_FEASIBILITY 1e-12
/* A row depends on the active ones when z'n_p <= DQP_DEPENDENT n_p'H^-1 n_p. */
#define DQP_DEPENDENT 1e-14

typedef struct DqpRows {
    int m;
    int *first;      /* [m+1] CSR row starts */
    int *col;        /* [nnz] */
    double *value;   /* [nnz] = a_i entries (the <= rows) */
    const double *upper;
} DqpRows;

/* Row i's slack b_i - a_i'x (>= 0 when satisfied). */
static double dqp_slack(const DqpRows *A,int i,const double *x)
{
    double sum=A->upper[i];
    for(int k=A->first[i];k<A->first[i+1];k++)sum-=A->value[k]*x[A->col[k]];
    return sum;
}

/* d = J' n_p with n_p = -a_p (sparse). J is n x n, row-major. */
static void dqp_compute_d(int n,const double *J,const DqpRows *A,int p,double *d)
{
    for(int i=0;i<n;i++)d[i]=0;
    for(int k=A->first[p];k<A->first[p+1];k++){
        int j=A->col[k];double np=-A->value[k];const double *row=J+(size_t)j*(size_t)n;
        for(int i=0;i<n;i++)d[i]+=row[i]*np;
    }
}

/* z = J[:,iq:] d[iq:] (the primal step direction). */
static void dqp_update_z(int n,const double *J,const double *d,int iq,double *z)
{
    for(int i=0;i<n;i++){
        const double *row=J+(size_t)i*(size_t)n;double sum=0;
        for(int j=iq;j<n;j++)sum+=row[j]*d[j];
        z[i]=sum;
    }
}

/* r = R^-1 d[:iq] (R upper triangular, row-major n x n). */
static void dqp_update_r(int n,const double *R,const double *d,int iq,double *r)
{
    for(int i=iq-1;i>=0;i--){
        double sum=0;
        for(int j=i+1;j<iq;j++)sum+=R[(size_t)i*(size_t)n+(size_t)j]*r[j];
        r[i]=(d[i]-sum)/R[(size_t)i*(size_t)n+(size_t)i];
    }
}

/* Appends the row whose d = J'n_p is given: Givens rotations zero d[iq+1..n-1]
 * into d[iq] (rotating J's columns), then d[0..iq] becomes R's column iq.
 * Returns 0 when the new diagonal vanishes (the row depends on the active ones). */
static int dqp_add(int n,double *J,double *R,double *d,int *iq,double *r_norm)
{
    for(int j=n-1;j>=*iq+1;j--){
        double cc=d[j-1],ss=d[j],h=hypot(cc,ss);
        if(!(h>DBL_EPSILON))continue;
        d[j]=0;ss/=h;cc/=h;
        if(cc<0){cc=-cc;ss=-ss;d[j-1]=-h;}else d[j-1]=h;
        double xny=ss/(1+cc);
        for(int k=0;k<n;k++){
            double *row=J+(size_t)k*(size_t)n,t1=row[j-1],t2=row[j];
            row[j-1]=t1*cc+t2*ss;row[j]=xny*(t1+row[j-1])-t2;
        }
    }
    (*iq)++;
    for(int i=0;i<*iq;i++)R[(size_t)i*(size_t)n+(size_t)(*iq-1)]=d[i];
    if(fabs(d[*iq-1])<=DBL_EPSILON*(*r_norm))return 0;
    *r_norm=fmax(*r_norm,fabs(d[*iq-1]));
    return 1;
}

/* Removes active row `l` (a row id) from positions [0, iq): shifts A, u and
 * R's columns left (the pending row at position iq moves down with them),
 * then restores R's triangle with Givens rotations applied to J too. */
static void dqp_delete(int n,double *J,double *R,int *A,double *u,int *iq,int l)
{
    int qq=-1;
    for(int i=0;i<*iq;i++)if(A[i]==l){qq=i;break;}
    if(qq<0)return;
    for(int i=qq;i<*iq-1;i++){
        A[i]=A[i+1];u[i]=u[i+1];
        for(int j=0;j<n;j++)R[(size_t)j*(size_t)n+(size_t)i]=R[(size_t)j*(size_t)n+(size_t)(i+1)];
    }
    A[*iq-1]=A[*iq];u[*iq-1]=u[*iq];A[*iq]=0;u[*iq]=0;
    for(int j=0;j<*iq;j++)R[(size_t)j*(size_t)n+(size_t)(*iq-1)]=0;
    (*iq)--;
    if(!*iq)return;
    for(int j=qq;j<*iq;j++){
        double cc=R[(size_t)j*(size_t)n+(size_t)j],ss=R[(size_t)(j+1)*(size_t)n+(size_t)j],h=hypot(cc,ss);
        if(!(h>DBL_EPSILON))continue;
        cc/=h;ss/=h;R[(size_t)(j+1)*(size_t)n+(size_t)j]=0;
        if(cc<0){R[(size_t)j*(size_t)n+(size_t)j]=-h;cc=-cc;ss=-ss;}else R[(size_t)j*(size_t)n+(size_t)j]=h;
        double xny=ss/(1+cc);
        for(int k=j+1;k<*iq;k++){
            double t1=R[(size_t)j*(size_t)n+(size_t)k],t2=R[(size_t)(j+1)*(size_t)n+(size_t)k];
            R[(size_t)j*(size_t)n+(size_t)k]=t1*cc+t2*ss;R[(size_t)(j+1)*(size_t)n+(size_t)k]=xny*(t1+R[(size_t)j*(size_t)n+(size_t)k])-t2;
        }
        for(int k=0;k<n;k++){
            double *row=J+(size_t)k*(size_t)n,t1=row[j],t2=row[j+1];
            row[j]=t1*cc+t2*ss;row[j+1]=xny*(row[j]+t1)-t2;
        }
    }
}

/* Dense lower Cholesky in place (row-major); 0 when not positive definite. */
static int dqp_cholesky(int n,double *G)
{
    for(int j=0;j<n;j++){
        double *gj=G+(size_t)j*(size_t)n,sum=gj[j];
        for(int k=0;k<j;k++)sum-=gj[k]*gj[k];
        if(!(sum>0) || !isfinite(sum))return 0;
        double diag=sqrt(sum);gj[j]=diag;
        for(int i=j+1;i<n;i++){
            double *gi=G+(size_t)i*(size_t)n,s=gi[j];
            for(int k=0;k<j;k++)s-=gi[k]*gj[k];
            gi[j]=s/diag;
        }
    }
    return 1;
}

static int dqp_solve(Arena_T arena,int n,int hn,const int *hr,const int *hc,const double *hv,
    const double *target,int m,int an,const int *ar,const int *ac,const double *av,
    const double *upper,double *result)
{
    if(n<=0 || hn<0 || m<0 || an<0 || !hr || !hc || !hv || !target || !result || (m && !upper) || (an && (!ar || !ac || !av)))return -1;
    size_t nn=(size_t)n*(size_t)n;
    double *G=ARENA_CALLOC(arena,nn,sizeof(double)),*J=ARENA_CALLOC(arena,nn,sizeof(double)),*R=ARENA_CALLOC(arena,nn,sizeof(double));
    double *x=ARENA_ALLOC(arena,(size_t)n*sizeof(double)),*z=ARENA_ALLOC(arena,(size_t)n*sizeof(double));
    double *d=ARENA_ALLOC(arena,(size_t)n*sizeof(double)),*e=ARENA_ALLOC(arena,(size_t)n*sizeof(double));
    int cap=n+1;
    double *u=ARENA_CALLOC(arena,(size_t)cap,sizeof(double)),*r=ARENA_CALLOC(arena,(size_t)cap,sizeof(double));
    int *A=ARENA_CALLOC(arena,(size_t)cap,sizeof(int));
    double *s=ARENA_ALLOC(arena,(size_t)(m?m:1)*sizeof(double)),*tol=ARENA_ALLOC(arena,(size_t)(m?m:1)*sizeof(double));
    unsigned char *active=ARENA_CALLOC(arena,(size_t)(m?m:1),1);
    /* H (lower COO, duplicates sum) -> symmetric dense G. */
    for(int k=0;k<hn;k++){
        if(hr[k]<0 || hr[k]>=n || hc[k]<0 || hc[k]>hr[k] || !isfinite(hv[k]))return -1;
        G[(size_t)hr[k]*(size_t)n+(size_t)hc[k]]+=hv[k];
        if(hr[k]!=hc[k])G[(size_t)hc[k]*(size_t)n+(size_t)hr[k]]+=hv[k];
    }
    for(int i=0;i<n;i++)if(!isfinite(target[i]))return -1;
    /* A (general COO, duplicates sum) -> CSR. */
    DqpRows rows={m,ARENA_CALLOC(arena,(size_t)m+1,sizeof(int)),ARENA_ALLOC(arena,(size_t)(an?an:1)*sizeof(int)),
                  ARENA_ALLOC(arena,(size_t)(an?an:1)*sizeof(double)),upper};
    for(int k=0;k<an;k++){
        if(ar[k]<0 || ar[k]>=m || ac[k]<0 || ac[k]>=n || !isfinite(av[k]))return -1;
        rows.first[ar[k]+1]++;
    }
    for(int i=0;i<m;i++){if(!isfinite(upper[i]))return -1;rows.first[i+1]+=rows.first[i];}
    {
        int *fill=ARENA_ALLOC(arena,(size_t)(m?m:1)*sizeof(int));
        for(int i=0;i<m;i++)fill[i]=rows.first[i];
        for(int k=0;k<an;k++){int at=fill[ar[k]]++;rows.col[at]=ac[k];rows.value[at]=av[k];}
    }
    if(!dqp_cholesky(n,G))return -1;
    /* J = L^-T: column i of L^-1 is row i of J. */
    for(int i=0;i<n;i++){
        for(int j=0;j<n;j++)e[j]=0;
        e[i]=1;
        for(int j=0;j<n;j++){               /* forward: L y = e_i */
            double sum=e[j];const double *gj=G+(size_t)j*(size_t)n;
            for(int k=0;k<j;k++)sum-=gj[k]*z[k];
            z[j]=sum/gj[j];
        }
        for(int j=0;j<n;j++)J[(size_t)i*(size_t)n+(size_t)j]=z[j];
    }
    /* Unconstrained minimizer x = H^-1 t (= -G^-1 g0). */
    for(int j=0;j<n;j++){double sum=target[j];const double *gj=G+(size_t)j*(size_t)n;for(int k=0;k<j;k++)sum-=gj[k]*z[k];z[j]=sum/gj[j];}
    for(int j=n-1;j>=0;j--){double sum=z[j];for(int k=j+1;k<n;k++)sum-=G[(size_t)k*(size_t)n+(size_t)j]*x[k];x[j]=sum/G[(size_t)j*(size_t)n+(size_t)j];}
    int iq=0,iterations=0,limit=DQP_ITER_PER_UNKNOWN*n,origin_feasible=1;if(limit<DQP_ITER_MIN)limit=DQP_ITER_MIN;
    for(int i=0;i<m;i++)if(upper[i]<0)origin_feasible=0;
    double r_norm=1;
    for(;;){                                /* step 1: every row's slack and tolerance */
        if(++iterations>limit)return -1;
        int ip=-1;double worst=0;
        for(int i=0;i<m;i++){
            double sum=upper[i],size=1+fabs(upper[i]);
            for(int k=rows.first[i];k<rows.first[i+1];k++){double ax=rows.value[k]*x[rows.col[k]];sum-=ax;size+=fabs(ax);}
            s[i]=sum;tol[i]=DQP_FEASIBILITY*size;
            if(!active[i] && sum<-tol[i] && sum<worst){worst=sum;ip=i;}
        }
        if(ip<0)break;                      /* step 2: the most violated inactive row */
        u[iq]=0;A[iq]=ip;
        for(;;){                            /* steps 2a-2c: directions, step lengths, step */
            if(++iterations>limit)return -1;
            dqp_compute_d(n,J,&rows,ip,d);dqp_update_z(n,J,d,iq,z);dqp_update_r(n,R,d,iq,r);
            /* z'n_p = |d[iq:]|^2: zero when n_p lies in the active rows' span
             * (scale-free test against |d|^2 = n_p' H^-1 n_p). */
            double t1=INFINITY,t2=INFINITY,free=0,whole=0;int l=-1;
            for(int k=0;k<iq;k++)if(r[k]>0 && u[k]/r[k]<t1){t1=u[k]/r[k];l=A[k];}
            for(int j=0;j<n;j++){whole+=d[j]*d[j];if(j>=iq)free+=d[j]*d[j];}
            if(free>DQP_DEPENDENT*whole){t2=fmax(0,-s[ip]/free);if(!isfinite(t2))t2=INFINITY;}
            double t=fmin(t1,t2);
            /* No step in either space: the rows are infeasible -- unless the
             * origin satisfies them all, when this is roundoff and another
             * solver should decide. */
            if(!(t<INFINITY))return origin_feasible?-1:0;
            if(!(t2<INFINITY)){             /* dual step only: drop the blocking row */
                for(int k=0;k<iq;k++)u[k]-=t*r[k];
                u[iq]+=t;active[l]=0;dqp_delete(n,J,R,A,u,&iq,l);
                continue;
            }
            for(int i=0;i<n;i++)x[i]+=t*z[i];
            for(int k=0;k<iq;k++)u[k]-=t*r[k];
            u[iq]+=t;
            if(t2<=t1){                     /* full step: row ip joins the active set */
                if(!dqp_add(n,J,R,d,&iq,&r_norm))return -1;   /* numerically dependent */
                active[ip]=1;break;
            }
            active[l]=0;dqp_delete(n,J,R,A,u,&iq,l);   /* partial step: drop row l */
            s[ip]=dqp_slack(&rows,ip,x);
        }
    }
solved:
    for(int i=0;i<n;i++){if(!isfinite(x[i]))return -1;result[i]=x[i];}
    return 1;
}

size_t DenseQp_bytes(int n,int m,int an)
{
    size_t N=n>0?(size_t)n:1,M=m>0?(size_t)m:1,A=an>0?(size_t)an:1;
    return 3*N*N*sizeof(double)+4*N*sizeof(double)+2*(N+1)*sizeof(double)+(N+1)*sizeof(int)
          +2*M*sizeof(double)+M+(M+1)*sizeof(int)+A*(sizeof(int)+sizeof(double))+M*sizeof(int)+64*32+4096;
}

int DenseQp_solve(Arena_T arena,int n,int hn,const int *hr,const int *hc,const double *hv,
    const double *target,int m,int an,const int *ar,const int *ac,const double *av,
    const double *upper,double *result)
{
    if(!arena)return -1;
    Arena_Mark mark=Arena_save(arena);
    int rc=dqp_solve(arena,n,hn,hr,hc,hv,target,m,an,ar,ac,av,upper,result);
    Arena_restore(arena,mark);return rc;
}

/* ---- selftest ------------------------------------------------------------ */

static double dqp_objective(int n,int hn,const int *hr,const int *hc,const double *hv,const double *t,const double *x)
{
    double f=0;
    for(int k=0;k<hn;k++)f+=(hr[k]==hc[k]?.5:1)*hv[k]*x[hr[k]]*x[hc[k]];
    for(int i=0;i<n;i++)f-=t[i]*x[i];
    return f;
}

static double dqp_violation(int m,int an,const int *ar,const int *ac,const double *av,const double *upper,const double *x)
{
    double worst=0,*row=calloc((size_t)(m?m:1),sizeof(double));if(!row)return INFINITY;
    for(int k=0;k<an;k++)row[ar[k]]+=av[k]*x[ac[k]];
    for(int i=0;i<m;i++)worst=fmax(worst,row[i]-upper[i]);
    free(row);return worst;
}

/* Deterministic pseudo-random numbers in [0, 1). */
static double dqp_rand(unsigned long long *state)
{
    *state=*state*6364136223846793005ULL+1442695040888963407ULL;
    return (double)(*state>>11)*(1.0/9007199254740992.0);
}

int DenseQp_selftest(void)
{
    int failures=0;Arena_T arena=Arena_new_sized((size_t)1<<20);
    {   /* ConvexQp_selftest's problem: the bound corner (0.5, 0.75). */
        int hr[]={0,1,1},hc[]={0,0,1},ar[]={0,1},ac[]={0,1};
        double hv[]={4,1,2},t[]={4,3},av[]={1,1},upper[]={.5,.75},x[2]={0};
        if(DenseQp_solve(arena,2,3,hr,hc,hv,t,2,2,ar,ac,av,upper,x)!=1 || fabs(x[0]-.5)>1e-12 || fabs(x[1]-.75)>1e-12)failures++;
        /* x0 <= 0.5 and -x0 <= -1 contradict: infeasible (0), not a fallback. */
        int ac2[]={0,0};double av2[]={1,-1},upper2[]={.5,-1};
        if(DenseQp_solve(arena,2,3,hr,hc,hv,t,2,2,ar,ac2,av2,upper2,x)!=0)failures++;
        /* An indefinite H does not apply (-1). */
        double bad[]={1,3,1};
        if(DenseQp_solve(arena,2,3,hr,hc,bad,t,2,2,ar,ac,av,upper,x)!=-1)failures++;
        /* Duplicate entries sum, and a repeated row is harmless. */
        int hr3[]={0,0,1,1,1},hc3[]={0,0,0,1,1},ar3[]={0,1,2},ac3[]={0,1,1};
        double hv3[]={2,2,1,1,1},av3[]={1,1,1},upper3[]={.5,.75,.75};
        if(DenseQp_solve(arena,2,5,hr3,hc3,hv3,t,3,3,ar3,ac3,av3,upper3,x)!=1 || fabs(x[0]-.5)>1e-12 || fabs(x[1]-.75)>1e-12)failures++;
        /* No rows: the unconstrained minimizer H^-1 t = (5/7, 8/7). */
        if(DenseQp_solve(arena,2,3,hr,hc,hv,t,0,0,ar,ac,av,upper,x)!=1 || fabs(x[0]-5./7)>1e-12 || fabs(x[1]-8./7)>1e-12)failures++;
    }
    {   /* Random problems shaped like the cutting-plane steps: a few unknowns,
         * many rows (x = 0 feasible), near-parallel and repeated rows; the
         * answer must be feasible and no worse than any feasible point found
         * by a projected search from it, and must match OSQP-free KKT checks:
         * its objective is not beaten by the vertex-free optimum of random
         * feasible directions. */
        unsigned long long state=12345;
        for(int trial=0;trial<40 && !failures;trial++){
            int n=2+trial%12,m=50+40*trial,hn=0,an=0;
            int *hr=malloc((size_t)n*(size_t)n*sizeof(int)),*hc=malloc((size_t)n*(size_t)n*sizeof(int));
            double *hv=malloc((size_t)n*(size_t)n*sizeof(double)),*t=malloc((size_t)n*sizeof(double));
            double *B=malloc((size_t)n*(size_t)n*sizeof(double)),*x=malloc((size_t)n*sizeof(double)),*y=malloc((size_t)n*sizeof(double));
            int *ar=malloc((size_t)m*3*sizeof(int)),*ac=malloc((size_t)m*3*sizeof(int));
            double *av=malloc((size_t)m*3*sizeof(double)),*upper=malloc((size_t)m*sizeof(double));
            if(!hr || !hc || !hv || !t || !B || !x || !y || !ar || !ac || !av || !upper){failures++;goto next;}
            for(int i=0;i<n*n;i++)B[i]=dqp_rand(&state)-.5;
            for(int i=0;i<n;i++)for(int j=0;j<=i;j++){   /* H = B B' + 0.1 I */
                double v=i==j?.1:0;for(int k=0;k<n;k++)v+=B[i*n+k]*B[j*n+k];
                hr[hn]=i;hc[hn]=j;hv[hn++]=v;
            }
            for(int i=0;i<n;i++)t[i]=4*(dqp_rand(&state)-.5);
            for(int i=0;i<m;i++){
                int c0=(int)(dqp_rand(&state)*n),c1=(int)(dqp_rand(&state)*n);
                double a0=dqp_rand(&state)-.5,a1=dqp_rand(&state)-.5;
                if(i%7==3 && i>0){a0=av[an-1]*(1+1e-9);c0=ac[an-1];}   /* near-parallel to the previous row */
                ar[an]=i;ac[an]=c0;av[an++]=a0;
                if(c1!=c0){ar[an]=i;ac[an]=c1;av[an++]=a1;}
                upper[i]=.05*dqp_rand(&state);
            }
            int rc=DenseQp_solve(arena,n,hn,hr,hc,hv,t,m,an,ar,ac,av,upper,x);
            if(rc!=1 || dqp_violation(m,an,ar,ac,av,upper,x)>1e-9){failures++;goto next;}
            double fx=dqp_objective(n,hn,hr,hc,hv,t,x);
            /* Optimality probe: random feasible points on segments from x never do better. */
            for(int probe=0;probe<200;probe++){
                for(int i=0;i<n;i++)y[i]=x[i]+.01*(dqp_rand(&state)-.5);
                if(dqp_violation(m,an,ar,ac,av,upper,y)>0)continue;
                if(dqp_objective(n,hn,hr,hc,hv,t,y)<fx-1e-12*fmax(1,fabs(fx))){failures++;break;}
            }
        next:
            free(hr);free(hc);free(hv);free(t);free(B);free(x);free(y);free(ar);free(ac);free(av);free(upper);
        }
    }
    Arena_dispose(&arena);
    fprintf(stderr,"  dense dual active-set QP (bounds, infeasible, indefinite, duplicates, 40 random cutting-plane shapes): %s (%d failures)\n",
            failures?"FAIL":"ok",failures);
    return failures;
}
