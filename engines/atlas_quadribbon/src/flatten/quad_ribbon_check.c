#include "quad_ribbon_check.h"
#include <math.h>
#include <string.h>

/* Intersect emitted and source triangles in their common, component-local
 * parameterization. Both maps are affine on each intersection polygon.
 * Checking the polygon vertices therefore bounds the entire emitted face,
 * including the interiors of transition triangles and the float conversion. */
typedef struct { double x,y; } Point;
typedef struct {
    Point uv[3];
    double p[3][3], normal[3], det;
} Triangle;

static double side(Point a,Point b,Point c)
{
    return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
}

static int load_triangle(const MeshBinData *mesh,size_t face,double grid,Triangle *t)
{
    for (int j=0;j<3;j++) {
        size_t k=(size_t)mesh->faces[3*face+j];
        t->uv[j]=(Point){mesh->uv[2*k]/grid,mesh->uv[2*k+1]/grid};
        for (int i=0;i<3;i++) t->p[j][i]=mesh->verts[3*k+i];
    }
    t->det=side(t->uv[0],t->uv[1],t->uv[2]);
    if (!(t->det>0) || !isfinite(t->det)) return -1;
    for (int j=0;j<3;j++) {
        int x=(j+1)%3,y=(j+2)%3;
        t->normal[j]=(t->p[1][x]-t->p[0][x])*(t->p[2][y]-t->p[0][y])
                    -(t->p[1][y]-t->p[0][y])*(t->p[2][x]-t->p[0][x]);
    }
    return 0;
}

static void position(const Triangle *t,Point uv,double xyz[3])
{
    double u=side(t->uv[0],uv,t->uv[2])/t->det;
    double v=side(t->uv[0],t->uv[1],uv)/t->det;
    for (int j=0;j<3;j++)
        xyz[j]=t->p[0][j]+u*(t->p[1][j]-t->p[0][j])+v*(t->p[2][j]-t->p[0][j]);
}

static int overlap(const Triangle *src,const Triangle *dst,double *area,double *error)
{
    Point buf[2][8];
    int n=3;
    *area=*error=0;
    memcpy(buf[0],src->uv,sizeof src->uv);
    for (int k=0;k<3;k++) {
        Point a=dst->uv[k],b=dst->uv[(k+1)%3];
        Point *in=buf[k%2],*out=buf[1-k%2];
        int m=0;
        for (int j=0;j<n;j++) {
            Point p=in[j],q=in[(j+1)%n];
            double u=side(a,b,p),v=side(a,b,q);
            if (u>=0) {
                if (m>=8) return -1;
                out[m++]=p;
            }
            if ((u<0 && v>0) || (u>0 && v<0)) {
                double t=u/(u-v);
                if (m>=8) return -1;
                out[m++]=(Point){p.x+t*(q.x-p.x),p.y+t*(q.y-p.y)};
            }
        }
        if (m<3) return 0;
        n=m;
    }
    for (int j=1;j+1<n;j++) *area+=side(buf[1][0],buf[1][j],buf[1][j+1]);
    if (*area<0) return -1;
    if (!*area) return 0;
    for (int j=0;j<n;j++) {
        double p[3],q[3],d=0;
        position(src,buf[1][j],p); position(dst,buf[1][j],q);
        for (int k=0;k<3;k++) d+=(p[k]-q[k])*(p[k]-q[k]);
        if (!isfinite(d)) return -1;
        *error=fmax(*error,sqrt(d));
    }
    return 0;
}

static size_t lower(const QuadRibbonObservation *a,size_t hi,int32_t chart,int y,int x)
{
    size_t lo=0;
    while (lo<hi) {
        size_t mid=lo+(hi-lo)/2;
        if (a[mid].chart<chart || (a[mid].chart==chart &&
            (a[mid].y<y || (a[mid].y==y && a[mid].x<x)))) lo=mid+1;
        else hi=mid;
    }
    return lo;
}

static int original(const MeshBinData *src,const QuadRibbonFitOutput *out,
                    size_t f,const int32_t id[3],int32_t ref)
{
    if (ref<0 || (size_t)ref>=src->nf) return 0;
    const int32_t *tri=src->faces+3*(size_t)ref;
    for (int j=0;j<3;j++) if (tri[j]==id[0] && tri[(j+1)%3]==id[1] && tri[(j+2)%3]==id[2]) {
        for (int k=0;k<3;k++) {
            size_t v=(size_t)out->mesh.faces[3*f+k];
            if (memcmp(src->verts+3*(size_t)id[k],out->mesh.verts+3*v,3*sizeof(float))) return 0;
        }
        return 1;
    }
    return 0;
}

int QuadRibbonCheck_run(Arena_T scratch,const MeshBinData *src,
    const int32_t *component,const uint8_t *retained,const uint8_t *anchor,
    const QuadRibbonObservation *ordered,size_t count,double grid,
    const double *budget,double tolerance,const QuadRibbonFitOutput *out,
    uint8_t *retry,size_t cells,QuadRibbonCheckReport *report)
{
    const MeshBinData *dst=&out->mesh;
    uint8_t *seen=(uint8_t *)ARENA_CALLOC(scratch,src->nv,1);
    double *coverage=(double *)ARENA_CALLOC(scratch,src->nf,sizeof(double));
    memset(report,0,sizeof *report);
    /* This fitter emits a subset of original lattice vertices, even when
     * displacing their XYZ. Never resolve an address by nearest neighbor. */
    for (size_t j=0;j<dst->nv;j++) {
        size_t i=(size_t)out->reference_vertex[j];
        if (i>=src->nv || seen[i] ||
            memcmp(src->uv+2*i,dst->uv+2*j,2*sizeof(float)) ||
            (anchor[i] && memcmp(src->verts+3*i,dst->verts+3*j,3*sizeof(float)))) return -1;
        seen[i]=1;
    }
    for (size_t i=0;i<src->nv;i++) if (anchor[i] && !seen[i]) return -1;
    for (size_t f=0;f<dst->nf;f++) {
        int32_t id[3],ref=out->reference_triangle[f],cell=out->face_cell[f];
        for (int j=0;j<3;j++) {
            size_t k=(size_t)dst->faces[3*f+j];
            if (k>=dst->nv) return -1;
            id[j]=out->reference_vertex[k];
            if (component[id[j]]!=component[id[0]]) return -1;
        }
        if (ref>=0) {
            if (!original(src,out,f,id,ref) || (cell<0)!=(retained[ref]!=0)) return -1;
            coverage[ref]+=1;
            continue;
        }
        if (cell<0 || (size_t)cell>=cells) return -1;
        Triangle fit;
        if (load_triangle(dst,f,grid,&fit)!=0) return -1;
        int32_t chart=component[id[0]];
        int x0=(int)fit.uv[0].x,x1=x0,y0=(int)fit.uv[0].y,y1=y0;
        double covered=0;
        for (int j=1;j<3;j++) {
            int x=(int)fit.uv[j].x,y=(int)fit.uv[j].y;
            if (x<x0) x0=x;
            if (x>x1) x1=x;
            if (y<y0) y0=y;
            if (y>y1) y1=y;
        }
        for (int y=y0;y<y1;y++) {
            for (size_t i=lower(ordered,count,chart,y,x0);i<count;i++) {
                const QuadRibbonObservation *o=ordered+i;
                if (o->chart!=chart || o->y!=y || o->x>=x1) break;
                size_t s=(size_t)o->face;
                Triangle sample;
                double area=0,error=0,dot=0;
                if (s>=src->nf || retained[s] || load_triangle(src,s,grid,&sample)!=0 ||
                    overlap(&sample,&fit,&area,&error)!=0) return -1;
                if (!area) continue;
                for (int k=0;k<3;k++) dot+=sample.normal[k]*fit.normal[k];
                covered+=area;
                coverage[s]+=area;
                report->overlaps++;
                report->maximum=fmax(report->maximum,error);
                if (!(dot>0) || error>tolerance || error>budget[s] || budget[s]==0) {
                    retry[cell]=1;
                    report->rejected++;
                }
            }
        }
        if (fabs(covered-fit.det)>1e-8) return -1;
    }
    /* In lattice coordinates a regular source triangle has doubled area 1.
     * For exceptional triangles count exact copies instead. */
    for (size_t f=0;f<src->nf;f++) if (fabs(coverage[f]-1)>1e-8) return -1;
    return 0;
}
