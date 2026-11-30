/* Triangle-supported initialization of an inward hole/bay (2026-10-26).
 *
 * A no-flux harmonic XYZ average collapses a bay whose DATA lie on only one
 * side. The raster's actual face supplies both tangents even when that face
 * covers only one grid column. Extend those six derivatives harmonically,
 * then integrate their edge gradients with DATA held exactly fixed. This is
 * an initializer, never CT/F0/fibre/contact evidence or permission to emit.
 * Missing/singular frames and reversed candidate triangles are UNKNOWN, not
 * dark. No source, state, face, owner or held position is changed.
 *
 * Include after AgGeo/AgLayer, AsmRun and SparseFactor declarations. Storage
 * is proportional to the listed unknowns, not the grid rectangle. Every
 * candidate is checked after float32 quantization, before any P is written.
 */
#include <float.h>
#include <limits.h>

#ifndef ALF_SURFACE_ALLOC
#define ALF_SURFACE_ALLOC malloc
#define ALF_SURFACE_FREE free
#endif
#ifndef ALF_SURFACE_FACTOR
#define ALF_SURFACE_FACTOR Sparse_factor_spd
#define ALF_SURFACE_SOLVE Sparse_factor_solve_multi
#define ALF_SURFACE_REPEAT 1   /* (2026-10-28) the default solver: a hole's two systems share one symbolic analysis */
#endif
#ifndef ALF_SURFACE_REPEAT
#define ALF_SURFACE_REPEAT 0
#endif

typedef struct AlfSurfaceRefs {
    const AsmRun *run;
    const size_t *charts;
    size_t n;
    const size_t *face_first; /* n+1 prefix offsets, in raster chart order */
    const AgLayer *node_face; /* exact raster face ID, -1 absent; NOT owner */
} AlfSurfaceRefs;

enum { ALF_SURFACE_FRAME_OK, ALF_SURFACE_FRAME_MISSING, ALF_SURFACE_FRAME_SINGULAR };
enum { ALF_SURFACE_NODE_UNKNOWN, ALF_SURFACE_NODE_SUPPORTED,
       ALF_SURFACE_NODE_SOLVED, ALF_SURFACE_NODE_SINGULAR, ALF_SURFACE_NODE_ORIENTATION };

typedef struct AlfSurfaceStats {
    /* Optional caller-owned diagnostics, indexed like nodes[]. Zero-init the
     * structure; these two fields survive counter reset on each call. */
    uint8_t *node_status;
    size_t node_status_capacity;
    size_t nodes, supported, unseeded, rim_valid, rim_missing, rim_singular;
    size_t singular_frames, triangles_checked, orientation_failed;
    int invalid_input, allocation_failed, solve_failed;
} AlfSurfaceStats;

static void alf_surface_cross(const double a[3], const double b[3], double c[3])
{
    c[0]=a[1]*b[2]-a[2]*b[1]; c[1]=a[2]*b[0]-a[0]*b[2]; c[2]=a[0]*b[1]-a[1]*b[0];
}

/* A scale-relative numerical rank test, not an area/density cutoff. */
static int alf_surface_rank(const double J[2][3], double normal[3])
{
    double aa=0, bb=0;
    for (int d=0; d<3; d++) {
        if (!isfinite(J[0][d]) || !isfinite(J[1][d])) return 0;
        aa+=J[0][d]*J[0][d]; bb+=J[1][d]*J[1][d];
    }
    alf_surface_cross(J[0],J[1],normal);
    double cc=normal[0]*normal[0]+normal[1]*normal[1]+normal[2]*normal[2];
    return isfinite(aa*bb) && isfinite(cc) && aa>0 && bb>0 && cc>64*DBL_EPSILON*aa*bb;
}

/* The exact placed-UV -> original-XYZ derivative; no polar normalization,
 * sign alignment, owner-map lookup, invented normal or current grid stencil. */
static int alf_surface_frame(const AlfSurfaceRefs *refs, size_t node, double J[2][3])
{
    memset(J,0,6*sizeof(double));
    if (!refs || !refs->run || !refs->run->charts || !refs->charts || !refs->n ||
        !refs->face_first || !refs->node_face || refs->node_face->bad ||
        refs->node_face->esz!=sizeof(int32_t) || !refs->node_face->pg ||
        (refs->node_face->pg==refs->node_face->flat_pg && node>=refs->node_face->pbytes/sizeof(int32_t)) ||
        (node >> refs->node_face->psh)>=refs->node_face->npages) return ALF_SURFACE_FRAME_MISSING;
    int32_t id=ag_i32(refs->node_face,node);
    if (id<0 || (size_t)id<refs->face_first[0] || (size_t)id>=refs->face_first[refs->n]) return ALF_SURFACE_FRAME_MISSING;
    size_t lo=0, hi=refs->n;
    while (lo<hi) { size_t mid=lo+(hi-lo)/2; if (refs->face_first[mid+1]<=(size_t)id) lo=mid+1; else hi=mid; }
    if (lo>=refs->n || refs->charts[lo]>=refs->run->n_charts || refs->face_first[lo]>(size_t)id) return ALF_SURFACE_FRAME_MISSING;
    const AsmChart *c=refs->run->charts+refs->charts[lo];
    size_t face=(size_t)id-refs->face_first[lo];
    if (face>=c->nf || !c->faces || !c->xyz || (!c->uv && !c->placed_uv)) return ALF_SURFACE_FRAME_MISSING;
    const int32_t *f=c->faces+3*face; double uv[3][2], p[3][3];
    for (int k=0; k<3; k++) {
        if (f[k]<0 || (size_t)f[k]>=c->nv) return ALF_SURFACE_FRAME_MISSING;
        AsmChart_point(c,(size_t)f[k],uv[k]);
        if (!isfinite(uv[k][0]) || !isfinite(uv[k][1])) return ALF_SURFACE_FRAME_SINGULAR;
        for (int d=0; d<3; d++) { p[k][d]=c->xyz[3*(size_t)f[k]+(size_t)d]; if (!isfinite(p[k][d])) return ALF_SURFACE_FRAME_SINGULAR; }
    }
    double a=uv[1][0]-uv[0][0], b=uv[1][1]-uv[0][1], c0=uv[2][0]-uv[0][0], d0=uv[2][1]-uv[0][1];
    double det=a*d0-b*c0, scale=fabs(a*d0)+fabs(b*c0);
    if (!isfinite(det) || !(fabs(det)>64*DBL_EPSILON*scale)) return ALF_SURFACE_FRAME_SINGULAR;
    for (int d=0; d<3; d++) {
        double e1=p[1][d]-p[0][d], e2=p[2][d]-p[0][d];
        J[0][d]=(d0*e1-b*e2)/det; J[1][d]=(-c0*e1+a*e2)/det;
    }
    double normal[3];
    if (!alf_surface_rank(J,normal)) { memset(J,0,6*sizeof(double)); return ALF_SURFACE_FRAME_SINGULAR; }
    return ALF_SURFACE_FRAME_OK;
}

static int alf_surface_pair_cmp(const void *a, const void *b)
{
    size_t x=*(const size_t *)a, y=*(const size_t *)b; return (x>y)-(x<y);
}

static long alf_surface_find(const size_t *sorted, size_t n, size_t node)
{
    size_t lo=0, hi=n;
    while (lo<hi) { size_t mid=lo+(hi-lo)/2; if (sorted[2*mid]<node) lo=mid+1; else hi=mid; }
    return lo<n && sorted[2*lo]==node ? (long)sorted[2*lo+1] : -1;
}

static void alf_surface_unpack(const double *frames, size_t n, size_t q, double J[2][3])
{
    for (int k=0; k<6; k++) J[k/3][k%3]=frames[(size_t)k*n+q];
}

/* Validate precisely the (a,b,c),(a,c,d) diagonals the fine fill emits, for
 * each complete cell touching the unknown domain. A triangle must agree with
 * every available corner frame, not just an average that can hide a flip. */
static int alf_surface_triangles(const AgGeo *g, const AgLayer *P, const AgLayer *state,
                                 const uint8_t held[256], const size_t *nodes, size_t n,
                                 const size_t *sorted, const double *frames, const double *candidate,
                                 const AlfSurfaceRefs *refs, AlfSurfaceStats *st)
{
    int bad=0;
    for (size_t q=0; q<n; q++) {
        size_t i=ag_ci(g,nodes[q]), j=ag_cj(g,nodes[q]);
        for (int oy=0; oy<2; oy++) for (int ox=0; ox<2; ox++) {
            if ((ox && !i) || (oy && !j)) continue;
            size_t x=i-(size_t)ox, y=j-(size_t)oy;
            if (x+1>=g->W || y+1>=g->H) continue;
            size_t a=ag_at(g,x,y), cell[4]={a,a+1,a+g->Ws+1,a+g->Ws};
            long local[4]; size_t first=n; int complete=1;
            for (int k=0; k<4; k++) {
                local[k]=alf_surface_find(sorted,n,cell[k]);
                if (local[k]>=0) { if ((size_t)local[k]<first) first=(size_t)local[k]; }
                else if (!held[ag_u8(state,cell[k])]) complete=0;
            }
            if (!complete || first!=q) continue;
            double p[4][3], normals[4][3]; int have[4]={0};
            for (int k=0; k<4; k++) {
                double J[2][3];
                if (local[k]>=0) {
                    for (int d=0; d<3; d++) p[k][d]=candidate[(size_t)d*n+(size_t)local[k]];
                    alf_surface_unpack(frames,n,(size_t)local[k],J); have[k]=alf_surface_rank(J,normals[k]);
                } else {
                    const float *p0=ag_p3(P,cell[k]); for (int d=0; d<3; d++) p[k][d]=p0[d];
                    have[k]=alf_surface_frame(refs,cell[k],J)==ALF_SURFACE_FRAME_OK && alf_surface_rank(J,normals[k]);
                }
            }
            const int tri[2][3]={{0,1,2},{0,2,3}};
            for (int t=0; t<2; t++) {
                const int *v=tri[t]; int touches=0, valid=1; double edge[2][3], normal[3];
                for (int k=0; k<3; k++) touches|=local[v[k]]>=0;
                if (!touches) continue;
                for (int d=0; d<3; d++) { edge[0][d]=p[v[1]][d]-p[v[0]][d]; edge[1][d]=p[v[2]][d]-p[v[0]][d]; }
                valid=alf_surface_rank(edge,normal); st->triangles_checked++;
                for (int k=0; k<3 && valid; k++) if (have[v[k]]) {
                    double dot=0; for (int d=0; d<3; d++) dot+=normal[d]*normals[v[k]][d];
                    if (!(dot>0) || !isfinite(dot)) valid=0;
                }
                if (!valid) {
                    bad=1; st->orientation_failed++;
                    if (st->node_status) for (int k=0; k<3; k++) if (local[v[k]]>=0)
                        st->node_status[(size_t)local[v[k]]]=ALF_SURFACE_NODE_ORIENTATION;
                }
            }
        }
    }
    return bad;
}

/* 0 initialized; 1 UNKNOWN/unqualified; -1 allocation/solve failure. P is
 * unchanged for every nonzero return. Caller pre-owns unknown P pages, as the
 * parallel hole loop already does. Rim counters count edge incidences. */
static int alf_surface_continue(const AgGeo *g, AgLayer *P, const AgLayer *state, const uint8_t held[256],
                                const size_t *nodes, size_t n, double h, const AlfSurfaceRefs *refs, AlfSurfaceStats *stats)
{
    AlfSurfaceStats local={0}; AlfSurfaceStats *st=stats ? stats : &local;
    uint8_t *status=st->node_status; size_t capacity=st->node_status_capacity;
    memset(st,0,sizeof *st); st->node_status=status; st->node_status_capacity=capacity; st->nodes=n;
    if (status && capacity<n) { st->invalid_input=1; return 1; }
    if (status) memset(status,ALF_SURFACE_NODE_UNKNOWN,n);
    if (!n) return 0;
    if (!g || !P || !state || !held || !nodes || !refs || !isfinite(h) || !(h>0) ||
        n>(size_t)INT_MAX/4 || n>SIZE_MAX/(6*sizeof(double)) || P->bad || state->bad ||
        P->esz!=3*sizeof(float) || state->esz!=1 || !P->pg || !state->pg ||
        P->npages!=g->npages || state->npages!=g->npages || P->psh!=g->psh || state->psh!=g->psh ||
        P->pbytes/P->esz!=(g->sh<0 ? g->N : g->S) || state->pbytes!=(g->sh<0 ? g->N : g->S) ||
        (refs->node_face && (refs->node_face->npages!=g->npages || refs->node_face->psh!=g->psh ||
                            refs->node_face->pbytes/sizeof(int32_t)!=(g->sh<0 ? g->N : g->S)))) { st->invalid_input=1; return 1; }
    size_t *sorted=ALF_SURFACE_ALLOC(2*n*sizeof *sorted), *queue=ALF_SURFACE_ALLOC(n*sizeof *queue);
    int *rows=ALF_SURFACE_ALLOC(3*n*sizeof *rows), *cols=ALF_SURFACE_ALLOC(3*n*sizeof *cols);
    double *vals=ALF_SURFACE_ALLOC(3*n*sizeof *vals), *B=ALF_SURFACE_ALLOC(6*n*sizeof *B);
    double *frames=ALF_SURFACE_ALLOC(6*n*sizeof *frames), *candidate=ALF_SURFACE_ALLOC(3*n*sizeof *candidate);
    uint8_t *reach=ALF_SURFACE_ALLOC(n); SparseFactor_T fac=NULL; int rc=-1; size_t nt=0, tail=0;
    SparseRepeat_T rep=NULL;   /* (2026-10-28) the two systems' shared pattern (ALF_SURFACE_REPEAT) */
    if (!sorted || !queue || !rows || !cols || !vals || !B || !frames || !candidate || !reach) { st->allocation_failed=1; goto out; }
    memset(reach,0,n); memset(B,0,6*n*sizeof *B);
    for (size_t q=0; q<n; q++) {
        size_t node=nodes[q], page=node >> P->psh;
        if (node>=g->N || ag_ci(g,node)>=g->W || page>=P->npages ||
            (node >> state->psh)>=state->npages || held[ag_u8(state,node)] || !ag_own(P,page)) { st->invalid_input=1; rc=1; goto out; }
        sorted[2*q]=node; sorted[2*q+1]=q;
    }
    qsort(sorted,n,2*sizeof *sorted,alf_surface_pair_cmp);
    for (size_t q=1; q<n; q++) if (sorted[2*q]==sorted[2*q-2]) { st->invalid_input=1; rc=1; goto out; }
    /* Frame Laplacian: absent rim frames carry no invented direction. Every
     * component must reach at least one valid actual face before factorizing. */
    for (size_t q=0; q<n; q++) {
        size_t nb[4]; int m=ag_nb4(g,nodes[q],nb); double diag=0;
        for (int e=0; e<m; e++) {
            long other=alf_surface_find(sorted,n,nb[e]);
            if (other>=0) {
                diag+=1; if ((size_t)other<q) { rows[nt]=(int)q; cols[nt]=(int)other; vals[nt++]=-1; }
            } else if (held[ag_u8(state,nb[e])]) {
                double J[2][3]; int frame=alf_surface_frame(refs,nb[e],J);
                if (frame==ALF_SURFACE_FRAME_MISSING) st->rim_missing++;
                else if (frame==ALF_SURFACE_FRAME_SINGULAR) st->rim_singular++;
                else {
                    diag+=1; st->rim_valid++;
                    for (int k=0; k<6; k++) B[(size_t)k*n+q]+=J[k/3][k%3];
                    if (!reach[q]) { reach[q]=1; queue[tail++]=q; }
                }
            }
        }
        rows[nt]=(int)q; cols[nt]=(int)q; vals[nt++]=diag;
    }
    for (size_t at=0; at<tail; at++) {
        size_t nb[4]; int m=ag_nb4(g,nodes[queue[at]],nb);
        for (int e=0; e<m; e++) { long other=alf_surface_find(sorted,n,nb[e]); if (other>=0 && !reach[other]) { reach[other]=1; queue[tail++]=(size_t)other; } }
    }
    st->supported=tail; st->unseeded=n-tail;
    if (status) for (size_t q=0; q<n; q++) if (reach[q]) status[q]=ALF_SURFACE_NODE_SUPPORTED;
    if (tail!=n) { rc=1; goto out; }
#if ALF_SURFACE_REPEAT
    /* (2026-10-28, vesuvius-c-22) Sparse_factor_spd + Sparse_factor_solve_multi's arithmetic, the symbolic analysis kept for
     * the integration's system below (the same pattern): 32 threads' holes had evicted each other's patterns from
     * Sparse_factor_spd's 4-slot cache, and 0211's round-1 births spent 82% of their samples on CCS builds and orderings */
    if (Sparse_repeat_solve_multi(&rep,(int)n,(int)nt,rows,cols,vals,B,frames,6)) { st->solve_failed=1; goto out; }
#else
    if (ALF_SURFACE_FACTOR((int)n,(int)nt,rows,cols,vals,&fac) || ALF_SURFACE_SOLVE(fac,B,frames,6)) { st->solve_failed=1; goto out; }
    Sparse_factor_free(&fac);
#endif
    for (size_t q=0; q<n; q++) {
        double J[2][3], normal[3]; alf_surface_unpack(frames,n,q,J);
        if (!alf_surface_rank(J,normal)) { st->singular_frames++; if (status) status[q]=ALF_SURFACE_NODE_SINGULAR; }
    }
    if (st->singular_frames) { rc=1; goto out; }
    /* Integrate desired X(q)-X(r), holding every DATA neighbor fixed even
     * when its triangle frame was unavailable. An edge with that missing
     * frame uses the supported unknown endpoint, never a fabricated rim. */
    nt=0; memset(B,0,3*n*sizeof *B);
    for (size_t q=0; q<n; q++) {
        size_t node=nodes[q], nb[4]; int m=ag_nb4(g,node,nb); double diag=0, Jq[2][3];
        alf_surface_unpack(frames,n,q,Jq);
        for (int e=0; e<m; e++) {
            long other=alf_surface_find(sorted,n,nb[e]); double Jr[2][3];
            if (other>=0) {
                alf_surface_unpack(frames,n,(size_t)other,Jr);
                if ((size_t)other<q) { rows[nt]=(int)q; cols[nt]=(int)other; vals[nt++]=-1; }
            } else if (held[ag_u8(state,nb[e])]) {
                if (alf_surface_frame(refs,nb[e],Jr)!=ALF_SURFACE_FRAME_OK) memcpy(Jr,Jq,sizeof Jr);
                const float *pr=ag_p3(P,nb[e]);
                for (int d=0; d<3; d++) { if (!isfinite(pr[d])) { st->invalid_input=1; rc=1; goto out; } B[(size_t)d*n+q]+=pr[d]; }
            } else continue;
            diag+=1;
            double du=h*((double)ag_ci(g,node)-(double)ag_ci(g,nb[e]));
            double dv=h*((double)ag_cj(g,node)-(double)ag_cj(g,nb[e]));
            for (int d=0; d<3; d++) B[(size_t)d*n+q]+=.5*(du*(Jq[0][d]+Jr[0][d])+dv*(Jq[1][d]+Jr[1][d]));
        }
        rows[nt]=(int)q; cols[nt]=(int)q; vals[nt++]=diag;
    }
#if ALF_SURFACE_REPEAT
    if (Sparse_repeat_solve_multi(&rep,(int)n,(int)nt,rows,cols,vals,B,candidate,3)) { st->solve_failed=1; goto out; }
#else
    if (ALF_SURFACE_FACTOR((int)n,(int)nt,rows,cols,vals,&fac) || ALF_SURFACE_SOLVE(fac,B,candidate,3)) { st->solve_failed=1; goto out; }
#endif
    for (size_t q=0; q<3*n; q++) {
        if (!isfinite(candidate[q]) || fabs(candidate[q])>FLT_MAX) { st->solve_failed=1; goto out; }
        candidate[q]=(double)(float)candidate[q];
    }
    if (alf_surface_triangles(g,P,state,held,nodes,n,sorted,frames,candidate,refs,st)) { rc=1; goto out; }
    for (size_t q=0; q<n; q++) {
        float *p=ag_p3w(P,nodes[q]); for (int d=0; d<3; d++) p[d]=(float)candidate[(size_t)d*n+q];
        if (status) status[q]=ALF_SURFACE_NODE_SOLVED;
    }
    rc=0;
out:
    if (fac) Sparse_factor_free(&fac);
    Sparse_repeat_free(&rep);
    ALF_SURFACE_FREE(sorted); ALF_SURFACE_FREE(queue); ALF_SURFACE_FREE(rows); ALF_SURFACE_FREE(cols);
    ALF_SURFACE_FREE(vals); ALF_SURFACE_FREE(B); ALF_SURFACE_FREE(frames); ALF_SURFACE_FREE(candidate); ALF_SURFACE_FREE(reach);
    return rc;
}
