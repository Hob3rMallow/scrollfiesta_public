#include "join_select.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct js_edge { struct js_edge *next; int a,b; } js_edge;

static int js_root(int *parent,int i)
{
    while (parent[i]!=i) { parent[i]=parent[parent[i]]; i=parent[i]; }
    return i;
}

static int js_conflict(const SliceMatchJoin *a,const SliceMatchJoin *b,int r)
{
    if (a->a==b->a || a->a==b->b || a->b==b->a || a->b==b->b) return 1;
    /* Convex-hull bounding boxes; safely prune distant curves before sampling. */
    for (int axis=0;axis<2;axis++) {
        float alo=a->curve.p[axis], ahi=alo, blo=b->curve.p[axis], bhi=blo;
        for (int k=2;k<8;k+=2) {
            alo=fminf(alo,a->curve.p[k+axis]); ahi=fmaxf(ahi,a->curve.p[k+axis]);
            blo=fminf(blo,b->curve.p[k+axis]); bhi=fmaxf(bhi,b->curve.p[k+axis]);
        }
        if (alo > bhi+(float)(2*r+3) || blo > ahi+(float)(2*r+3)) return 0;
    }
    return JoinPaint_curves_conflict(&a->curve,&b->curve,r);
}

typedef struct {
    uint32_t conflict[24], best_bits;
    double weight[24], best;
    int nodes, exhausted;
} js_search;

static void js_visit(js_search *s,uint32_t available,uint32_t chosen,double value)
{
    if (++s->nodes > 100000) { s->exhausted=1; return; }
    if (!available) {
        if (value > s->best+1e-9) { s->best=value; s->best_bits=chosen; }
        return;
    }
    double upper=value; int first=-1;
    for (int i=0;i<24;i++) if (available & (1u<<i)) {
        upper+=s->weight[i]; if (first<0) first=i;
    }
    if (upper <= s->best+1e-9) return;
    uint32_t bit=1u<<first, rest=available & ~bit;
    js_visit(s,rest & ~s->conflict[first],chosen|bit,value+s->weight[first]);
    if (!s->exhausted) js_visit(s,rest,chosen,value);
}

void JoinSelect_run(Arena_T arena,const SliceMatchJoin *c,int n,int radius,
                     uint8_t *take,int *exact,int *bounded)
{
    *exact=0; *bounded=0;
    if (!n) return;
    memset(take,0,(size_t)n);
    Arena_Mark mark=Arena_save(arena);
    int *parent=ARENA_ALLOC(arena,(size_t)n*sizeof(*parent));
    int *degree=ARENA_CALLOC(arena,(size_t)n,sizeof(*degree));
    int *next=ARENA_ALLOC(arena,(size_t)n*sizeof(*next));
    int *head=ARENA_ALLOC(arena,(size_t)n*sizeof(*head));
    for (int i=0;i<n;i++) { parent[i]=i; head[i]=-1; }
    js_edge *edges=NULL;
    for (int i=0;i<n;i++) for (int j=i+1;j<n;j++) {
        if (!js_conflict(&c[i],&c[j],radius)) continue;
        js_edge *e=ARENA_ALLOC(arena,sizeof(*e));
        e->a=i; e->b=j; e->next=edges; edges=e;
        degree[i]++; degree[j]++;
        int a=js_root(parent,i), b=js_root(parent,j);
        if (a!=b) parent[b]=a;
    }
    int *offset=ARENA_ALLOC(arena,((size_t)n+1)*sizeof(*offset));
    offset[0]=0;
    for (int i=0;i<n;i++) { offset[i+1]=offset[i]+degree[i]; degree[i]=0; }
    int *adj=ARENA_ALLOC(arena,((size_t)offset[n]+1)*sizeof(*adj));
    for (js_edge *e=edges;e;e=e->next) {
        adj[offset[e->a]+degree[e->a]++]=e->b;
        adj[offset[e->b]+degree[e->b]++]=e->a;
    }
    for (int i=n-1;i>=0;i--) {
        int root=js_root(parent,i); next[i]=head[root]; head[root]=i;
    }
    for (int root=0;root<n;root++) {
        if (head[root]<0) continue;
        int count=0, ids[24];
        for (int i=head[root];i>=0;i=next[i]) {
            if (count<24) ids[count]=i;
            count++;
            int allowed=1;
            for (int k=offset[i];k<offset[i+1];k++) if (take[adj[k]]) { allowed=0; break; }
            if (allowed) take[i]=1;
        }
        if (count<=24) {
            js_search search={0};
            for (int i=0;i<count;i++) {
                int id=ids[i]; search.weight[i]=(double)c[id].score;
                if (take[id]) { search.best+=search.weight[i]; search.best_bits|=1u<<i; }
                for (int j=0;j<count;j++) for (int k=offset[id];k<offset[id+1];k++)
                    if (adj[k]==ids[j]) { search.conflict[i]|=1u<<j; break; }
            }
            js_visit(&search,(1u<<count)-1u,0,0.0);
            for (int i=0;i<count;i++) take[ids[i]]=(uint8_t)((search.best_bits>>i)&1u);
            if (search.exhausted) (*bounded)++; else (*exact)++;
        } else {
            (*bounded)++;
            /* Bounded local exchange: two compatible proposals can displace
             * one early greedy choice. Every change preserves ALL conflicts. */
            for (int pass=0;pass<4;pass++) {
                int improved=0;
                for (int i=head[root];i>=0;i=next[i]) if (!take[i]) {
                    int blocker=-1, blocks=0;
                    for (int k=offset[i];k<offset[i+1];k++) if (take[adj[k]]) {
                        blocker=adj[k]; blocks++;
                    }
                    if (blocks!=1) continue;
                    for (int j=next[i];j>=0;j=next[j]) if (!take[j]) {
                        if (c[i].score+c[j].score <= c[blocker].score+1e-6f) continue;
                        int valid=1;
                        for (int k=offset[j];k<offset[j+1];k++)
                            if (adj[k]==i || (take[adj[k]] && adj[k]!=blocker)) { valid=0; break; }
                        if (!valid) continue;
                        take[blocker]=0; take[i]=take[j]=1; improved=1; break;
                    }
                }
                if (!improved) break;
            }
        }
    }
    Arena_restore(arena,mark);
}

int JoinSelect_selftest(void)
{
    Arena_T arena=Arena_new();
    SliceMatchJoin c[4]; memset(c,0,sizeof(c));
    /* Greedy's top horizontal join blocks TWO vertical, noncrossing joins. */
    const int xy[3][4]={{32,10,32,54},{10,22,54,22},{10,42,54,42}};
    for (int i=0;i<3;i++) {
        SliceTraceEndpoint a={0},b={0};
        a.y=xy[i][0];a.x=xy[i][1];b.y=xy[i][2];b.x=xy[i][3];
        float d=hypotf((float)(b.y-a.y),(float)(b.x-a.x));
        a.tan_dy=(float)(b.y-a.y)/d; a.tan_dx=(float)(b.x-a.x)/d;
        b.tan_dy=-a.tan_dy;b.tan_dx=-a.tan_dx;
        JoinPaint_curve_default(&a,&b,&c[i].curve);
        c[i].a=2*i;c[i].b=2*i+1;c[i].score=i?0.7f:0.9f;
    }
    uint8_t take[4]; int exact,bounded,fails=0;
    JoinSelect_run(arena,c,3,1,take,&exact,&bounded);
    fails+=take[0] || !take[1] || !take[2] || bounded || exact!=1;
    /* Shared endpoints also conflict even when geometry is far apart. */
    c[2].a=c[1].a;
    JoinSelect_run(arena,c,3,1,take,&exact,&bounded);
    fails+=!take[0] || take[1] || take[2];
    /* Four tips, TWO complete pairings: diagonal pairing crosses, horizontal
     * pairing does not. Reject the crossing solution, not both whole gaps. */
    const int tips[4][2]={{16,16},{16,48},{48,16},{48,48}};
    const int pair[4][2]={{0,3},{1,2},{0,1},{2,3}};
    for(int i=0;i<4;i++) {
        SliceTraceEndpoint a={0},b={0};
        a.y=tips[pair[i][0]][0];a.x=tips[pair[i][0]][1];
        b.y=tips[pair[i][1]][0];b.x=tips[pair[i][1]][1];
        float d=hypotf((float)(b.y-a.y),(float)(b.x-a.x));
        a.tan_dy=(float)(b.y-a.y)/d;a.tan_dx=(float)(b.x-a.x)/d;
        b.tan_dy=-a.tan_dy;b.tan_dx=-a.tan_dx;
        JoinPaint_curve_default(&a,&b,&c[i].curve);
        c[i].a=pair[i][0];c[i].b=pair[i][1];c[i].score=i<2?0.9f:0.7f;
    }
    JoinSelect_run(arena,c,4,1,take,&exact,&bounded);
    fails+=take[0] || take[1] || !take[2] || !take[3];
    /* A 25-candidate component exercises the bounded fallback. */
    SliceMatchJoin many[25]; uint8_t picked[25];
    for (int i=0;i<25;i++) { many[i]=c[0]; many[i].score=1.0f-0.01f*(float)i; }
    JoinSelect_run(arena,many,25,1,picked,&exact,&bounded);
    int count=0;for(int i=0;i<25;i++) count+=picked[i];
    fails+=count!=1 || !picked[0] || bounded!=1;
    Arena_dispose(&arena);
    fprintf(stderr,"JoinSelect_selftest: %s\n",fails?"FAIL":"ok");
    return fails;
}
