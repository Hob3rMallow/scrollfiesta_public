/* Actual-triangle frames for a growth-gap rim (2026-10-26).
 *
 * Include after asm_surface_continue.inc. This adapter is derivative evidence
 * only: its private triangle soup is never a material/contact mesh. Prefer the
 * exact original raster triangle, including its singular/missing diagnostic;
 * where no original face exists, use a complete held fine-grid cell's actual
 * (a,b,c)/(a,c,d) triangle. Never estimate a second tangent from a 1-D stencil.
 *
 * Initialize once per piece, rebuild for each cell-connected unknown domain,
 * then dispose. The AgLayer pointer table is O(grid pages), allocated once;
 * triangle scratch is O(unique held rim nodes), and owned value pages cover
 * only visited rims. Rebuild clears only touched pages, not the whole table.
 * Flat-grid test views retain their ordinary dense single-page semantics.
 * The adapter contains interior pointers: do not copy/move an initialized one.
 */
#ifndef ALF_ADAPTER_ALLOC
#define ALF_ADAPTER_ALLOC malloc
#define ALF_ADAPTER_FREE free
#endif
#ifndef ALF_ADAPTER_ARENA_NEW
#define ALF_ADAPTER_ARENA_NEW Arena_new_sized
#define ALF_ADAPTER_ARENA_ALLOC ARENA_ALLOC
#endif
#ifndef ALF_ADAPTER_ARENA_DISPOSE
#define ALF_ADAPTER_ARENA_DISPOSE Arena_dispose
#endif
#ifndef ALF_ADAPTER_LAYER_INIT
#define ALF_ADAPTER_LAYER_INIT ag_layer_init
#endif
#ifndef ALF_ADAPTER_PAGE_MAKE
#define ALF_ADAPTER_PAGE_MAKE ag_page_make
#endif

typedef struct AlfSurfaceAdapterStats {
    size_t unknowns, rim_nodes, source_faces, source_singular, source_missing;
    size_t grid_faces, grid_singular, missing, touched_pages;
    int invalid_input, allocation_failed;
} AlfSurfaceAdapterStats;

typedef struct AlfSurfaceAdapter {
    AlfSurfaceRefs refs;
    AlfSurfaceAdapterStats stats;
    AgGeo geometry;
    AgLayer node_face;
    Arena_T arena;
    AsmRun run;
    AsmChart chart;
    size_t chart_id, first[2];
    size_t *pages, n_pages, cap_pages;
    int initialized;
} AlfSurfaceAdapter;

static void alf_surface_adapter_dispose(AlfSurfaceAdapter *out)
{
    if (!out) return;
    ag_layer_free(&out->node_face);
    if (out->arena) ALF_ADAPTER_ARENA_DISPOSE(&out->arena);
    ALF_ADAPTER_FREE(out->pages);
    memset(out,0,sizeof *out);
}

/* out must be fresh/zeroed or previously disposed. */
static int alf_surface_adapter_init(AlfSurfaceAdapter *out, const AgGeo *g)
{
    if (!out) return 1;
    memset(out,0,sizeof *out);
    if (!g || !g->W || !g->H || !g->S || !g->npages ||
        g->npages>SIZE_MAX/sizeof(void *) || g->S>SIZE_MAX/sizeof(int32_t)) return 1;
    int32_t absent=-1;
    if (ALF_ADAPTER_LAYER_INIT(&out->node_face,g,sizeof absent,&absent,NULL)) {
        alf_surface_adapter_dispose(out); return -1;
    }
    out->geometry=*g; out->initialized=1;
    out->run.charts=&out->chart; out->run.n_charts=1;
    out->refs.run=&out->run; out->refs.charts=&out->chart_id; out->refs.n=1;
    out->refs.face_first=out->first; out->refs.node_face=&out->node_face;
    return 0;
}

static void alf_surface_adapter_clear(AlfSurfaceAdapter *out)
{
    for (size_t q=0;q<out->n_pages;q++)
        memset(out->node_face.pg[out->pages[q]],0xff,out->node_face.pbytes);
    out->n_pages=0;
    if (out->arena) ALF_ADAPTER_ARENA_DISPOSE(&out->arena);
    memset(&out->chart,0,sizeof out->chart); out->first[1]=0;
}

static size_t alf_adapter_hash(size_t node, size_t cap)
{
    uint64_t x=(uint64_t)node;
    x^=x>>30; x*=UINT64_C(0xbf58476d1ce4e5b9);
    x^=x>>27; x*=UINT64_C(0x94d049bb133111eb); x^=x>>31;
    return (size_t)x&(cap-1);
}

/* Empty keys are SIZE_MAX, outside the validated grid's node range. */
static int alf_adapter_insert(size_t **table, size_t *cap, size_t *count, size_t node)
{
    if (*cap) {
        size_t slot=alf_adapter_hash(node,*cap);
        while ((*table)[slot]!=SIZE_MAX) {
            if ((*table)[slot]==node) return 0;
            slot=(slot+1)&(*cap-1);
        }
    }
    if (!*cap || *count>=*cap/2) {
        size_t next=*cap ? *cap*2 : 16;
        if (next<*cap || next>SIZE_MAX/sizeof(size_t)) return -1;
        size_t *fresh=ALF_ADAPTER_ALLOC(next*sizeof *fresh);
        if (!fresh) return -1;
        for (size_t q=0;q<next;q++) fresh[q]=SIZE_MAX;
        for (size_t q=0;q<*cap;q++) if ((*table)[q]!=SIZE_MAX) {
            size_t slot=alf_adapter_hash((*table)[q],next);
            while (fresh[slot]!=SIZE_MAX) slot=(slot+1)&(next-1);
            fresh[slot]=(*table)[q];
        }
        ALF_ADAPTER_FREE(*table); *table=fresh; *cap=next;
    }
    size_t slot=alf_adapter_hash(node,*cap);
    while ((*table)[slot]!=SIZE_MAX) slot=(slot+1)&(*cap-1);
    (*table)[slot]=node; (*count)++; return 0;
}

/* 0 no original ID; 1 exact original triangle copied; 2 ID exists but its
 * references are invalid. Never hide a singular/invalid original with a grid
 * substitute. The caller has already validated the node-face layer shape. */
static int alf_adapter_source(const AlfSurfaceRefs *refs, size_t node, float xyz[9], double uv[6])
{
    if (!refs || !refs->node_face) return 0;
    int32_t id=ag_i32(refs->node_face,node);
    if (id<0) return 0;
    if (!refs->run || !refs->run->charts || !refs->charts || !refs->n || !refs->face_first ||
        (size_t)id<refs->face_first[0] || (size_t)id>=refs->face_first[refs->n]) return 2;
    size_t lo=0,hi=refs->n;
    while (lo<hi) { size_t mid=lo+(hi-lo)/2; if (refs->face_first[mid+1]<=(size_t)id) lo=mid+1; else hi=mid; }
    if (lo>=refs->n || refs->charts[lo]>=refs->run->n_charts || refs->face_first[lo]>(size_t)id) return 2;
    const AsmChart *c=refs->run->charts+refs->charts[lo];
    size_t face=(size_t)id-refs->face_first[lo];
    if (face>=c->nf || !c->faces || !c->xyz || (!c->uv && !c->placed_uv)) return 2;
    for (int k=0;k<3;k++) {
        int32_t v=c->faces[3*face+(size_t)k];
        if (v<0 || (size_t)v>=c->nv) return 2;
        memcpy(xyz+3*k,c->xyz+3*(size_t)v,3*sizeof(float));
        AsmChart_point(c,(size_t)v,uv+2*k);
    }
    return 1;
}

/* Use the qualified provider itself to assess an actual candidate triangle. */
static int alf_adapter_triangle_frame(float xyz[9], double uv[6], double J[2][3])
{
    int32_t indices[3]={0,1,2},id=0;
    AsmChart chart={0}; AsmRun run={0}; AgGeo one; AgLayer face;
    size_t charts=0,first[2]={0,1};
    chart.nv=3; chart.nf=1; chart.xyz=xyz; chart.placed_uv=uv; chart.faces=indices;
    run.charts=&chart; run.n_charts=1; ag_geo_flat(&one,1,1); ag_layer_flat(&face,&one,&id,sizeof id);
    AlfSurfaceRefs refs={&run,&charts,1,first,&face};
    return alf_surface_frame(&refs,0,J);
}

/* First valid incident emitted triangle in ascending cell (y,x), then its
 * fixed diagonal order. A complete held four-corner cell is mandatory even
 * when the chosen triangle itself has only three corners. */
static int alf_adapter_grid(const AgGeo *g, const AgLayer *P, const AgLayer *state,
                            const uint8_t held[256], size_t node, double h, double u0, double v0,
                            float xyz[9], double uv[6], size_t *singular)
{
    size_t i=ag_ci(g,node),j=ag_cj(g,node);
    const int tri[2][3]={{0,1,2},{0,2,3}};
    for (int oy=1;oy>=0;oy--) for (int ox=1;ox>=0;ox--) {
        if ((oy && !j) || (ox && !i)) continue;
        size_t x=i-(size_t)ox,y=j-(size_t)oy;
        if (x+1>=g->W || y+1>=g->H) continue;
        size_t a=ag_at(g,x,y),cell[4]={a,a+1,a+g->Ws+1,a+g->Ws}; int known=1;
        for (int k=0;k<4;k++) {
            if (!held[ag_u8(state,cell[k])]) { known=0; break; }
            const float *p=ag_p3(P,cell[k]);
            for (int d=0;d<3;d++) if (!isfinite(p[d])) known=0;
        }
        if (!known) continue;
        for (int t=0;t<2;t++) {
            int incident=0;
            for (int k=0;k<3;k++) incident|=cell[tri[t][k]]==node;
            if (!incident) continue;
            for (int k=0;k<3;k++) {
                size_t v=cell[tri[t][k]];
                memcpy(xyz+3*k,ag_p3(P,v),3*sizeof(float));
                uv[2*k]=u0+h*(double)ag_ci(g,v); uv[2*k+1]=v0+h*(double)ag_cj(g,v);
            }
            double J[2][3];
            if (alf_adapter_triangle_frame(xyz,uv,J)==ALF_SURFACE_FRAME_OK) return 1;
            (*singular)++;
        }
    }
    return 0;
}

/* 0 built (individual missing frames remain UNKNOWN downstream); 1 invalid
 * input; -1 allocation failure. All caller geometry/state/source bytes are
 * read-only. On any error no frame from a previous build remains available.
 * A page allocation failure disposes the adapter; initialize it again before
 * reuse. Other failures leave a valid empty reusable adapter. */
static int alf_surface_adapter_build(AlfSurfaceAdapter *out, const AgGeo *g, const AgLayer *P,
                                     const AgLayer *state, const uint8_t held[256],
                                     const size_t *nodes, size_t n, double h, double u0, double v0,
                                     const AlfSurfaceRefs *original)
{
    if (!out || !out->initialized) return 1;
    alf_surface_adapter_clear(out); memset(&out->stats,0,sizeof out->stats); out->stats.unknowns=n;
    if (!g || !P || !state || !held || (n && !nodes) || !isfinite(h) || !(h>0) || !isfinite(u0) || !isfinite(v0) ||
        g->W!=out->geometry.W || g->H!=out->geometry.H || g->Ws!=out->geometry.Ws || g->N!=out->geometry.N ||
        g->psh!=out->geometry.psh || g->S!=out->geometry.S || g->npages!=out->geometry.npages ||
        P->bad || state->bad || !P->pg || !state->pg || P->esz!=3*sizeof(float) || state->esz!=1 ||
        P->npages!=g->npages || state->npages!=g->npages || P->psh!=g->psh || state->psh!=g->psh ||
        P->pbytes/P->esz!=g->S || state->pbytes!=g->S ||
        (original && original->node_face && (original->node_face->bad || !original->node_face->pg ||
            original->node_face->esz!=sizeof(int32_t) || original->node_face->npages!=g->npages ||
            original->node_face->psh!=g->psh || original->node_face->pbytes/sizeof(int32_t)!=g->S))) {
        out->stats.invalid_input=1; return 1;
    }
    if (!n) return 0;
    size_t *table=NULL,*rim=NULL,cap=0,count=0; int rc=-1;
    for (size_t q=0;q<n;q++) {
        size_t node=nodes[q];
        if (node>=g->N || ag_ci(g,node)>=g->W || held[ag_u8(state,node)]) { out->stats.invalid_input=1; rc=1; goto done; }
        size_t i=ag_ci(g,node),j=ag_cj(g,node);
        for (int dy=-1;dy<=1;dy++) for (int dx=-1;dx<=1;dx++) {
            if ((!dx && !dy) || (dx<0 && !i) || (dy<0 && !j) || (dx>0 && i+1>=g->W) || (dy>0 && j+1>=g->H)) continue;
            size_t x=dx<0 ? i-1 : dx>0 ? i+1 : i,y=dy<0 ? j-1 : dy>0 ? j+1 : j;
            size_t v=ag_at(g,x,y);
            if (held[ag_u8(state,v)] && alf_adapter_insert(&table,&cap,&count,v)) goto done;
        }
    }
    out->stats.rim_nodes=count;
    if (!count) { rc=0; goto done; }
    if (count>(size_t)INT32_MAX/3 || count>SIZE_MAX/(9*sizeof(float)) || count>SIZE_MAX/(6*sizeof(double))) goto done;
    rim=ALF_ADAPTER_ALLOC(count*sizeof *rim); if (!rim) goto done;
    size_t at=0; for (size_t q=0;q<cap;q++) if (table[q]!=SIZE_MAX) rim[at++]=table[q];
    qsort(rim,count,sizeof *rim,alf_surface_pair_cmp);
    if (count>out->cap_pages) {
        size_t *pages=ALF_ADAPTER_ALLOC(count*sizeof *pages); if (!pages) goto done;
        ALF_ADAPTER_FREE(out->pages); out->pages=pages; out->cap_pages=count;
    }
    volatile int raised=0;
    TRY {
        out->arena=ALF_ADAPTER_ARENA_NEW(65536);
        out->chart.xyz=ALF_ADAPTER_ARENA_ALLOC(out->arena,9*count*sizeof(float));
        out->chart.placed_uv=ALF_ADAPTER_ARENA_ALLOC(out->arena,6*count*sizeof(double));
        out->chart.faces=ALF_ADAPTER_ARENA_ALLOC(out->arena,3*count*sizeof(int32_t));
    } EXCEPT(Arena_Failed) { raised=1; } END_TRY;
    if (raised) goto done;
    for (size_t q=0;q<count;q++) {
        float xyz[9]; double uv[6],J[2][3];
        int source=alf_adapter_source(original,rim[q],xyz,uv),have=0;
        if (source==1) {
            have=1; out->stats.source_faces++;
            out->stats.source_singular+=alf_adapter_triangle_frame(xyz,uv,J)==ALF_SURFACE_FRAME_SINGULAR;
        } else if (source==2) out->stats.source_missing++;
        else {
            have=alf_adapter_grid(g,P,state,held,rim[q],h,u0,v0,xyz,uv,&out->stats.grid_singular);
            out->stats.grid_faces+=(size_t)have;
        }
        if (!have) { out->stats.missing++; continue; }
        size_t face=out->chart.nf,page=rim[q] >> out->node_face.psh;
        memcpy(out->chart.xyz+9*face,xyz,sizeof xyz); memcpy(out->chart.placed_uv+6*face,uv,sizeof uv);
        for (int k=0;k<3;k++) out->chart.faces[3*face+(size_t)k]=(int32_t)(3*face+(size_t)k);
        if (!out->n_pages || out->pages[out->n_pages-1]!=page) out->pages[out->n_pages++]=page;
        if (!ag_own(&out->node_face,page)) ALF_ADAPTER_PAGE_MAKE(&out->node_face,page);
        if (out->node_face.bad) goto done;
        ((int32_t *)out->node_face.pg[page])[rim[q]&out->node_face.pmask]=(int32_t)face;
        out->chart.nf++; out->chart.nv+=3;
    }
    out->first[1]=out->chart.nf; out->stats.touched_pages=out->n_pages; rc=0;
done:
    ALF_ADAPTER_FREE(table); ALF_ADAPTER_FREE(rim);
    if (rc) {
        if (out->node_face.bad) {
            alf_surface_adapter_dispose(out); out->stats.allocation_failed=1;
        } else {
            alf_surface_adapter_clear(out);
            if (rc<0) out->stats.allocation_failed=1;
        }
    }
    return rc;
}
