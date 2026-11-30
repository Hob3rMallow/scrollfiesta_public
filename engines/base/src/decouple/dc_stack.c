/* dc_stack.c -- see dc_stack.h. */
#include "dc_stack.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "dc_clock.h"
#include "dc_hash.h"
#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"

#define IDX(z, y, x, H, W) ((size_t)(z) * (size_t)(H) * (size_t)(W) + (size_t)(y) * (size_t)(W) + (size_t)(x))
#define TG_SIGNED 8u
#define ST_SBINS 64
#define ST_KBINS 9          /* k in -4..4 */

/* ---------------------------------------------------------------- sign propagation per segment */

static int st_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static int st_me(void)
{
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

/* the neighbourhood the walk will read at voxel p: lab, tangled and nrm at p and its +-W, +-HW neighbours (+-1 share
 * p's lines but at a line's ends) -- a cache hint only (2026-11-04: a big segment's walk waited on memory) */
#define SW_AHEAD 16          /* queue entries ahead of the walk */
static inline void sw_prefetch(const DcFields *f, const DcTangle *tg, size_t p, size_t W, size_t HW, size_t N)
{
    const size_t at[5] = { p, p >= W ? p - W : p, p + W < N ? p + W : p, p >= HW ? p - HW : p, p + HW < N ? p + HW : p };
    for (int k = 0; k < 5; k++) {
        ves_prefetch(tg->lab + at[k]);
        ves_prefetch(tg->tangled + at[k]);
        ves_prefetch(f->nrm + 3 * at[k]);
    }
}

/* the sign walk from voxel s through its segment: the propagated normals agree with their BFS parent's */
static void sign_walk(DcFields *f, DcTangle *tg, int D, int H, int W, size_t s, DcVox *queue)
{
    size_t HW = (size_t)H * (size_t)W, N = (size_t)D * HW;
    int32_t seg = tg->lab[s];
    size_t head = 0, tail = 0;
    queue[tail++] = (DcVox)s; tg->tangled[s] |= TG_SIGNED;
    while (head < tail) {
        if (head + SW_AHEAD < tail) sw_prefetch(f, tg, (size_t)queue[head + SW_AHEAD], (size_t)W, HW, N);
        size_t i = (size_t)queue[head++];
        const int8_t *ni = f->nrm + 3 * i;
        const uint32_t i32 = (uint32_t)i, hw32 = (uint32_t)HW, z32 = i32 / hw32, r32 = i32 - z32 * hw32, y32 = r32 / (uint32_t)W;
        size_t z = z32, y = y32, x = r32 - y32 * (uint32_t)W;          /* a DcVox: 32-bit divisions */
        size_t nb[6]; int nn = 0;
        if (x > 0) nb[nn++] = i - 1;
        if (x + 1 < (size_t)W) nb[nn++] = i + 1;
        if (y > 0) nb[nn++] = i - (size_t)W;
        if (y + 1 < (size_t)H) nb[nn++] = i + (size_t)W;
        if (z > 0) nb[nn++] = i - HW;
        if (z + 1 < (size_t)D) nb[nn++] = i + HW;
        for (int q = 0; q < nn; q++) {
            size_t j = nb[q];
            if (tg->lab[j] != seg || (tg->tangled[j] & TG_SIGNED)) continue;
            int8_t *nj = f->nrm + 3 * j;
            if (!nj[0] && !nj[1] && !nj[2]) continue;   /* no normal: not a carrier */
            int dot = ni[0] * nj[0] + ni[1] * nj[1] + ni[2] * nj[2];
            if (dot < 0) { nj[0] = (int8_t)-nj[0]; nj[1] = (int8_t)-nj[1]; nj[2] = (int8_t)-nj[2]; }
            tg->tangled[j] |= TG_SIGNED; queue[tail++] = (DcVox)j;
        }
    }
}

static void propagate_signs_serial(DcFields *f, DcTangle *tg, int D, int H, int W, DcVox *queue)
{
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    for (size_t s = 0; s < N; s++) {
        if (tg->lab[s] <= 0 || (tg->tangled[s] & TG_SIGNED)) continue;
        int8_t *ns = f->nrm + 3 * s;
        if (!ns[0] && !ns[1] && !ns[2]) continue;      /* a start needs a normal */
        sign_walk(f, tg, D, H, W, s, queue);
    }
}

/* the same walks in parallel, one segment per task: a walk never leaves its segment (lab == seg), so segments are
 * independent; within a segment the walks start in raster order, as in the serial scan, from the segment's voxel list
 * (raster order: per-slab counts, then a stable fill).  The scratch holds the lists [0, n) and the walk queues [n, 2n)
 * (a segment's queue is its own list's length: a walk visits each voxel once); serial when they would not fit. */
#define ST_SLAB 16
static void propagate_signs(DcFields *f, DcTangle *tg, int D, int H, int W, DcVox *scratch)
{
    size_t N = (size_t)D * (size_t)H * (size_t)W, HW = (size_t)H * (size_t)W;
    int32_t ns = tg->n_segs;
    int nsl = (D + ST_SLAB - 1) / ST_SLAB, k = 0;
    size_t stride = (size_t)ns + 1;
    uint32_t *cnt = ns > 0 ? (uint32_t *)calloc((size_t)nsl * stride, sizeof *cnt) : NULL;
    size_t *start = ns > 0 ? (size_t *)calloc(stride + 1, sizeof *start) : NULL;
    if (!cnt || !start) { free(cnt); free(start); propagate_signs_serial(f, tg, D, H, W, scratch); return; }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (k = 0; k < nsl; k++) {
        uint32_t *c = cnt + (size_t)k * stride;
        size_t i1 = (size_t)(k + 1) * ST_SLAB * HW < N ? (size_t)(k + 1) * ST_SLAB * HW : N;
        for (size_t i = (size_t)k * ST_SLAB * HW; i < i1; i++) { int32_t l = tg->lab[i]; if (l > 0 && l <= ns) c[l]++; }
    }
    /* start[l]: the first slot of label l; cnt becomes each slab's write position for l */
    size_t total = 0;
    for (size_t l = 1; l < stride; l++) {
        start[l] = total;
        for (k = 0; k < nsl; k++) { uint32_t c = cnt[(size_t)k * stride + l]; cnt[(size_t)k * stride + l] = (uint32_t)(total - start[l]); total += c; }
    }
    start[stride] = total;
    if (2 * total > N || total >= (size_t)UINT32_MAX) { free(cnt); free(start); propagate_signs_serial(f, tg, D, H, W, scratch); return; }
    DcVox *list = scratch, *queues = scratch + total;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (k = 0; k < nsl; k++) {
        uint32_t *c = cnt + (size_t)k * stride;
        size_t i1 = (size_t)(k + 1) * ST_SLAB * HW < N ? (size_t)(k + 1) * ST_SLAB * HW : N;
        for (size_t i = (size_t)k * ST_SLAB * HW; i < i1; i++) {
            int32_t l = tg->lab[i];
            if (l > 0 && l <= ns) list[start[l] + c[l]++] = (DcVox)i;
        }
    }
    long l = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (l = 1; l <= (long)ns; l++) {
        for (size_t q = start[l]; q < start[l + 1]; q++) {
            size_t s = (size_t)list[q];
            if (tg->tangled[s] & TG_SIGNED) continue;
            const int8_t *n8 = f->nrm + 3 * s;
            if (!n8[0] && !n8[1] && !n8[2]) continue;      /* a start needs a normal */
            sign_walk(f, tg, D, H, W, s, queues + start[l]);
        }
    }
    free(cnt); free(start);
}

/* the port's gauge sign: its normal (region gauge) against the propagated normal of a segment voxel at the contact */
static void port_gsigns(const DcFields *f, const DcTangle *tg, int D, int H, int W)
{
    for (int32_t k = 0; k < tg->n_ports; k++) {
        DcPort *p = &tg->ports[k];
        p->gsign = 1;
        if (!p->valid) continue;
        size_t HW = (size_t)H * (size_t)W, sv = (size_t)p->seed_vox;
        int cz = (int)(sv / HW), cy = (int)((sv % HW) / (size_t)W), cx = (int)(sv % (size_t)W);
        double best = 0.0; int found = 0;
        for (int dz = -2; dz <= 2 && !found; dz++) for (int dy = -2; dy <= 2 && !found; dy++) for (int dx = -2; dx <= 2 && !found; dx++) {
            int z = cz + dz, y = cy + dy, x = cx + dx;
            if (z < 0 || z >= D || y < 0 || y >= H || x < 0 || x >= W) continue;
            size_t i = IDX(z, y, x, H, W);
            if (tg->lab[i] != p->seg) continue;
            const int8_t *n = f->nrm + 3 * i;
            if (!n[0] && !n[1] && !n[2]) continue;
            best = p->n[0] * n[0] + p->n[1] * n[1] + p->n[2] * n[2];
            found = 1;
        }
        if (found && best < 0.0) p->gsign = -1;
    }
}

/* ---------------------------------------------------------------- patches */

typedef struct { int ncz, ncy, ncx; } Cells;

static inline int32_t cell_of(const Cells *c, int z, int y, int x)
{
    return ((z / DC_PATCH_CELL) * c->ncy + (y / DC_PATCH_CELL)) * c->ncx + (x / DC_PATCH_CELL);
}

/* a patch = one 6-connected piece of one segment INSIDE one cell (two turns of a wrap through the same cell are two
 * patches: they do not touch inside it); patch_of[v] per voxel; the 6-adjacent patches of one segment across cell
 * boundaries -> intra edges.
 * In parallel, and the serial numbering: a cell's patches never leave it, so the cells are walked independently (local
 * ids, the cell-raster scan and BFS of the serial pass), then numbered by a prefix over the cells in their serial order.
 * The intra edges are found per z slab in raster order and joined slab after slab: the serial pass's first-occurrence
 * order of the edges, and their face counts summed. */
typedef struct { DcPatch *p; double *cs; size_t n, cap; } PatchVec;
typedef struct { int32_t lo, hi, cnt; } EdgeRec;
typedef struct { EdgeRec *e; size_t n, cap; } EdgeVec;

static int patch_push(PatchVec *v)
{
    if (v->n < v->cap) return 0;
    size_t nc = v->cap ? 2 * v->cap : 256;
    DcPatch *g = (DcPatch *)realloc(v->p, nc * sizeof *g);
    if (!g) return -1;
    v->p = g;
    double *gc = (double *)realloc(v->cs, 3 * nc * sizeof *gc);
    if (!gc) return -1;
    v->cs = gc; v->cap = nc;
    return 0;
}

static int edge_push(EdgeVec *v, int32_t lo, int32_t hi)
{
    if (v->n == v->cap) {
        size_t nc = v->cap ? 2 * v->cap : 256;
        EdgeRec *g = (EdgeRec *)realloc(v->e, nc * sizeof *g);
        if (!g) return -1;
        v->e = g; v->cap = nc;
    }
    v->e[v->n].lo = lo; v->e[v->n].hi = hi; v->e[v->n].cnt = 1; v->n++;
    return 0;
}

static int build_patches(Arena_T arena, const DcTangle *tg, int D, int H, int W, const Cells *cells, int32_t *patch_of, DcStack *out)
{
    size_t N = (size_t)D * (size_t)H * (size_t)W, HW = (size_t)H * (size_t)W;
    const int CS = DC_PATCH_CELL;
    long NN = (long)N, ii = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (ii = 0; ii < NN; ii++) patch_of[ii] = -1;
    long nc = (long)cells->ncz * cells->ncy * cells->ncx, c = 0;
    PatchVec *pv = (PatchVec *)calloc((size_t)(nc ? nc : 1), sizeof *pv);
    int nt = st_threads(), failed = 0;
    DcVox *qbuf = (DcVox *)malloc((size_t)nt * (size_t)CS * CS * CS * sizeof(DcVox));
    if (!pv || !qbuf) { free(pv); free(qbuf); return -1; }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) reduction(+:failed)
#endif
    for (c = 0; c < nc; c++) {
        DcVox *queue = qbuf + (size_t)st_me() * (size_t)CS * CS * CS;
        int cx = (int)(c % cells->ncx), cy = (int)((c / cells->ncx) % cells->ncy), cz = (int)(c / ((long)cells->ncx * cells->ncy));
        int z0 = cz * CS, y0 = cy * CS, x0 = cx * CS, z1 = z0 + CS < D ? z0 + CS : D, y1 = y0 + CS < H ? y0 + CS : H, x1 = x0 + CS < W ? x0 + CS : W;
        PatchVec *V = &pv[c];
        for (int z = z0; z < z1 && !failed; z++) for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) {
            size_t s = IDX(z, y, x, H, W);
            int32_t seg = tg->lab[s];
            if (seg <= 0 || patch_of[s] >= 0) continue;
            if (patch_push(V)) { failed++; break; }
            int32_t p = (int32_t)V->n++;
            DcPatch *P = &V->p[p];
            double *cs = V->cs + 3 * (size_t)p;
            P->seg = seg; P->cell = (int32_t)c; P->n_vox = 0; cs[0] = cs[1] = cs[2] = 0.0;
            size_t head = 0, tail = 0;
            queue[tail++] = (DcVox)s; patch_of[s] = p;
            while (head < tail) {
                size_t i = (size_t)queue[head++];
                int iz = (int)(i / HW), iy = (int)((i % HW) / (size_t)W), ix = (int)(i % (size_t)W);
                P->n_vox++; cs[0] += iz; cs[1] += iy; cs[2] += ix;
                static const int d6[6][3] = {{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
                for (int q = 0; q < 6; q++) {
                    int zz = iz + d6[q][0], yy = iy + d6[q][1], xx = ix + d6[q][2];
                    if (zz < z0 || zz >= z1 || yy < y0 || yy >= y1 || xx < x0 || xx >= x1) continue;
                    size_t j = IDX(zz, yy, xx, H, W);
                    if (tg->lab[j] != seg || patch_of[j] >= 0) continue;
                    patch_of[j] = p; queue[tail++] = (DcVox)j;
                }
            }
        }
    }
    free(qbuf);
    /* the serial numbering: cells in order, each cell's patches in its own order */
    int32_t *base = failed ? NULL : (int32_t *)malloc(((size_t)nc + 1) * sizeof *base);
    size_t n = 0;
    if (base) { for (c = 0; c < nc; c++) { base[c] = (int32_t)n; n += pv[c].n; } base[nc] = (int32_t)n; }
    if (!base || n >= (size_t)INT32_MAX) {
        for (c = 0; c < nc; c++) { free(pv[c].p); free(pv[c].cs); }
        free(pv); free(base); return -1;
    }
    DcPatch *pt = (DcPatch *)ARENA_ALLOC(arena, (n ? n : 1) * sizeof *pt);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (c = 0; c < nc; c++) {
        const PatchVec *V = &pv[c];
        for (size_t p = 0; p < V->n; p++) {
            DcPatch *P = &pt[(size_t)base[c] + p];
            *P = V->p[p];
            for (int a = 0; a < 3; a++) P->c[a] = (float)(V->cs[3 * p + (size_t)a] / P->n_vox);
        }
        if (!V->n) continue;
        int cx = (int)(c % cells->ncx), cy = (int)((c / cells->ncx) % cells->ncy), cz = (int)(c / ((long)cells->ncx * cells->ncy));
        int z0 = cz * CS, y0 = cy * CS, x0 = cx * CS, z1 = z0 + CS < D ? z0 + CS : D, y1 = y0 + CS < H ? y0 + CS : H, x1 = x0 + CS < W ? x0 + CS : W;
        for (int z = z0; z < z1; z++) for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) {
            size_t s = IDX(z, y, x, H, W);
            if (patch_of[s] >= 0) patch_of[s] += base[c];
        }
    }
    for (c = 0; c < nc; c++) { free(pv[c].p); free(pv[c].cs); }
    free(pv); free(base);
    out->patches = pt; out->n_patches = (int32_t)n;
    /* intra edges: a voxel and its +z/+y/+x neighbour in the same segment but different patches (across a cell face):
     * per slab of ST_SLAB planes in raster order (a thread's own lookup table), then the slabs in order */
    int nsl = (D + ST_SLAB - 1) / ST_SLAB, k = 0;
    EdgeVec *ev = (EdgeVec *)calloc((size_t)nsl, sizeof *ev);
    if (!ev) return -1;
    failed = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(+:failed)
#endif
    {
        Arena_T ta = Arena_new();
        DcHash eset; DcHash_init(ta, &eset, 1024);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (k = 0; k < nsl; k++) {
            EdgeVec *E = &ev[k];
            memset(eset.key, 0xff, eset.cap * sizeof *eset.key); eset.n = 0;
            size_t i0 = (size_t)k * ST_SLAB * HW, i1 = (size_t)(k + 1) * ST_SLAB * HW < N ? (size_t)(k + 1) * ST_SLAB * HW : N;
            for (size_t i = i0; i < i1 && !failed; i++) {
                int32_t seg = tg->lab[i];
                if (seg <= 0) continue;
                int z = (int)(i / HW), y = (int)((i % HW) / (size_t)W), x = (int)(i % (size_t)W);
                size_t nb[3]; int nn = 0;
                if (x + 1 < W) nb[nn++] = i + 1;
                if (y + 1 < H) nb[nn++] = i + (size_t)W;
                if (z + 1 < D) nb[nn++] = i + HW;
                for (int q = 0; q < nn; q++) {
                    if (tg->lab[nb[q]] != seg) continue;
                    int32_t pa = patch_of[i], pb = patch_of[nb[q]];
                    if (pa < 0 || pb < 0 || pa == pb) continue;
                    int32_t lo = pa < pb ? pa : pb, hi = pa < pb ? pb : pa;
                    uint64_t key = DcHash_key2((uint32_t)lo, (uint32_t)hi);
                    int32_t e = DcHash_get(&eset, key);
                    if (e >= 0) { E->e[e].cnt++; continue; }
                    if (2 * (eset.n + 1) > eset.cap) {              /* grow the slab's table (twice the slots) */
                        DcHash g; DcHash_init(ta, &g, eset.cap);
                        for (size_t r = 0; r < E->n; r++) DcHash_put(&g, DcHash_key2((uint32_t)E->e[r].lo, (uint32_t)E->e[r].hi), (int32_t)r);
                        eset = g;
                    }
                    if (edge_push(E, lo, hi)) { failed++; break; }
                    DcHash_put(&eset, key, (int32_t)(E->n - 1));
                }
            }
        }
        Arena_dispose(&ta);
    }
    size_t tot = 0;
    for (k = 0; k < nsl; k++) tot += ev[k].n;
    DcHash eset; DcHash_init(arena, &eset, tot + 64);
    int32_t *edges = (int32_t *)ARENA_ALLOC(arena, (tot ? tot : 1) * 2 * sizeof(int32_t));
    int32_t *ecnt = (int32_t *)ARENA_ALLOC(arena, (tot ? tot : 1) * sizeof(int32_t));     /* voxel-face contacts per edge */
    size_t ne = 0;
    for (k = 0; k < nsl && !failed; k++) {
        for (size_t r = 0; r < ev[k].n; r++) {
            const EdgeRec *R = &ev[k].e[r];
            uint64_t key = DcHash_key2((uint32_t)R->lo, (uint32_t)R->hi);
            int32_t e = DcHash_get(&eset, key);
            if (e >= 0) { ecnt[e] += R->cnt; continue; }
            DcHash_put(&eset, key, (int32_t)ne);
            edges[2 * ne] = R->lo; edges[2 * ne + 1] = R->hi; ecnt[ne] = R->cnt; ne++;
        }
    }
    for (k = 0; k < nsl; k++) free(ev[k].e);
    free(ev);
    if (failed) return -1;
    out->n_intra = (int32_t)ne;
    out->intra_e = edges; out->intra_w = ecnt;
    out->intra_off = (int32_t *)ARENA_CALLOC(arena, n + 2, sizeof(int32_t));
    for (size_t e = 0; e < ne; e++) { out->intra_off[edges[2 * e] + 1]++; out->intra_off[edges[2 * e + 1] + 1]++; }
    for (size_t p = 1; p <= n + 1; p++) out->intra_off[p] += out->intra_off[p - 1];
    out->intra_adj = (int32_t *)ARENA_ALLOC(arena, (2 * ne + 1) * sizeof(int32_t));
    int32_t *fill = (int32_t *)ARENA_CALLOC(arena, n + 2, sizeof(int32_t));
    for (size_t e = 0; e < ne; e++) {
        int32_t a = edges[2 * e], b = edges[2 * e + 1];
        out->intra_adj[out->intra_off[a] + fill[a]++] = b; out->intra_adj[out->intra_off[b] + fill[b]++] = a;
    }
    return 0;
}

/* ---------------------------------------------------------------- probes */

typedef struct { int32_t a, b; int32_t hits; uint16_t sh[ST_SBINS]; uint16_t kh[ST_KBINS]; int32_t rho_pos, rho_neg; } Rec;

typedef struct { Arena_T arena; DcHash map; Rec *rec; size_t n, cap; } RecTable;

static Rec *rec_get(RecTable *t, int32_t a, int32_t b)
{
    uint64_t key = DcHash_key2((uint32_t)a, (uint32_t)b);
    int32_t k = DcHash_get(&t->map, key);
    if (k >= 0) return &t->rec[k];
    if (t->n == t->cap) {
        Rec *g = (Rec *)ARENA_ALLOC(t->arena, t->cap * 2 * sizeof *g);
        memcpy(g, t->rec, t->n * sizeof *g); t->rec = g; t->cap *= 2;
    }
    if (DcHash_put(&t->map, key, (int32_t)t->n) < 0) return NULL;
    Rec *r = &t->rec[t->n++];
    memset(r, 0, sizeof *r); r->a = a; r->b = b;
    return r;
}

/* a thread's own table grows: twice the slots once it is half full (the window's table is sized for every pair) */
static Rec *rec_get_grow(RecTable *t, int32_t a, int32_t b)
{
    if (2 * (t->map.n + 1) > t->map.cap) {
        DcHash nm;
        DcHash_init(t->arena, &nm, t->map.cap);
        for (size_t k = 0; k < t->n; k++)
            if (DcHash_put(&nm, DcHash_key2((uint32_t)t->rec[k].a, (uint32_t)t->rec[k].b), (int32_t)k) < 0) return NULL;
        t->map = nm;
    }
    return rec_get(t, a, b);
}

/* the probes of one medial voxel i (both sides along its normal) into the table t */
static void probe_one(const DcFields *f, const DcTangle *tg, int D, int H, int W, const int32_t *patch_of, float s_max, size_t i,
                      RecTable *t, uint32_t first_hist[ST_SBINS], size_t *n_probes, size_t *n_rays_hit)
{
    size_t HW = (size_t)H * (size_t)W;
    const int8_t *n8 = f->nrm + 3 * i;
    if (!n8[0] && !n8[1] && !n8[2]) return;
    float n[3] = { n8[0] / 127.0f, n8[1] / 127.0f, n8[2] / 127.0f };
    int oz = (int)(i / HW), oy = (int)((i % HW) / (size_t)W), ox = (int)(i % (size_t)W);
    int32_t pm = patch_of[i];
    if (pm < 0) return;
    (*n_probes)++;
    for (int side = -1; side <= 1; side += 2) {
        int order = 0, first = 1;
        float sd = (float)DC_STACK_PROBE_MIN_VOX;
        while (sd <= s_max && order < 4) {
            int z = (int)lrintf(oz + side * sd * n[0]), y = (int)lrintf(oy + side * sd * n[1]), x = (int)lrintf(ox + side * sd * n[2]);
            if (z < 0 || z >= D || y < 0 || y >= H || x < 0 || x >= W) break;
            size_t v = IDX(z, y, x, H, W);
            int32_t l = tg->lab[v];
            if (l > 0) {
                int32_t ph = patch_of[v];
                const int8_t *nv = f->nrm + 3 * v;
                if (ph >= 0 && ph != pm && (nv[0] || nv[1] || nv[2])) {
                    float dot = (n[0] * nv[0] + n[1] * nv[1] + n[2] * nv[2]) / 127.0f;
                    if (fabsf(dot) >= (float)DC_STACK_NORMAL_COS) {
                        order++;
                        if (first) { first = 0; (*n_rays_hit)++; int b = (int)sd; if (b >= ST_SBINS) b = ST_SBINS - 1; first_hist[b]++; }
                        Rec *r = rec_get_grow(t, pm, ph);
                        if (r) {
                            r->hits++;
                            int b = (int)sd; if (b >= ST_SBINS) b = ST_SBINS - 1; r->sh[b]++;
                            int k = side * order; r->kh[k + 4]++;
                            if (dot >= 0.0f) r->rho_pos++; else r->rho_neg++;
                        }
                        /* step through the rest of this layer: one crossing, one hit */
                        for (;;) {
                            sd += 1.0f;
                            if (sd > s_max) break;
                            int z2 = (int)lrintf(oz + side * sd * n[0]), y2 = (int)lrintf(oy + side * sd * n[1]), x2 = (int)lrintf(ox + side * sd * n[2]);
                            if (z2 < 0 || z2 >= D || y2 < 0 || y2 >= H || x2 < 0 || x2 >= W) { sd = s_max + 1.0f; break; }
                            if (tg->lab[IDX(z2, y2, x2, H, W)] != l) break;
                        }
                        continue;
                    }
                }
            }
            sd += 1.0f;
        }
    }
}

/* march from every stride-th medial voxel of every segment; first_hit histogram for the pitch.  In parallel: every probe
 * only reads the fields and adds to sums (hits, histograms, sign counts) in its thread's own table; the tables are
 * summed into t afterwards.  Sums do not depend on the order (the uint16 histograms wrap the same), and the pairs are
 * sorted by (a, b) after, so the result is the serial one.  0 ok, -1 out of memory. */
static int probe_all(const DcFields *f, const DcTangle *tg, int D, int H, int W, const int32_t *patch_of,
                     float s_max, RecTable *t, uint32_t first_hist[ST_SBINS], size_t *n_probes, size_t *n_rays_hit)
{
    /* the probes in one flat index, segment by segment, so the threads share them evenly (segments differ 1e4-fold) */
    size_t ns = (size_t)(tg->n_segs > 0 ? tg->n_segs : 0);
    size_t *off = (size_t *)malloc((ns + 1) * sizeof *off);
    if (!off) return -1;
    off[0] = 0;
    for (size_t s = 0; s < ns; s++) {
        const DcSegment *S = &tg->segs[s];
        size_t np = (S->skin || S->n_medial <= 0) ? 0 : ((size_t)S->n_medial + DC_STACK_SAMPLE_STRIDE - 1) / DC_STACK_SAMPLE_STRIDE;
        off[s + 1] = off[s] + np;
    }
    long total = (long)off[ns], p = 0;
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    RecTable *loc = (RecTable *)calloc((size_t)nt, sizeof *loc);
    uint32_t *hist = (uint32_t *)calloc((size_t)nt * ST_SBINS, sizeof *hist);
    size_t *cnt = (size_t *)calloc(2 * (size_t)nt, sizeof *cnt);

    if (!loc || !hist || !cnt) { free(off); free(loc); free(hist); free(cnt); return -1; }
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int me = 0;
#ifdef _OPENMP
        me = omp_get_thread_num();
#endif
        RecTable *L = &loc[me];
        L->arena = Arena_new(); L->n = 0; L->cap = 1024;
        L->rec = (Rec *)ARENA_ALLOC(L->arena, L->cap * sizeof(Rec));
        DcHash_init(L->arena, &L->map, 4096);
        uint32_t *h = hist + (size_t)me * ST_SBINS;
        size_t seg = 0;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4096)
#endif
        for (p = 0; p < total; p++) {
            size_t lo = 0, hi = ns;                       /* the segment holding probe p: off[s] <= p < off[s + 1] */
            if (seg < ns && off[seg] <= (size_t)p && (size_t)p < off[seg + 1]) lo = seg;
            else {
                while (hi - lo > 1) { size_t mid = (lo + hi) / 2; if (off[mid] <= (size_t)p) lo = mid; else hi = mid; }
            }
            seg = lo;
            const DcSegment *S = &tg->segs[seg];
            size_t m = ((size_t)p - off[seg]) * DC_STACK_SAMPLE_STRIDE;
            probe_one(f, tg, D, H, W, patch_of, s_max, (size_t)tg->medial_by_lab[(size_t)S->medial0 + m], L, h,
                      &cnt[2 * (size_t)me], &cnt[2 * (size_t)me + 1]);
        }
    }
    /* the sums, thread by thread */
    for (int th = 0; th < nt; th++) {
        const RecTable *L = &loc[th];
        for (size_t k = 0; k < L->n; k++) {
            const Rec *R = &L->rec[k];
            Rec *G = rec_get(t, R->a, R->b);
            if (!G) continue;                                 /* the window table is full: as the serial probe dropped them */
            G->hits += R->hits;
            for (int b = 0; b < ST_SBINS; b++) G->sh[b] = (uint16_t)(G->sh[b] + R->sh[b]);
            for (int b = 0; b < ST_KBINS; b++) G->kh[b] = (uint16_t)(G->kh[b] + R->kh[b]);
            G->rho_pos += R->rho_pos; G->rho_neg += R->rho_neg;
        }
        for (int b = 0; b < ST_SBINS; b++) first_hist[b] += hist[(size_t)th * ST_SBINS + b];
        *n_probes += cnt[2 * (size_t)th]; *n_rays_hit += cnt[2 * (size_t)th + 1];
        if (loc[th].arena) Arena_dispose(&loc[th].arena);
    }
    free(off); free(loc); free(hist); free(cnt);
    return 0;
}

static float hist_median(const uint16_t *h, int n)
{
    uint32_t total = 0, acc = 0;
    for (int b = 0; b < n; b++) total += h[b];
    for (int b = 0; b < n; b++) { acc += h[b]; if (2 * acc >= total) return (float)b; }
    return 0.0f;
}

static int pair_cmp(const void *x, const void *y)
{
    const DcStackPair *p = (const DcStackPair *)x, *q = (const DcStackPair *)y;
    if (p->a != q->a) return p->a < q->a ? -1 : 1;
    return p->b < q->b ? -1 : (p->b > q->b);
}

int DcStack_run(Arena_T arena, const DcWin *win, DcFields *f, DcTangle *tg, DcStack *out)
{
    assert(arena && win && f && tg && out);
    const int D = win->D, H = win->H, W = win->W;
    size_t N = (size_t)D * (size_t)H * (size_t)W, HW = (size_t)H * (size_t)W;
    memset(out, 0, sizeof *out);
    out->pitch = (float)DC_PITCH_FALLBACK_VOX;
    DcVox *queue = f->scratch;          /* the shared N-voxel scratch (dc_fields): the sign queue, then the patch map */
    double sw[4] = {0, 0, 0, 0}, sc[4] = {0, 0, 0, 0};       /* signs, patches, probes, pairs */
    DcClock sk; DcClock_start(&sk);
    propagate_signs(f, tg, D, H, W, queue);
    port_gsigns(f, tg, D, H, W);
    DcClock_lap(&sk, &sw[0], &sc[0]);
    Cells cells = { (D + DC_PATCH_CELL - 1) / DC_PATCH_CELL, (H + DC_PATCH_CELL - 1) / DC_PATCH_CELL, (W + DC_PATCH_CELL - 1) / DC_PATCH_CELL };
    int32_t *patch_of = (int32_t *)queue;      /* the sign propagation is done with the queue: its N int32 hold the patch map now */
    if (build_patches(arena, tg, D, H, W, &cells, patch_of, out)) { fprintf(stderr, "dc_stack: out of memory building the patches\n"); return -1; }
    DcClock_lap(&sk, &sw[1], &sc[1]);
    out->patch_of = patch_of;
    out->port_patch = (int32_t *)ARENA_ALLOC(arena, (size_t)(tg->n_ports ? tg->n_ports : 1) * sizeof(int32_t));
    for (int32_t k = 0; k < tg->n_ports; k++) {
        const DcPort *p = &tg->ports[k];
        out->port_patch[k] = -1;
        if (!p->valid) continue;
        size_t sv = (size_t)p->seed_vox;
        out->port_patch[k] = tg->lab[sv] == p->seg ? patch_of[sv] : -1;
    }
    (void)HW; (void)N;

    Arena_Mark mark = Arena_save(arena);
    RecTable t; t.arena = arena; t.cap = 4096; t.n = 0; t.rec = (Rec *)ARENA_ALLOC(arena, t.cap * sizeof(Rec));
    DcHash_init(arena, &t.map, (size_t)out->n_patches * 8 + 1024);
    uint32_t first_hist[ST_SBINS];
    for (int pass = 0; pass < 2; pass++) {
        memset(first_hist, 0, sizeof first_hist);
        t.n = 0; memset(t.map.key, 0xff, t.map.cap * sizeof *t.map.key); t.map.n = 0;
        out->n_probes = out->n_rays_hit = 0;
        float s_max = (float)DC_STACK_PROBE_MAX_PITCHES * out->pitch;
        if (probe_all(f, tg, D, H, W, patch_of, s_max, &t, first_hist, &out->n_probes, &out->n_rays_hit)) {
            fprintf(stderr, "dc_stack: out of memory in the probes\n");
            return -1;
        }
        uint32_t total = 0, acc = 0; float med = out->pitch;
        for (int b = 0; b < ST_SBINS; b++) total += first_hist[b];
        if (total >= 1000) { for (int b = 0; b < ST_SBINS; b++) { acc += first_hist[b]; if (2 * acc >= total) { med = (float)b; break; } } }
        if (pass == 0 && fabsf(med - out->pitch) >= 1.0f) { out->pitch = med; continue; }
        out->pitch = med;
        break;
    }
    DcClock_lap(&sk, &sw[2], &sc[2]);
    /* finalize: symmetrise to a < b with reciprocity */
    size_t n_rec = t.n;
    DcStackPair *pairs = (DcStackPair *)ARENA_ALLOC(arena, (n_rec ? n_rec : 1) * sizeof *pairs);
    int32_t np = 0;
    for (size_t r = 0; r < n_rec; r++) {
        Rec *R = &t.rec[r];
        if (R->a > R->b) continue;                              /* the reciprocal record carries the pair */
        uint64_t key = DcHash_key2((uint32_t)R->b, (uint32_t)R->a);
        int32_t rk = DcHash_get(&t.map, key);
        Rec *Q = rk >= 0 ? &t.rec[rk] : NULL;
        DcStackPair p; memset(&p, 0, sizeof p);
        p.a = R->a; p.b = R->b;
        int hits = R->hits + (Q ? Q->hits : 0);
        p.hits = (int16_t)(hits > 32767 ? 32767 : hits);
        const Rec *lead = (Q && Q->hits > R->hits) ? Q : R;
        int kb = 0; uint16_t kbest = 0; uint32_t ksum = 0;
        for (int b = 0; b < ST_KBINS; b++) { ksum += lead->kh[b]; if (lead->kh[b] > kbest) { kbest = lead->kh[b]; kb = b - 4; } }
        int rho = (lead->rho_pos >= lead->rho_neg) ? 1 : -1;
        uint32_t rsum = (uint32_t)(lead->rho_pos + lead->rho_neg), rbest = (uint32_t)(rho > 0 ? lead->rho_pos : lead->rho_neg);
        int k = (lead == R) ? kb : -rho * kb;                /* mirror b's view into a's gauge */
        p.k = (int8_t)k; p.rho = (int8_t)rho;
        uint16_t sh[ST_SBINS];
        for (int b = 0; b < ST_SBINS; b++) sh[b] = (uint16_t)(R->sh[b] + (Q ? Q->sh[b] : 0));
        p.d_median = hist_median(sh, ST_SBINS);
        int hard = hits >= DC_STACK_MIN_HITS && p.d_median >= 2.0f && k != 0;
        if (ksum && (double)kbest < DC_STACK_SIGN_AGREE * (double)ksum) hard = 0;
        if (rsum && (double)rbest < DC_STACK_SIGN_AGREE * (double)rsum) hard = 0;
        if (abs(k) == 1) { if (p.d_median > (float)DC_STACK_PROBE_MAX_PITCHES * out->pitch) hard = 0; }
        else if ((int)lrintf(p.d_median / out->pitch) != abs(k)) hard = 0;
        if (Q && Q->hits >= DC_STACK_MIN_HITS && R->hits >= DC_STACK_MIN_HITS) {
            const Rec *other = (lead == R) ? Q : R;
            int ob = 0; uint16_t obest = 0;
            for (int b = 0; b < ST_KBINS; b++) if (other->kh[b] > obest) { obest = other->kh[b]; ob = b - 4; }
            int expect = (lead == R) ? -rho * k : k;      /* what the other record should hold in its own gauge */
            if (ob != expect) hard = 0;
        }
        p.hard = (uint8_t)hard;
        pairs[np++] = p;
    }
    qsort(pairs, (size_t)np, sizeof *pairs, pair_cmp);
    DcStackPair *tmp = (DcStackPair *)malloc((size_t)(np ? np : 1) * sizeof *tmp);
    if (!tmp) return -1;
    memcpy(tmp, pairs, (size_t)np * sizeof *tmp);
    Arena_restore(arena, mark);
    out->pairs = (DcStackPair *)ARENA_ALLOC(arena, (size_t)(np ? np : 1) * sizeof *out->pairs);
    memcpy(out->pairs, tmp, (size_t)np * sizeof *tmp);
    free(tmp);
    out->n_pairs = np;
    for (int32_t i = 0; i < np; i++) out->n_hard += out->pairs[i].hard;
    size_t npch = (size_t)out->n_patches;
    out->adj_off = (int32_t *)ARENA_CALLOC(arena, npch + 2, sizeof(int32_t));
    for (int32_t i = 0; i < np; i++) { out->adj_off[out->pairs[i].a + 1]++; out->adj_off[out->pairs[i].b + 1]++; }
    for (size_t s = 1; s <= npch + 1; s++) out->adj_off[s] += out->adj_off[s - 1];
    out->adj = (int32_t *)ARENA_ALLOC(arena, (size_t)(2 * np + 1) * sizeof(int32_t));
    int32_t *fill = (int32_t *)ARENA_CALLOC(arena, npch + 2, sizeof(int32_t));
    for (int32_t i = 0; i < np; i++) {
        int32_t a = out->pairs[i].a, b = out->pairs[i].b;
        out->adj[out->adj_off[a] + fill[a]++] = i;
        out->adj[out->adj_off[b] + fill[b]++] = i;
    }
    DcClock_lap(&sk, &sw[3], &sc[3]);
    fprintf(stderr, "[decouple] stack steps (s / cores busy): signs %.1f / %.1f, patches %.1f / %.1f, probes %.1f / %.1f, pairs %.1f / %.1f\n",
            sw[0], DcClock_cores(sc[0], sw[0]), sw[1], DcClock_cores(sc[1], sw[1]), sw[2], DcClock_cores(sc[2], sw[2]), sw[3], DcClock_cores(sc[3], sw[3]));
    return 0;
}

/* ---------------------------------------------------------------- selftest */

static void box(uint8_t *v, int D, int H, int W, int z0, int z1, int y0, int y1, int x0, int x1)
{
    for (int z = z0; z <= z1; z++) for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++)
        if (z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W) v[IDX(z, y, x, H, W)] = 1;
}

int DcStack_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    const int D = 48, H = 40, W = 80;
    size_t N = (size_t)D * H * W;
    uint8_t *v = (uint8_t *)ARENA_CALLOC(arena, N, 1);
    DcWin win; memset(&win, 0, sizeof win); win.D = D; win.H = H; win.W = W; win.core_hi[0] = D; win.core_hi[1] = H; win.core_hi[2] = W;
    win.ncube[0] = win.ncube[1] = win.ncube[2] = 1;
    /* three parallel slabs 5 thick, 13 apart in z (centres 10, 23, 36): adjacent patch pairs k = +-1 at d = 11 */
    box(v, D, H, W, 8, 12, 2, H - 3, 2, W - 3); box(v, D, H, W, 21, 25, 2, H - 3, 2, W - 3); box(v, D, H, W, 34, 38, 2, H - 3, 2, W - 3);
    DcFields f; DcTangle tg; DcStack st;
    if (DcFields_run(arena, v, D, H, W, &f) || DcTangle_run(arena, &win, &f, &tg) || DcStack_run(arena, &win, &f, &tg, &st)) { fails++; fprintf(stderr, "[selftest] dc_stack: run failed\n"); }
    else {
        if (tg.n_segs != 3) { fails++; fprintf(stderr, "[selftest] dc_stack: %d segments (want 3)\n", tg.n_segs); }
        /* patches: each slab spans 2 cells in z? no: z 8-12 is cell 0, 21-25 cell 0, 34-38 cell 1; y 2 cells, x 3 cells */
        int hard_adjacent = 0, bad = 0, intra_ok = st.n_intra > 0;
        for (int32_t i = 0; i < st.n_pairs; i++) {
            const DcStackPair *p = &st.pairs[i];
            if (!p->hard) continue;
            const DcPatch *A = &st.patches[p->a], *B = &st.patches[p->b];
            float ca = tg.segs[A->seg - 1].c[0], cb = tg.segs[B->seg - 1].c[0];
            int layers = (int)lrintf(fabsf(cb - ca) / 13.0f);
            if (layers != 1) continue;
            int nz = 0;
            for (int32_t q = 0; q < tg.segs[A->seg - 1].n_medial && abs(nz) < 100; q++) nz = f.nrm[3 * (size_t)tg.medial_by_lab[tg.segs[A->seg - 1].medial0 + q]];
            int expect = (cb > ca) ? (nz > 0 ? 1 : -1) : (nz > 0 ? -1 : 1);
            int b1 = abs(p->k) != 1, b2 = fabsf(p->d_median - 11.0f) > 2.5f, b3 = (p->k > 0 ? 1 : -1) != expect;
            if (b1 || b2 || b3) { bad++; if (bad < 4) fprintf(stderr, "           pair %d-%d (segs %d-%d): k %d rho %d d %.1f hits %d, nz %d -> bad k %d d %d sign %d\n", p->a, p->b, A->seg, B->seg, p->k, p->rho, p->d_median, p->hits, nz, b1, b2, b3); }
            hard_adjacent++;
        }
        if (fabsf(st.pitch - 11.0f) > 2.0f) { fails++; fprintf(stderr, "[selftest] dc_stack: pitch %.1f (first hit from the medial centre to the next surface ~11)\n", st.pitch); }
        if (hard_adjacent < 2 || bad || !intra_ok) { fails++; fprintf(stderr, "[selftest] dc_stack: hard adjacent pairs %d (want >= 2), bad %d, pairs %d, patches %d, intra edges %d\n", hard_adjacent, bad, st.n_pairs, st.n_patches, st.n_intra); }
        for (int32_t i = 0; i < st.n_pairs; i++) {
            int r1, k1, r2, k2;
            DcStack_label(&st.pairs[i], st.pairs[i].a, &r1, &k1);
            DcStack_label(&st.pairs[i], st.pairs[i].b, &r2, &k2);
            int phi = 0, sigma = 1;
            phi += sigma * k1; sigma *= r1; phi += sigma * k2; sigma *= r2;
            if (phi != 0 || sigma != 1) { fails++; fprintf(stderr, "[selftest] dc_stack: label round trip phi %d sigma %d\n", phi, sigma); break; }
        }
    }
    Arena_dispose(&arena);
    fprintf(stderr, "[selftest] dc_stack (three slabs: patches, intra edges, pitch, hard pairs, orders, label round trip) -> %s\n", fails ? "FAIL" : "ok");
    return fails;
}
