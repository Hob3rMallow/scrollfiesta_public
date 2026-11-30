#include "../common/ves_platform.h"
#include "dc_stitch.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "dc_tiles.h"
#include "dc_ledger.h"
#include "../common/arena.h"
#include "../common/pipeline_constants.h"
#include "../common/tiff_io.h"

/* ---------------------------------------------------------------- growable arrays (malloc; the stitch's sizes are
 * not known in advance and outlive the per-tile arenas) */

typedef struct { uint64_t *v; size_t n, cap; } U64Vec;
typedef struct { uint32_t *v; size_t n, cap; } U32Vec;

static int u64_push(U64Vec *a, uint64_t x)
{
    if (a->n == a->cap) {
        size_t cap = a->cap ? 2 * a->cap : 1024;
        uint64_t *p = (uint64_t *)realloc(a->v, cap * sizeof *p);
        if (!p) return -1;
        a->v = p; a->cap = cap;
    }
    a->v[a->n++] = x;
    return 0;
}

static int u32_push(U32Vec *a, uint32_t x)
{
    if (a->n == a->cap) {
        size_t cap = a->cap ? 2 * a->cap : 1024;
        uint32_t *p = (uint32_t *)realloc(a->v, cap * sizeof *p);
        if (!p) return -1;
        a->v = p; a->cap = cap;
    }
    a->v[a->n++] = x;
    return 0;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

static void u64_sort_unique(U64Vec *a)
{
    if (a->n < 2) return;
    qsort(a->v, a->n, sizeof *a->v, cmp_u64);
    size_t m = 1;
    for (size_t i = 1; i < a->n; i++) if (a->v[i] != a->v[m - 1]) a->v[m++] = a->v[i];
    a->n = m;
}

static inline uint64_t pair_key(uint32_t a, uint32_t b) { return a < b ? ((uint64_t)a << 32) | b : ((uint64_t)b << 32) | a; }

/* a small open-addressing set of 64-bit keys (UINT64_MAX reserved), growing at half load */
typedef struct { uint64_t *k; size_t cap, n; } PairSet;

static int ps_grow(PairSet *s)
{
    size_t cap = s->cap ? 2 * s->cap : 4096;
    uint64_t *k = (uint64_t *)malloc(cap * sizeof *k);
    if (!k) return -1;
    memset(k, 0xff, cap * sizeof *k);
    for (size_t i = 0; i < s->cap; i++) {
        uint64_t x = s->k[i];
        if (x == UINT64_MAX) continue;
        size_t j = (size_t)((x * 0x9E3779B97F4A7C15ULL) >> 20) & (cap - 1);
        while (k[j] != UINT64_MAX) j = (j + 1) & (cap - 1);
        k[j] = x;
    }
    free(s->k); s->k = k; s->cap = cap;
    return 0;
}

static int ps_add(PairSet *s, uint64_t x)
{
    if (2 * (s->n + 1) > s->cap && ps_grow(s)) return -1;
    size_t j = (size_t)((x * 0x9E3779B97F4A7C15ULL) >> 20) & (s->cap - 1);
    while (s->k[j] != UINT64_MAX) { if (s->k[j] == x) return 0; j = (j + 1) & (s->cap - 1); }
    s->k[j] = x; s->n++;
    return 0;
}

static int ps_has(const PairSet *s, uint64_t x)
{
    if (!s->cap) return 0;
    size_t j = (size_t)((x * 0x9E3779B97F4A7C15ULL) >> 20) & (s->cap - 1);
    while (s->k[j] != UINT64_MAX) { if (s->k[j] == x) return 1; j = (j + 1) & (s->cap - 1); }
    return 0;
}

static int ps_drain(PairSet *s, U64Vec *out)
{
    for (size_t i = 0; i < s->cap; i++) if (s->k[i] != UINT64_MAX && u64_push(out, s->k[i])) return -1;
    free(s->k); memset(s, 0, sizeof *s);
    return 0;
}

/* ---------------------------------------------------------------- the components of equal colour */

/* 6-connected components of equal nonzero value, labelled 1..nc in scan order (deterministic); lab [N] zero on entry,
 * queue capacity >= the largest component; sizes appended in label order. Returns nc, or UINT32_MAX when out of memory. */
static uint32_t label_equal(const uint8_t *v, int D, int H, int W, uint32_t *lab, uint32_t *queue, U32Vec *sizes)
{
    const size_t HW = (size_t)H * (size_t)W, N = (size_t)D * HW;
    uint32_t nc = 0;
    for (size_t i = 0; i < N; i++) {
        if (!v[i] || lab[i]) continue;
        const uint8_t c = v[i];
        nc++;
        size_t head = 0, tail = 0;
        queue[tail++] = (uint32_t)i; lab[i] = nc;
        while (head < tail) {
            size_t p = queue[head++];
            int z = (int)(p / HW), y = (int)((p % HW) / (size_t)W), x = (int)(p % (size_t)W);
            size_t nb[6]; int k = 0;
            if (z > 0) nb[k++] = p - HW;
            if (z < D - 1) nb[k++] = p + HW;
            if (y > 0) nb[k++] = p - (size_t)W;
            if (y < H - 1) nb[k++] = p + (size_t)W;
            if (x > 0) nb[k++] = p - 1;
            if (x < W - 1) nb[k++] = p + 1;
            for (int j = 0; j < k; j++) {
                size_t q = nb[j];
                if (v[q] == c && !lab[q]) { lab[q] = nc; queue[tail++] = (uint32_t)q; }
            }
        }
        if (u32_push(sizes, (uint32_t)tail)) return UINT32_MAX;
    }
    return nc;
}

/* the half of the Chebyshev ball of radius R (lexicographically positive offsets): (2R+1)^3 - 1 over 2 */
#define SR DC_STITCH_CONTACT_VOX
#define S_HALF (((2 * SR + 1) * (2 * SR + 1) * (2 * SR + 1) - 1) / 2)

/* label_equal in parallel, label for label: z slabs of LE_SLAB planes labelled independently (a BFS that stays in its
 * slab, local ids from 1, each local component's first voxel and size), joined across the slab faces (equal colours
 * meet), numbered by their first voxel in raster order (the serial scan's ids), relabelled.  queue: room for every
 * non-zero voxel (the slabs take their parts of it in order).  Returns the count, UINT32_MAX when out of memory. */
#define LE_SLAB 16
typedef struct { size_t *seed; uint32_t *size; size_t n, cap; } LeSlab;

static uint32_t le_find(uint32_t *par, uint32_t k) { while (par[k] != k) { par[k] = par[par[k]]; k = par[k]; } return k; }

static uint32_t label_equal_par(const uint8_t *v, int D, int H, int W, uint32_t *lab, uint32_t *queue, U32Vec *sizes)
{
    const size_t HW = (size_t)H * (size_t)W;
    int ns = (D + LE_SLAB - 1) / LE_SLAB, k = 0, failed = 0;
    size_t *qoff = (size_t *)calloc((size_t)ns + 1, sizeof *qoff);
    LeSlab *sl = (LeSlab *)calloc((size_t)ns, sizeof *sl);
    if (!qoff || !sl) { free(qoff); free(sl); return UINT32_MAX; }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (k = 0; k < ns; k++) {
        size_t i0 = (size_t)k * LE_SLAB * HW, i1 = (size_t)(k + 1) * LE_SLAB < (size_t)D ? (size_t)(k + 1) * LE_SLAB * HW : (size_t)D * HW, c = 0;
        for (size_t i = i0; i < i1; i++) c += v[i] != 0;
        qoff[k + 1] = c;
    }
    for (k = 0; k < ns; k++) qoff[k + 1] += qoff[k];
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:failed)
#endif
    for (k = 0; k < ns; k++) {
        int z0 = k * LE_SLAB, z1 = z0 + LE_SLAB < D ? z0 + LE_SLAB : D;
        uint32_t *q = queue + qoff[k];
        LeSlab *S = &sl[k];
        for (size_t i = (size_t)z0 * HW; i < (size_t)z1 * HW && !failed; i++) {
            if (!v[i] || lab[i]) continue;
            if (S->n == S->cap) {
                size_t nc = S->cap ? 2 * S->cap : 1024;
                size_t *g = (size_t *)realloc(S->seed, nc * sizeof *g);
                if (!g) { failed++; break; }
                S->seed = g;
                uint32_t *gs = (uint32_t *)realloc(S->size, nc * sizeof *gs);
                if (!gs) { failed++; break; }
                S->size = gs; S->cap = nc;
            }
            const uint8_t c = v[i];
            uint32_t id = (uint32_t)++S->n;
            S->seed[id - 1] = i;
            size_t head = 0, tail = 0;
            q[tail++] = (uint32_t)i; lab[i] = id;
            while (head < tail) {
                size_t p = q[head++];
                int z = (int)(p / HW), y = (int)((p % HW) / (size_t)W), x = (int)(p % (size_t)W);
                size_t nb[6]; int nn = 0;
                if (z > z0) nb[nn++] = p - HW;
                if (z < z1 - 1) nb[nn++] = p + HW;
                if (y > 0) nb[nn++] = p - (size_t)W;
                if (y < H - 1) nb[nn++] = p + (size_t)W;
                if (x > 0) nb[nn++] = p - 1;
                if (x < W - 1) nb[nn++] = p + 1;
                for (int j = 0; j < nn; j++) {
                    size_t r = nb[j];
                    if (v[r] == c && !lab[r]) { lab[r] = id; q[tail++] = (uint32_t)r; }
                }
            }
            S->size[id - 1] = (uint32_t)tail;
        }
    }
    uint32_t *base = (uint32_t *)malloc(((size_t)ns + 1) * sizeof *base);
    size_t P = 0;
    for (k = 0; k < ns; k++) P += sl[k].n;
    uint32_t *par = NULL, *fin = NULL;
    uint64_t *tot = NULL;
    if (!failed && base && P < (size_t)UINT32_MAX) {
        par = (uint32_t *)malloc((P + 1) * sizeof *par); fin = (uint32_t *)malloc((P + 1) * sizeof *fin);
        tot = (uint64_t *)calloc(P + 1, sizeof *tot);
    }
    if (failed || !base || !par || !fin || !tot) {
        for (k = 0; k < ns; k++) { free(sl[k].seed); free(sl[k].size); }
        free(sl); free(qoff); free(base); free(par); free(fin); free(tot); return UINT32_MAX;
    }
    base[0] = 0;
    for (k = 0; k < ns; k++) base[k + 1] = base[k] + (uint32_t)sl[k].n;
    for (size_t p = 0; p < P; p++) par[p] = (uint32_t)p;
    /* the slab faces: equal colours on the last plane of slab k and the first of slab k + 1 */
    for (k = 0; k + 1 < ns; k++) {
        size_t a0 = (size_t)((k + 1) * LE_SLAB - 1) * HW, b0 = a0 + HW;
        for (size_t yx = 0; yx < HW; yx++) {
            if (!v[a0 + yx] || v[a0 + yx] != v[b0 + yx]) continue;
            uint32_t pa = le_find(par, base[k] + lab[a0 + yx] - 1), pb = le_find(par, base[k + 1] + lab[b0 + yx] - 1);
            if (pa != pb) { if (pa < pb) par[pb] = pa; else par[pa] = pb; }
        }
    }
    /* the numbering: the slabs in order, each slab's components in order -- a joined component is first met at its first
     * voxel in raster order */
    for (size_t p = 0; p < P; p++) fin[p] = 0;
    uint32_t nc = 0;
    for (k = 0; k < ns; k++) for (size_t c = 0; c < sl[k].n; c++) {
        uint32_t r = le_find(par, base[k] + (uint32_t)c);
        if (!fin[r]) fin[r] = ++nc;
        tot[fin[r]] += sl[k].size[c];
    }
    for (size_t p = 0; p < P; p++) fin[p] = fin[le_find(par, (uint32_t)p)];
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (k = 0; k < ns; k++) {
        size_t i0 = (size_t)k * LE_SLAB * HW, i1 = (size_t)(k + 1) * LE_SLAB < (size_t)D ? (size_t)(k + 1) * LE_SLAB * HW : (size_t)D * HW;
        for (size_t i = i0; i < i1; i++) if (v[i]) lab[i] = fin[base[k] + lab[i] - 1];
    }
    for (uint32_t c = 1; c <= nc && !failed; c++) if (u32_push(sizes, (uint32_t)tot[c])) failed++;
    for (k = 0; k < ns; k++) { free(sl[k].seed); free(sl[k].size); }
    free(sl); free(qoff); free(base); free(par); free(fin); free(tot);
    return failed ? UINT32_MAX : nc;
}

static int half_offsets(int off[][3])
{
    int m = 0;
    for (int dz = -SR; dz <= SR; dz++) for (int dy = -SR; dy <= SR; dy++) for (int dx = -SR; dx <= SR; dx++) {
        if (dz > 0 || (dz == 0 && dy > 0) || (dz == 0 && dy == 0 && dx > 0)) { off[m][0] = dz; off[m][1] = dy; off[m][2] = dx; m++; }
    }
    return m;
}

/* within one tile core: pairs of components of DIFFERENT colours within SR voxels (global ids = base + label) */
static int tile_contacts(const uint8_t *v, const uint32_t *lab, int D, int H, int W, uint32_t base, U64Vec *out)
{
    static int off[S_HALF][3];
    static int n_off = 0;
    if (!n_off) n_off = half_offsets(off);
    int failed = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(+:failed)
#endif
    {
        PairSet ps; memset(&ps, 0, sizeof ps);
        long z;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (z = 0; z < D; z++) {
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                size_t i = ((size_t)z * H + (size_t)y) * (size_t)W + (size_t)x;
                if (!lab[i]) continue;
                for (int o = 0; o < n_off; o++) {
                    int zz = (int)z + off[o][0], yy = y + off[o][1], xx = x + off[o][2];
                    if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                    size_t j = ((size_t)zz * H + (size_t)yy) * (size_t)W + (size_t)xx;
                    if (!lab[j] || lab[j] == lab[i] || v[j] == v[i]) continue;
                    if (ps_add(&ps, pair_key(base + lab[i], base + lab[j]))) failed++;
                }
            }
        }
#ifdef _OPENMP
#pragma omp critical
#endif
        { if (ps_drain(&ps, out)) failed++; }
    }
    return failed ? -1 : 0;
}

/* ---------------------------------------------------------------- tiles */

typedef struct {
    int64_t org[3]; int dim[3];   /* the core window (grid voxels); dim 0 when the tile holds no cube */
    uint32_t base, nc;            /* global ids base + 1 .. base + nc */
    uint32_t *face[6][2];         /* face 2a + side (0 low, 1 high) planes k = 0 (boundary), 1: global ids, malloc'ed */
    DcCubeId *core; size_t n_core;
} TileRec;

static void lateral(int a, int *b, int *c) { *b = a == 0 ? 1 : 0; *c = a == 2 ? 1 : 2; }

static int save_faces(TileRec *T, const uint32_t *lab, const int need[6])
{
    for (int f = 0; f < 6; f++) {
        if (!need[f]) continue;
        int a = f / 2, s = f % 2, b, c;
        lateral(a, &b, &c);
        size_t np = (size_t)T->dim[b] * (size_t)T->dim[c];
        for (int k = 0; k < 2 && k < T->dim[a]; k++) {
            uint32_t *P = (uint32_t *)malloc(np * sizeof *P);
            if (!P) return -1;
            int q = s == 0 ? k : T->dim[a] - 1 - k;
            for (int pb = 0; pb < T->dim[b]; pb++) for (int pc = 0; pc < T->dim[c]; pc++) {
                int co[3]; co[a] = q; co[b] = pb; co[c] = pc;
                size_t i = ((size_t)co[0] * T->dim[1] + (size_t)co[1]) * (size_t)T->dim[2] + (size_t)co[2];
                P[(size_t)pb * T->dim[c] + pc] = lab[i] ? T->base + lab[i] : 0;
            }
            T->face[f][k] = P;
        }
    }
    return 0;
}

static int load_core(Arena_T arena, const char *dir, const TileRec *T, DcWin *win, uint8_t **vol)
{
    *vol = NULL;
    if (DcWindow_single(arena, T->core, T->n_core, win)) return -1;
    return DcWindow_load(arena, dir, T->core, T->n_core, win, vol);
}

/* ---------------------------------------------------------------- the faces between two tiles */

typedef struct { uint32_t x, y, w; } Cand;

static int cand_cmp(const void *p, const void *q)
{
    const Cand *a = (const Cand *)p, *b = (const Cand *)q;
    if (a->w != b->w) return a->w > b->w ? -1 : 1;
    if (a->x != b->x) return a->x < b->x ? -1 : 1;
    return (a->y > b->y) - (a->y < b->y);
}

static uint32_t count_of(const U64Vec *runs, uint32_t id)
{
    /* runs: sorted keys (id << 32 | count) */
    size_t lo = 0, hi = runs->n;
    while (lo < hi) { size_t m = (lo + hi) / 2; if ((uint32_t)(runs->v[m] >> 32) < id) lo = m + 1; else hi = m; }
    return lo < runs->n && (uint32_t)(runs->v[lo] >> 32) == id ? (uint32_t)runs->v[lo] : 0;
}

static int cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

/* run-length counts of a list of ids (sorted in place) as (id << 32 | count), in increasing id */
static int counts_of_ids(U32Vec *ids, U64Vec *out)
{
    if (!ids->n) return 0;
    qsort(ids->v, ids->n, sizeof *ids->v, cmp_u32);
    size_t i = 0;
    while (i < ids->n) {
        size_t j = i;
        while (j < ids->n && ids->v[j] == ids->v[i]) j++;
        if (u64_push(out, ((uint64_t)ids->v[i] << 32) | (uint64_t)(j - i))) return -1;
        i = j;
    }
    return 0;
}

/* one face between A (its high face along a) and B (its low face): union candidates appended to cands, contacts (pairs
 * within SR across the face that are not candidates) appended to contacts. */
static int stitch_face(const TileRec *A, const TileRec *B, int a, U64Vec *contacts, Cand **cands, size_t *n_cands, size_t *cap_cands)
{
    int b, c;
    lateral(a, &b, &c);
    if (A->org[a] + A->dim[a] != B->org[a]) return 0;                       /* not adjacent (a gap of missing cubes) */
    int64_t lo_b = A->org[b] > B->org[b] ? A->org[b] : B->org[b], hi_b = A->org[b] + A->dim[b] < B->org[b] + B->dim[b] ? A->org[b] + A->dim[b] : B->org[b] + B->dim[b];
    int64_t lo_c = A->org[c] > B->org[c] ? A->org[c] : B->org[c], hi_c = A->org[c] + A->dim[c] < B->org[c] + B->dim[c] ? A->org[c] + A->dim[c] : B->org[c] + B->dim[c];
    if (lo_b >= hi_b || lo_c >= hi_c) return 0;
    const uint32_t *A0 = A->face[2 * a + 1][0], *A1 = A->face[2 * a + 1][1], *B0 = B->face[2 * a][0], *B1 = B->face[2 * a][1];
    if (!A0 || !B0) return 0;
#define IA(gb, gc) ((size_t)((gb) - A->org[b]) * A->dim[c] + (size_t)((gc) - A->org[c]))
#define IB(gb, gc) ((size_t)((gb) - B->org[b]) * B->dim[c] + (size_t)((gc) - B->org[c]))
    U32Vec ida = {0}, idb = {0}; U64Vec pairs = {0}, csa = {0}, csb = {0};
    int rc = 0;
    for (int64_t gb = lo_b; gb < hi_b && !rc; gb++) for (int64_t gc = lo_c; gc < hi_c && !rc; gc++) {
        uint32_t x = A0[IA(gb, gc)], y = B0[IB(gb, gc)];
        if (x && u32_push(&ida, x)) rc = -1;
        if (y && u32_push(&idb, y)) rc = -1;
        if (x && y && u64_push(&pairs, ((uint64_t)x << 32) | y)) rc = -1;
    }
    if (!rc) rc = counts_of_ids(&ida, &csa) || counts_of_ids(&idb, &csb);
    /* overlap counts per (x, y): sorted keys, run lengths */
    U64Vec pc = {0};                    /* (x << 32 | y) with the count kept beside in pcount */
    U32Vec pcount = {0};
    if (!rc && pairs.n) {
        qsort(pairs.v, pairs.n, sizeof *pairs.v, cmp_u64);
        size_t i = 0;
        while (i < pairs.n && !rc) {
            size_t j = i;
            while (j < pairs.n && pairs.v[j] == pairs.v[i]) j++;
            if (u64_push(&pc, pairs.v[i]) || u32_push(&pcount, (uint32_t)(j - i))) rc = -1;
            i = j;
        }
    }
    /* best partner of each x (pc is sorted by x then y: ties keep the smaller y) and of each y */
    PairSet cand_set; memset(&cand_set, 0, sizeof cand_set);
    if (!rc && pc.n) {
        /* best y per x */
        U64Vec bx = {0};                /* (x << 32 | index into pc) of the best */
        size_t i = 0;
        while (i < pc.n && !rc) {
            uint32_t x = (uint32_t)(pc.v[i] >> 32);
            size_t best = i;
            size_t j = i;
            while (j < pc.n && (uint32_t)(pc.v[j] >> 32) == x) { if (pcount.v[j] > pcount.v[best]) best = j; j++; }
            if (u64_push(&bx, ((uint64_t)x << 32) | best)) rc = -1;
            i = j;
        }
        /* best x per y: order the pairs by (y, x) */
        U64Vec byy = {0};
        for (size_t k = 0; k < pc.n && !rc; k++) {
            uint32_t x = (uint32_t)(pc.v[k] >> 32), y = (uint32_t)pc.v[k];
            if (u64_push(&byy, ((uint64_t)y << 32) | x)) rc = -1;
        }
        if (!rc) qsort(byy.v, byy.n, sizeof *byy.v, cmp_u64);
        /* for each y: the x with the largest count (ties: the smaller x) */
        size_t k = 0;
        while (k < byy.n && !rc) {
            uint32_t y = (uint32_t)(byy.v[k] >> 32);
            uint32_t best_x = 0, best_w = 0;
            size_t j = k;
            while (j < byy.n && (uint32_t)(byy.v[j] >> 32) == y) {
                uint32_t x = (uint32_t)byy.v[j];
                /* the count of (x, y): binary search in pc */
                uint64_t key = ((uint64_t)x << 32) | y;
                size_t lo = 0, hi = pc.n;
                while (lo < hi) { size_t m = (lo + hi) / 2; if (pc.v[m] < key) lo = m + 1; else hi = m; }
                uint32_t w = pcount.v[lo];
                if (w > best_w || (w == best_w && x < best_x)) { best_w = w; best_x = x; }
                j++;
            }
            /* mutual: y is best_x's best */
            size_t lo = 0, hi = bx.n;
            while (lo < hi) { size_t m = (lo + hi) / 2; if ((uint32_t)(bx.v[m] >> 32) < best_x) lo = m + 1; else hi = m; }
            if (lo < bx.n && (uint32_t)(bx.v[lo] >> 32) == best_x) {
                size_t bi = (size_t)(uint32_t)bx.v[lo];
                if ((uint32_t)pc.v[bi] == y) {
                    uint32_t ca = count_of(&csa, best_x), cb = count_of(&csb, y);
                    uint32_t mn = ca < cb ? ca : cb;
                    if ((double)best_w >= DC_STITCH_MIN_OVERLAP_FRAC * (double)mn) {
                        if (*n_cands == *cap_cands) {
                            size_t cap = *cap_cands ? 2 * *cap_cands : 1024;
                            Cand *p = (Cand *)realloc(*cands, cap * sizeof *p);
                            if (!p) { rc = -1; break; }
                            *cands = p; *cap_cands = cap;
                        }
                        (*cands)[(*n_cands)++] = (Cand){ best_x, y, best_w };
                        if (ps_add(&cand_set, pair_key(best_x, y))) rc = -1;
                    }
                }
            }
            k = j;
        }
        free(bx.v); free(byy.v);
    }
    /* contacts across the face: A plane kA and B plane kB are kA + kB + 1 apart along a; lateral offsets up to SR */
    if (!rc) {
        PairSet nearby; memset(&nearby, 0, sizeof nearby);
        const uint32_t *AP[2] = { A0, A1 }, *BP[2] = { B0, B1 };
        for (int kA = 0; kA < 2 && !rc; kA++) for (int kB = 0; kB < 2 && !rc; kB++) {
            if (kA + kB + 1 > SR || !AP[kA] || !BP[kB]) continue;
            for (int64_t gb = lo_b; gb < hi_b && !rc; gb++) for (int64_t gc = lo_c; gc < hi_c && !rc; gc++) {
                uint32_t x = AP[kA][IA(gb, gc)];
                if (!x) continue;
                for (int db = -SR; db <= SR && !rc; db++) for (int dc = -SR; dc <= SR && !rc; dc++) {
                    int64_t gb2 = gb + db, gc2 = gc + dc;
                    if (gb2 < lo_b || gb2 >= hi_b || gc2 < lo_c || gc2 >= hi_c) continue;
                    uint32_t y = BP[kB][IB(gb2, gc2)];
                    if (!y) continue;
                    uint64_t key = pair_key(x, y);
                    if (!ps_has(&cand_set, key) && ps_add(&nearby, key)) rc = -1;
                }
            }
        }
        if (!rc && ps_drain(&nearby, contacts)) rc = -1;
        free(nearby.k);
    }
#undef IA
#undef IB
    free(cand_set.k); free(ida.v); free(idb.v); free(pairs.v); free(csa.v); free(csb.v); free(pc.v); free(pcount.v);
    return rc;
}

/* ---------------------------------------------------------------- sheets: union-find with member lists */

typedef struct {
    uint32_t *parent, *next, *head, *tail, *nmem;
    uint64_t *vox;
} Sets;

static uint32_t s_find(Sets *s, uint32_t x)
{
    while (s->parent[x] != x) { s->parent[x] = s->parent[s->parent[x]]; x = s->parent[x]; }
    return x;
}

/* contact CSR over global ids */
typedef struct { uint32_t *ptr, *adj; } Csr;

static int csr_build(const U64Vec *edges, uint32_t n_ids, Csr *g)
{
    g->ptr = (uint32_t *)calloc((size_t)n_ids + 2, sizeof *g->ptr);
    g->adj = (uint32_t *)malloc((edges->n ? 2 * edges->n : 1) * sizeof *g->adj);
    if (!g->ptr || !g->adj) return -1;
    for (size_t i = 0; i < edges->n; i++) { g->ptr[(uint32_t)(edges->v[i] >> 32) + 1]++; g->ptr[(uint32_t)edges->v[i] + 1]++; }
    for (uint32_t i = 0; i <= n_ids; i++) g->ptr[i + 1] += g->ptr[i];
    uint32_t *fill = (uint32_t *)malloc(((size_t)n_ids + 1) * sizeof *fill);
    if (!fill) return -1;
    memcpy(fill, g->ptr, ((size_t)n_ids + 1) * sizeof *fill);
    for (size_t i = 0; i < edges->n; i++) {
        uint32_t x = (uint32_t)(edges->v[i] >> 32), y = (uint32_t)edges->v[i];
        g->adj[fill[x]++] = y; g->adj[fill[y]++] = x;
    }
    free(fill);
    return 0;
}

/* would joining the sets of rx and ry put a contact inside one sheet? scan the smaller set's members */
static int conflict(Sets *s, const Csr *g, uint32_t rx, uint32_t ry)
{
    uint32_t small = s->nmem[rx] <= s->nmem[ry] ? rx : ry, other = small == rx ? ry : rx;
    for (uint32_t m = s->head[small]; m; m = s->next[m])
        for (uint32_t e = g->ptr[m]; e < g->ptr[m + 1]; e++) if (s_find(s, g->adj[e]) == other) return 1;
    return 0;
}

static void s_union(Sets *s, uint32_t rx, uint32_t ry)
{
    uint32_t big = s->nmem[rx] >= s->nmem[ry] ? rx : ry, small = big == rx ? ry : rx;
    if (s->nmem[rx] == s->nmem[ry]) { big = rx < ry ? rx : ry; small = big == rx ? ry : rx; }   /* deterministic */
    s->parent[small] = big;
    s->next[s->tail[big]] = s->head[small]; s->tail[big] = s->tail[small];
    s->nmem[big] += s->nmem[small]; s->vox[big] += s->vox[small];
}

/* every component its own set; vox[g] = sizes[g - 1] */
static int sets_init(Sets *s, uint32_t G, const uint32_t *sizes)
{
    size_t n1 = (size_t)G + 1;
    s->parent = (uint32_t *)malloc(n1 * sizeof(uint32_t)); s->next = (uint32_t *)calloc(n1, sizeof(uint32_t));
    s->head = (uint32_t *)malloc(n1 * sizeof(uint32_t)); s->tail = (uint32_t *)malloc(n1 * sizeof(uint32_t));
    s->nmem = (uint32_t *)malloc(n1 * sizeof(uint32_t)); s->vox = (uint64_t *)malloc(n1 * sizeof(uint64_t));
    if (!s->parent || !s->next || !s->head || !s->tail || !s->nmem || !s->vox) return -1;
    for (uint32_t i = 0; i <= G; i++) { s->parent[i] = i; s->head[i] = i; s->tail[i] = i; s->nmem[i] = 1; s->vox[i] = i ? sizes[i - 1] : 0; }
    return 0;
}

static void sets_free(Sets *s)
{
    free(s->parent); free(s->next); free(s->head); free(s->tail); free(s->nmem); free(s->vox);
    memset(s, 0, sizeof *s);
}

/* the unions in decreasing overlap (cands sorted here); a union that would put a contact inside one sheet is refused and
 * its pair appended to refused (the two stay apart and become a contact). 0 ok */
static int run_unions(Sets *s, const Csr *g, Cand *cands, size_t n, U64Vec *refused, size_t *n_unions, size_t *n_refused)
{
    if (n) qsort(cands, n, sizeof *cands, cand_cmp);
    for (size_t k = 0; k < n; k++) {
        uint32_t rx = s_find(s, cands[k].x), ry = s_find(s, cands[k].y);
        if (rx == ry) continue;
        if (conflict(s, g, rx, ry)) { (*n_refused)++; if (u64_push(refused, pair_key(cands[k].x, cands[k].y))) return -1; continue; }
        s_union(s, rx, ry); (*n_unions)++;
    }
    return 0;
}

typedef struct { uint64_t vox; uint32_t root; } RootOrd;

static int root_cmp(const void *p, const void *q)
{
    const RootOrd *a = (const RootOrd *)p, *b = (const RootOrd *)q;
    if (a->vox != b->vox) return a->vox > b->vox ? -1 : 1;
    return (a->root > b->root) - (a->root < b->root);
}

/* ---------------------------------------------------------------- the run */

static int read_core_cubes(const char *in_dir)
{
    char path[2100];
    snprintf(path, sizeof path, "%s/cubes_PRED/sheet_colours.json", in_dir);
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    char buf[8192]; size_t n = fread(buf, 1, sizeof buf - 1, fp); fclose(fp); buf[n] = 0;
    const char *k = strstr(buf, "\"core_cubes\"");
    if (!k) return -1;
    k = strchr(k, ':');
    return k ? atoi(k + 1) : -1;
}

int DcStitch_run(const char *in_dir, const char *out_dir, DcStitchReport *rep)
{
    assert(in_dir && out_dir && rep);
    memset(rep, 0, sizeof *rep);
    double t0 = ves_clock_sec();
    int core = read_core_cubes(in_dir);
    if (core <= 0) { fprintf(stderr, "[stitch] %s carries no tiled marker (cubes_PRED/sheet_colours.json with core_cubes)\n", in_dir); return 1; }
    Arena_T arena = Arena_new();
    DcCubeId *ids = NULL; size_t n = 0;
    if (DcWindow_scan_grid(arena, in_dir, &ids, &n) || !n) { fprintf(stderr, "[stitch] no cubes under %s\n", in_dir); Arena_dispose(&arena); return 1; }
    {   /* a subgrid run's present.json may list the whole input grid: stitch the cubes that exist */
        size_t listed = n;
        n = DcWindow_keep_existing(in_dir, ids, n);
        if (n != listed) fprintf(stderr, "[stitch] %zu of the %zu listed cubes exist under %s; stitching those\n", n, listed, in_dir);
        if (!n) { Arena_dispose(&arena); return 1; }
    }
    DcTile *plan = NULL; size_t nt = 0;
    DcTiles_plan(arena, ids, n, core, &plan, &nt);
    int nt3[3] = { 0, 0, 0 };
    for (size_t t = 0; t < nt; t++) for (int a = 0; a < 3; a++) if (plan[t].t[a] + 1 > nt3[a]) nt3[a] = plan[t].t[a] + 1;
    TileRec *T = (TileRec *)ARENA_CALLOC(arena, nt, sizeof *T);
    for (size_t t = 0; t < nt; t++) {
        T[t].core = (DcCubeId *)ARENA_ALLOC(arena, n * sizeof *T[t].core);
        for (size_t i = 0; i < n; i++) {
            const DcCubeId *cc = &ids[i];
            if (cc->oz >= plan[t].lo[0] && cc->oz < plan[t].hi[0] && cc->oy >= plan[t].lo[1] && cc->oy < plan[t].hi[1] &&
                cc->ox >= plan[t].lo[2] && cc->ox < plan[t].hi[2]) T[t].core[T[t].n_core++] = *cc;
        }
    }
#define TIDX(z, y, x) (((size_t)(z) * nt3[1] + (size_t)(y)) * nt3[2] + (size_t)(x))
    int rc = 0;
    U32Vec sizes = {0};
    U64Vec contacts = {0};
    uint32_t base = 0;
    /* pass 1 */
    for (size_t t = 0; t < nt && !rc; t++) {
        TileRec *R = &T[t];
        if (!R->n_core) continue;
        Arena_T ta = Arena_new();
        DcWin win; uint8_t *vol = NULL;
        double s0 = ves_clock_sec();
        if (load_core(ta, in_dir, R, &win, &vol)) { free(vol); Arena_dispose(&ta); rc = 1; break; }
        double s1 = ves_clock_sec();
        for (int a = 0; a < 3; a++) R->org[a] = win.origin[a];
        R->dim[0] = win.D; R->dim[1] = win.H; R->dim[2] = win.W;
        size_t N = (size_t)win.D * win.H * win.W, nfg = 0;
        for (size_t i = 0; i < N; i++) nfg += vol[i] != 0;
        uint32_t *lab = (uint32_t *)calloc(N, sizeof *lab), *queue = (uint32_t *)malloc((nfg ? nfg : 1) * sizeof *queue);
        if (!lab || !queue) { free(lab); free(queue); free(vol); Arena_dispose(&ta); rc = 1; break; }
        double s2 = ves_clock_sec();
        R->base = base;
        R->nc = label_equal_par(vol, win.D, win.H, win.W, lab, queue, &sizes);
        double s3 = ves_clock_sec();
        if (R->nc == UINT32_MAX || tile_contacts(vol, lab, win.D, win.H, win.W, base, &contacts)) rc = 1;
        double s4 = ves_clock_sec();
        fprintf(stderr, "[stitch] pass 1 tile %zu steps (s): load %.1f, count + alloc %.1f, label %.1f, contacts %.1f (%zu so far)\n",
                t + 1, s1 - s0, s2 - s1, s3 - s2, s4 - s3, contacts.n);
        int need[6] = { 0, 0, 0, 0, 0, 0 };
        const int *ti = plan[t].t;
        for (int a = 0; a < 3 && !rc; a++) {
            int lo[3] = { ti[0], ti[1], ti[2] }, hi[3] = { ti[0], ti[1], ti[2] };
            lo[a]--; hi[a]++;
            if (lo[a] >= 0 && T[TIDX(lo[0], lo[1], lo[2])].n_core) need[2 * a] = 1;
            if (hi[a] < nt3[a] && T[TIDX(hi[0], hi[1], hi[2])].n_core) need[2 * a + 1] = 1;
        }
        if (!rc && save_faces(R, lab, need)) rc = 1;
        base += R->nc;
        fprintf(stderr, "[stitch] pass 1 tile %zu of %zu: %u components (%.1f s)\n", t + 1, nt, R->nc, ves_clock_sec() - t0);
        free(lab); free(queue); free(vol); Arena_dispose(&ta);
    }
    const uint32_t G = base;
    rep->n_tiles = (int)nt; rep->n_components = G;
    /* the faces */
    Cand *cands = NULL; size_t n_cands = 0, cap_cands = 0;
    for (size_t t = 0; t < nt && !rc; t++) {
        if (!T[t].n_core) continue;
        const int *ti = plan[t].t;
        for (int a = 0; a < 3 && !rc; a++) {
            int hi[3] = { ti[0], ti[1], ti[2] };
            hi[a]++;
            if (hi[a] >= nt3[a]) continue;
            TileRec *B = &T[TIDX(hi[0], hi[1], hi[2])];
            if (!B->n_core) continue;
            if (stitch_face(&T[t], B, a, &contacts, &cands, &n_cands, &cap_cands)) rc = 1;
            rep->n_faces++;
        }
    }
    u64_sort_unique(&contacts);
    rep->n_contacts = contacts.n;
    /* the sheets */
    Sets S; memset(&S, 0, sizeof S);
    Csr g = { NULL, NULL };
    uint8_t *colour = NULL;
    U64Vec refused = {0};
    if (!rc && (sets_init(&S, G, sizes.v) || csr_build(&contacts, G, &g))) rc = 1;
    if (!rc && run_unions(&S, &g, cands, n_cands, &refused, &rep->n_unions, &rep->n_refused)) rc = 1;
    /* the colouring: every sheet in size order takes the smallest colour none of its contacts holds */
    if (!rc) {
        for (size_t i = 0; i < refused.n; i++) if (u64_push(&contacts, refused.v[i])) rc = 1;
        u64_sort_unique(&contacts);
        free(g.ptr); free(g.adj); g.ptr = g.adj = NULL;
        if (!rc && csr_build(&contacts, G, &g)) rc = 1;
        colour = (uint8_t *)calloc((size_t)G + 1, 1);
        RootOrd *roots = (RootOrd *)malloc(((size_t)G + 1) * sizeof *roots);
        size_t nr = 0;
        if (!colour || !roots) rc = 1;
        for (uint32_t i = 1; i <= G && !rc; i++) if (s_find(&S, i) == i) roots[nr++] = (RootOrd){ S.vox[i], i };
        if (!rc) qsort(roots, nr, sizeof *roots, root_cmp);
        rep->n_sheets = nr;
        uint32_t used[DC_MAX_COLOURS + 1]; memset(used, 0, sizeof used);
        for (size_t k = 0; k < nr && !rc; k++) {
            uint32_t r = roots[k].root, stamp = (uint32_t)k + 1;
            for (uint32_t m = S.head[r]; m; m = S.next[m])
                for (uint32_t e = g.ptr[m]; e < g.ptr[m + 1]; e++) {
                    uint8_t cc = colour[s_find(&S, g.adj[e])];
                    if (cc) used[cc] = stamp;
                }
            int pick = 0;
            for (int cc = 1; cc <= DC_MAX_COLOURS; cc++) if (used[cc] != stamp) { pick = cc; break; }
            if (!pick) { fprintf(stderr, "[stitch] more than %d colours needed\n", DC_MAX_COLOURS); rc = 2; break; }
            colour[r] = (uint8_t)pick;
            if (pick > rep->n_colours) rep->n_colours = pick;
        }
        for (uint32_t i = 1; i <= G && !rc; i++) colour[i] = colour[s_find(&S, i)];
        free(roots);
    }
    fprintf(stderr, "[stitch] %zu components in %d tiles, %d faces: %zu unions, %zu refused (contact), %zu contacts -> %zu sheets, %d colours (%.1f s)\n",
            rep->n_components, rep->n_tiles, rep->n_faces, rep->n_unions, rep->n_refused, rep->n_contacts, rep->n_sheets, rep->n_colours, ves_clock_sec() - t0);
    /* pass 2: the same components, recoloured */
    for (size_t t = 0; t < nt && !rc; t++) {
        TileRec *R = &T[t];
        if (!R->n_core) continue;
        Arena_T ta = Arena_new();
        DcWin win; uint8_t *vol = NULL;
        double s0 = ves_clock_sec();
        if (load_core(ta, in_dir, R, &win, &vol)) { free(vol); Arena_dispose(&ta); rc = 1; break; }
        double s1 = ves_clock_sec();
        size_t N = (size_t)win.D * win.H * win.W, nfg = 0;
        for (size_t i = 0; i < N; i++) nfg += vol[i] != 0;
        uint32_t *lab = (uint32_t *)calloc(N, sizeof *lab), *queue = (uint32_t *)malloc((nfg ? nfg : 1) * sizeof *queue);
        U32Vec sz2 = {0};
        if (!lab || !queue) rc = 1;
        double s2 = ves_clock_sec();
        uint32_t nc = rc ? 0 : label_equal_par(vol, win.D, win.H, win.W, lab, queue, &sz2);
        double s3 = ves_clock_sec(), s4 = s3;
        if (!rc && nc != R->nc) { fprintf(stderr, "[stitch] tile %zu relabelled to %u components, pass 1 had %u\n", t, nc, R->nc); rc = 1; }
        if (!rc) {
            long i, NN = (long)N;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (i = 0; i < NN; i++) vol[i] = lab[i] ? colour[R->base + lab[i]] : 0;
            if (DcWindow_write(out_dir, R->core, R->n_core, &win, vol)) rc = 1;
            s4 = ves_clock_sec();
        }
        fprintf(stderr, "[stitch] pass 2 tile %zu steps (s): load %.1f, count + alloc %.1f, label %.1f, colour + write %.1f\n",
                t + 1, s1 - s0, s2 - s1, s3 - s2, s4 - s3);
        free(sz2.v); free(lab); free(queue); free(vol); Arena_dispose(&ta);
        fprintf(stderr, "[stitch] pass 2 tile %zu of %zu written (%.1f s)\n", t + 1, nt, ves_clock_sec() - t0);
    }
    if (!rc) {
        DcWindow_copy_sidecars(in_dir, out_dir);
        if (DcWindow_write_present(out_dir, ids, n)) rc = 1;      /* exactly the cubes written */
        if (!rc && DcLedger_stitch_marker(out_dir, in_dir, rep->n_tiles, core, rep->n_components, rep->n_sheets, rep->n_unions,
                                   rep->n_refused, rep->n_colours, DC_STITCH_MIN_OVERLAP_FRAC, DC_STITCH_CONTACT_VOX)) rc = 1;
    }
    rep->seconds = ves_clock_sec() - t0;
    fprintf(stderr, "[stitch] %s: %s (%.1f s)\n", out_dir, rc ? "FAILED" : "done", rep->seconds);
    for (size_t t = 0; t < nt; t++) for (int f = 0; f < 6; f++) for (int k = 0; k < 2; k++) free(T[t].face[f][k]);
    free(sizes.v); free(contacts.v); free(cands); free(refused.v); free(colour); free(g.ptr); free(g.adj);
    sets_free(&S);
    Arena_dispose(&arena);
#undef TIDX
    return rc;
}

/* ---------------------------------------------------------------- selftest */

enum { SC = DC_CUBE };

static void fill(uint8_t *v, int z0, int z1, int y0, int y1, int x0, int x1, uint8_t c)
{
    for (int z = z0; z <= z1; z++) for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) v[((size_t)z * SC + y) * SC + x] = c;
}

/* a 1 x 1 x 3 tiled grid (tiles of one cube; cube x = k has parity class k & 1): sheets as colour patterns, the marker */
static int write_tiled(const char *dir, uint8_t *cubes[3])
{
    char pred[1200], path[1400];
    snprintf(pred, sizeof pred, "%s/cubes_PRED", dir);
    (void)ves_mkdir(dir); (void)ves_mkdir(pred);
    for (int k = 0; k < 3; k++) {
        snprintf(path, sizeof path, "%s/z00000_y00000_x%05d.tif", pred, k * SC);
        if (TiffIO_save(path, cubes[k], SC, SC, SC)) return -1;
    }
    snprintf(path, sizeof path, "%s/sheet_colours.json", pred);
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    fputs("{\n \"policy\": \"decouple_v1\",\n \"tiles\": {\"count\": 3, \"core_cubes\": 1, \"halo_cubes\": 1, \"class_colours\": 31}\n}\n", fp);
    fclose(fp);
    /* a present.json that also lists a cube the grid does not hold (a subgrid run's copied sidecar) */
    snprintf(path, sizeof path, "%s/present.json", pred);
    fp = fopen(path, "wb");
    if (!fp) return -1;
    fputs("[\"z00000_y00000_x00000\", \"z00000_y00000_x00128\", \"z00000_y00000_x00256\", \"z00128_y00000_x00000\"]\n", fp);
    fclose(fp);
    return 0;
}

/* a 1 x 1 x 4 binary grid for the decoupler: two slabs across cubes 0..2 (z 40-44, z 60-64, x 4..379) joined by a wall in
 * cube 1, cube 3 (x 384..511) all zero -- as a zero file (listed = 0) or listed in cubes_PRED/empty.json without a file */
static int write_raw4(const char *dir, int listed)
{
    char pred[1200], path[1400];
    snprintf(pred, sizeof pred, "%s/cubes_PRED", dir);
    (void)ves_mkdir(dir); (void)ves_mkdir(pred);
    const size_t NC = (size_t)SC * SC * SC;
    uint8_t *c = (uint8_t *)malloc(NC);
    if (!c) return -1;
    int rc = 0;
    for (int k = 0; k < 4 && !rc; k++) {
        memset(c, 0, NC);
        for (int z = 0; z < SC; z++) for (int y = 8; y <= 119; y++) for (int x = 0; x < SC; x++) {
            int gx = k * SC + x;
            int slab = (z >= 40 && z <= 44) || (z >= 60 && z <= 64);
            int wall = z > 44 && z < 60 && gx >= 180 && gx <= 188;
            if ((slab && gx >= 4 && gx <= 379) || wall) c[((size_t)z * SC + y) * SC + x] = 255;
        }
        if (k == 3 && listed) break;
        snprintf(path, sizeof path, "%s/z00000_y00000_x%05d.tif", pred, k * SC);
        if (TiffIO_save(path, c, SC, SC, SC)) rc = -1;
    }
    free(c);
    if (!rc && listed) {
        snprintf(path, sizeof path, "%s/empty.json", pred);
        FILE *fp = fopen(path, "wb");
        if (!fp) return -1;
        fputs("{\"schema\": \"f0-empty-cubes-v1\", \"cubes\": [\"z00000_y00000_x00384\"], \"prediction\": \"all-zero\"}\n", fp);
        fclose(fp);
    }
    return rc;
}

/* 0 when the two files hold the same bytes (both present) */
static int same_bytes(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int same = fa && fb;
    while (same) {
        int ca = fgetc(fa), cb = fgetc(fb);
        if (ca != cb) same = 0;
        if (ca == EOF || cb == EOF) break;
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same ? 0 : 1;
}

static int file_there(const char *p)
{
    FILE *f = fopen(p, "rb");
    if (f) fclose(f);
    return f != NULL;
}

/* the decoupler (tiles of one cube + a one-cube halo) and the stitch over the same grid with its empty cube as a zero file
 * (Z) and listed in empty.json (E): every written cube and every tile's CSV ledger byte-identical; E never writes the
 * listed cube and carries empty.json to both outputs */
static int listed_empty_identity(const char *dir)
{
    int fails = 0;
    char zin[1100], ein[1100], zdec[1100], edec[1100], zst[1100], est[1100];
    snprintf(zin, sizeof zin, "%s/le_zero_in", dir); snprintf(ein, sizeof ein, "%s/le_listed_in", dir);
    snprintf(zdec, sizeof zdec, "%s/le_zero_dec", dir); snprintf(edec, sizeof edec, "%s/le_listed_dec", dir);
    snprintf(zst, sizeof zst, "%s/le_zero_st", dir); snprintf(est, sizeof est, "%s/le_listed_st", dir);
    if (write_raw4(zin, 0) || write_raw4(ein, 1)) { fprintf(stderr, "[selftest] dc_stitch: cannot write the listed-empty fixture\n"); return 1; }
    Arena_T arena = Arena_new();
    DcCubeId *zi = NULL, *ei = NULL; size_t zn = 0, en = 0;
    if (DcWindow_scan_grid(arena, zin, &zi, &zn) || DcWindow_scan_grid(arena, ein, &ei, &en) || zn != 4 || en != 4 ||
        DcWindow_count_empty(zi, zn) != 0 || DcWindow_count_empty(ei, en) != 1) {
        fprintf(stderr, "[selftest] dc_stitch: listed-empty scans gave %zu and %zu cubes\n", zn, en);
        Arena_dispose(&arena); return 1;
    }
    int rz = DcTiles_run(zin, zdec, zi, zn, 1, 1, 0, 1), re = DcTiles_run(ein, edec, ei, en, 1, 1, 0, 1);
    DcStitchReport sz, se;
    memset(&sz, 0, sizeof sz); memset(&se, 0, sizeof se);
    int sz_rc = rz ? -1 : DcStitch_run(zdec, zst, &sz), se_rc = re ? -1 : DcStitch_run(edec, est, &se);
    if (rz || re || sz_rc || se_rc) { fails++; fprintf(stderr, "[selftest] dc_stitch: listed-empty runs returned %d %d, stitch %d %d\n", rz, re, sz_rc, se_rc); }
    else {
        char a[1400], b[1400];
        for (int k = 0; k < 3; k++) {
            snprintf(a, sizeof a, "%s/cubes_PRED/z00000_y00000_x%05d.tif", zdec, k * SC); snprintf(b, sizeof b, "%s/cubes_PRED/z00000_y00000_x%05d.tif", edec, k * SC);
            if (same_bytes(a, b)) { fails++; fprintf(stderr, "[selftest] dc_stitch: decoupled cube %d differs (zero file vs listed empty)\n", k); }
            snprintf(a, sizeof a, "%s/cubes_PRED/z00000_y00000_x%05d.tif", zst, k * SC); snprintf(b, sizeof b, "%s/cubes_PRED/z00000_y00000_x%05d.tif", est, k * SC);
            if (same_bytes(a, b)) { fails++; fprintf(stderr, "[selftest] dc_stitch: stitched cube %d differs (zero file vs listed empty)\n", k); }
            static const char *ledger[] = { "decisions.csv", "ports.csv", "segments.csv", "patches.csv", "intra.csv", "stacks.csv" };
            for (size_t l = 0; l < sizeof ledger / sizeof ledger[0]; l++) {
                snprintf(a, sizeof a, "%s/tiles/t00_00_%02d/%s", zdec, k, ledger[l]); snprintf(b, sizeof b, "%s/tiles/t00_00_%02d/%s", edec, k, ledger[l]);
                if (file_there(a) != file_there(b) || (file_there(a) && same_bytes(a, b))) {
                    fails++; fprintf(stderr, "[selftest] dc_stitch: tile %d %s differs (zero file vs listed empty)\n", k, ledger[l]);
                }
            }
        }
        snprintf(a, sizeof a, "%s/cubes_PRED/z00000_y00000_x00384.tif", zdec); snprintf(b, sizeof b, "%s/cubes_PRED/z00000_y00000_x00384.tif", edec);
        int z_has = file_there(a), e_has = file_there(b);
        snprintf(a, sizeof a, "%s/cubes_PRED/z00000_y00000_x00384.tif", est);
        int est_has = file_there(a);
        snprintf(a, sizeof a, "%s/cubes_PRED/empty.json", edec); snprintf(b, sizeof b, "%s/cubes_PRED/empty.json", est);
        int ej_dec = file_there(a), ej_st = file_there(b);
        snprintf(a, sizeof a, "%s/cubes_PRED/empty.json", zdec);
        int ej_z = file_there(a);
        DcCubeId *si = NULL; size_t sn = 0;
        int ss = DcWindow_scan_grid(arena, est, &si, &sn);
        if (!z_has || e_has || est_has || !ej_dec || !ej_st || ej_z || ss || sn != 4 || DcWindow_count_empty(si, sn) != 1 ||
            sz.n_tiles != se.n_tiles || sz.n_components != se.n_components || sz.n_sheets != se.n_sheets) {
            fails++;
            fprintf(stderr, "[selftest] dc_stitch: listed empty: zero-file run wrote it %d, listed run wrote it %d / stitched %d, empty.json "
                            "%d %d (zero run %d), rescan %zu, tiles %d/%d, components %zu/%zu\n", z_has, e_has, est_has, ej_dec, ej_st, ej_z,
                    sn, sz.n_tiles, se.n_tiles, sz.n_components, se.n_components);
        }
    }
    Arena_dispose(&arena);
    return fails;
}

static int read_out(Arena_T arena, const char *dir, uint8_t *all)
{
    char path[1400];
    for (int k = 0; k < 3; k++) {
        snprintf(path, sizeof path, "%s/cubes_PRED/z00000_y00000_x%05d.tif", dir, k * SC);
        uint8_t *c = NULL; int D = 0, H = 0, W = 0;
        if (TiffIO_load(arena, path, &c, &D, &H, &W) || D != SC || H != SC || W != SC) return -1;
        for (int z = 0; z < SC; z++) for (int y = 0; y < SC; y++) memcpy(all + ((size_t)z * SC + y) * 3 * SC + (size_t)k * SC, c + ((size_t)z * SC + y) * SC, SC);
    }
    return 0;
}

int DcStitch_selftest(void)
{
    int fails = 0;
    char dir[1024];
    if (ves_selftest_dir(dir, sizeof dir, "dc_stitch")) { fprintf(stderr, "[selftest] dc_stitch: no scratch dir\n"); return 1; }
    const size_t NC = (size_t)SC * SC * SC;
    uint8_t *cube[3];
    for (int k = 0; k < 3; k++) cube[k] = (uint8_t *)calloc(NC, 1);
    /* S1 / S2: slabs through all three cubes, coloured per tile class (class 0: 1.., class 1: 32..) */
    const uint8_t s1[3] = { 1, 32, 1 }, s2[3] = { 2, 33, 2 };
    for (int k = 0; k < 3; k++) { fill(cube[k], 40, 44, 8, 119, 0, SC - 1, s1[k]); fill(cube[k], 60, 64, 8, 119, 0, SC - 1, s2[k]); }
    /* T1 / T2: two touching sheets in cube 0 (the decoupler separated them: different colours); M: one band in cube 1 */
    fill(cube[0], 90, 94, 8, 119, 0, SC - 1, 3); fill(cube[0], 95, 99, 8, 119, 0, SC - 1, 4);
    fill(cube[1], 90, 99, 8, 119, 0, SC - 1, 34);
    /* P (cube 1) and Q (cube 2) touch at the face over a small corner only */
    fill(cube[1], 110, 114, 8, 119, 0, SC - 1, 35);
    fill(cube[2], 114, 118, 110, 119, 0, 40, 3);
    char in[1100], o1[1100], o2[1100];
    snprintf(in, sizeof in, "%s/tiled", dir); snprintf(o1, sizeof o1, "%s/out1", dir); snprintf(o2, sizeof o2, "%s/out2", dir);
    if (write_tiled(in, cube)) { fprintf(stderr, "[selftest] dc_stitch: cannot write the fixture\n"); fails++; }
    DcStitchReport r1, r2;
    memset(&r1, 0, sizeof r1); memset(&r2, 0, sizeof r2);
    int rc1 = fails ? -1 : DcStitch_run(in, o1, &r1), rc2 = fails ? -1 : DcStitch_run(in, o2, &r2);
    if (rc1 || rc2) { fails++; fprintf(stderr, "[selftest] dc_stitch: runs returned %d %d\n", rc1, rc2); }
    else {
        Arena_T arena = Arena_new();
        const size_t NA = 3 * NC;
        uint8_t *a = (uint8_t *)ARENA_CALLOC(arena, NA, 1), *b = (uint8_t *)ARENA_CALLOC(arena, NA, 1);
        if (read_out(arena, o1, a) || read_out(arena, o2, b)) { fails++; fprintf(stderr, "[selftest] dc_stitch: outputs not readable\n"); }
        else {
#define AT(v, z, y, x) (v)[((size_t)(z) * SC + (y)) * 3 * SC + (x)]
            if (memcmp(a, b, NA)) { fails++; fprintf(stderr, "[selftest] dc_stitch: two runs differ\n"); }
            /* nothing gained or lost */
            size_t moved = 0;
            for (int k = 0; k < 3; k++) for (int z = 0; z < SC; z++) for (int y = 0; y < SC; y++) for (int x = 0; x < SC; x++)
                moved += (AT(a, z, y, k * SC + x) != 0) != (cube[k][((size_t)z * SC + y) * SC + x] != 0);
            uint8_t cs1 = AT(a, 42, 60, 10), cs2 = AT(a, 62, 60, 10), ct1 = AT(a, 92, 60, 10), ct2 = AT(a, 97, 60, 10);
            uint8_t cm = AT(a, 95, 60, SC + 10), cp = AT(a, 112, 60, SC + 10), cq = AT(a, 116, 115, 2 * SC + 10);
            size_t s1_odd = 0, s2_odd = 0;
            for (int k = 0; k < 3; k++) for (int z = 40; z <= 44; z++) for (int y = 8; y <= 119; y++) for (int x = 0; x < SC; x++) {
                s1_odd += AT(a, z, y, k * SC + x) != cs1;
                s2_odd += AT(a, z + 20, y, k * SC + x) != cs2;
            }
            if (moved) { fails++; fprintf(stderr, "[selftest] dc_stitch: %zu voxels changed foreground\n", moved); }
            /* each slab one colour through all three tiles (two slabs that never touch may share one) */
            if (s1_odd || s2_odd || !cs1 || !cs2) { fails++; fprintf(stderr, "[selftest] dc_stitch: slabs not one colour each (%zu / %zu odd voxels, %d / %d)\n", s1_odd, s2_odd, cs1, cs2); }
            if (ct1 == ct2 || cm != ct1 || cm == ct2) { fails++; fprintf(stderr, "[selftest] dc_stitch: the decoupled pair: T1 %d T2 %d M %d (want M = T1 != T2)\n", ct1, ct2, cm); }
            if (cp == cq) { fails++; fprintf(stderr, "[selftest] dc_stitch: a corner touch was stitched (P %d = Q %d)\n", cp, cq); }
            /* S1 x 2, S2 x 2, T1-M: five unions; T2 never meets M as a mutual best, P-Q fails the overlap: nothing refused */
            if (r1.n_unions != 5 || r1.n_refused != 0) { fails++; fprintf(stderr, "[selftest] dc_stitch: %zu unions, %zu refused (want 5, 0)\n", r1.n_unions, r1.n_refused); }
            /* the listed-but-missing cube was skipped, and the output lists exactly the three it holds */
            char pp[1300]; snprintf(pp, sizeof pp, "%s/cubes_PRED/present.json", o1);
            FILE *pf = fopen(pp, "rb");
            char pbuf[512] = {0};
            if (pf) { size_t got = fread(pbuf, 1, sizeof pbuf - 1, pf); pbuf[got] = 0; fclose(pf); }
            if (!pf || strstr(pbuf, "z00128_y00000_x00000") || !strstr(pbuf, "z00000_y00000_x00256")) { fails++; fprintf(stderr, "[selftest] dc_stitch: the output present.json: %s\n", pbuf); }
#undef AT
        }
        Arena_dispose(&arena);
    }
    /* the refusal itself (a loop of tiles closes a chain): components 1..4, 1 and 2 in contact (the decoupler separated
     * them); candidates 1-3, 3-4, 4-2 in decreasing overlap -> 1-3 and 3-4 join, 4-2 is refused: 1 and 2 stay apart */
    {
        uint32_t sz[4] = { 10, 10, 10, 10 };
        U64Vec e = {0}, ref = {0};
        Sets s; memset(&s, 0, sizeof s);
        Csr g = { NULL, NULL };
        Cand cd[3] = { { 1, 3, 30 }, { 3, 4, 20 }, { 4, 2, 10 } };
        size_t nu = 0, nf = 0;
        int ok = !u64_push(&e, pair_key(1, 2)) && !sets_init(&s, 4, sz) && !csr_build(&e, 4, &g) &&
                 !run_unions(&s, &g, cd, 3, &ref, &nu, &nf);
        if (!ok || nu != 2 || nf != 1 || s_find(&s, 1) != s_find(&s, 3) || s_find(&s, 3) != s_find(&s, 4) ||
            s_find(&s, 1) == s_find(&s, 2) || ref.n != 1 || ref.v[0] != pair_key(2, 4)) {
            fails++; fprintf(stderr, "[selftest] dc_stitch: the refusal: %zu unions, %zu refused (want 2, 1; 1 and 2 apart)\n", nu, nf);
        }
        sets_free(&s); free(g.ptr); free(g.adj); free(e.v); free(ref.v);
    }
    /* an empty tiled grid: the cubes unchanged, a marker, exit 0; a grid without the tiled marker is refused */
    {
        for (int k = 0; k < 3; k++) memset(cube[k], 0, NC);
        char ein[1100], eout[1100], nin[1100], nout[1100];
        snprintf(ein, sizeof ein, "%s/empty", dir); snprintf(eout, sizeof eout, "%s/empty_out", dir);
        snprintf(nin, sizeof nin, "%s/plain", dir); snprintf(nout, sizeof nout, "%s/plain_out", dir);
        DcStitchReport re;
        int er = write_tiled(ein, cube) ? -1 : DcStitch_run(ein, eout, &re);
        char marker[1300]; snprintf(marker, sizeof marker, "%s/cubes_PRED/sheet_colours.json", eout);
        FILE *fp = fopen(marker, "rb");
        if (er || !fp) { fails++; fprintf(stderr, "[selftest] dc_stitch: empty grid: rc %d, marker %s\n", er, fp ? "yes" : "no"); }
        if (fp) fclose(fp);
        int nr = write_tiled(nin, cube);
        snprintf(marker, sizeof marker, "%s/cubes_PRED/sheet_colours.json", nin);
        fp = fopen(marker, "wb");
        if (fp) { fputs("{\"policy\": \"decouple_v1\"}\n", fp); fclose(fp); }
        nr = nr ? -1 : DcStitch_run(nin, nout, &re);
        if (nr != 1) { fails++; fprintf(stderr, "[selftest] dc_stitch: a grid without the tiled marker returned %d (want 1)\n", nr); }
    }
    for (int k = 0; k < 3; k++) free(cube[k]);
    fails += listed_empty_identity(dir);
    /* the parallel labelling is the serial one, label for label and size for size: random colours 0..3 on a box that is
     * not a whole number of slabs */
    {
        const int LD = 2 * LE_SLAB + 5, LH = 29, LW = 41;
        size_t LN = (size_t)LD * LH * LW;
        uint8_t *lv = (uint8_t *)malloc(LN);
        uint32_t *la = (uint32_t *)calloc(LN, sizeof *la), *lb = (uint32_t *)calloc(LN, sizeof *lb), *lq = (uint32_t *)malloc(LN * sizeof *lq);
        U32Vec sa = {0}, sb = {0};
        if (!lv || !la || !lb || !lq) { fails++; fprintf(stderr, "[selftest] dc_stitch: labelling: out of memory\n"); }
        else {
            uint32_t rng = 0x5151u;
            for (size_t i = 0; i < LN; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; lv[i] = (uint8_t)((rng >> 3) % 7 < 4 ? (rng >> 9) % 3 + 1 : 0); }
            uint32_t na = label_equal(lv, LD, LH, LW, la, lq, &sa), nb = label_equal_par(lv, LD, LH, LW, lb, lq, &sb);
            size_t diff = 0;
            for (size_t i = 0; i < LN; i++) diff += la[i] != lb[i];
            int sizes_same = sa.n == sb.n && (!sa.n || !memcmp(sa.v, sb.v, sa.n * sizeof *sa.v));
            if (na != nb || diff || !sizes_same || na < 100) {
                fails++; fprintf(stderr, "[selftest] dc_stitch: parallel labelling: %u vs %u components, %zu voxels differ, sizes %s\n", na, nb, diff, sizes_same ? "same" : "differ");
            }
        }
        free(lv); free(la); free(lb); free(lq); free(sa.v); free(sb.v);
    }
    if (!fails) (void)ves_selftest_clean(dir);
    fprintf(stderr, "[selftest] dc_stitch (slabs one colour across tile faces, a decoupled pair never re-merged, a corner touch kept apart, the refusal of a closing chain, nothing gained, two runs identical, empty / untiled grids, a listed-empty cube == a zero file through decouple + stitch, parallel labelling == serial) -> %s\n", fails ? "FAIL" : "ok");
    return fails;
}
