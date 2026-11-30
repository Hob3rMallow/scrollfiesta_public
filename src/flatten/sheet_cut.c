/*
 * sheet_cut.c -- the one layer that continues a trusted sheet across a hole (see sheet_cut.h).
 */
#include "sheet_cut.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"

#define SC_N SHEET_CUT_CUBE
#define SC_N2 ((size_t)SC_N * SC_N)
#define SC_N3 ((size_t)SC_N * SC_N * SC_N)
#define SC_NONE 0xFFFFFFFFu
#define SC_INF (INT64_MAX / 4)
#define SC_BMAX 64                              /* the largest block side */
#define SC_PMAX ((SC_BMAX + 2) * (SC_BMAX + 2) * (SC_BMAX + 2))
#define SC_EMPTY UINT64_MAX

static inline int sc_bit(const uint8_t *b, size_t i) { return (b[i >> 3] >> (i & 7u)) & 1; }
static inline void sc_set1(uint8_t *b, size_t i) { b[i >> 3] |= (uint8_t)(1u << (i & 7u)); }

void SheetCutOpts_default(SheetCutOpts *o)
{
    memset(o, 0, sizeof *o);
    o->nlevels = 3; o->block[0] = SHEET_CUT_BLOCK_0; o->block[1] = SHEET_CUT_BLOCK_1; o->block[2] = SHEET_CUT_BLOCK_2;
    o->tiny_a = SHEET_CUT_TINY_A; o->tiny_b = SHEET_CUT_TINY_B;
    o->cost_band = SHEET_CUT_COST_BAND; o->cost_bright = SHEET_CUT_COST_BRIGHT; o->cost_dark = SHEET_CUT_COST_DARK;
    o->ct_bright = 130; o->ct_dark = 95;       /* the tool measures them on the band's own voxels (SHEET_CUT_CT_*_PCT) */
    o->shell_blocks = SHEET_CUT_SHELL_BLOCKS; o->press_rounds = SHEET_CUT_PRESS_ROUNDS;
}

static size_t sc_ncubes(const SheetCutVolume *v) { return (size_t)(v->n[0] * v->n[1] * v->n[2]); }
static int sc_in(const SheetCutVolume *v, size_t c) { return v->mask == NULL || v->mask[c] != 0; }

int SheetCut_side(const SheetCutVolume *vol, uint8_t *const *side, long z, long y, long x)
{
    long cz = 0, cy = 0, cx = 0;
    size_t c = 0, i = 0;
    if (z < vol->box[0] || z >= vol->box[1] || y < vol->box[2] || y >= vol->box[3] || x < vol->box[4] || x >= vol->box[5]) return -1;
    cz = (z - vol->box[0]) / SC_N; cy = (y - vol->box[2]) / SC_N; cx = (x - vol->box[4]) / SC_N;
    c = (size_t)((cz * vol->n[1] + cy) * vol->n[2] + cx);
    if (!sc_in(vol, c) || side[c] == NULL) return -1;
    i = ((size_t)(z - vol->box[0] - cz * SC_N) * SC_N + (size_t)(y - vol->box[2] - cy * SC_N)) * SC_N + (size_t)(x - vol->box[4] - cx * SC_N);
    return sc_bit(side[c], i);
}

void SheetCut_free(const SheetCutVolume *vol, uint8_t **cubes)
{
    size_t c = 0;
    if (!cubes) return;
    for (c = 0; c < sc_ncubes(vol); c++) free(cubes[c]);
    free(cubes);
}

/* ------------------------------------------------------------------ pairs: (a, b) -> summed cost, first-seen order */

typedef struct ScPairs {
    uint64_t *key;
    uint32_t *val, *order;
    size_t cap, n;
    int bits;
} ScPairs;

static int sc_pairs_init(ScPairs *p, int bits)
{
    size_t i = 0;
    memset(p, 0, sizeof *p);
    p->bits = bits; p->cap = (size_t)1 << bits;
    p->key = (uint64_t *)malloc(p->cap * sizeof *p->key);
    p->val = (uint32_t *)malloc(p->cap * sizeof *p->val);
    p->order = (uint32_t *)malloc(p->cap / 2 * sizeof *p->order);
    if (!p->key || !p->val || !p->order) return -1;
    for (i = 0; i < p->cap; i++) p->key[i] = SC_EMPTY;
    return 0;
}

static void sc_pairs_free(ScPairs *p) { free(p->key); free(p->val); free(p->order); memset(p, 0, sizeof *p); }

static void sc_pairs_clear(ScPairs *p)
{
    size_t i = 0;
    for (i = 0; i < p->n; i++) p->key[p->order[i]] = SC_EMPTY;
    p->n = 0;
}

static int sc_pairs_add(ScPairs *p, uint64_t key, uint32_t v);

static int sc_pairs_grow(ScPairs *p)
{
    ScPairs q;
    size_t i = 0;
    if (sc_pairs_init(&q, p->bits + 1) != 0) { sc_pairs_free(&q); return -1; }
    for (i = 0; i < p->n; i++) (void)sc_pairs_add(&q, p->key[p->order[i]], p->val[p->order[i]]);
    sc_pairs_free(p);
    *p = q;
    return 0;
}

static int sc_pairs_add(ScPairs *p, uint64_t key, uint32_t v)
{
    size_t h = (size_t)((key * 0x9E3779B97F4A7C15ull) >> (64 - p->bits));
    for (;;) {
        if (p->key[h] == key) { p->val[h] += v; return 0; }
        if (p->key[h] == SC_EMPTY) break;
        h = (h + 1) & (p->cap - 1);
    }
    if (p->n >= p->cap / 2) {
        if (sc_pairs_grow(p) != 0) return -1;
        return sc_pairs_add(p, key, v);
    }
    p->key[h] = key; p->val[h] = v; p->order[p->n++] = (uint32_t)h;
    return 0;
}

/* ------------------------------------------------------------------ one level */

typedef struct ScCube {         /* one cube's part of a level's graph */
    uint32_t n;                 /* its pieces */
    uint32_t ne;
    uint32_t *ea, *eb, *ec;     /* pairs of its pieces sharing faces inside the cube (local ids), and their cost */
    int64_t *ts, *tt;           /* per piece: cost of its faces to source-side / sink-side voxels outside the shell */
    uint8_t *hard;              /* per piece: 1 holds a source seed, 2 a sink seed, 3 both */
    uint32_t *plane;            /* [6 * N2] the pieces on the faces z = 0, z = 127, y = 0, y = 127, x = 0, x = 127 */
    uint8_t *plane_bl;          /* [6 * N2] band-like there */
    int done;
} ScCube;

typedef struct ScLevel {
    const SheetCutVolume *vol;
    const SheetCutOpts *o;
    int b, tiny, contract;
    int sb;                     /* the side of the shell's blocks (the block of the level before) */
    const uint8_t *active;      /* per shell block of the whole box (z, y, x order), or NULL: every block */
    uint8_t **side;             /* per cube bits: the sides outside the shell (in), the level's result (out) */
    int32_t lut[511];           /* cost of a face between two off-band voxels by the sum of their CT */
} ScLevel;

typedef struct ScScratch {
    uint8_t *bl;                /* [N3] 1 = counts as band at this level */
    uint32_t *lab;              /* [N3] */
    int32_t *locp;              /* [SC_PMAX] a padded block's labels: -2 padding, -1 unlabelled */
    uint8_t *gp;                /* [SC_PMAX] gap voxels of the padded block */
    uint32_t *q;                /* [SC_BMAX^3] */
    int32_t *size, *map;        /* [SC_BMAX^3] */
    ScPairs pairs;
} ScScratch;

static int sc_scratch_init(ScScratch *s)
{
    memset(s, 0, sizeof *s);
    s->bl = (uint8_t *)malloc(SC_N3);
    s->lab = (uint32_t *)malloc(SC_N3 * sizeof *s->lab);
    s->locp = (int32_t *)malloc(SC_PMAX * sizeof *s->locp);
    s->gp = (uint8_t *)malloc(SC_PMAX);
    s->q = (uint32_t *)malloc((size_t)SC_BMAX * SC_BMAX * SC_BMAX * sizeof *s->q);
    s->size = (int32_t *)malloc((size_t)SC_BMAX * SC_BMAX * SC_BMAX * sizeof *s->size);
    s->map = (int32_t *)malloc((size_t)SC_BMAX * SC_BMAX * SC_BMAX * sizeof *s->map);
    if (!s->bl || !s->lab || !s->locp || !s->gp || !s->q || !s->size || !s->map) return -1;
    return sc_pairs_init(&s->pairs, 20);
}

static void sc_scratch_free(ScScratch *s)
{
    free(s->bl); free(s->lab); free(s->locp); free(s->gp); free(s->q); free(s->size); free(s->map);
    sc_pairs_free(&s->pairs);
}

static void sc_lut(const SheetCutOpts *o, int32_t *lut)
{
    int s = 0;
    for (s = 0; s < 511; s++) {
        const double v = 0.5 * (double)s;
        double d = o->ct_bright > o->ct_dark ? ((double)o->ct_bright - v) / (double)(o->ct_bright - o->ct_dark) : (v < (double)o->ct_bright ? 1.0 : 0.0);
        if (d < 0.0) d = 0.0;
        if (d > 1.0) d = 1.0;
        lut[s] = (int32_t)floor((double)o->cost_bright + (double)(o->cost_dark - o->cost_bright) * d + 0.5);
        if (lut[s] < 1) lut[s] = 1;
    }
}

static int sc_cube_active(const ScLevel *L, size_t c)
{
    const SheetCutVolume *vol = L->vol;
    const long nb = SC_N / L->sb;
    const long cz = (long)(c / (size_t)(vol->n[1] * vol->n[2])), cy = (long)((c / (size_t)vol->n[2]) % (size_t)vol->n[1]), cx = (long)(c % (size_t)vol->n[2]);
    long bz = 0, by = 0, bx = 0;
    if (!L->active) return 1;
    for (bz = 0; bz < nb; bz++) for (by = 0; by < nb; by++) for (bx = 0; bx < nb; bx++)
        if (L->active[((size_t)(cz * nb + bz) * (size_t)(vol->n[1] * nb) + (size_t)(cy * nb + by)) * (size_t)(vol->n[2] * nb) + (size_t)(cx * nb + bx)]) return 1;
    return 0;
}

/* The pieces of cube c at the level's block side: within every (active) block the 6-connected components of the voxels
 * off the band; a component under `tiny` voxels counts as band; band voxels take the piece nearest through the band (a
 * breadth-first flood from all pieces at once, scan order); a block without a piece is one piece.  s->bl: 1 where the
 * voxel counts as band; s->lab: the cube-local piece id, SC_NONE in an inactive block.  Returns the piece count. */
static uint32_t sc_label(const ScLevel *L, size_t c, ScScratch *s)
{
    const SheetCutVolume *vol = L->vol;
    const uint8_t *bits = vol->band[c];
    const int b = L->b, P = b + 2, PP = P * P, ba = L->sb;
    const long nb = SC_N / ba;
    const long cz = (long)(c / (size_t)(vol->n[1] * vol->n[2])), cy = (long)((c / (size_t)vol->n[2]) % (size_t)vol->n[1]), cx = (long)(c % (size_t)vol->n[2]);
    const int off[6] = { 1, -1, P, -P, PP, -PP };
    uint32_t next = 0;
    size_t i = 0;
    int z0 = 0, y0 = 0, x0 = 0, lz = 0, ly = 0, lx = 0, k = 0;
    if (bits) {
        for (i = 0; i < SC_N3 / 8; i++) {
            const uint8_t v = bits[i];
            uint8_t *d = &s->bl[8 * i];
            d[0] = v & 1u; d[1] = (v >> 1) & 1u; d[2] = (v >> 2) & 1u; d[3] = (v >> 3) & 1u;
            d[4] = (v >> 4) & 1u; d[5] = (v >> 5) & 1u; d[6] = (v >> 6) & 1u; d[7] = (v >> 7) & 1u;
        }
    } else memset(s->bl, 0, SC_N3);
    for (z0 = 0; z0 < SC_N; z0 += b) for (y0 = 0; y0 < SC_N; y0 += b) for (x0 = 0; x0 < SC_N; x0 += b) {
        int ncomp = 0, kept = 0, qh = 0, qt = 0, p = 0;
        if (L->active && !L->active[((size_t)(cz * nb + z0 / ba) * (size_t)(vol->n[1] * nb) + (size_t)(cy * nb + y0 / ba)) * (size_t)(vol->n[2] * nb) +
                                    (size_t)(cx * nb + x0 / ba)]) {
            for (lz = 0; lz < b; lz++) for (ly = 0; ly < b; ly++) for (lx = 0; lx < b; lx++)
                s->lab[((size_t)(z0 + lz) * SC_N + (size_t)(y0 + ly)) * SC_N + (size_t)(x0 + lx)] = SC_NONE;
            continue;
        }
        for (p = 0; p < P * PP; p++) { s->gp[p] = 0; s->locp[p] = -2; }
        for (lz = 0; lz < b; lz++) for (ly = 0; ly < b; ly++) for (lx = 0; lx < b; lx++) {
            p = ((lz + 1) * P + (ly + 1)) * P + lx + 1;
            s->gp[p] = (uint8_t)!s->bl[((size_t)(z0 + lz) * SC_N + (size_t)(y0 + ly)) * SC_N + (size_t)(x0 + lx)];
            s->locp[p] = -1;
        }
        for (lz = 0; lz < b; lz++) for (ly = 0; ly < b; ly++) for (lx = 0; lx < b; lx++) {   /* the gap's components */
            int cnt = 0;
            p = ((lz + 1) * P + (ly + 1)) * P + lx + 1;
            if (!s->gp[p] || s->locp[p] != -1) continue;
            qh = qt = 0;
            s->locp[p] = ncomp; s->q[qt++] = (uint32_t)p;
            while (qh < qt) {
                const int u = (int)s->q[qh++];
                cnt++;
                for (k = 0; k < 6; k++) {
                    const int r = u + off[k];
                    if (s->gp[r] && s->locp[r] == -1) { s->locp[r] = ncomp; s->q[qt++] = (uint32_t)r; }
                }
            }
            s->size[ncomp++] = cnt;
        }
        kept = ncomp;
        if (L->tiny > 0 && ncomp > 0) {
            kept = 0;
            for (k = 0; k < ncomp; k++) s->map[k] = s->size[k] < L->tiny ? -1 : kept++;
            if (kept != ncomp)
                for (lz = 0; lz < b; lz++) for (ly = 0; ly < b; ly++) for (lx = 0; lx < b; lx++) {
                    p = ((lz + 1) * P + (ly + 1)) * P + lx + 1;
                    if (!s->gp[p]) continue;
                    if (s->map[s->locp[p]] < 0) {
                        s->gp[p] = 0; s->locp[p] = -1;
                        s->bl[((size_t)(z0 + lz) * SC_N + (size_t)(y0 + ly)) * SC_N + (size_t)(x0 + lx)] = 1;
                    } else s->locp[p] = s->map[s->locp[p]];
                }
        }
        if (kept == 0) {
            for (lz = 0; lz < b; lz++) for (ly = 0; ly < b; ly++) for (lx = 0; lx < b; lx++) s->locp[((lz + 1) * P + (ly + 1)) * P + lx + 1] = 0;
            kept = 1;
        } else {
            qh = qt = 0;
            for (lz = 0; lz < b; lz++) for (ly = 0; ly < b; ly++) for (lx = 0; lx < b; lx++) {
                p = ((lz + 1) * P + (ly + 1)) * P + lx + 1;
                if (s->gp[p]) s->q[qt++] = (uint32_t)p;
            }
            while (qh < qt) {
                const int u = (int)s->q[qh++];
                for (k = 0; k < 6; k++) {
                    const int r = u + off[k];
                    if (s->locp[r] == -1) { s->locp[r] = s->locp[u]; s->q[qt++] = (uint32_t)r; }
                }
            }
        }
        for (lz = 0; lz < b; lz++) for (ly = 0; ly < b; ly++) for (lx = 0; lx < b; lx++)
            s->lab[((size_t)(z0 + lz) * SC_N + (size_t)(y0 + ly)) * SC_N + (size_t)(x0 + lx)] = next + (uint32_t)s->locp[((lz + 1) * P + (ly + 1)) * P + lx + 1];
        next += (uint32_t)kept;
    }
    return next;
}

static void sc_cube_free(ScCube *q)
{
    free(q->ea); free(q->eb); free(q->ec); free(q->ts); free(q->tt); free(q->hard); free(q->plane); free(q->plane_bl);
    memset(q, 0, sizeof *q);
}

/* cube c's pieces, their seeds, the pairs sharing faces inside the cube, the contracted terminals and the face planes */
static int sc_cube_graph(const ScLevel *L, size_t c, ScScratch *s, ScCube *out)
{
    const SheetCutVolume *vol = L->vol;
    const uint8_t *ct = vol->ct[c];
    const uint8_t *ss = vol->seed_source ? vol->seed_source[c] : NULL, *sk = vol->seed_sink ? vol->seed_sink[c] : NULL;
    const uint8_t *sidec = L->side[c];
    const int cband = L->o->cost_band;
    uint32_t n = 0;
    size_t i = 0, k = 0;
    int z = 0, y = 0, x = 0, f = 0, rc = 0;
    memset(out, 0, sizeof *out);
    if (!sc_cube_active(L, c)) return 0;
    n = sc_label(L, c, s);
    if (n == 0) return 0;
    out->n = n; out->done = 1;
    out->hard = (uint8_t *)calloc(n, 1);
    if (L->contract) { out->ts = (int64_t *)calloc(n, sizeof *out->ts); out->tt = (int64_t *)calloc(n, sizeof *out->tt); }
    out->plane = (uint32_t *)malloc(6 * SC_N2 * sizeof *out->plane);
    out->plane_bl = (uint8_t *)malloc(6 * SC_N2);
    if (!out->hard || (L->contract && (!out->ts || !out->tt)) || !out->plane || !out->plane_bl) return -1;
    for (k = 0; k < SC_N3 / 8; k++) {
        if (ss && ss[k]) for (f = 0; f < 8; f++) if ((ss[k] >> f) & 1u) { const uint32_t l = s->lab[8 * k + (size_t)f]; if (l != SC_NONE) out->hard[l] |= 1u; }
        if (sk && sk[k]) for (f = 0; f < 8; f++) if ((sk[k] >> f) & 1u) { const uint32_t l = s->lab[8 * k + (size_t)f]; if (l != SC_NONE) out->hard[l] |= 2u; }
    }
    sc_pairs_clear(&s->pairs);
#define SC_FACE(J) do { \
        const size_t j_ = (J); \
        const uint32_t lq = s->lab[j_]; \
        if (lp != lq) { \
            const uint32_t cap = (s->bl[i] | s->bl[j_]) ? (uint32_t)cband : (uint32_t)L->lut[ct ? (int)ct[i] + (int)ct[j_] : 0]; \
            if (lp != SC_NONE && lq != SC_NONE) { \
                const uint64_t key = lp < lq ? ((uint64_t)lp << 32) | lq : ((uint64_t)lq << 32) | lp; \
                if (sc_pairs_add(&s->pairs, key, cap) != 0) rc = -1; \
            } else if (L->contract) { \
                const uint32_t node = lp != SC_NONE ? lp : lq; \
                if (sc_bit(sidec, lp != SC_NONE ? j_ : i)) out->ts[node] += cap; else out->tt[node] += cap; \
            } \
        } \
    } while (0)
    for (z = 0; z < SC_N; z++) for (y = 0; y < SC_N; y++) for (x = 0; x < SC_N; x++) {
        const uint32_t lp = s->lab[i = ((size_t)z * SC_N + (size_t)y) * SC_N + (size_t)x];
        if (x + 1 < SC_N) SC_FACE(i + 1);
        if (y + 1 < SC_N) SC_FACE(i + SC_N);
        if (z + 1 < SC_N) SC_FACE(i + SC_N2);
    }
#undef SC_FACE
    if (rc != 0) return -1;
    out->ne = (uint32_t)s->pairs.n;
    out->ea = (uint32_t *)malloc((s->pairs.n ? s->pairs.n : 1) * sizeof *out->ea);
    out->eb = (uint32_t *)malloc((s->pairs.n ? s->pairs.n : 1) * sizeof *out->eb);
    out->ec = (uint32_t *)malloc((s->pairs.n ? s->pairs.n : 1) * sizeof *out->ec);
    if (!out->ea || !out->eb || !out->ec) return -1;
    for (k = 0; k < s->pairs.n; k++) {
        const uint64_t key = s->pairs.key[s->pairs.order[k]];
        out->ea[k] = (uint32_t)(key >> 32); out->eb[k] = (uint32_t)(key & 0xFFFFFFFFu); out->ec[k] = s->pairs.val[s->pairs.order[k]];
    }
    for (y = 0; y < SC_N; y++) for (x = 0; x < SC_N; x++) {     /* (y, x) here stand for the plane's two coordinates */
        const size_t j = (size_t)y * SC_N + (size_t)x;
        const size_t iz0 = j, iz1 = (SC_N - 1) * SC_N2 + j;                                        /* z planes: (y, x) */
        const size_t iy0 = (size_t)y * SC_N2 + (size_t)x, iy1 = iy0 + (size_t)(SC_N - 1) * SC_N;    /* y planes: (z, x) */
        const size_t ix0 = (size_t)y * SC_N2 + (size_t)x * SC_N, ix1 = ix0 + (size_t)(SC_N - 1);    /* x planes: (z, y) */
        out->plane[j] = s->lab[iz0]; out->plane[SC_N2 + j] = s->lab[iz1];
        out->plane[2 * SC_N2 + j] = s->lab[iy0]; out->plane[3 * SC_N2 + j] = s->lab[iy1];
        out->plane[4 * SC_N2 + j] = s->lab[ix0]; out->plane[5 * SC_N2 + j] = s->lab[ix1];
        out->plane_bl[j] = s->bl[iz0]; out->plane_bl[SC_N2 + j] = s->bl[iz1];
        out->plane_bl[2 * SC_N2 + j] = s->bl[iy0]; out->plane_bl[3 * SC_N2 + j] = s->bl[iy1];
        out->plane_bl[4 * SC_N2 + j] = s->bl[ix0]; out->plane_bl[5 * SC_N2 + j] = s->bl[ix1];
    }
    return 0;
}

/* the voxel index, in its cube, of point j of the plane at coordinate `at` (0 or 127) along axis */
static inline size_t sc_plane_voxel(int axis, size_t j, size_t at)
{
    const size_t a = j / SC_N, b = j % SC_N;
    return axis == 0 ? at * SC_N2 + a * SC_N + b : axis == 1 ? a * SC_N2 + at * SC_N + b : a * SC_N2 + b * SC_N + at;
}

typedef struct ScList {         /* a thread's records from the faces between cubes */
    uint32_t *a, *b, *c;        /* pairs of global pieces and their cost */
    size_t n, cap;
    uint32_t *tn; int64_t *tc; uint8_t *tside;   /* contracted terminals: global piece, cost, the side */
    size_t tnn, tcap;
} ScList;

static int sc_list_edge(ScList *l, uint32_t a, uint32_t b, uint32_t c)
{
    if (l->n == l->cap) {
        const size_t cap = l->cap ? l->cap * 2 : 1 << 16;
        uint32_t *na = (uint32_t *)realloc(l->a, cap * sizeof *na), *nb2 = NULL, *nc = NULL;
        if (!na) return -1;
        l->a = na;
        nb2 = (uint32_t *)realloc(l->b, cap * sizeof *nb2);
        if (!nb2) return -1;
        l->b = nb2;
        nc = (uint32_t *)realloc(l->c, cap * sizeof *nc);
        if (!nc) return -1;
        l->c = nc; l->cap = cap;
    }
    l->a[l->n] = a; l->b[l->n] = b; l->c[l->n] = c; l->n++;
    return 0;
}

static int sc_list_term(ScList *l, uint32_t node, int source_side, int64_t c)
{
    if (l->tnn == l->tcap) {
        const size_t cap = l->tcap ? l->tcap * 2 : 1 << 14;
        uint32_t *nn = (uint32_t *)realloc(l->tn, cap * sizeof *nn);
        int64_t *nc = NULL;
        uint8_t *nsd = NULL;
        if (!nn) return -1;
        l->tn = nn;
        nc = (int64_t *)realloc(l->tc, cap * sizeof *nc);
        if (!nc) return -1;
        l->tc = nc;
        nsd = (uint8_t *)realloc(l->tside, cap);
        if (!nsd) return -1;
        l->tside = nsd; l->tcap = cap;
    }
    l->tn[l->tnn] = node; l->tc[l->tnn] = c; l->tside[l->tnn] = (uint8_t)source_side; l->tnn++;
    return 0;
}

static void sc_list_free(ScList *l) { free(l->a); free(l->b); free(l->c); free(l->tn); free(l->tc); free(l->tside); memset(l, 0, sizeof *l); }

/* the faces between cube c and its neighbour one cube up along axis */
static int sc_cross(const ScLevel *L, const ScCube *cubes, const uint64_t *base, size_t c, int axis, ScPairs *pairs, ScList *out)
{
    const SheetCutVolume *vol = L->vol;
    const long cz = (long)(c / (size_t)(vol->n[1] * vol->n[2])), cy = (long)((c / (size_t)vol->n[2]) % (size_t)vol->n[1]), cx = (long)(c % (size_t)vol->n[2]);
    const long nz = cz + (axis == 0), ny = cy + (axis == 1), nx = cx + (axis == 2);
    size_t c2 = 0, j = 0, k = 0;
    const ScCube *A = &cubes[c], *B = NULL;
    const uint8_t *cta = NULL, *ctb = NULL, *ba = NULL, *bb = NULL;
    if (nz >= vol->n[0] || ny >= vol->n[1] || nx >= vol->n[2]) return 0;
    c2 = (size_t)((nz * vol->n[1] + ny) * vol->n[2] + nx);
    B = &cubes[c2];
    if (!sc_in(vol, c) || !sc_in(vol, c2) || (!A->done && !B->done)) return 0;
    cta = vol->ct[c]; ctb = vol->ct[c2]; ba = vol->band[c]; bb = vol->band[c2];
    sc_pairs_clear(pairs);
    for (j = 0; j < SC_N2; j++) {
        const uint32_t la = A->done ? A->plane[(size_t)(2 * axis + 1) * SC_N2 + j] : SC_NONE;
        const uint32_t lb = B->done ? B->plane[(size_t)(2 * axis) * SC_N2 + j] : SC_NONE;
        const size_t ia = sc_plane_voxel(axis, j, SC_N - 1), ib = sc_plane_voxel(axis, j, 0);
        int bla = 0, blb = 0;
        uint32_t cap = 0;
        if (la == SC_NONE && lb == SC_NONE) continue;
        bla = A->done ? A->plane_bl[(size_t)(2 * axis + 1) * SC_N2 + j] : (ba ? sc_bit(ba, ia) : 0);
        blb = B->done ? B->plane_bl[(size_t)(2 * axis) * SC_N2 + j] : (bb ? sc_bit(bb, ib) : 0);
        cap = (bla | blb) ? (uint32_t)L->o->cost_band : (uint32_t)L->lut[(cta ? (int)cta[ia] : 0) + (ctb ? (int)ctb[ib] : 0)];
        if (la != SC_NONE && lb != SC_NONE) {
            if (sc_pairs_add(pairs, ((uint64_t)(base[c] + la) << 32) | (uint64_t)(base[c2] + lb), cap) != 0) return -1;
        } else if (L->contract) {
            if (la != SC_NONE) { if (sc_list_term(out, (uint32_t)(base[c] + la), sc_bit(L->side[c2], ib), cap) != 0) return -1; }
            else if (sc_list_term(out, (uint32_t)(base[c2] + lb), sc_bit(L->side[c], ia), cap) != 0) return -1;
        }
    }
    for (k = 0; k < pairs->n; k++) {
        const uint64_t key = pairs->key[pairs->order[k]];
        if (sc_list_edge(out, (uint32_t)(key >> 32), (uint32_t)(key & 0xFFFFFFFFu), pairs->val[pairs->order[k]]) != 0) return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ max flow */

typedef struct ScGraph {
    size_t n, na;
    uint32_t *first;        /* [n + 1] */
    uint32_t *to, *rev;     /* [na] */
    int32_t *cap;           /* [na] residual capacity */
    int64_t *rs, *rt;       /* [n] residual capacity from the source / to the sink */
} ScGraph;

static void sc_graph_free(ScGraph *g) { free(g->first); free(g->to); free(g->rev); free(g->cap); free(g->rs); free(g->rt); memset(g, 0, sizeof *g); }

/* Dinic with implicit terminals (a cross-check of sc_maxflow in the selftest).  reach[v] = 1 where v is on the source side
 * (reachable from a node with source capacity left, in the residual graph).  Changes g's residuals.  0, -1 memory.
 * Every phase searches the whole residual graph again: MEASURED 11-10, 0.63 M pieces of a shell level 6 s, but 11.9 M
 * pieces of a whole box at blocks of 16 took 1,059 phases and 1,607 s, and 54 M pieces of the last level's shell had not
 * finished after 25 min. */
static int sc_maxflow_dinic(ScGraph *g, uint8_t *reach, int64_t *flow, int *phases)
{
    const size_t n = g->n;
    int32_t *level = (int32_t *)malloc((n ? n : 1) * sizeof *level);
    uint32_t *it = (uint32_t *)malloc((n ? n : 1) * sizeof *it), *queue = (uint32_t *)malloc((n ? n : 1) * sizeof *queue);
    uint32_t *src = NULL, *pn = NULL, *pa = NULL;
    size_t nsrc = 0, pcap = 0, v = 0, qh = 0, qt = 0, i = 0;
    int64_t total = 0;
    int rc = -1, ph = 0;
    if (!level || !it || !queue) goto out;
    for (v = 0; v < n; v++) nsrc += g->rs[v] > 0;
    src = (uint32_t *)malloc((nsrc ? nsrc : 1) * sizeof *src);
    if (!src) goto out;
    nsrc = 0;
    for (v = 0; v < n; v++) if (g->rs[v] > 0) src[nsrc++] = (uint32_t)v;
    for (;;) {
        int32_t levelT = INT32_MAX;
        memset(level, 0xFF, n * sizeof *level);
        qh = qt = 0;
        for (i = 0; i < nsrc; i++) if (g->rs[src[i]] > 0) { level[src[i]] = 0; queue[qt++] = src[i]; }
        while (qh < qt) {
            const uint32_t u = queue[qh++];
            const int32_t lu = level[u];
            uint32_t a = 0;
            if (g->rt[u] > 0 && lu + 1 < levelT) levelT = lu + 1;
            if (lu + 1 >= levelT) continue;
            for (a = g->first[u]; a < g->first[u + 1]; a++) {
                const uint32_t w = g->to[a];
                if (g->cap[a] > 0 && level[w] < 0) { level[w] = lu + 1; queue[qt++] = w; }
            }
        }
        if (levelT == INT32_MAX) break;
        ph++;
        for (i = 0; i < qt; i++) it[queue[i]] = g->first[queue[i]];
        if ((size_t)levelT + 2 > pcap) {
            uint32_t *np = NULL, *na = NULL;
            pcap = (size_t)levelT + 64;
            np = (uint32_t *)realloc(pn, pcap * sizeof *np);
            if (!np) goto out;
            pn = np;
            na = (uint32_t *)realloc(pa, pcap * sizeof *na);
            if (!na) goto out;
            pa = na;
        }
        for (i = 0; i < nsrc; i++) {
            const uint32_t s = src[i];
            if (level[s] != 0) continue;
            while (g->rs[s] > 0) {
                size_t depth = 0, k = 0;
                uint32_t u = s;
                int found = 0;
                int64_t f = 0;
                pn[0] = s;
                for (;;) {
                    int adv = 0;
                    u = pn[depth];
                    if (g->rt[u] > 0 && level[u] == levelT - 1) { found = 1; break; }
                    if (level[u] >= 0 && level[u] < levelT - 1) {
                        while (it[u] < g->first[u + 1]) {
                            const uint32_t a = it[u], w = g->to[a];
                            if (g->cap[a] > 0 && level[w] == level[u] + 1) { pa[depth] = a; pn[++depth] = w; adv = 1; break; }
                            it[u]++;
                        }
                    }
                    if (adv) continue;
                    level[u] = -1;
                    if (depth == 0) break;
                    depth--;
                    it[pn[depth]]++;
                }
                if (!found) break;
                f = g->rs[s] < g->rt[u] ? g->rs[s] : g->rt[u];
                for (k = 0; k < depth; k++) if ((int64_t)g->cap[pa[k]] < f) f = g->cap[pa[k]];
                g->rs[s] -= f; g->rt[u] -= f;
                for (k = 0; k < depth; k++) { g->cap[pa[k]] -= (int32_t)f; g->cap[g->rev[pa[k]]] += (int32_t)f; }
                total += f;
            }
        }
    }
    memset(reach, 0, n);
    qh = qt = 0;
    for (i = 0; i < nsrc; i++) if (g->rs[src[i]] > 0) { reach[src[i]] = 1; queue[qt++] = src[i]; }
    while (qh < qt) {
        const uint32_t u = queue[qh++];
        uint32_t a = 0;
        for (a = g->first[u]; a < g->first[u + 1]; a++) {
            const uint32_t w = g->to[a];
            if (g->cap[a] > 0 && !reach[w]) { reach[w] = 1; queue[qt++] = w; }
        }
    }
    *flow = total; *phases = ph;
    rc = 0;
out:
    free(level); free(it); free(queue); free(src); free(pn); free(pa);
    return rc;
}

/* Boykov-Kolmogorov augmenting paths with implicit terminals: a search tree grows from the pieces with source capacity
 * and one from those with sink capacity; where they meet, the path through both is saturated, the pieces it orphans look
 * for a new parent in their tree, and the trees go on growing from where they were (nothing is searched twice for the
 * next path, which is what a shell level needs: its paths are a few blocks long and its graph tens of millions of pieces).
 * reach[v] = 1 where v is on the source side: reachable in the final residual graph from a piece with source capacity
 * left -- the smallest source side of a minimum cut, the same for every maximum flow and so for every solver here.
 * *phases counts the augmentations in thousands.  Changes g's residuals.  0, -1 memory. */
#define SC_PAR_NONE 0xFFFFFFFFu
#define SC_PAR_TERMINAL 0xFFFFFFFEu
#define SC_PAR_ORPHAN 0xFFFFFFFDu
static int sc_maxflow(ScGraph *g, uint8_t *reach, int64_t *flow, int *phases)
{
    const size_t n = g->n;
    uint32_t *par = (uint32_t *)malloc((n ? n : 1) * sizeof *par);       /* the arc from a piece to its parent, or a mark */
    uint32_t *ts = (uint32_t *)calloc(n ? n : 1, sizeof *ts), *dist = (uint32_t *)calloc(n ? n : 1, sizeof *dist);
    uint32_t *act = (uint32_t *)malloc((n ? n : 1) * sizeof *act);       /* the active pieces: a ring of n */
    uint8_t *tree = (uint8_t *)calloc(n ? n : 1, 1), *queued = (uint8_t *)calloc(n ? n : 1, 1);   /* tree: 0 source, 1 sink */
    uint32_t *orph = NULL;
    size_t ah = 0, an = 0, ocap = 0, oh = 0, on = 0, v = 0, qh = 0, qt = 0;
    int64_t total = 0;
    uint64_t augs = 0;
    uint32_t tm = 0;
    int rc = -1;
    if (!par || !ts || !dist || !act || !tree || !queued) goto out;
#define SC_ACTIVATE(V) do { const uint32_t v_ = (V); if (!queued[v_]) { queued[v_] = 1; act[(ah + an) % n] = v_; an++; } } while (0)
#define SC_ORPHAN(V) do { \
        if (on == ocap) { \
            const size_t c_ = ocap ? ocap * 2 : 1024; \
            uint32_t *o_ = (uint32_t *)realloc(orph, c_ * sizeof *o_); \
            if (!o_) goto out; \
            orph = o_; ocap = c_; \
        } \
        orph[on++] = (V); \
    } while (0)
    for (v = 0; v < n; v++) {
        par[v] = SC_PAR_NONE;
        if (g->rs[v] > 0 && g->rt[v] > 0) {          /* straight through */
            const int64_t d = g->rs[v] < g->rt[v] ? g->rs[v] : g->rt[v];
            g->rs[v] -= d; g->rt[v] -= d; total += d;
        }
        if (g->rs[v] > 0) { tree[v] = 0; par[v] = SC_PAR_TERMINAL; dist[v] = 1; SC_ACTIVATE((uint32_t)v); }
        else if (g->rt[v] > 0) { tree[v] = 1; par[v] = SC_PAR_TERMINAL; dist[v] = 1; SC_ACTIVATE((uint32_t)v); }
    }
    while (an > 0) {
        const uint32_t i = act[ah];
        uint32_t a = 0, meet = SC_PAR_NONE;
        if (par[i] == SC_PAR_NONE) { queued[i] = 0; ah = (ah + 1) % n; an--; continue; }      /* freed since it was queued */
        if (tree[i] == 0) {
            for (a = g->first[i]; a < g->first[i + 1]; a++) {
                const uint32_t j = g->to[a];
                if (g->cap[a] <= 0) continue;
                if (par[j] == SC_PAR_NONE) { tree[j] = 0; par[j] = g->rev[a]; ts[j] = ts[i]; dist[j] = dist[i] + 1; SC_ACTIVATE(j); }
                else if (tree[j] == 1) { meet = a; break; }
                else if (ts[j] <= ts[i] && dist[j] > dist[i]) { par[j] = g->rev[a]; ts[j] = ts[i]; dist[j] = dist[i] + 1; }   /* a shorter way to the terminal */
            }
        } else {
            for (a = g->first[i]; a < g->first[i + 1]; a++) {
                const uint32_t j = g->to[a];
                if (g->cap[g->rev[a]] <= 0) continue;
                if (par[j] == SC_PAR_NONE) { tree[j] = 1; par[j] = g->rev[a]; ts[j] = ts[i]; dist[j] = dist[i] + 1; SC_ACTIVATE(j); }
                else if (tree[j] == 0) { meet = g->rev[a]; break; }
                else if (ts[j] <= ts[i] && dist[j] > dist[i]) { par[j] = g->rev[a]; ts[j] = ts[i]; dist[j] = dist[i] + 1; }
            }
        }
        tm++;
        if (meet == SC_PAR_NONE) { queued[i] = 0; ah = (ah + 1) % n; an--; continue; }      /* i has grown all it can: no longer active */
        {   /* augment along: source ... -> u -(meet)-> w -> ... sink; i stays active */
            const uint32_t w = g->to[meet], u = g->to[g->rev[meet]];
            int64_t b = g->cap[meet];
            uint32_t x = 0, pa = 0;
            for (x = u; (pa = par[x]) != SC_PAR_TERMINAL; x = g->to[pa]) if ((int64_t)g->cap[g->rev[pa]] < b) b = g->cap[g->rev[pa]];
            if (g->rs[x] < b) b = g->rs[x];
            for (x = w; (pa = par[x]) != SC_PAR_TERMINAL; x = g->to[pa]) if ((int64_t)g->cap[pa] < b) b = g->cap[pa];
            if (g->rt[x] < b) b = g->rt[x];
            g->cap[meet] -= (int32_t)b; g->cap[g->rev[meet]] += (int32_t)b;
            for (x = u; (pa = par[x]) != SC_PAR_TERMINAL;) {
                const uint32_t up = g->to[pa];
                g->cap[pa] += (int32_t)b; g->cap[g->rev[pa]] -= (int32_t)b;
                if (g->cap[g->rev[pa]] == 0) { par[x] = SC_PAR_ORPHAN; SC_ORPHAN(x); }
                x = up;
            }
            if (g->rs[x] < SC_INF) { g->rs[x] -= b; if (g->rs[x] == 0) { par[x] = SC_PAR_ORPHAN; SC_ORPHAN(x); } }
            for (x = w; (pa = par[x]) != SC_PAR_TERMINAL;) {
                const uint32_t up = g->to[pa];
                g->cap[g->rev[pa]] += (int32_t)b; g->cap[pa] -= (int32_t)b;
                if (g->cap[pa] == 0) { par[x] = SC_PAR_ORPHAN; SC_ORPHAN(x); }
                x = up;
            }
            if (g->rt[x] < SC_INF) { g->rt[x] -= b; if (g->rt[x] == 0) { par[x] = SC_PAR_ORPHAN; SC_ORPHAN(x); } }
            total += b; augs++;
        }
        while (oh < on) {       /* adoption: every orphan finds a parent in its tree whose own path to the terminal holds, or goes free */
            const uint32_t o = orph[oh++];
            const int sink = tree[o];
            uint32_t best = SC_PAR_NONE, dmin = 0xFFFFFFFFu, a0 = 0;
            if (oh == on) { oh = on = 0; }
            for (a0 = g->first[o]; a0 < g->first[o + 1]; a0++) {
                uint32_t j = g->to[a0], d = 0;
                if ((sink ? g->cap[a0] : g->cap[g->rev[a0]]) <= 0) continue;        /* the parent must be able to carry flow to / from o */
                if (par[j] == SC_PAR_NONE || tree[j] != sink) continue;
                for (;;) {              /* does j's path reach the terminal? */
                    uint32_t pa = 0;
                    if (ts[j] == tm) { d += dist[j]; break; }
                    pa = par[j]; d++;
                    if (pa == SC_PAR_TERMINAL) { ts[j] = tm; dist[j] = 1; break; }
                    if (pa == SC_PAR_ORPHAN || pa == SC_PAR_NONE) { d = 0xFFFFFFFFu; break; }
                    j = g->to[pa];
                }
                if (d == 0xFFFFFFFFu) continue;
                if (d < dmin) { best = a0; dmin = d; }
                for (j = g->to[a0]; ts[j] != tm; j = g->to[par[j]]) { ts[j] = tm; dist[j] = d--; }
            }
            if (best != SC_PAR_NONE) { par[o] = best; ts[o] = tm; dist[o] = dmin + 1; continue; }
            for (a0 = g->first[o]; a0 < g->first[o + 1]; a0++) {     /* no parent: o goes free; its neighbours in the tree may grow into it again */
                const uint32_t j = g->to[a0], pj = par[j];
                if (pj == SC_PAR_NONE || tree[j] != sink) continue;
                if ((sink ? g->cap[a0] : g->cap[g->rev[a0]]) > 0) SC_ACTIVATE(j);
                if (pj != SC_PAR_TERMINAL && pj != SC_PAR_ORPHAN && g->to[pj] == o) { par[j] = SC_PAR_ORPHAN; SC_ORPHAN(j); }
            }
            par[o] = SC_PAR_NONE;
        }
    }
#undef SC_ACTIVATE
#undef SC_ORPHAN
    memset(reach, 0, n);
    qh = qt = 0;
    for (v = 0; v < n; v++) if (g->rs[v] > 0) { reach[v] = 1; act[qt++] = (uint32_t)v; }
    while (qh < qt) {
        const uint32_t u = act[qh++];
        uint32_t a = 0;
        for (a = g->first[u]; a < g->first[u + 1]; a++) {
            const uint32_t w = g->to[a];
            if (g->cap[a] > 0 && !reach[w]) { reach[w] = 1; act[qt++] = w; }
        }
    }
    *flow = total; *phases = (int)(augs / 1000u);
    rc = 0;
out:
    free(par); free(ts); free(dist); free(act); free(tree); free(queued); free(orph);
    return rc;
}

/* Highest-label push-relabel with global relabelling, first phase only (a maximum preflow: enough for the cut), run with
 * the terminals' roles swapped: the sink seeds push, the source seeds absorb.  The pieces that can still reach the
 * absorbing side in the final residual graph are that problem's smallest sink side, which for these symmetric capacities
 * is the original problem's smallest source side: the same set sc_maxflow and sc_maxflow_dinic mark.  *phases counts the global
 * relabellings.  Changes g's residuals.  0, -1 memory.  The selftest's cross-check only: with no gap relabelling it
 * thrashes on a shell level's many small terminal capacities (MEASURED 11-10, the same 0.63 M pieces: 519 s, the same
 * sides). */
static int sc_maxflow_pr(ScGraph *g, uint8_t *reach, int64_t *flow, int *phases)
{
    const size_t n = g->n;
    const uint32_t N = (uint32_t)n, NONE = 0xFFFFFFFFu;
    int64_t *ex = (int64_t *)calloc(n ? n : 1, sizeof *ex), *absorb = g->rs;       /* absorb[v]: what v may still hand to the terminal */
    uint32_t *h = (uint32_t *)malloc((n ? n : 1) * sizeof *h), *cur = (uint32_t *)malloc((n ? n : 1) * sizeof *cur);
    uint32_t *nxt = (uint32_t *)malloc((n ? n : 1) * sizeof *nxt), *bucket = (uint32_t *)malloc((n + 2) * sizeof *bucket);
    uint32_t *queue = (uint32_t *)malloc((n ? n : 1) * sizeof *queue);
    uint8_t *term = (uint8_t *)malloc(n ? n : 1);        /* 1 a pushing terminal (a hard sink seed), 2 an absorbing one */
    const uint64_t limit = 2u * (6u * (uint64_t)n + (uint64_t)g->na);
    uint64_t work = 0;
    int64_t total = 0;
    uint32_t maxh = 0;
    size_t v = 0, qh = 0, qt = 0;
    int rc = -1, relabels = 0, final = 0;
    if (!ex || !h || !cur || !nxt || !bucket || !queue || !term) goto out;
    for (v = 0; v < n; v++) {
        term[v] = (uint8_t)(g->rt[v] >= SC_INF ? 1 : g->rs[v] >= SC_INF ? 2 : 0);
        if (term[v] == 0 && g->rt[v] > 0) ex[v] = g->rt[v];
    }
    for (v = 0; v < n; v++) {       /* the pushing terminals saturate their arcs */
        uint32_t a = 0;
        if (term[v] != 1) continue;
        for (a = g->first[v]; a < g->first[v + 1]; a++) {
            const uint32_t u = g->to[a];
            const int32_t d = g->cap[a];
            if (term[u] == 1 || d <= 0) continue;
            g->cap[a] = 0; g->cap[g->rev[a]] += d;
            if (term[u] == 2) total += d; else ex[u] += d;
        }
    }
    for (;;) {
        /* global relabelling: the exact distance to the absorbing side in the residual graph; the active pieces by height */
        for (v = 0; v < n; v++) h[v] = N;
        qh = qt = 0;
        for (v = 0; v < n; v++) if (term[v] == 2 || (term[v] == 0 && absorb[v] > 0)) { h[v] = 1; queue[qt++] = (uint32_t)v; }
        while (qh < qt) {
            const uint32_t x = queue[qh++];
            uint32_t a = 0;
            for (a = g->first[x]; a < g->first[x + 1]; a++) {
                const uint32_t u = g->to[a];
                if (h[u] == N && term[u] != 1 && g->cap[g->rev[a]] > 0) { h[u] = h[x] + 1; queue[qt++] = u; }
            }
        }
        relabels++;
        if (final) break;
        for (v = 0; v <= n; v++) bucket[v] = NONE;
        maxh = 0;
        for (v = 0; v < n; v++) {
            cur[v] = g->first[v];
            if (term[v] == 0 && ex[v] > 0 && h[v] < N) { nxt[v] = bucket[h[v]]; bucket[h[v]] = (uint32_t)v; if (h[v] > maxh) maxh = h[v]; }
        }
        work = 0;
        for (;;) {
            uint32_t x = 0;
            while (maxh > 0 && bucket[maxh] == NONE) maxh--;
            if (bucket[maxh] == NONE) { final = 1; break; }      /* no active piece left: one more relabelling for the sides */
            x = bucket[maxh]; bucket[maxh] = nxt[x];
            while (ex[x] > 0) {
                uint32_t a = 0, newh = N;
                if (absorb[x] > 0 && h[x] == 1) {
                    const int64_t d = ex[x] < absorb[x] ? ex[x] : absorb[x];
                    absorb[x] -= d; ex[x] -= d; total += d;
                    if (ex[x] == 0) break;
                }
                for (a = cur[x]; a < g->first[x + 1]; a++) {
                    const uint32_t u = g->to[a];
                    if (g->cap[a] > 0 && h[x] == h[u] + 1) {
                        const int32_t d = ex[x] < (int64_t)g->cap[a] ? (int32_t)ex[x] : g->cap[a];
                        g->cap[a] -= d; g->cap[g->rev[a]] += d; ex[x] -= d;
                        if (term[u] == 2) total += d;
                        else {
                            if (ex[u] == 0) { nxt[u] = bucket[h[u]]; bucket[h[u]] = u; if (h[u] > maxh) maxh = h[u]; }
                            ex[u] += d;
                        }
                        if (ex[x] == 0) break;
                    }
                }
                cur[x] = a;
                if (ex[x] == 0) break;
                if (absorb[x] > 0) newh = 1;                    /* relabel: one above the lowest piece it can still push to */
                for (a = g->first[x]; a < g->first[x + 1]; a++)
                    if (g->cap[a] > 0 && h[g->to[a]] + 1 < newh) newh = h[g->to[a]] + 1;
                work += (uint64_t)(g->first[x + 1] - g->first[x]) + 12u;
                h[x] = newh; cur[x] = g->first[x];
                if (newh >= N) break;                           /* cut off from the absorbing side: its excess stays */
            }
            if (work > limit) break;                            /* heights have drifted: relabel globally */
        }
    }
    for (v = 0; v < n; v++) reach[v] = (uint8_t)(term[v] != 1 && h[v] < N);
    *flow = total; *phases = relabels;
    rc = 0;
out:
    free(ex); free(h); free(cur); free(nxt); free(bucket); free(queue); free(term);
    return rc;
}

/* One level: the pieces of every (active) cube, the graph, the cut, and the sides written back.  0, -1, -3. */
static int sc_level_run(ScLevel *L, SheetCutLevelStats *st)
{
    const SheetCutVolume *vol = L->vol;
    const size_t nc = sc_ncubes(vol);
    const double t0 = ves_clock_sec();
    ScCube *cubes = (ScCube *)calloc(nc, sizeof *cubes);
    uint64_t *base = (uint64_t *)malloc((nc + 1) * sizeof *base);
    ScList *lists = NULL;
    ScGraph g;
    uint8_t *reach = NULL;
    uint32_t *cur = NULL;
    size_t c = 0, k = 0, N = 0, E = 0;
    int nthreads = 1, t = 0, failed = 0, rc = -1;
    long ci = 0;
    memset(&g, 0, sizeof g); memset(st, 0, sizeof *st);
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif
    lists = (ScList *)calloc((size_t)nthreads, sizeof *lists);
    if (!cubes || !base || !lists) goto out;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        ScScratch s;
        const int okS = sc_scratch_init(&s) == 0;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (ci = 0; ci < (long)nc; ci++) {
            if (!okS) { failed = 1; continue; }
            if (failed || !sc_in(vol, (size_t)ci)) continue;
            if (sc_cube_graph(L, (size_t)ci, &s, &cubes[ci]) != 0) failed = 1;
        }
        sc_scratch_free(&s);
    }
    if (failed) goto out;
    base[0] = 0;
    for (c = 0; c < nc; c++) { base[c + 1] = base[c] + cubes[c].n; st->cubes += cubes[c].done != 0; E += cubes[c].ne; }
    N = (size_t)base[nc];
    if (N == 0) { fprintf(stderr, "[sheet_cut] a level without pieces\n"); rc = -3; goto out; }
    if (N >= 0xFFFFFFF0u) { fprintf(stderr, "[sheet_cut] %zu pieces: too many for 32-bit ids\n", N); goto out; }
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        ScPairs pairs;
        const int okP = sc_pairs_init(&pairs, 16) == 0;
        int axis = 0, tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#pragma omp for schedule(dynamic, 4)
#endif
        for (ci = 0; ci < (long)nc; ci++) {
            if (!okP) { failed = 1; continue; }
            if (failed) continue;
            for (axis = 0; axis < 3; axis++)
                if (sc_cross(L, cubes, base, (size_t)ci, axis, &pairs, &lists[tid]) != 0) failed = 1;
        }
        sc_pairs_free(&pairs);
    }
    if (failed) goto out;
    for (t = 0; t < nthreads; t++) E += lists[t].n;
    if (2 * E >= 0xFFFFFFF0u) { fprintf(stderr, "[sheet_cut] %zu pairs: too many for 32-bit arc ids\n", E); goto out; }
    g.n = N; g.na = 2 * E;
    g.first = (uint32_t *)calloc(N + 1, sizeof *g.first);
    g.to = (uint32_t *)malloc((g.na ? g.na : 1) * sizeof *g.to);
    g.rev = (uint32_t *)malloc((g.na ? g.na : 1) * sizeof *g.rev);
    g.cap = (int32_t *)malloc((g.na ? g.na : 1) * sizeof *g.cap);
    g.rs = (int64_t *)calloc(N, sizeof *g.rs); g.rt = (int64_t *)calloc(N, sizeof *g.rt);
    cur = (uint32_t *)malloc(N * sizeof *cur);
    reach = (uint8_t *)malloc(N);
    if (!g.first || !g.to || !g.rev || !g.cap || !g.rs || !g.rt || !cur || !reach) goto out;
    for (c = 0; c < nc; c++) for (k = 0; k < cubes[c].ne; k++) { g.first[base[c] + cubes[c].ea[k] + 1]++; g.first[base[c] + cubes[c].eb[k] + 1]++; }
    for (t = 0; t < nthreads; t++) for (k = 0; k < lists[t].n; k++) { g.first[(size_t)lists[t].a[k] + 1]++; g.first[(size_t)lists[t].b[k] + 1]++; }
    for (k = 0; k < N; k++) g.first[k + 1] += g.first[k];
    for (k = 0; k < N; k++) cur[k] = g.first[k];
#define SC_ARC(A, B, C) do { \
        const uint32_t a_ = (uint32_t)(A), b_ = (uint32_t)(B); \
        const uint32_t i_ = cur[a_]++, j_ = cur[b_]++; \
        g.to[i_] = b_; g.to[j_] = a_; g.cap[i_] = (int32_t)(C); g.cap[j_] = (int32_t)(C); g.rev[i_] = j_; g.rev[j_] = i_; \
    } while (0)
    for (c = 0; c < nc; c++) for (k = 0; k < cubes[c].ne; k++) SC_ARC(base[c] + cubes[c].ea[k], base[c] + cubes[c].eb[k], cubes[c].ec[k]);
    for (t = 0; t < nthreads; t++) for (k = 0; k < lists[t].n; k++) SC_ARC(lists[t].a[k], lists[t].b[k], lists[t].c[k]);
#undef SC_ARC
    for (c = 0; c < nc; c++) for (k = 0; k < cubes[c].n; k++) {
        const size_t v = (size_t)base[c] + k;
        const uint8_t h = cubes[c].hard[k];
        if (cubes[c].ts) { g.rs[v] = cubes[c].ts[k]; g.rt[v] = cubes[c].tt[k]; }
        if (h == 1) { g.rs[v] = SC_INF; g.rt[v] = 0; st->hard_source++; }
        else if (h == 2) { g.rt[v] = SC_INF; g.rs[v] = 0; st->hard_sink++; }
        else if (h == 3) st->hard_both++;
    }
    for (t = 0; t < nthreads; t++) for (k = 0; k < lists[t].tnn; k++) {
        const size_t v = lists[t].tn[k];
        if (lists[t].tside[k]) { if (g.rs[v] < SC_INF && g.rt[v] < SC_INF) g.rs[v] += lists[t].tc[k]; }
        else if (g.rt[v] < SC_INF && g.rs[v] < SC_INF) g.rt[v] += lists[t].tc[k];
    }
    for (t = 0; t < nthreads; t++) sc_list_free(&lists[t]);
    for (c = 0; c < nc; c++) {      /* only the piece counts are needed from here */
        const uint32_t n = cubes[c].n;
        const int done = cubes[c].done;
        sc_cube_free(&cubes[c]);
        cubes[c].n = n; cubes[c].done = done;
    }
    free(cur); cur = NULL;
    st->nodes = N; st->edges = E;
    if (!L->contract && (st->hard_source == 0 || st->hard_sink == 0)) {
        fprintf(stderr, "[sheet_cut] no usable seed on one side (%zu source pieces, %zu sink pieces, %zu seeded both ways)\n",
                st->hard_source, st->hard_sink, st->hard_both);
        rc = -3; goto out;
    }
    fprintf(stderr, "[sheet_cut]   block %d: %zu pieces in %zu cubes, %zu pairs; seeds: %zu source, %zu sink pieces (%zu seeded both ways, left free); graph in %.1f s\n",
            L->b, N, st->cubes, E, st->hard_source, st->hard_sink, st->hard_both, ves_clock_sec() - t0);
    {
        const double t1 = ves_clock_sec();
        if (sc_maxflow(&g, reach, &st->flow, &st->phases) != 0) goto out;
        fprintf(stderr, "[sheet_cut]   block %d: max flow %lld in %d thousand augmentations, %.1f s\n", L->b, (long long)st->flow, st->phases, ves_clock_sec() - t1);
    }
    sc_graph_free(&g);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        ScScratch s;
        const int okS = sc_scratch_init(&s) == 0;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (ci = 0; ci < (long)nc; ci++) {
            size_t i = 0;
            uint32_t n = 0;
            uint8_t *sd = L->side[ci];
            if (!okS) { failed = 1; continue; }
            if (failed || !cubes[ci].done) continue;
            n = sc_label(L, (size_t)ci, &s);
            if (n != cubes[ci].n) { failed = 1; continue; }     /* the labelling is a pure function of the cube */
            for (i = 0; i < SC_N3; i++) {
                const uint32_t l = s.lab[i];
                if (l == SC_NONE) continue;
                if (reach[base[ci] + l]) sd[i >> 3] |= (uint8_t)(1u << (i & 7u)); else sd[i >> 3] &= (uint8_t)~(1u << (i & 7u));
            }
        }
        sc_scratch_free(&s);
    }
    if (failed) goto out;
    st->seconds = ves_clock_sec() - t0;
    rc = 0;
out:
    if (cubes) { for (c = 0; c < nc; c++) sc_cube_free(&cubes[c]); free(cubes); }
    if (lists) { for (t = 0; t < nthreads; t++) sc_list_free(&lists[t]); free(lists); }
    free(base); free(cur); free(reach);
    sc_graph_free(&g);
    return rc;
}

/* ------------------------------------------------------------------ the shell, the press test, the surface's cost */

/* the coarse blocks holding the surface (both sides inside, or a neighbour block wholly on the other side), widened */
static int sc_shell(const SheetCutVolume *vol, uint8_t *const *side, int sb, int widen, uint8_t *active)
{
    const long nb = SC_N / sb, ba = sb;
    const long BZ = vol->n[0] * nb, BY = vol->n[1] * nb, BX = vol->n[2] * nb;
    const size_t nblk = (size_t)(BZ * BY * BX);
    uint8_t *state = (uint8_t *)malloc(nblk), *tmp = (uint8_t *)malloc(nblk);
    long cc = 0, z = 0, y = 0, x = 0;
    int r = 0;
    if (!state || !tmp) { free(state); free(tmp); return -1; }
    memset(state, 3, nblk);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
    for (cc = 0; cc < (long)sc_ncubes(vol); cc++) {
        const long cz = cc / (vol->n[1] * vol->n[2]), cy = (cc / vol->n[2]) % vol->n[1], cx = cc % vol->n[2];
        long bz = 0, by = 0, bx = 0, lz = 0, ly = 0, lx = 0;
        if (!sc_in(vol, (size_t)cc) || !side[cc]) continue;
        for (bz = 0; bz < nb; bz++) for (by = 0; by < nb; by++) for (bx = 0; bx < nb; bx++) {
            const uint8_t *ss = vol->seed_source ? vol->seed_source[cc] : NULL, *sk = vol->seed_sink ? vol->seed_sink[cc] : NULL;
            long ones = 0, wrong = 0;
            for (lz = 0; lz < ba; lz++) for (ly = 0; ly < ba; ly++) for (lx = 0; lx < ba; lx++) {
                const size_t i = ((size_t)(bz * ba + lz) * SC_N + (size_t)(by * ba + ly)) * SC_N + (size_t)(bx * ba + lx);
                const int s = sc_bit(side[cc], i);
                ones += s;
                /* a seed on the wrong side (its piece at the level before held seeds of both kinds and was left free):
                 * the trusted sheet runs through this block although the level's cut does not */
                if ((ss && !s && sc_bit(ss, i)) || (sk && s && sc_bit(sk, i))) wrong++;
            }
            state[((size_t)(cz * nb + bz) * (size_t)BY + (size_t)(cy * nb + by)) * (size_t)BX + (size_t)(cx * nb + bx)] =
                (uint8_t)(wrong ? 2 : ones == 0 ? 0 : ones == ba * ba * ba ? 1 : 2);
        }
    }
    memset(active, 0, nblk);
    for (z = 0; z < BZ; z++) for (y = 0; y < BY; y++) for (x = 0; x < BX; x++) {
        const size_t k = ((size_t)z * (size_t)BY + (size_t)y) * (size_t)BX + (size_t)x;
        const uint8_t s = state[k];
        if (s == 2) active[k] = 1;
        else if (s <= 1) {
            const uint8_t other = (uint8_t)(1 - s);
            if ((x + 1 < BX && state[k + 1] == other) || (x > 0 && state[k - 1] == other) || (y + 1 < BY && state[k + (size_t)BX] == other) ||
                (y > 0 && state[k - (size_t)BX] == other) || (z + 1 < BZ && state[k + (size_t)(BY * BX)] == other) ||
                (z > 0 && state[k - (size_t)(BY * BX)] == other)) active[k] = 1;
        }
    }
    for (r = 0; r < widen; r++) {
        memcpy(tmp, active, nblk);
        for (z = 0; z < BZ; z++) for (y = 0; y < BY; y++) for (x = 0; x < BX; x++) {
            const size_t k = ((size_t)z * (size_t)BY + (size_t)y) * (size_t)BX + (size_t)x;
            long dz = 0, dy = 0, dx = 0;
            if (tmp[k] || state[k] == 3) continue;
            for (dz = -1; dz <= 1 && !active[k]; dz++) for (dy = -1; dy <= 1 && !active[k]; dy++) for (dx = -1; dx <= 1; dx++) {
                const long zz = z + dz, yy = y + dy, xx = x + dx;
                if (zz < 0 || yy < 0 || xx < 0 || zz >= BZ || yy >= BY || xx >= BX) continue;
                if (tmp[((size_t)zz * (size_t)BY + (size_t)yy) * (size_t)BX + (size_t)xx]) { active[k] = 1; break; }
            }
        }
    }
    for (z = 0; z < (long)nblk; z++) if (state[z] == 3) active[z] = 0;
    free(state); free(tmp);
    return 0;
}

/* faces between a voxel of the shell and a voxel outside it that lie on different sides: the fine surface runs on the
 * shell's rim there.  The blocks outside the shell at such faces are marked in press (cleared first).  Returns the count. */
static size_t sc_press(const SheetCutVolume *vol, uint8_t *const *side, int sb, const uint8_t *active, uint8_t *press)
{
    const long nb = SC_N / sb, ba = sb;
    const long BZ = vol->n[0] * nb, BY = vol->n[1] * nb, BX = vol->n[2] * nb;
    const long step[3] = { BY * BX, BX, 1 };
    size_t count = 0;
    long z = 0, y = 0, x = 0;
    int axis = 0, dir = 0;
    memset(press, 0, (size_t)(BZ * BY * BX));
    for (z = 0; z < BZ; z++) for (y = 0; y < BY; y++) for (x = 0; x < BX; x++) {
        const long k = (z * BY + y) * BX + x;
        if (!active[k]) continue;
        for (axis = 0; axis < 3; axis++) for (dir = -1; dir <= 1; dir += 2) {
            const long zz = z + (axis == 0 ? dir : 0), yy = y + (axis == 1 ? dir : 0), xx = x + (axis == 2 ? dir : 0);
            long a = 0, b2 = 0, hits = 0;
            if (zz < 0 || yy < 0 || xx < 0 || zz >= BZ || yy >= BY || xx >= BX || active[k + dir * step[axis]]) continue;
            for (a = 0; a < ba; a++) for (b2 = 0; b2 < ba; b2++) {
                long p[3], q[3];
                int sp = 0, sq = 0;
                p[0] = z * ba; p[1] = y * ba; p[2] = x * ba;
                p[axis] += dir > 0 ? ba - 1 : 0;
                p[(axis + 1) % 3] += a; p[(axis + 2) % 3] += b2;
                q[0] = p[0]; q[1] = p[1]; q[2] = p[2]; q[axis] += dir;
                sp = SheetCut_side(vol, side, vol->box[0] + p[0], vol->box[2] + p[1], vol->box[4] + p[2]);
                sq = SheetCut_side(vol, side, vol->box[0] + q[0], vol->box[2] + q[1], vol->box[4] + q[2]);
                if (sp >= 0 && sq >= 0 && sp != sq) hits++;
            }
            if (hits) { count += (size_t)hits; press[k + dir * step[axis]] = 1; }
        }
    }
    return count;
}

/* the surface between the two sides: its voxel faces, those through the band, those off the band in the darker half of
 * the CT ramp, and its cost */
static void sc_surface(const SheetCutVolume *vol, uint8_t *const *side, const SheetCutOpts *o, const int32_t *lut, size_t *faces, size_t *fband,
                       size_t *fdark, int64_t *cost)
{
    size_t nf = 0, nb2 = 0, nd = 0;
    int64_t total = 0;
    long cc = 0;
    const int32_t half = (o->cost_bright + o->cost_dark) / 2;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : nf, nb2, nd, total)
#endif
    for (cc = 0; cc < (long)sc_ncubes(vol); cc++) {
        const long cz = cc / (vol->n[1] * vol->n[2]), cy = (cc / vol->n[2]) % vol->n[1], cx = cc % vol->n[2];
        const uint8_t *sd = side[cc], *bd = vol->band[cc], *ct = vol->ct[cc];
        int z = 0, y = 0, x = 0, axis = 0;
        if (!sc_in(vol, (size_t)cc) || !sd) continue;
        for (z = 0; z < SC_N; z++) for (y = 0; y < SC_N; y++) for (x = 0; x < SC_N; x++) {
            const size_t i = ((size_t)z * SC_N + (size_t)y) * SC_N + (size_t)x;
            const int sp = sc_bit(sd, i);
            for (axis = 0; axis < 3; axis++) {
                const int at = axis == 0 ? z : axis == 1 ? y : x;
                int sq = 0, bq = 0, cq = 0;
                if (at + 1 < SC_N) {
                    const size_t j = i + (axis == 0 ? SC_N2 : axis == 1 ? (size_t)SC_N : 1u);
                    sq = sc_bit(sd, j);
                    if (sq == sp) continue;
                    bq = bd ? sc_bit(bd, j) : 0; cq = ct ? ct[j] : 0;
                } else {
                    const long nz = cz + (axis == 0), ny = cy + (axis == 1), nx = cx + (axis == 2);
                    size_t c2 = 0, j = 0;
                    if (nz >= vol->n[0] || ny >= vol->n[1] || nx >= vol->n[2]) continue;
                    c2 = (size_t)((nz * vol->n[1] + ny) * vol->n[2] + nx);
                    if (!sc_in(vol, c2) || !side[c2]) continue;
                    j = axis == 0 ? (size_t)y * SC_N + (size_t)x : axis == 1 ? (size_t)z * SC_N2 + (size_t)x : (size_t)z * SC_N2 + (size_t)y * SC_N;
                    sq = sc_bit(side[c2], j);
                    if (sq == sp) continue;
                    bq = vol->band[c2] ? sc_bit(vol->band[c2], j) : 0; cq = vol->ct[c2] ? vol->ct[c2][j] : 0;
                }
                nf++;
                if ((bd ? sc_bit(bd, i) : 0) | bq) { nb2++; total += o->cost_band; }
                else { const int32_t cst = lut[(ct ? (int)ct[i] : 0) + cq]; total += cst; nd += cst >= half; }
            }
        }
    }
    *faces = nf; *fband = nb2;
    if (fdark) *fdark = nd;
    *cost = total;
}

int SheetCut_run(const SheetCutVolume *vol, const SheetCutOpts *o, uint8_t ***side_out, SheetCutStats *st)
{
    const size_t nc = sc_ncubes(vol);
    uint8_t **side = NULL, *active = NULL, *press = NULL;
    ScLevel L;
    size_t c = 0, nblk = 0, k = 0;
    int rc = -1, q = 0, round = 0, lv = 0;
    memset(st, 0, sizeof *st); memset(&L, 0, sizeof L);
    *side_out = NULL;
    for (q = 0; q < 3; q++)
        if (vol->n[q] <= 0 || vol->box[2 * q] % SC_N || vol->box[2 * q + 1] - vol->box[2 * q] != vol->n[q] * SC_N) return -2;
    if (o->nlevels < 1 || o->nlevels > SHEET_CUT_MAX_LEVELS || o->cost_band < 1 || o->cost_bright < 1 || o->cost_dark < o->cost_bright || o->shell_blocks < 1) return -2;
    for (lv = 0; lv < o->nlevels; lv++)
        if (o->block[lv] < 1 || o->block[lv] > SC_BMAX || SC_N % o->block[lv] || (lv > 0 && (o->block[lv] >= o->block[lv - 1] || o->block[lv - 1] % o->block[lv]))) return -2;
    side = (uint8_t **)calloc(nc, sizeof *side);
    if (!side) return -1;
    for (c = 0; c < nc; c++) if (sc_in(vol, c)) { side[c] = (uint8_t *)calloc(SC_N3 / 8, 1); if (!side[c]) goto out; }
    L.vol = vol; L.o = o; L.side = side;
    sc_lut(o, L.lut);
    st->nlevels = o->nlevels;
    for (lv = 0; lv < o->nlevels; lv++) {
        const int last = lv == o->nlevels - 1;
        L.b = o->block[lv]; L.tiny = last ? o->tiny_b : o->tiny_a;
        if (lv == 0) {
            L.contract = 0; L.active = NULL; L.sb = L.b;
            fprintf(stderr, "[sheet_cut] level 1 of %d (blocks of %d, the whole box)\n", o->nlevels, L.b);
            rc = sc_level_run(&L, &st->level[0]);
            if (rc != 0) goto out;
            st->rounds[0] = 1;
        } else {
            const int sb = o->block[lv - 1];
            const long nb = SC_N / sb;
            nblk = (size_t)(vol->n[0] * nb * vol->n[1] * nb * vol->n[2] * nb);
            free(active); free(press);
            active = (uint8_t *)malloc(nblk); press = (uint8_t *)malloc(nblk);
            rc = -1;
            if (!active || !press || sc_shell(vol, side, sb, o->shell_blocks, active) != 0) goto out;
            for (round = 0;; round++) {
                size_t na = 0, np = 0;
                for (k = 0; k < nblk; k++) na += active[k];
                fprintf(stderr, "[sheet_cut] level %d of %d (blocks of %d), round %d: a shell of %zu blocks of %d (%.1f M voxels)\n", lv + 1, o->nlevels,
                        L.b, round + 1, na, sb, (double)na * sb * sb * sb / 1e6);
                L.contract = 1; L.active = active; L.sb = sb;
                rc = sc_level_run(&L, &st->level[lv]);
                if (rc != 0) goto out;
                np = sc_press(vol, side, sb, active, press);
                st->rounds[lv] = round + 1; st->shell_blocks[lv] = na; st->press_faces[lv] = np;
                fprintf(stderr, "[sheet_cut] level %d: the cut lies on its shell's rim at %zu faces\n", lv + 1, np);
                if (np == 0 || round >= o->press_rounds) break;
                {   /* widen the shell round the pressed blocks (26-neighbourhood) */
                    const long BZ = vol->n[0] * nb, BY = vol->n[1] * nb, BX = vol->n[2] * nb;
                    long z = 0, y = 0, x = 0, dz = 0, dy = 0, dx = 0;
                    for (z = 0; z < BZ; z++) for (y = 0; y < BY; y++) for (x = 0; x < BX; x++) {
                        if (!press[(z * BY + y) * BX + x]) continue;
                        for (dz = -1; dz <= 1; dz++) for (dy = -1; dy <= 1; dy++) for (dx = -1; dx <= 1; dx++) {
                            const long zz = z + dz, yy = y + dy, xx = x + dx;
                            long cz = 0, cy = 0, cx = 0;
                            if (zz < 0 || yy < 0 || xx < 0 || zz >= BZ || yy >= BY || xx >= BX) continue;
                            cz = zz / nb; cy = yy / nb; cx = xx / nb;
                            if (sc_in(vol, (size_t)((cz * vol->n[1] + cy) * vol->n[2] + cx))) active[(zz * BY + yy) * BX + xx] = 1;
                        }
                    }
                }
            }
        }
        sc_surface(vol, side, o, L.lut, &st->level_faces[lv], &st->level_faces_band[lv], last ? &st->faces_dark : NULL, &st->level_cost[lv]);
        fprintf(stderr, "[sheet_cut] level %d: the surface has %zu faces, %.1f%% through the band, cost %lld\n", lv + 1, st->level_faces[lv],
                st->level_faces[lv] ? 100.0 * (double)st->level_faces_band[lv] / (double)st->level_faces[lv] : 0.0, (long long)st->level_cost[lv]);
    }
    st->faces = st->level_faces[o->nlevels - 1]; st->faces_band = st->level_faces_band[o->nlevels - 1]; st->cost = st->level_cost[o->nlevels - 1];
    *side_out = side; side = NULL;
    rc = 0;
out:
    if (side) SheetCut_free(vol, side);
    free(active); free(press);
    return rc;
}

/* ------------------------------------------------------------------ the layer's band */

int SheetCut_layer_band(const SheetCutVolume *vol, uint8_t *const *side, const SheetCutOpts *o, uint8_t *const *keep, uint8_t ***layer_out,
                        uint8_t ***bridge_out, size_t *nvox, size_t *nbridge, size_t *dropped)
{
    const size_t nc = sc_ncubes(vol);
    uint8_t **out = (uint8_t **)calloc(nc, sizeof *out), **brg = (uint8_t **)calloc(nc, sizeof *brg), **seen = NULL;
    uint64_t *queue = NULL;
    size_t total = 0, kept = 0, qh = 0, qt = 0, qcap = 0, c = 0, nb_total = 0;
    int32_t lut[511];
    const int32_t half = (o->cost_bright + o->cost_dark) / 2;
    long cc = 0;
    int failed = 0, rc = -1;
    *layer_out = NULL; *nvox = 0;
    if (bridge_out) *bridge_out = NULL;
    if (nbridge) *nbridge = 0;
    if (dropped) *dropped = 0;
    if (!out || !brg) { free(out); free(brg); return -1; }
    sc_lut(o, lut);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : total)
#endif
    for (cc = 0; cc < (long)nc; cc++) {
        const long cz = cc / (vol->n[1] * vol->n[2]), cy = (cc / vol->n[2]) % vol->n[1], cx = cc % vol->n[2];
        const uint8_t *bd = vol->band[cc], *sd = side[cc], *ct = vol->ct[cc];
        uint8_t *o2 = NULL, *b2 = NULL;
        size_t cnt = 0;
        int z = 0, y = 0, x = 0, k = 0;
        if (failed || !sc_in(vol, (size_t)cc) || !sd) continue;
        for (z = 0; z < SC_N && !failed; z++) for (y = 0; y < SC_N && !failed; y++) for (x = 0; x < SC_N; x++) {
            const size_t i = ((size_t)z * SC_N + (size_t)y) * SC_N + (size_t)x;
            const int sp = sc_bit(sd, i), bp = bd ? sc_bit(bd, i) : 0;
            int on_band = 0, on_bridge = 0;
            for (k = 0; k < 6; k++) {
                const int dz = k == 0 ? 1 : k == 1 ? -1 : 0, dy = k == 2 ? 1 : k == 3 ? -1 : 0, dx = k == 4 ? 1 : k == 5 ? -1 : 0;
                const int zz = z + dz, yy = y + dy, xx = x + dx;
                int sq = 0, bq = 0, cq = 0;
                if (zz >= 0 && yy >= 0 && xx >= 0 && zz < SC_N && yy < SC_N && xx < SC_N) {
                    const size_t j = ((size_t)zz * SC_N + (size_t)yy) * SC_N + (size_t)xx;
                    sq = sc_bit(sd, j);
                    if (sq == sp) continue;
                    bq = bd ? sc_bit(bd, j) : 0; cq = ct ? ct[j] : 0;
                } else {
                    const long gz = vol->box[0] + cz * SC_N + zz, gy = vol->box[2] + cy * SC_N + yy, gx = vol->box[4] + cx * SC_N + xx;
                    long qz = 0, qy = 0, qx = 0;
                    size_t c2 = 0, j = 0;
                    sq = SheetCut_side(vol, side, gz, gy, gx);
                    if (sq < 0 || sq == sp) continue;
                    qz = (gz - vol->box[0]) / SC_N; qy = (gy - vol->box[2]) / SC_N; qx = (gx - vol->box[4]) / SC_N;
                    c2 = (size_t)((qz * vol->n[1] + qy) * vol->n[2] + qx);
                    j = ((size_t)(gz - vol->box[0] - qz * SC_N) * SC_N + (size_t)(gy - vol->box[2] - qy * SC_N)) * SC_N + (size_t)(gx - vol->box[4] - qx * SC_N);
                    bq = vol->band[c2] ? sc_bit(vol->band[c2], j) : 0; cq = vol->ct[c2] ? vol->ct[c2][j] : 0;
                }
                if (bp | bq) { if (bp) on_band = 1; }
                else if (lut[(ct ? (int)ct[i] : 0) + cq] < half) on_bridge = 1;
            }
            if (!on_band && !on_bridge) continue;
            if (!o2) { o2 = (uint8_t *)calloc(SC_N3 / 8, 1); if (!o2) { failed = 1; break; } }
            sc_set1(o2, i); cnt++;
            if (!on_band) {
                if (!b2) { b2 = (uint8_t *)calloc(SC_N3 / 8, 1); if (!b2) { failed = 1; break; } }
                sc_set1(b2, i);
            }
        }
        out[cc] = o2; brg[cc] = b2; total += cnt;
    }
    if (failed) goto out_;
    if (keep) {      /* only what hangs together with the keep voxels (26-connected) */
        seen = (uint8_t **)calloc(nc, sizeof *seen);
        qcap = total ? total : 1;
        queue = (uint64_t *)malloc(qcap * sizeof *queue);
        if (!seen || !queue) goto out_;
#define SC_PUSH(Z, Y, X) do { \
            const long z_ = (Z), y_ = (Y), x_ = (X); \
            if (z_ >= vol->box[0] && z_ < vol->box[1] && y_ >= vol->box[2] && y_ < vol->box[3] && x_ >= vol->box[4] && x_ < vol->box[5]) { \
                const long cz_ = (z_ - vol->box[0]) / SC_N, cy_ = (y_ - vol->box[2]) / SC_N, cx_ = (x_ - vol->box[4]) / SC_N; \
                const size_t c_ = (size_t)((cz_ * vol->n[1] + cy_) * vol->n[2] + cx_); \
                const size_t i_ = ((size_t)(z_ - vol->box[0] - cz_ * SC_N) * SC_N + (size_t)(y_ - vol->box[2] - cy_ * SC_N)) * SC_N + (size_t)(x_ - vol->box[4] - cx_ * SC_N); \
                if (out[c_] && sc_bit(out[c_], i_)) { \
                    if (!seen[c_]) { seen[c_] = (uint8_t *)calloc(SC_N3 / 8, 1); if (!seen[c_]) failed = 1; } \
                    if (seen[c_] && !sc_bit(seen[c_], i_)) { sc_set1(seen[c_], i_); queue[qt++] = ((uint64_t)c_ << 21) | (uint64_t)i_; kept++; } \
                } \
            } \
        } while (0)
        for (c = 0; c < nc && !failed; c++) {
            const long cz = (long)(c / (size_t)(vol->n[1] * vol->n[2])), cy = (long)((c / (size_t)vol->n[2]) % (size_t)vol->n[1]), cx = (long)(c % (size_t)vol->n[2]);
            size_t i = 0;
            long dz = 0, dy = 0, dx = 0;
            if (!keep[c]) continue;
            for (i = 0; i < SC_N3; i++) {
                if (!(keep[c][i >> 3])) { i |= 7u; continue; }
                if (!sc_bit(keep[c], i)) continue;
                for (dz = -1; dz <= 1; dz++) for (dy = -1; dy <= 1; dy++) for (dx = -1; dx <= 1; dx++)
                    SC_PUSH(vol->box[0] + cz * SC_N + (long)(i / SC_N2) + dz, vol->box[2] + cy * SC_N + (long)((i / SC_N) % SC_N) + dy,
                            vol->box[4] + cx * SC_N + (long)(i % SC_N) + dx);
            }
        }
        while (qh < qt && !failed) {
            const uint64_t e = queue[qh++];
            const size_t c2 = (size_t)(e >> 21), i = (size_t)(e & 0x1FFFFFu);
            const long cz = (long)(c2 / (size_t)(vol->n[1] * vol->n[2])), cy = (long)((c2 / (size_t)vol->n[2]) % (size_t)vol->n[1]), cx = (long)(c2 % (size_t)vol->n[2]);
            const long z = vol->box[0] + cz * SC_N + (long)(i / SC_N2), y = vol->box[2] + cy * SC_N + (long)((i / SC_N) % SC_N), x = vol->box[4] + cx * SC_N + (long)(i % SC_N);
            long dz = 0, dy = 0, dx = 0;
            for (dz = -1; dz <= 1; dz++) for (dy = -1; dy <= 1; dy++) for (dx = -1; dx <= 1; dx++) if (dz || dy || dx) SC_PUSH(z + dz, y + dy, x + dx);
        }
#undef SC_PUSH
        if (failed) goto out_;
        for (c = 0; c < nc; c++) { free(out[c]); out[c] = seen[c]; seen[c] = NULL; }
        if (dropped) *dropped = total - kept;
        total = kept;
    }
    for (c = 0; c < nc; c++) {          /* the bridge marks of what stayed */
        size_t i = 0;
        if (!brg[c]) continue;
        if (!out[c]) { free(brg[c]); brg[c] = NULL; continue; }
        for (i = 0; i < SC_N3 / 8; i++) {
            uint8_t v = (uint8_t)(brg[c][i] & out[c][i]);
            brg[c][i] = v;
            for (; v; v &= (uint8_t)(v - 1)) nb_total++;
        }
    }
    if (nbridge) *nbridge = nb_total;
    *layer_out = out; out = NULL; *nvox = total;
    if (bridge_out) { *bridge_out = brg; brg = NULL; }
    rc = 0;
out_:
    if (out) SheetCut_free(vol, out);
    if (brg) SheetCut_free(vol, brg);
    if (seen) SheetCut_free(vol, seen);
    free(queue);
    return rc;
}

#include "sheet_cut_test.inc"
