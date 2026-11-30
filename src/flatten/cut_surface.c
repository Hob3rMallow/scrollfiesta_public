/* cut_surface.c -- see cut_surface.h */
#include "cut_surface.h"
#include "../common/ves_platform.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _MSC_VER
#include <intrin.h>
#endif

#define CS_N CUT_SURFACE_CUBE
#define CS_ROWW 2                       /* 64-bit words in a row of 128 voxels */
#define CS_SLABW (CS_N * CS_ROWW)       /* ... in a z slab */
#define CS_WORDS (CS_N * CS_SLABW)      /* ... in a cube */
#define CS_RING_MAX 16                  /* faces round one voxel corner (a manifold corner holds at most 7) */

typedef struct CsVol {
    long n[3];
    size_t nc;
    const uint8_t *mask;
    uint8_t *const *side;
} CsVol;

/* a face's edges and corners, counter-clockwise round its normal in the axis order (a, a+1, a+2): edge j runs from corner
 * j to corner j + 1.  T: the tangential axis the neighbour across edge j lies along (1 = a+1, 2 = a+2), S: its sense */
static const int8_t CS_EDGE_T[2][4] = { { 1, 2, 1, 2 }, { 2, 1, 2, 1 } };
static const int8_t CS_EDGE_S[2][4] = { { -1, +1, +1, -1 }, { -1, +1, +1, -1 } };
static const int8_t CS_OB[2][4] = { { 0, 0, 1, 1 }, { 0, 1, 1, 0 } };
static const int8_t CS_OC[2][4] = { { 0, 1, 1, 0 }, { 0, 0, 1, 1 } };

static inline uint64_t cs_word(const uint8_t *b, size_t w) { uint64_t x = 0; memcpy(&x, b + 8 * w, 8); return x; }

static inline int cs_pop(uint64_t x)
{
#if defined(_MSC_VER)
    return (int)__popcnt64(x);
#else
    return __builtin_popcountll(x);
#endif
}

static inline int cs_ctz(uint64_t x)
{
#if defined(_MSC_VER)
    unsigned long i = 0;
    _BitScanForward64(&i, x);
    return (int)i;
#else
    return __builtin_ctzll(x);
#endif
}

static inline const uint8_t *cs_cube(const CsVol *v, long cz, long cy, long cx)
{
    size_t c = 0;
    if (cz < 0 || cy < 0 || cx < 0 || cz >= v->n[0] || cy >= v->n[1] || cx >= v->n[2]) return NULL;
    c = (size_t)((cz * v->n[1] + cy) * v->n[2] + cx);
    if (v->mask && !v->mask[c]) return NULL;
    return v->side[c];
}

/* the side of a box-relative voxel; -1 where no cube takes part */
static inline int cs_side(const CsVol *v, long z, long y, long x)
{
    const uint8_t *b = NULL;
    size_t i = 0;
    if (z < 0 || y < 0 || x < 0) return -1;
    b = cs_cube(v, z >> 7, y >> 7, x >> 7);
    if (!b) return -1;
    i = ((size_t)(z & 127) * CS_N + (size_t)(y & 127)) * CS_N + (size_t)(x & 127);
    return (b[i >> 3] >> (i & 7u)) & 1;
}

/* the voxels of word w of cube b whose next voxel along z, y, x is of the other side (bz, by, bx: the next cubes) */
static inline void cs_masks(const uint8_t *b, const uint8_t *bz, const uint8_t *by, const uint8_t *bx, size_t w, uint64_t *dz,
                            uint64_t *dy, uint64_t *dx)
{
    const size_t z = w / CS_SLABW, y = (w / CS_ROWW) % CS_N, half = w % CS_ROWW;
    const uint64_t W = cs_word(b, w);
    if (half == 0) *dx = W ^ ((W >> 1) | (cs_word(b, w + 1) << 63));
    else {
        uint64_t d = (W ^ (W >> 1)) & ~((uint64_t)1 << 63);
        if (bx) d |= ((W >> 63) ^ (cs_word(bx, (z * CS_N + y) * CS_ROWW) & 1u)) << 63;
        *dx = d;
    }
    if (y + 1 < CS_N) *dy = W ^ cs_word(b, w + CS_ROWW);
    else *dy = by ? W ^ cs_word(by, (z * CS_N) * CS_ROWW + half) : 0;
    if (z + 1 < CS_N) *dz = W ^ cs_word(b, w + CS_SLABW);
    else *dz = bz ? W ^ cs_word(bz, y * CS_ROWW + half) : 0;
}

static inline uint32_t cs_key(const CutSurfaceFace *F)
{
    return ((((uint32_t)(F->z & 127) * CS_N + (uint32_t)(F->y & 127)) * CS_N + (uint32_t)(F->x & 127)) << 2) | F->axis;
}

/* the face whose lower voxel is (z, y, x) along axis; -1 when the surface has none there */
static int32_t cs_find(const CutSurface *cs, long z, long y, long x, int axis)
{
    size_t c = 0, lo = 0, hi = 0, end = 0;
    uint32_t key = 0;
    if (z < 0 || y < 0 || x < 0 || (z >> 7) >= cs->n[0] || (y >> 7) >= cs->n[1] || (x >> 7) >= cs->n[2]) return -1;
    c = (size_t)(((z >> 7) * cs->n[1] + (y >> 7)) * cs->n[2] + (x >> 7));
    lo = cs->cube_first[c]; end = hi = cs->cube_first[c + 1];
    key = ((((uint32_t)(z & 127) * CS_N + (uint32_t)(y & 127)) * CS_N + (uint32_t)(x & 127)) << 2) | (uint32_t)axis;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (cs_key(&cs->face[mid]) < key) lo = mid + 1; else hi = mid;
    }
    return lo < end && cs_key(&cs->face[lo]) == key ? (int32_t)lo : -1;
}

/* the face across edge j of F; -1: the surface ends there */
static int32_t cs_neighbour(const CutSurface *cs, const CsVol *vol, const CutSurfaceFace *F, int j)
{
    const int a = F->axis, t = (a + CS_EDGE_T[F->up][j]) % 3, s = CS_EDGE_S[F->up][j];
    const int A = F->up, B = !A;
    long v[3], u[3], p[3], q[3];
    const long *lower = NULL;
    int SP = 0, SQ = 0;
    v[0] = F->z; v[1] = F->y; v[2] = F->x;
    memcpy(u, v, sizeof u); u[a] += 1;
    memcpy(p, v, sizeof p); p[t] += s;
    memcpy(q, u, sizeof q); q[t] += s;
    SP = cs_side(vol, p[0], p[1], p[2]); SQ = cs_side(vol, q[0], q[1], q[2]);
    if (SP < 0 || SQ < 0) return -1;
    if (SP == A && SQ == B) return cs_find(cs, p[0], p[1], p[2], a);         /* straight on */
    if (SP == A && SQ == A) lower = s > 0 ? u : q;                          /* round the far voxel */
    else if (SP == B && SQ == B) lower = s > 0 ? v : p;                     /* round the near voxel */
    else if (A == 1) lower = s > 0 ? v : p;                                  /* four faces here: paired round the side-1 voxels */
    else lower = s > 0 ? u : q;
    return cs_find(cs, lower[0], lower[1], lower[2], t);
}

/* corner k of F in doubled box-relative coordinates */
static inline void cs_corner(const CutSurfaceFace *F, int k, long X[3])
{
    const int a = F->axis, b = (a + 1) % 3, c = (a + 2) % 3;
    const long v[3] = { F->z, F->y, F->x };
    X[a] = 2 * v[a] + 1; X[b] = 2 * v[b] - 1 + 2 * CS_OB[F->up][k]; X[c] = 2 * v[c] - 1 + 2 * CS_OC[F->up][k];
}

typedef struct CsTri { int32_t a, b, c; } CsTri;

/* a triangle turned so that its smallest vertex comes first (the cyclic order kept) */
static inline CsTri cs_canon(int32_t a, int32_t b, int32_t c)
{
    CsTri t;
    if (a <= b && a <= c) { t.a = a; t.b = b; t.c = c; }
    else if (b <= a && b <= c) { t.a = b; t.b = c; t.c = a; }
    else { t.a = c; t.b = a; t.c = b; }
    return t;
}

static int cs_tri_cmp(const void *x, const void *y)
{
    const CsTri *p = (const CsTri *)x, *q = (const CsTri *)y;
    const int32_t pl = p->b < p->c ? p->b : p->c, ph = p->b < p->c ? p->c : p->b;
    const int32_t ql = q->b < q->c ? q->b : q->c, qh = q->b < q->c ? q->c : q->b;
    if (p->a != q->a) return p->a < q->a ? -1 : 1;
    if (pl != ql) return pl < ql ? -1 : 1;
    if (ph != qh) return ph < qh ? -1 : 1;
    return (p->b > p->c) - (q->b > q->c);
}

typedef struct CsEdge { int32_t lo, hi; int32_t dir; } CsEdge;

static int cs_edge_cmp(const void *x, const void *y)
{
    const CsEdge *p = (const CsEdge *)x, *q = (const CsEdge *)y;
    if (p->lo != q->lo) return p->lo < q->lo ? -1 : 1;
    if (p->hi != q->hi) return p->hi < q->hi ? -1 : 1;
    return p->dir - q->dir;
}

void CutSurface_free(CutSurface *cs)
{
    if (!cs) return;
    free(cs->cube_first); free(cs->face); free(cs->fpatch); free(cs->pv); free(cs->pn); free(cs->pfirst); free(cs->pface); free(cs->tri);
    memset(cs, 0, sizeof *cs);
}

static inline double cs_d2(const float *p, const float *q)
{
    const double a = (double)p[0] - q[0], b = (double)p[1] - q[1], c = (double)p[2] - q[2];
    return a * a + b * b + c * c;
}

int CutSurface_build(const long box[6], const uint8_t *mask, uint8_t *const *side, const uint8_t *roi, int block,
                     CutSurface *out, CutSurfaceStats *st)
{
    const double t0 = ves_clock_sec();
    CsVol vol;
    CutSurface cs;
    CutSurfaceStats S;
    int32_t *nbr = NULL, *cube_np = NULL;
    size_t *pbase = NULL;
    CsTri *tris = NULL;
    size_t ntris = 0, c = 0, k = 0, maxf = 0;
    long cc = 0;
    int q = 0, fail = 0, rc = -1;
    memset(&cs, 0, sizeof cs); memset(&S, 0, sizeof S);
    if (st) memset(st, 0, sizeof *st);
    if (!box || !side || !out || block < 1 || block > 64 || (block & (block - 1)) != 0) return -2;
    for (q = 0; q < 3; q++) {
        vol.n[q] = (box[2 * q + 1] - box[2 * q]) / CS_N;
        if (vol.n[q] <= 0 || (box[2 * q + 1] - box[2 * q]) % CS_N != 0 || box[2 * q + 1] - box[2 * q] > 32767) return -2;
    }
    vol.nc = (size_t)(vol.n[0] * vol.n[1] * vol.n[2]); vol.mask = mask; vol.side = side;
    memcpy(cs.box, box, sizeof cs.box); memcpy(cs.n, vol.n, sizeof cs.n);
    cs.cube_first = (size_t *)calloc(vol.nc + 1, sizeof *cs.cube_first);
    cube_np = (int32_t *)calloc(vol.nc ? vol.nc : 1, sizeof *cube_np);
    pbase = (size_t *)calloc(vol.nc + 1, sizeof *pbase);
    if (!cs.cube_first || !cube_np || !pbase) goto out;

    /* the faces: counted, then written cube by cube in voxel order */
#pragma omp parallel for schedule(dynamic, 8)
    for (cc = 0; cc < (long)vol.nc; cc++) {
        const long cz = cc / (vol.n[1] * vol.n[2]), cy = (cc / vol.n[2]) % vol.n[1], cx = cc % vol.n[2];
        const uint8_t *b = cs_cube(&vol, cz, cy, cx), *bz = NULL, *by = NULL, *bx = NULL;
        size_t w = 0, count = 0;
        if (!b || (roi && !roi[cc])) continue;
        bz = cs_cube(&vol, cz + 1, cy, cx); by = cs_cube(&vol, cz, cy + 1, cx); bx = cs_cube(&vol, cz, cy, cx + 1);
        for (w = 0; w < CS_WORDS; w++) {
            uint64_t dz = 0, dy = 0, dx = 0;
            cs_masks(b, bz, by, bx, w, &dz, &dy, &dx);
            count += (size_t)(cs_pop(dz) + cs_pop(dy) + cs_pop(dx));
        }
        cs.cube_first[cc + 1] = count;
    }
    for (c = 0; c < vol.nc; c++) {
        if (cs.cube_first[c + 1]) S.cubes++;
        if (cs.cube_first[c + 1] > maxf) maxf = cs.cube_first[c + 1];
        cs.cube_first[c + 1] += cs.cube_first[c];
    }
    cs.nf = cs.cube_first[vol.nc];
    if (cs.nf >= (size_t)INT32_MAX) { rc = -2; goto out; }
    cs.face = (CutSurfaceFace *)malloc((cs.nf ? cs.nf : 1) * sizeof *cs.face);
    cs.fpatch = (int32_t *)malloc((cs.nf ? cs.nf : 1) * sizeof *cs.fpatch);
    nbr = (int32_t *)malloc((cs.nf ? cs.nf : 1) * 4 * sizeof *nbr);
    if (!cs.face || !cs.fpatch || !nbr) goto out;
#pragma omp parallel for schedule(dynamic, 8)
    for (cc = 0; cc < (long)vol.nc; cc++) {
        const long cz = cc / (vol.n[1] * vol.n[2]), cy = (cc / vol.n[2]) % vol.n[1], cx = cc % vol.n[2];
        const uint8_t *b = NULL, *bz = NULL, *by = NULL, *bx = NULL;
        size_t w = 0, at = cs.cube_first[cc];
        if (cs.cube_first[cc + 1] == cs.cube_first[cc]) continue;
        b = cs_cube(&vol, cz, cy, cx);
        bz = cs_cube(&vol, cz + 1, cy, cx); by = cs_cube(&vol, cz, cy + 1, cx); bx = cs_cube(&vol, cz, cy, cx + 1);
        for (w = 0; w < CS_WORDS; w++) {
            uint64_t d[3] = { 0, 0, 0 }, m = 0;
            const uint64_t W = cs_word(b, w);
            cs_masks(b, bz, by, bx, w, &d[0], &d[1], &d[2]);
            m = d[0] | d[1] | d[2];
            while (m) {
                const int bit = cs_ctz(m);
                const size_t i = w * 64 + (size_t)bit;
                int a = 0;
                m &= m - 1;
                for (a = 0; a < 3; a++) {
                    CutSurfaceFace *F = NULL;
                    if (!((d[a] >> bit) & 1u)) continue;
                    F = &cs.face[at++];
                    F->z = (int16_t)(cz * CS_N + (long)(i >> 14)); F->y = (int16_t)(cy * CS_N + (long)((i >> 7) & 127u));
                    F->x = (int16_t)(cx * CS_N + (long)(i & 127u));
                    F->axis = (uint8_t)a; F->up = (uint8_t)((W >> bit) & 1u);
                }
            }
        }
    }

    /* the faces across each face's four edges */
#pragma omp parallel for schedule(static)
    for (cc = 0; cc < (long)cs.nf; cc++) {
        int j = 0;
        for (j = 0; j < 4; j++) nbr[4 * (size_t)cc + (size_t)j] = cs_neighbour(&cs, &vol, &cs.face[cc], j);
    }
    for (k = 0; k < cs.nf * 4; k++) S.open_edges += nbr[k] < 0;

    /* patches: the faces of one block that hang together inside it */
#pragma omp parallel
    {
        int32_t *stack = (int32_t *)malloc((maxf ? maxf : 1) * sizeof *stack);
        if (!stack) {
#pragma omp critical
            fail = 1;
        }
#pragma omp for schedule(dynamic, 8)
        for (cc = 0; cc < (long)vol.nc; cc++) {
            const size_t f0 = cs.cube_first[cc], f1 = cs.cube_first[cc + 1];
            size_t f = 0;
            int32_t next = 0;
            if (!stack || f0 == f1) continue;
            for (f = f0; f < f1; f++) cs.fpatch[f] = -1;
            for (f = f0; f < f1; f++) {
                size_t top = 0;
                long bz = 0, by = 0, bx = 0;
                if (cs.fpatch[f] >= 0) continue;
                bz = cs.face[f].z / block; by = cs.face[f].y / block; bx = cs.face[f].x / block;
                cs.fpatch[f] = next; stack[top++] = (int32_t)f;
                while (top) {
                    const int32_t g = stack[--top];
                    int j = 0;
                    for (j = 0; j < 4; j++) {
                        const int32_t h = nbr[4 * (size_t)g + (size_t)j];
                        if (h < 0 || (size_t)h < f0 || (size_t)h >= f1 || cs.fpatch[h] >= 0) continue;
                        if (cs.face[h].z / block != bz || cs.face[h].y / block != by || cs.face[h].x / block != bx) continue;
                        cs.fpatch[h] = next; stack[top++] = h;
                    }
                }
                next++;
            }
            cube_np[cc] = next;
        }
        free(stack);
    }
    if (fail) goto out;
    for (c = 0; c < vol.nc; c++) pbase[c + 1] = pbase[c] + (size_t)cube_np[c];
    cs.np = pbase[vol.nc];
    if (cs.np >= (size_t)INT32_MAX) { rc = -2; goto out; }
#pragma omp parallel for schedule(dynamic, 8)
    for (cc = 0; cc < (long)vol.nc; cc++) {
        size_t f = 0;
        for (f = cs.cube_first[cc]; f < cs.cube_first[cc + 1]; f++) cs.fpatch[f] += (int32_t)pbase[cc];
    }
    cs.pv = (float *)calloc((cs.np ? cs.np : 1) * 3, sizeof *cs.pv); cs.pn = (float *)calloc((cs.np ? cs.np : 1) * 3, sizeof *cs.pn);
    cs.pfirst = (uint32_t *)calloc(cs.np + 1, sizeof *cs.pfirst); cs.pface = (uint32_t *)malloc((cs.nf ? cs.nf : 1) * sizeof *cs.pface);
    if (!cs.pv || !cs.pn || !cs.pfirst || !cs.pface) goto out;
    {
        double *acc = (double *)calloc((cs.np ? cs.np : 1) * 6, sizeof *acc);
        uint32_t *at = NULL;
        if (!acc) goto out;
        for (k = 0; k < cs.nf; k++) {
            const size_t p = (size_t)cs.fpatch[k];
            double ctr[3];
            CutSurface_centre(&cs, k, ctr);
            acc[6 * p] += ctr[0]; acc[6 * p + 1] += ctr[1]; acc[6 * p + 2] += ctr[2];
            acc[6 * p + 3 + cs.face[k].axis] += cs.face[k].up ? 1.0 : -1.0;
            cs.pfirst[p + 1]++;
        }
        for (k = 0; k < cs.np; k++) {
            const double cnt = (double)cs.pfirst[k + 1];
            const double nl = sqrt(acc[6 * k + 3] * acc[6 * k + 3] + acc[6 * k + 4] * acc[6 * k + 4] + acc[6 * k + 5] * acc[6 * k + 5]);
            for (q = 0; q < 3; q++) {
                cs.pv[3 * k + (size_t)q] = (float)(acc[6 * k + (size_t)q] / (cnt > 0.0 ? cnt : 1.0));
                cs.pn[3 * k + (size_t)q] = (float)(nl > 1e-12 ? acc[6 * k + 3 + (size_t)q] / nl : 0.0);
            }
        }
        free(acc);
        for (k = 0; k < cs.np; k++) cs.pfirst[k + 1] += cs.pfirst[k];
        at = (uint32_t *)malloc((cs.np ? cs.np : 1) * sizeof *at);
        if (!at) goto out;
        memcpy(at, cs.pfirst, cs.np * sizeof *at);
        for (k = 0; k < cs.nf; k++) cs.pface[at[cs.fpatch[k]]++] = (uint32_t)k;
        free(at);
    }

    /* the mesh: at every voxel corner with a closed ring of faces, the ring's patches (each once per run) are a polygon */
#pragma omp parallel
    {
        CsTri *buf = NULL;
        size_t nb = 0, cap = 0, corners = 0, polys = 0, repeats = 0;
        int bad = 0;
#pragma omp for schedule(dynamic, 8)
        for (cc = 0; cc < (long)vol.nc; cc++) {
            size_t f = 0;
            if (bad) continue;
            for (f = cs.cube_first[cc]; f < cs.cube_first[cc + 1]; f++) {
                int kc = 0;
                for (kc = 0; kc < 4; kc++) {
                    int32_t ring[CS_RING_MAX], poly[CS_RING_MAX];
                    long X[3];
                    int len = 0, np2 = 0, closed = 0, cur_k = kc, i = 0, least = 1, rep = 0;
                    int32_t cur = (int32_t)f;
                    cs_corner(&cs.face[f], kc, X);
                    while (len < CS_RING_MAX) {
                        const int32_t nx = nbr[4 * (size_t)cur + (size_t)((cur_k + 3) & 3)];
                        long Y[3];
                        int kk = 0;
                        ring[len++] = cur;
                        if (nx < 0) break;
                        if ((size_t)nx < f) { least = 0; break; }          /* a face before f starts this ring */
                        if ((size_t)nx == f) { closed = 1; break; }
                        for (kk = 0; kk < 4; kk++) {
                            cs_corner(&cs.face[nx], kk, Y);
                            if (Y[0] == X[0] && Y[1] == X[1] && Y[2] == X[2]) break;
                        }
                        if (kk == 4) break;                              /* cannot happen: paired faces share the edge's ends */
                        cur = nx; cur_k = kk;
                    }
                    if (!closed || !least) continue;
                    corners++;
                    for (i = 0; i < len; i++) {
                        const int32_t p = cs.fpatch[ring[i]];
                        if (np2 == 0 || poly[np2 - 1] != p) poly[np2++] = p;
                    }
                    while (np2 > 1 && poly[np2 - 1] == poly[0]) np2--;
                    if (np2 < 3) continue;
                    for (i = 0; i < np2 && !rep; i++) {
                        int i2 = 0;
                        for (i2 = i + 1; i2 < np2; i2++) if (poly[i2] == poly[i]) { rep = 1; break; }
                    }
                    if (rep) { repeats++; continue; }
                    polys++;
                    if (nb + (size_t)np2 > cap) {
                        const size_t ncap = cap ? cap * 2 : 4096;
                        CsTri *nbuf = (CsTri *)realloc(buf, ncap * sizeof *buf);
                        if (!nbuf) { bad = 1; break; }
                        buf = nbuf; cap = ncap;
                    }
                    if (np2 == 4 && cs_d2(&cs.pv[3 * (size_t)poly[1]], &cs.pv[3 * (size_t)poly[3]]) <
                                    cs_d2(&cs.pv[3 * (size_t)poly[0]], &cs.pv[3 * (size_t)poly[2]])) {
                        buf[nb++] = cs_canon(poly[0], poly[1], poly[3]);
                        buf[nb++] = cs_canon(poly[1], poly[2], poly[3]);
                    } else
                        for (i = 1; i + 1 < np2; i++) buf[nb++] = cs_canon(poly[0], poly[i], poly[i + 1]);
                }
                if (bad) break;
            }
        }
#pragma omp critical
        {
            if (bad) fail = 1;
            else if (nb) {
                CsTri *nt2 = (CsTri *)realloc(tris, (ntris + nb) * sizeof *tris);
                if (!nt2) fail = 1;
                else { tris = nt2; memcpy(tris + ntris, buf, nb * sizeof *tris); ntris += nb; }
            }
            S.corners += corners; S.polygons += polys; S.polygons_repeat += repeats;
        }
        free(buf);
    }
    if (fail) goto out;
    free(nbr); nbr = NULL;

    /* each triangle once (two corners can lie between the same three patches), in one order whatever the threads did */
    if (ntris) qsort(tris, ntris, sizeof *tris, cs_tri_cmp);
    {
        size_t w = 0;
        for (k = 0; k < ntris; k++) {
            if (w && tris[w - 1].a == tris[k].a &&
                ((tris[w - 1].b == tris[k].b && tris[w - 1].c == tris[k].c) || (tris[w - 1].b == tris[k].c && tris[w - 1].c == tris[k].b))) {
                S.triangles_twice++;
                continue;
            }
            tris[w++] = tris[k];
        }
        ntris = w;
    }
    cs.nt = ntris;
    cs.tri = (int32_t *)malloc((ntris ? ntris : 1) * 3 * sizeof *cs.tri);
    if (!cs.tri) goto out;
    for (k = 0; k < ntris; k++) { cs.tri[3 * k] = tris[k].a; cs.tri[3 * k + 1] = tris[k].b; cs.tri[3 * k + 2] = tris[k].c; }
    {   /* the mesh's edges and bare patches */
        CsEdge *e = (CsEdge *)malloc((ntris ? ntris : 1) * 3 * sizeof *e);
        uint8_t *used = (uint8_t *)calloc(cs.np ? cs.np : 1, 1);
        size_t i = 0;
        if (!e || !used) { free(e); free(used); goto out; }
        for (k = 0; k < ntris; k++) {
            int j = 0;
            for (j = 0; j < 3; j++) {
                const int32_t a = cs.tri[3 * k + (size_t)j], b = cs.tri[3 * k + (size_t)((j + 1) % 3)];
                e[3 * k + (size_t)j].lo = a < b ? a : b; e[3 * k + (size_t)j].hi = a < b ? b : a; e[3 * k + (size_t)j].dir = a < b ? 0 : 1;
                used[a] = 1;
            }
        }
        if (ntris) qsort(e, ntris * 3, sizeof *e, cs_edge_cmp);
        for (i = 0; i < ntris * 3;) {
            size_t i2 = i + 1;
            while (i2 < ntris * 3 && e[i2].lo == e[i].lo && e[i2].hi == e[i].hi) i2++;
            if (i2 - i == 1) S.edges_border++;
            else if (i2 - i > 2 || e[i].dir == e[i + 1].dir) S.edges_bad++;
            i = i2;
        }
        for (k = 0; k < cs.np; k++) S.patches_bare += !used[k];
        free(e); free(used);
    }
    S.faces = cs.nf; S.patches = cs.np; S.triangles = cs.nt; S.seconds = ves_clock_sec() - t0;
    *out = cs;
    memset(&cs, 0, sizeof cs);
    if (st) *st = S;
    rc = 0;
out:
    free(nbr); free(cube_np); free(pbase); free(tris);
    CutSurface_free(&cs);
    return rc;
}

void CutSurface_measure(const CutSurface *cs, long *euler, size_t *pieces, double *area)
{
    CsEdge *e = (CsEdge *)malloc((cs->nt ? cs->nt : 1) * 3 * sizeof *e);
    int32_t *root = (int32_t *)malloc((cs->np ? cs->np : 1) * sizeof *root);
    uint8_t *used = (uint8_t *)calloc(cs->np ? cs->np : 1, 1);
    size_t k = 0, i = 0, nv = 0, ne = 0, np = 0;
    double a = 0.0;
    if (euler) *euler = 0;
    if (pieces) *pieces = 0;
    if (area) *area = 0.0;
    if (!e || !root || !used) { free(e); free(root); free(used); return; }
    for (k = 0; k < cs->np; k++) root[k] = (int32_t)k;
    for (k = 0; k < cs->nt; k++) {
        const int32_t *T = &cs->tri[3 * k];
        const float *A = &cs->pv[3 * (size_t)T[0]], *B = &cs->pv[3 * (size_t)T[1]], *C = &cs->pv[3 * (size_t)T[2]];
        const double e1[3] = { (double)B[0] - A[0], (double)B[1] - A[1], (double)B[2] - A[2] };
        const double e2[3] = { (double)C[0] - A[0], (double)C[1] - A[1], (double)C[2] - A[2] };
        const double cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz = e1[0] * e2[1] - e1[1] * e2[0];
        int j = 0;
        a += 0.5 * sqrt(cx * cx + cy * cy + cz * cz);
        for (j = 0; j < 3; j++) {
            int32_t p = T[j], q = T[(j + 1) % 3];
            e[3 * k + (size_t)j].lo = p < q ? p : q; e[3 * k + (size_t)j].hi = p < q ? q : p; e[3 * k + (size_t)j].dir = 0;
            used[T[j]] = 1;
            while (root[p] != p) { root[p] = root[root[p]]; p = root[p]; }
            while (root[q] != q) { root[q] = root[root[q]]; q = root[q]; }
            if (p != q) root[p < q ? q : p] = p < q ? p : q;
        }
    }
    if (cs->nt) qsort(e, cs->nt * 3, sizeof *e, cs_edge_cmp);
    for (i = 0; i < cs->nt * 3; i++) if (i == 0 || e[i].lo != e[i - 1].lo || e[i].hi != e[i - 1].hi) ne++;
    for (k = 0; k < cs->np; k++) {
        if (!used[k]) continue;
        nv++;
        if (root[k] == (int32_t)k) np++;
    }
    if (euler) *euler = (long)nv - (long)ne + (long)cs->nt;
    if (pieces) *pieces = np;
    if (area) *area = a;
    free(e); free(root); free(used);
}

#include "cut_surface_test.inc"
