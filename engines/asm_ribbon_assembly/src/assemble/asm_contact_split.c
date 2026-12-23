/* asm_contact_split.c -- charts that cross a contact (see asm_contact_split.h). */
#include "asm_contact_split.h"
#include "asm_progress.h"
#include "asm_flatten.h"
#include "asm_refine.h"
#include "../common/kdtree.h"
#include "../common/pipeline_constants.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32) && defined(far)
#undef far
#endif

static double acs_tri_area(const float *x, const int32_t *t)
{
    double e1[3], e2[3];
    for (int k = 0; k < 3; k++) {
        e1[k] = (double)x[(size_t)t[1]*3 + (size_t)k] - x[(size_t)t[0]*3 + (size_t)k];
        e2[k] = (double)x[(size_t)t[2]*3 + (size_t)k] - x[(size_t)t[0]*3 + (size_t)k];
    }
    double c0 = e1[1]*e2[2] - e1[2]*e2[1], c1 = e1[2]*e2[0] - e1[0]*e2[2], c2 = e1[0]*e2[1] - e1[1]*e2[0];
    return 0.5 * sqrt(c0*c0 + c1*c1 + c2*c2);
}

static int acs_u64_order(const void *x, const void *y)
{
    uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y;
    return (a > b) - (a < b);
}

static int acs_i32_order(const void *x, const void *y)
{
    int32_t a = *(const int32_t *)x, b = *(const int32_t *)y;
    return (a > b) - (a < b);
}

int AsmContactSplit_cut(Arena_T scratch, const AsmChart *child, const AsmChart *parent, size_t *edges, double *length)
{
    *edges = 0; *length = 0;
    if (!child || !parent || !child->nf || !parent->nf || !child->vid || !parent->vid || !child->xyz || !child->faces ||
        !parent->faces) return 0;
    Arena_Mark mark = Arena_save(scratch);
    int32_t *used = ARENA_ALLOC(scratch, 3 * parent->nf * sizeof *used);
    size_t nu = 0;
    for (size_t t = 0; t < 3 * parent->nf; t++) {
        int32_t v = parent->faces[t];
        if (v < 0 || (size_t)v >= parent->nv || parent->vid[v] < 0) continue;
        used[nu++] = parent->vid[v];
    }
    qsort(used, nu, sizeof *used, acs_i32_order);
    uint64_t *key = ARENA_ALLOC(scratch, 3 * child->nf * sizeof *key);
    for (size_t t = 0; t < child->nf; t++)
        for (int k = 0; k < 3; k++) {
            uint32_t x = (uint32_t)child->faces[t*3 + (size_t)k], y = (uint32_t)child->faces[t*3 + (size_t)((k + 1) % 3)];
            key[t*3 + (size_t)k] = (uint64_t)(x < y ? x : y) << 32 | (x < y ? y : x);
        }
    qsort(key, 3 * child->nf, sizeof *key, acs_u64_order);
    for (size_t i = 0, j; i < 3 * child->nf; i = j) {
        for (j = i + 1; j < 3 * child->nf && key[j] == key[i]; j++) {}
        if (j - i != 1) continue;   /* an edge two faces use is inside the child */
        size_t a = (size_t)(key[i] >> 32), b = (size_t)(key[i] & 0xffffffffu);
        if (a >= child->nv || b >= child->nv) continue;
        int32_t va = child->vid[a], vb = child->vid[b];
        if (va < 0 || vb < 0 || !bsearch(&va, used, nu, sizeof *used, acs_i32_order) ||
            !bsearch(&vb, used, nu, sizeof *used, acs_i32_order)) continue;
        const float *p = child->xyz + a*3, *q = child->xyz + b*3;
        (*edges)++;
        *length += sqrt((double)(q[0]-p[0])*(q[0]-p[0]) + (double)(q[1]-p[1])*(q[1]-p[1]) + (double)(q[2]-p[2])*(q[2]-p[2]));
    }
    Arena_restore(scratch, mark);
    return 0;
}

int AsmContactSplit_mark_trims(AsmRun *run, size_t n)
{
    if (!run || n > run->n_charts) return -1;
    size_t first = run->n_charts - n;
    for (size_t c = first; c < run->n_charts; c++) {
        const AsmChart *C = run->charts + c;
        if (!(C->flags & ASM_CHART_CONTACT_CHILD) || C->parent < 0 || (size_t)C->parent >= first) return -1;
    }
    for (size_t c = first; c < run->n_charts; c++) run->charts[c].flags |= ASM_CHART_TRIM_CHILD;
    return 0;
}

int AsmContactSplit_subset(Arena_T arena, const AsmChart *src, const uint8_t *take, uint8_t want, AsmChart *out)
{
    size_t nf = 0, nv = 0;
    for (size_t f = 0; f < src->nf; f++) nf += take[f] == want;
    if (!nf) return -1;
    int32_t *map = ARENA_ALLOC(arena, (src->nv ? src->nv : 1) * sizeof *map);
    for (size_t v = 0; v < src->nv; v++) map[v] = -1;
    for (size_t f = 0; f < src->nf; f++) {
        if (take[f] != want) continue;
        for (int k = 0; k < 3; k++) {
            int32_t v = src->faces[f*3 + (size_t)k];
            if (map[v] < 0) map[v] = (int32_t)nv++;
        }
    }
    AsmChart c = *src;
    c.nv = nv; c.nf = nf; c.placed_uv = NULL;
    c.vid = ARENA_ALLOC(arena, nv * sizeof *c.vid);
    c.xyz = ARENA_ALLOC(arena, nv * 3 * sizeof *c.xyz);
    c.nrm = ARENA_ALLOC(arena, nv * 3 * sizeof *c.nrm);
    c.uv = src->uv ? ARENA_ALLOC(arena, nv * 2 * sizeof *c.uv) : NULL;
    c.repaired = src->repaired ? ARENA_ALLOC(arena, nv) : NULL;
    c.boundary = ARENA_CALLOC(arena, nv, 1);
    c.faces = ARENA_ALLOC(arena, nf * 3 * sizeof *c.faces);
    for (size_t v = 0; v < src->nv; v++) {
        if (map[v] < 0) continue;
        size_t w = (size_t)map[v];
        c.vid[w] = src->vid[v];
        memcpy(c.xyz + w*3, src->xyz + v*3, 3 * sizeof(float));
        memcpy(c.nrm + w*3, src->nrm + v*3, 3 * sizeof(float));
        if (c.uv) memcpy(c.uv + w*2, src->uv + v*2, 2 * sizeof(float));
        if (c.repaired) c.repaired[w] = src->repaired[v];
    }
    size_t k = 0;
    for (size_t f = 0; f < src->nf; f++) {
        if (take[f] != want) continue;
        for (int j = 0; j < 3; j++) c.faces[k*3 + (size_t)j] = map[src->faces[f*3 + (size_t)j]];
        k++;
    }
    /* the boundary of the subset: its edges used by one of its faces (the cut included) */
    uint64_t *key = ARENA_ALLOC(arena, nf * 3 * sizeof *key);
    for (size_t f = 0; f < nf; f++)
        for (int j = 0; j < 3; j++) {
            uint64_t a = (uint32_t)c.faces[f*3 + (size_t)j], b = (uint32_t)c.faces[f*3 + (size_t)((j + 1) % 3)];
            key[f*3 + (size_t)j] = a < b ? (a << 32) | b : (b << 32) | a;
        }
    qsort(key, nf * 3, sizeof *key, acs_u64_order);
    for (size_t i = 0, j; i < nf * 3; i = j) {
        for (j = i + 1; j < nf * 3 && key[j] == key[i]; j++) {}
        if (j - i == 1) { c.boundary[key[i] >> 32] = 1; c.boundary[key[i] & 0xffffffffu] = 1; }
    }
    c.area3d = 0.0; c.area_uv = 0.0;
    for (size_t f = 0; f < nf; f++) {
        c.area3d += acs_tri_area(c.xyz, c.faces + f*3);
        if (c.uv) {
            const int32_t *t = c.faces + f*3;
            double ax = (double)c.uv[t[1]*2] - c.uv[t[0]*2], ay = (double)c.uv[t[1]*2+1] - c.uv[t[0]*2+1];
            double bx = (double)c.uv[t[2]*2] - c.uv[t[0]*2], by = (double)c.uv[t[2]*2+1] - c.uv[t[0]*2+1];
            c.area_uv += 0.5 * fabs(ax*by - ay*bx);
        }
    }
    if (c.uv) {
        Arena_Mark m = Arena_save(arena);
        double *lo = ARENA_ALLOC(arena, nf * sizeof *lo), *hi = ARENA_ALLOC(arena, nf * sizeof *hi);
        int8_t *sign = ARENA_ALLOC(arena, nf);
        AsmFlatten_face_singular(c.xyz, c.faces, nf, c.uv, lo, hi, sign);
        size_t stressed = 0; c.sigma_lo = 1e300; c.sigma_hi = 0.0; c.n_flipped = 0;
        for (size_t f = 0; f < nf; f++) {
            if (lo[f] < c.sigma_lo) c.sigma_lo = lo[f];
            if (hi[f] > c.sigma_hi) c.sigma_hi = hi[f];
            if (sign[f] < 0) c.n_flipped++;
            if (lo[f] < 1.0 - ASM_STRESS_BAND || hi[f] > 1.0 + ASM_STRESS_BAND || sign[f] <= 0) stressed++;
        }
        c.stress_frac = (double)stressed / (double)nf;
        Arena_restore(arena, m);
    }
    for (int d = 0; d < 3; d++) { c.centroid[d] = 0.0; c.bbox_lo[d] = FLT_MAX; c.bbox_hi[d] = -FLT_MAX; }
    for (size_t v = 0; v < nv; v++)
        for (int d = 0; d < 3; d++) {
            float x = c.xyz[v*3 + (size_t)d];
            c.centroid[d] += x / (double)nv;
            if (x < c.bbox_lo[d]) c.bbox_lo[d] = x;
            if (x > c.bbox_hi[d]) c.bbox_hi[d] = x;
        }
    *out = c;
    return 0;
}

/* ---- the partition: a graph Voronoi between the stacked vertices and the seam ---------------------------------- */

typedef struct { double d; int32_t v; } AcsItem;

static void acs_push(AcsItem *h, size_t *n, double d, int32_t v)
{
    size_t i = (*n)++;
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (h[p].d <= d) break;
        h[i] = h[p]; i = p;
    }
    h[i].d = d; h[i].v = v;
}

static AcsItem acs_pop(AcsItem *h, size_t *n)
{
    AcsItem top = h[0], last = h[--(*n)];
    size_t i = 0;
    for (;;) {
        size_t l = 2*i + 1, r = l + 1, m = i;
        double dm = last.d;
        if (l < *n && h[l].d < dm) { m = l; dm = h[l].d; }
        if (r < *n && h[r].d < dm) m = r;
        if (m == i) break;
        h[i] = h[m]; i = m;
    }
    if (*n) h[i] = last;
    return top;
}

static size_t acs_find(size_t *p, size_t x)
{
    while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
    return x;
}

size_t AsmContactSplit_partition(Arena_T scratch, const AsmChart *c, const uint8_t *stacked,
                                 const int32_t *witness, size_t n_witness, uint8_t *free_face)
{
    size_t nv = c->nv, nf = c->nf;
    memset(free_face, 0, nf);
    if (!nv || !nf || !n_witness) return 0;
    Arena_Mark mark = Arena_save(scratch);
    /* vertex adjacency over the faces' edges (both directions; duplicates are harmless) */
    size_t *off = ARENA_CALLOC(scratch, nv + 1, sizeof *off);
    for (size_t f = 0; f < nf; f++) for (int k = 0; k < 3; k++) off[(size_t)c->faces[f*3 + (size_t)k] + 1] += 2;
    for (size_t v = 0; v < nv; v++) off[v + 1] += off[v];
    int32_t *nb = ARENA_ALLOC(scratch, (off[nv] ? off[nv] : 1) * sizeof *nb);
    size_t *fill = ARENA_ALLOC(scratch, nv * sizeof *fill);
    memcpy(fill, off, nv * sizeof *fill);
    for (size_t f = 0; f < nf; f++)
        for (int k = 0; k < 3; k++) {
            int32_t a = c->faces[f*3 + (size_t)k], b1 = c->faces[f*3 + (size_t)((k + 1) % 3)], b2 = c->faces[f*3 + (size_t)((k + 2) % 3)];
            nb[fill[a]++] = b1; nb[fill[a]++] = b2;
        }
    /* multi-source Dijkstra: label 2 grows from the seam's witnesses, label 1 from the stacked vertices (which keep
     * label 1 even when they are witnesses: a stacked vertex is never free) */
    double *dist = ARENA_ALLOC(scratch, nv * sizeof *dist);
    uint8_t *lab = ARENA_CALLOC(scratch, nv, 1);
    AcsItem *heap = ARENA_ALLOC(scratch, (off[nv] + nv + n_witness + 1) * sizeof *heap);
    size_t hn = 0;
    for (size_t v = 0; v < nv; v++) dist[v] = DBL_MAX;
    for (size_t i = 0; i < n_witness; i++) {
        int32_t v = witness[i];
        if (v < 0 || (size_t)v >= nv || stacked[v]) continue;
        if (dist[v] > 0.0) { dist[v] = 0.0; lab[v] = 2; acs_push(heap, &hn, 0.0, v); }
    }
    for (size_t v = 0; v < nv; v++) if (stacked[v]) { dist[v] = 0.0; lab[v] = 1; acs_push(heap, &hn, 0.0, (int32_t)v); }
    while (hn) {
        AcsItem it = acs_pop(heap, &hn);
        if (it.d > dist[it.v]) continue;
        for (size_t j = off[it.v]; j < off[(size_t)it.v + 1]; j++) {
            int32_t w = nb[j];
            double dz = (double)c->xyz[(size_t)w*3] - c->xyz[(size_t)it.v*3];
            double dy = (double)c->xyz[(size_t)w*3+1] - c->xyz[(size_t)it.v*3+1];
            double dx = (double)c->xyz[(size_t)w*3+2] - c->xyz[(size_t)it.v*3+2];
            double nd = it.d + sqrt(dz*dz + dy*dy + dx*dx);
            if (nd < dist[w]) { dist[w] = nd; lab[w] = lab[it.v]; acs_push(heap, &hn, nd, w); }
        }
    }
    /* free faces (all three vertices nearer the seam), their edge-connected components, the one with most witnesses */
    size_t *parent = ARENA_ALLOC(scratch, nf * sizeof *parent);
    uint8_t *is_free = ARENA_CALLOC(scratch, nf, 1);
    for (size_t f = 0; f < nf; f++) {
        parent[f] = f;
        is_free[f] = lab[c->faces[f*3]] == 2 && lab[c->faces[f*3+1]] == 2 && lab[c->faces[f*3+2]] == 2;
    }
    uint64_t *key = ARENA_ALLOC(scratch, nf * 3 * 2 * sizeof *key);   /* (edge key, face) pairs */
    size_t nk = 0;
    for (size_t f = 0; f < nf; f++) {
        if (!is_free[f]) continue;
        for (int k = 0; k < 3; k++) {
            uint64_t a = (uint32_t)c->faces[f*3 + (size_t)k], b = (uint32_t)c->faces[f*3 + (size_t)((k + 1) % 3)];
            key[2*nk] = a < b ? (a << 32) | b : (b << 32) | a;
            key[2*nk + 1] = f;
            nk++;
        }
    }
    /* sort the pairs by edge key: qsort on 16-byte records through an index */
    size_t *ord = ARENA_ALLOC(scratch, (nk ? nk : 1) * sizeof *ord);
    uint64_t *k1 = ARENA_ALLOC(scratch, nf * 3 * 2 * sizeof *k1);   /* (edge, face) records of either part */
    for (size_t i = 0; i < nk; i++) { k1[2*i] = key[2*i]; k1[2*i + 1] = i; }
    qsort(k1, nk, 2 * sizeof *k1, acs_u64_order);   /* orders by the first word: the edge key */
    for (size_t i = 0; i < nk; i++) ord[i] = (size_t)k1[2*i + 1];
    for (size_t i = 0; i + 1 < nk; i++)
        if (key[2*ord[i]] == key[2*ord[i + 1]]) {
            size_t a = acs_find(parent, (size_t)key[2*ord[i] + 1]), b = acs_find(parent, (size_t)key[2*ord[i + 1] + 1]);
            if (a != b) parent[a] = b;
        }
    uint8_t *wit = ARENA_CALLOC(scratch, nv, 1);
    for (size_t i = 0; i < n_witness; i++) if (witness[i] >= 0 && (size_t)witness[i] < nv) wit[witness[i]] = 1;
    size_t *score = ARENA_CALLOC(scratch, nf, sizeof *score);
    double *area = ARENA_CALLOC(scratch, nf, sizeof *area);
    for (size_t f = 0; f < nf; f++) {
        if (!is_free[f]) continue;
        size_t r = acs_find(parent, f);
        score[r] += (size_t)(wit[c->faces[f*3]] | wit[c->faces[f*3+1]] | wit[c->faces[f*3+2]]);
        area[r] += acs_tri_area(c->xyz, c->faces + f*3);
    }
    size_t best = SIZE_MAX;
    for (size_t f = 0; f < nf; f++) {
        if (!is_free[f] || parent[f] != f || !score[f]) continue;
        if (best == SIZE_MAX || score[f] > score[best] || (score[f] == score[best] && area[f] > area[best])) best = f;
    }
    if (best == SIZE_MAX) { Arena_restore(scratch, mark); return 0; }
    for (size_t f = 0; f < nf; f++) free_face[f] = is_free[f] && acs_find(parent, f) == best;
    /* both parts must be vertex-manifold (every vertex on 0 or 2 boundary edges of its part, which the boundary
     * ordering of continuity requires): a vertex where either part is pinched loses its free faces to the rest, until
     * none is (the free part only shrinks, so this ends) */
    uint64_t *ek = ARENA_ALLOC(scratch, nf * 3 * sizeof *ek);
    uint8_t *deg = ARENA_ALLOC(scratch, nv * 2);
    for (int round = 0; round < 64; round++) {
        memset(deg, 0, nv * 2);
        for (int side = 0; side < 2; side++) {
            size_t ne = 0;
            for (size_t f = 0; f < nf; f++) {
                if (free_face[f] != (uint8_t)side) continue;
                for (int k = 0; k < 3; k++) {
                    uint64_t a = (uint32_t)c->faces[f*3 + (size_t)k], b = (uint32_t)c->faces[f*3 + (size_t)((k + 1) % 3)];
                    ek[ne++] = a < b ? (a << 32) | b : (b << 32) | a;
                }
            }
            qsort(ek, ne, sizeof *ek, acs_u64_order);
            for (size_t i = 0, j; i < ne; i = j) {
                for (j = i + 1; j < ne && ek[j] == ek[i]; j++) {}
                if (j - i == 1) {
                    size_t u = (size_t)(ek[i] >> 32), w = (size_t)(ek[i] & 0xffffffffu);
                    if (deg[u*2 + (size_t)side] < 255) deg[u*2 + (size_t)side]++;
                    if (deg[w*2 + (size_t)side] < 255) deg[w*2 + (size_t)side]++;
                }
            }
        }
        size_t moved = 0;
        for (size_t f = 0; f < nf; f++) {
            if (!free_face[f]) continue;
            for (int k = 0; k < 3; k++) {
                size_t v = (size_t)c->faces[f*3 + (size_t)k];
                if (deg[v*2] > 2 || deg[v*2 + 1] > 2) { free_face[f] = 0; moved++; break; }
            }
        }
        if (!moved) break;
        /* the free part may have fallen apart: keep its component with the most witnesses */
        for (size_t f = 0; f < nf; f++) parent[f] = f;
        nk = 0;
        for (size_t f = 0; f < nf; f++) {
            if (!free_face[f]) continue;
            for (int k = 0; k < 3; k++) {
                uint64_t a = (uint32_t)c->faces[f*3 + (size_t)k], b = (uint32_t)c->faces[f*3 + (size_t)((k + 1) % 3)];
                k1[2*nk] = a < b ? (a << 32) | b : (b << 32) | a; k1[2*nk + 1] = f; nk++;
            }
        }
        qsort(k1, nk, 2 * sizeof *k1, acs_u64_order);
        for (size_t i = 0; i + 1 < nk; i++)
            if (k1[2*i] == k1[2*(i + 1)]) {
                size_t x = acs_find(parent, (size_t)k1[2*i + 1]), y = acs_find(parent, (size_t)k1[2*(i + 1) + 1]);
                if (x != y) parent[x] = y;
            }
        memset(score, 0, nf * sizeof *score);
        best = SIZE_MAX;
        for (size_t f = 0; f < nf; f++)
            if (free_face[f]) score[acs_find(parent, f)] += (size_t)(wit[c->faces[f*3]] | wit[c->faces[f*3+1]] | wit[c->faces[f*3+2]]) + 1;
        for (size_t f = 0; f < nf; f++)
            if (free_face[f] && parent[f] == f && (best == SIZE_MAX || score[f] > score[best])) best = f;
        for (size_t f = 0; f < nf; f++) free_face[f] = free_face[f] && best != SIZE_MAX && acs_find(parent, f) == best;
    }
    /* the rest must stay one edge-connected piece: a split that cuts a chart in three is not planned */
    size_t n = 0;
    for (size_t f = 0; f < nf; f++) { parent[f] = f; n += free_face[f]; }
    nk = 0;
    for (size_t f = 0; f < nf; f++) {
        if (free_face[f]) continue;
        for (int k = 0; k < 3; k++) {
            uint64_t a = (uint32_t)c->faces[f*3 + (size_t)k], b = (uint32_t)c->faces[f*3 + (size_t)((k + 1) % 3)];
            k1[2*nk] = a < b ? (a << 32) | b : (b << 32) | a; k1[2*nk + 1] = f; nk++;
        }
    }
    qsort(k1, nk, 2 * sizeof *k1, acs_u64_order);
    for (size_t i = 0; i + 1 < nk; i++)
        if (k1[2*i] == k1[2*(i + 1)]) {
            size_t x = acs_find(parent, (size_t)k1[2*i + 1]), y = acs_find(parent, (size_t)k1[2*(i + 1) + 1]);
            if (x != y) parent[x] = y;
        }
    size_t rest_roots = 0;
    for (size_t f = 0; f < nf; f++) if (!free_face[f] && acs_find(parent, f) == f) rest_roots++;
    if (rest_roots != 1 || !n) { memset(free_face, 0, nf); n = 0; }
    Arena_restore(scratch, mark);
    return n;
}

/* ---- the plan ------------------------------------------------------------------------------------------------- */

typedef struct { size_t rel; double area; } AcsRefused;

static int acs_refused_order(const void *x, const void *y)
{
    const AcsRefused *a = x, *b = y;
    if (a->area != b->area) return a->area > b->area ? -1 : 1;
    return (a->rel > b->rel) - (a->rel < b->rel);
}

/* the local layer spacing for the stacked reach: the chart's own, else the run's, else the fallback */
static double acs_layer_d(const AsmRun *run, size_t c)
{
    double d = run->chart_layer_d ? run->chart_layer_d[c] : 0.0;
    if (!(d > 0.0)) d = run->layer_d_global;
    if (!(d > 0.0)) d = ASM_CONTACT_LAYER_D_FALLBACK_VOX;
    return d;
}

/* stacked[v] for chart C against the charts of piece P (any chart c with root[c] == P, in the layout) */
static size_t acs_stacked(Arena_T scratch, const AsmRun *run, const size_t *first, const size_t *member, size_t C, size_t P, uint8_t *stacked)
{
    const AsmChart *cc = run->charts + C;
    double dmax = ASM_CONTACT_STACK_REACH * acs_layer_d(run, C), dmin = ASM_CONTACT_STACK_MIN_VOX;
    memset(stacked, 0, cc->nv);
    Arena_Mark mark = Arena_save(scratch);
    size_t cap = 0;
    for (size_t pos = first[P]; pos < first[P + 1]; pos++) {
        const size_t t = member[pos];
        const AsmChart *tc = run->charts + t;
        if (t == C) continue;
        int far = 0;
        for (int d = 0; d < 3; d++)
            if (tc->bbox_lo[d] > cc->bbox_hi[d] + dmax || tc->bbox_hi[d] < cc->bbox_lo[d] - dmax) far = 1;
        if (!far) cap += tc->nv;
    }
    if (!cap) { Arena_restore(scratch, mark); return 0; }
    float *pts = ARENA_ALLOC(scratch, cap * 3 * sizeof *pts);
    size_t n = 0;
    for (size_t pos = first[P]; pos < first[P + 1]; pos++) {
        const size_t t = member[pos];
        const AsmChart *tc = run->charts + t;
        if (t == C) continue;
        int far = 0;
        for (int d = 0; d < 3; d++)
            if (tc->bbox_lo[d] > cc->bbox_hi[d] + dmax || tc->bbox_hi[d] < cc->bbox_lo[d] - dmax) far = 1;
        if (far) continue;
        for (size_t v = 0; v < tc->nv; v++) {
            const float *x = tc->xyz + v*3;
            if (x[0] < cc->bbox_lo[0] - dmax || x[0] > cc->bbox_hi[0] + dmax || x[1] < cc->bbox_lo[1] - dmax ||
                x[1] > cc->bbox_hi[1] + dmax || x[2] < cc->bbox_lo[2] - dmax || x[2] > cc->bbox_hi[2] + dmax) continue;
            memcpy(pts + n*3, x, 3 * sizeof(float)); n++;
        }
    }
    size_t marked = 0;
    if (n) {
        KDTree_T tree = KDTree_new(scratch, pts, n);
        int32_t hits[ASM_CONTACT_BALL_MAX];
        for (size_t v = 0; v < cc->nv; v++) {
            const float *x = cc->xyz + v*3, *nv3 = cc->nrm + v*3;
            size_t k = KDTree_ball_query(tree, x, (float)(dmax * dmax), hits, ASM_CONTACT_BALL_MAX);
            for (size_t i = 0; i < k; i++) {
                const float *t = pts + (size_t)hits[i]*3;
                double d0 = (double)t[0] - x[0], d1 = (double)t[1] - x[1], d2 = (double)t[2] - x[2];
                double dist = sqrt(d0*d0 + d1*d1 + d2*d2);
                if (dist < dmin) continue;
                if (fabs(d0*nv3[0] + d1*nv3[1] + d2*nv3[2]) >= ASM_CONTACT_STACK_COS * dist) { stacked[v] = 1; marked++; break; }
            }
        }
    }
    Arena_restore(scratch, mark);
    return marked;
}

long AsmContactSplit_plan(Arena_T scratch, const AsmRun *run, const uint8_t *decision, const size_t *root,
                          const char *dir)
{
    size_t nc = run->n_charts, nr = run->n_rels;
    char path[2048];
    snprintf(path, sizeof path, "%s/contact_split_plan.csv", dir);
    FILE *csv = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/contact_split_faces.txt", dir);
    FILE *faces = fopen(path, "wb");
    if (!csv || !faces) { if (csv) fclose(csv); if (faces) fclose(faces); return -1; }
    int io = fputs("relation,chart,partner,target_piece,chart_faces,free_faces,free_area,rest_area,stacked_vertices,"
                   "witnesses\n", csv) >= 0;
    Arena_Mark mark = Arena_save(scratch);
    double *parea = ARENA_CALLOC(scratch, nc ? nc : 1, sizeof *parea);
    /* Count each placed member once. The reverse scatter below leaves
     * [first[p],first[p+1]) in the exact order of the original chart scan. */
    size_t *first = ARENA_CALLOC(scratch, nc + 1, sizeof *first);
    for (size_t c = 0; c < nc; c++) if (AsmChart_in_layout(run->charts + c)) {
        first[root[c]]++;
        parea[root[c]] += run->charts[c].area3d;
    }
    for (size_t c = 1; c <= nc; c++) first[c] += first[c-1];
    size_t *member = ARENA_ALLOC(scratch, (first[nc] ? first[nc] : 1) * sizeof *member);
    for (size_t c = nc; c > 0; ) {
        --c;
        if (AsmChart_in_layout(run->charts + c)) member[--first[root[c]]] = c;
    }
    AcsRefused *ref = ARENA_ALLOC(scratch, (nr ? nr : 1) * sizeof *ref);
    size_t nref = 0;
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels + i;
        if (decision[i] != 3 || r->a < 0 || r->b < 0 || (size_t)r->a >= nc || (size_t)r->b >= nc) continue;
        if (r->corr_first < 0 || r->corr_count <= 0 || root[r->a] == root[r->b]) continue;
        ref[nref].rel = i; ref[nref].area = parea[root[r->a]] + parea[root[r->b]]; nref++;
    }
    qsort(ref, nref, sizeof *ref, acs_refused_order);
    uint8_t *planned = ARENA_CALLOC(scratch, nc ? nc : 1, 1);
    long n_planned = 0;
    AsmProgress plan_progress;
    AsmProgress_begin(&plan_progress, "layer assembly: contact split candidates", nref);
    for (size_t q = 0; q < nref; q++) {
        Arena_Mark candidate = Arena_save(scratch);
        const AsmRelation *r = run->rels + ref[q].rel;
        size_t best_c = SIZE_MAX, best_partner = 0, best_target = 0, best_nfree = 0, best_stacked = 0, best_nw = 0;
        double best_free = 0.0, best_rest = 0.0;
        uint8_t *best_faces = NULL;
        for (int side = 0; side < 2; side++) {
            size_t C = (size_t)(side ? r->b : r->a), partner = (size_t)(side ? r->a : r->b), P = root[partner];
            const AsmChart *cc = run->charts + C;
            /* (2026-11-16, lqa10) an exactly refined chart is no source chart: its faces are not the inventory's to split */
            if (planned[C] || !AsmChart_in_layout(cc) || cc->nf < 2 || AsmRefine_level(cc)) continue;
            uint8_t *stacked = ARENA_ALLOC(scratch, cc->nv);
            size_t ns = acs_stacked(scratch, run, first, member, C, P, stacked);
            if (ns < ASM_CONTACT_MIN_SEEDS) continue;
            int32_t *wit = ARENA_ALLOC(scratch, (size_t)r->corr_count * sizeof *wit);
            size_t nw = 0;
            for (int32_t k = 0; k < r->corr_count; k++) {
                const AsmCorr *x = run->corr + r->corr_first + k;
                int32_t v = (size_t)r->a == C ? x->va : x->vb;
                if (v >= 0 && (size_t)v < cc->nv) wit[nw++] = v;
            }
            if (!nw) continue;
            uint8_t *ff = ARENA_ALLOC(scratch, cc->nf);
            size_t nfree = AsmContactSplit_partition(scratch, cc, stacked, wit, nw, ff);
            if (!nfree || nfree == cc->nf) continue;
            double fa = 0.0, ra = 0.0;
            for (size_t f = 0; f < cc->nf; f++) {
                double a = acs_tri_area(cc->xyz, cc->faces + f*3);
                if (ff[f]) fa += a; else ra += a;
            }
            if (fa < ASM_CONTACT_MIN_PART_AREA || ra < ASM_CONTACT_MIN_PART_AREA) continue;
            /* the chart that CROSSES the contact has a real stretch on the other wrap's band; a parallel layer is free
             * only in a sliver by the seam (relation 829: chart 1289, the other wrap, had 74 of 17,506 vox^2 free) */
            if (fa < ASM_CONTACT_MIN_FREE_FRACTION * (fa + ra)) continue;
            if (best_c == SIZE_MAX || fa / (fa + ra) > best_free / (best_free + best_rest)) {
                best_c = C; best_partner = partner; best_target = P; best_nfree = nfree; best_free = fa; best_rest = ra;
                best_faces = ff; best_stacked = ns; best_nw = nw;
            }
        }
        if (best_c == SIZE_MAX) {
            Arena_restore(scratch, candidate);
            AsmProgress_step(&plan_progress, 1);
            continue;
        }
        planned[best_c] = 1; n_planned++;
        const AsmChart *cc = run->charts + best_c;
        io &= fprintf(csv, "%zu,%zu,%zu,%zu,%zu,%zu,%.1f,%.1f,%zu,%zu\n", ref[q].rel, best_c, best_partner, best_target,
                      cc->nf, best_nfree, best_free, best_rest, best_stacked, best_nw) >= 0;
        io &= fprintf(faces, "%zu %zu %zu", best_c, cc->nf, best_nfree) >= 0;
        for (size_t f = 0; f < cc->nf; f++) if (best_faces[f]) io &= fprintf(faces, " %zu", f) >= 0;
        io &= fputc('\n', faces) != EOF;
        /* The two candidate masks have been consumed by the ledgers. */
        Arena_restore(scratch, candidate);
        AsmProgress_step(&plan_progress, 1);
    }
    AsmProgress_end(&plan_progress);
    Arena_restore(scratch, mark);
    if (fclose(csv)) io = 0;
    if (fclose(faces)) io = 0;
    fprintf(stderr, "[contact split] plan: %ld charts cross a contact of %zu refused joins (%s)\n", n_planned, nref, dir);
    return io ? n_planned : -1;
}

/* ---- apply ---------------------------------------------------------------------------------------------------- */

long AsmContactSplit_apply(AsmRun *run, const char *plan_path, size_t *skipped)
{
    if (skipped) *skipped = 0;
    FILE *in = fopen(plan_path, "rb");
    if (!in) { fprintf(stderr, "[contact split] cannot read %s\n", plan_path); return -1; }
    long n_split = 0;
    size_t n_skip = 0, n0 = run->n_charts;
    uint8_t *done = ARENA_CALLOC(run->arena, n0 ? n0 : 1, 1);
    for (;;) {
        unsigned long long c, nf, n;
        if (fscanf(in, "%llu %llu %llu", &c, &nf, &n) != 3) break;
        uint8_t *take = NULL;
        int ok = c < n0 && !done[c] && run->charts[c].nf == nf && AsmChart_in_layout(run->charts + c) && n > 0 && n < nf;
        if (ok) take = ARENA_CALLOC(run->arena, (size_t)nf, 1);
        for (unsigned long long i = 0; i < n; i++) {
            unsigned long long f;
            if (fscanf(in, "%llu", &f) != 1) { fclose(in); return -1; }
            if (ok) { if (f < nf) take[f] = 1; else ok = 0; }
        }
        if (!ok) { n_skip++; continue; }
        AsmChart child, rest;
        if (AsmContactSplit_subset(run->arena, run->charts + c, take, 1, &child) ||
            AsmContactSplit_subset(run->arena, run->charts + c, take, 0, &rest)) { n_skip++; continue; }
        done[c] = 1;
        run->charts[c] = rest;                      /* the rest keeps the chart's id */
        child.parent = (int32_t)c;
        child.flags |= ASM_CHART_CONTACT_CHILD;
        child.id = (int32_t)run->n_charts;
        AsmRun_push_chart(run, &child);
        n_split++;
    }
    fclose(in);
    if (skipped) *skipped = n_skip;
    fprintf(stderr, "[contact split] applied %s: %ld charts split, %zu plan lines skipped; charts %zu -> %zu\n",
            plan_path, n_split, n_skip, n0, run->n_charts);
    return n_split;
}

/* ---- selftest ------------------------------------------------------------------------------------------------- */

static int acs_grid(Arena_T a, int nx, int nz, AsmChart *c)
{
    memset(c, 0, sizeof *c);
    c->nv = (size_t)(nx * nz); c->nf = (size_t)((nx - 1) * (nz - 1) * 2);
    c->vid = ARENA_ALLOC(a, c->nv * sizeof *c->vid); c->xyz = ARENA_ALLOC(a, c->nv * 3 * sizeof *c->xyz);
    c->nrm = ARENA_ALLOC(a, c->nv * 3 * sizeof *c->nrm); c->uv = ARENA_ALLOC(a, c->nv * 2 * sizeof *c->uv);
    c->faces = ARENA_ALLOC(a, c->nf * 3 * sizeof *c->faces); c->boundary = ARENA_CALLOC(a, c->nv, 1);
    for (int j = 0; j < nz; j++) for (int i = 0; i < nx; i++) {
        size_t v = (size_t)(j * nx + i);
        c->vid[v] = (int32_t)v;
        c->xyz[v*3] = (float)j; c->xyz[v*3+1] = 0.0f; c->xyz[v*3+2] = (float)i;   /* (z, y, x): the plane y = 0 */
        c->nrm[v*3] = 0.0f; c->nrm[v*3+1] = 1.0f; c->nrm[v*3+2] = 0.0f;
        c->uv[v*2] = (float)i; c->uv[v*2+1] = (float)j;
    }
    size_t f = 0;
    for (int j = 0; j + 1 < nz; j++) for (int i = 0; i + 1 < nx; i++) {
        int32_t p = j * nx + i, q = p + 1, r = p + nx, s = r + 1;
        c->faces[f*3] = p; c->faces[f*3+1] = q; c->faces[f*3+2] = s; f++;
        c->faces[f*3] = p; c->faces[f*3+1] = s; c->faces[f*3+2] = r; f++;
    }
    return 0;
}

int AsmContactSplit_selftest(void)
{
    int fails = 0;
    Arena_T a = Arena_new();
    /* subset: a 6 x 6 grid split along x = 2 (face centroids below 2); the halves partition the faces and the area,
     * and the four interior vertices of the cut become boundary on the left half */
    {
        AsmChart g; acs_grid(a, 6, 6, &g);
        uint8_t *take = ARENA_CALLOC(a, g.nf, 1);
        for (size_t f = 0; f < g.nf; f++) {
            double x = (g.xyz[g.faces[f*3]*3+2] + g.xyz[g.faces[f*3+1]*3+2] + g.xyz[g.faces[f*3+2]*3+2]) / 3.0;
            take[f] = x < 2.0;
        }
        AsmChart l, r;
        int rc = AsmContactSplit_subset(a, &g, take, 1, &l) | AsmContactSplit_subset(a, &g, take, 0, &r);
        size_t cut_l = 0;
        for (size_t v = 0; v < l.nv; v++) if (l.xyz[v*3+2] == 2.0f && l.xyz[v*3] > 0.0f && l.xyz[v*3] < 5.0f) cut_l += l.boundary[v];
        if (rc || l.nf != 20 || r.nf != 30 || fabs(l.area3d - 10.0) > 1e-9 || fabs(r.area3d - 15.0) > 1e-9 || l.nv != 18 ||
            r.nv != 24 || cut_l != 4 || fabs(l.sigma_lo - 1.0) > 1e-6 || l.n_flipped) {
            fprintf(stderr, "  contact-split selftest FAIL: subset rc %d faces %zu+%zu areas %.3f+%.3f verts %zu/%zu cut boundary %zu "
                    "sigma %.3f\n", rc, l.nf, r.nf, l.area3d, r.area3d, l.nv, r.nv, cut_l, l.sigma_lo);
            fails++;
        }
        /* (2026-11-18, lqa23) the cut between the halves: the line x = 2, 5 unit edges, the same from either side; a
         * chart that shares no vertex has none */
        size_t ce = 0, ce2 = 0, ce3 = 0; double cl = 0, cl2 = 0, cl3 = 0;
        AsmChart far = r; int32_t *far_vid = ARENA_ALLOC(a, r.nv * sizeof *far_vid);
        for (size_t v = 0; v < r.nv; v++) far_vid[v] = r.vid[v] + 1000;
        far.vid = far_vid;
        AsmContactSplit_cut(a, &l, &r, &ce, &cl); AsmContactSplit_cut(a, &r, &l, &ce2, &cl2); AsmContactSplit_cut(a, &l, &far, &ce3, &cl3);
        int cut_ok = ce == 5 && fabs(cl - 5.0) < 1e-9 && ce2 == 5 && fabs(cl2 - 5.0) < 1e-9 && !ce3 && cl3 == 0;
        /* the trim marks: the last charts must be contact children of earlier charts */
        AsmChart three[3]; memset(three, 0, sizeof three);
        AsmRun tr; memset(&tr, 0, sizeof tr); tr.charts = three; tr.n_charts = 3;
        three[0].parent = -1; three[1].flags = ASM_CHART_CONTACT_CHILD; three[1].parent = 0;
        three[2].flags = ASM_CHART_CONTACT_CHILD; three[2].parent = 0;
        int marks = !AsmContactSplit_mark_trims(&tr, 1) && (three[2].flags & ASM_CHART_TRIM_CHILD) && !(three[1].flags & ASM_CHART_TRIM_CHILD);
        marks &= !AsmContactSplit_mark_trims(&tr, 2) && (three[1].flags & ASM_CHART_TRIM_CHILD);
        marks &= AsmContactSplit_mark_trims(&tr, 3) == -1 && !(three[0].flags & ASM_CHART_TRIM_CHILD) && AsmContactSplit_mark_trims(&tr, 4) == -1;
        three[1].flags = three[2].flags = ASM_CHART_CONTACT_CHILD; three[2].parent = 1;
        marks &= AsmContactSplit_mark_trims(&tr, 2) == -1 && !(three[1].flags & ASM_CHART_TRIM_CHILD) && !AsmContactSplit_mark_trims(&tr, 0);
        if (!cut_ok || !marks) fails++;
        fprintf(stderr, "  contact-split cut and trim marks (2026-11-18, lqa23): a 5-edge cut measured %zu / %zu edges, %.3f / %.3f long, "
                "none with a chart that shares no vertex (%zu) %s; trim marks on contact children of earlier charts only %s: %s\n",
                ce, ce2, cl, cl2, ce3, cut_ok ? "ok" : "FAIL", marks ? "ok" : "FAIL", cut_ok && marks ? "ok" : "FAIL");
    }
    /* partition: a 6 x 30 strip, stacked where z < 12, the seam's witnesses on z = 29: the free part is the far end,
     * holds every witness's faces and no stacked vertex */
    {
        AsmChart s; acs_grid(a, 6, 30, &s);
        uint8_t *stacked = ARENA_CALLOC(a, s.nv, 1);
        for (size_t v = 0; v < s.nv; v++) stacked[v] = s.xyz[v*3] < 12.0f;
        int32_t wit[6];
        for (int i = 0; i < 6; i++) wit[i] = 29 * 6 + i;
        uint8_t *ff = ARENA_ALLOC(a, s.nf);
        size_t n = AsmContactSplit_partition(a, &s, stacked, wit, 6, ff);
        size_t bad = 0, far_free = 0;
        for (size_t f = 0; f < s.nf; f++) {
            if (!ff[f]) continue;
            for (int k = 0; k < 3; k++) if (stacked[s.faces[f*3 + (size_t)k]]) bad++;
            if (s.xyz[s.faces[f*3]*3] >= 28.0f) far_free++;
        }
        /* the Voronoi line between z = 11 and z = 29 is z = 20: rows 20..28 of quads, 9 x 5 x 2 faces, give or take one */
        if (n < 70 || n > 110 || bad || far_free != 10) {
            fprintf(stderr, "  contact-split selftest FAIL: partition %zu free faces, %zu stacked vertices in them, %zu at the seam\n",
                    n, bad, far_free);
            fails++;
        }
    }
    Arena_dispose(&a);
    return fails;
}
