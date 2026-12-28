



























#include "../common/kdtree.h"

typedef struct AlaClimbMesh {
    size_t charts, *first, *link_first, *vertex_first;                    /* [charts+1]: a chart's nodes, links and vertices */
    float *x, *normal, *across, *clear, *area;                            /* a node's place and normal (zyx), the scan's direction there and its clearness, its area */
    int32_t *link, *node;                                                 /* [2 a link] nodes of the chart; [a vertex] its node, -1 = in no face */
} AlaClimbMesh;

typedef struct AlaClimbTotal { size_t charts, nodes, cubes, joins, measured, against; double seconds; } AlaClimbTotal;

/* ---- the patches in cells ------------------------------------------------------ */

typedef struct AlaClimbKey { uint64_t key; int32_t v; } AlaClimbKey;
static int ala_climb_key_order(const void *x, const void *y)
{
    const AlaClimbKey *a = x, *b = y; int c = (a->key > b->key)-(a->key < b->key);
    return c ? c : (a->v > b->v)-(a->v < b->v);
}

typedef struct AlaClimbPart { size_t n, links; double *x, *normal, *area; int32_t *node; uint64_t *link; } AlaClimbPart;

/* one patch in cells, all in arena; no nodes when it has fewer than four faces */
static void ala_climb_part(Arena_T arena, const AsmChart *c, AlaClimbPart *p)
{
    size_t nv = c->nv, used = 0, n = 0, m = 0; long lo[3] = {LONG_MAX, LONG_MAX, LONG_MAX}, hi[3] = {LONG_MIN, LONG_MIN, LONG_MIN};
    memset(p, 0, sizeof *p); p->node = ARENA_ALLOC(arena, (nv ? nv : 1)*sizeof *p->node); for (size_t v = 0; v < nv; v++) p->node[v] = -1;
    if (c->nf < 4 || !c->xyz || !c->faces) return;
    for (size_t k = 0; k < 3*c->nf; k++) p->node[c->faces[k]] = 0;
    AlaClimbKey *key = ARENA_ALLOC(arena, nv*sizeof *key); long *cell = ARENA_ALLOC(arena, 3*nv*sizeof *cell);
    for (size_t v = 0; v < nv; v++) if (!p->node[v]) for (size_t d = 0; d < 3; d++) {
        long q = (long)floor((double)c->xyz[3*v+d]/ASM_LAYER_CLIMB_CELL); cell[3*v+d] = q; if (q < lo[d]) lo[d] = q; if (q > hi[d]) hi[d] = q;
    }
    for (size_t v = 0; v < nv; v++) if (!p->node[v]) {
        uint64_t k = 0; for (size_t d = 0; d < 3; d++) k = k*(uint64_t)(hi[d]-lo[d]+1)+(uint64_t)(cell[3*v+d]-lo[d]);
        key[used].key = k; key[used++].v = (int32_t)v;
    }
    qsort(key, used, sizeof *key, ala_climb_key_order);
    for (size_t k = 0; k < used; k++) { n += !k || key[k].key != key[k-1].key; p->node[key[k].v] = (int32_t)(n-1); }
    p->n = n; p->x = ARENA_CALLOC(arena, 3*n, sizeof *p->x); p->normal = ARENA_CALLOC(arena, 3*n, sizeof *p->normal); p->area = ARENA_CALLOC(arena, n, sizeof *p->area);
    double *count = ARENA_CALLOC(arena, n, sizeof *count); p->link = ARENA_ALLOC(arena, 3*c->nf*sizeof *p->link);
    for (size_t k = 0; k < used; k++) { size_t v = (size_t)key[k].v, i = (size_t)p->node[v]; count[i]++; for (size_t d = 0; d < 3; d++) p->x[3*i+d] += (double)c->xyz[3*v+d]; }
    for (size_t i = 0; i < n; i++) for (size_t d = 0; d < 3; d++) p->x[3*i+d] /= count[i];
    for (size_t f = 0; f < c->nf; f++) {
        const float *a = c->xyz+3*(size_t)c->faces[3*f], *b = c->xyz+3*(size_t)c->faces[3*f+1], *g = c->xyz+3*(size_t)c->faces[3*f+2]; double e[3], h[3], w[3];
        for (size_t d = 0; d < 3; d++) { e[d] = (double)b[d]-(double)a[d]; h[d] = (double)g[d]-(double)a[d]; }
        w[0] = e[1]*h[2]-e[2]*h[1]; w[1] = e[2]*h[0]-e[0]*h[2]; w[2] = e[0]*h[1]-e[1]*h[0]; double third = sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2])/6;
        for (size_t k = 0; k < 3; k++) {
            int32_t i = p->node[c->faces[3*f+k]], j = p->node[c->faces[3*f+(k+1)%3]];
            p->area[i] += third; for (size_t d = 0; d < 3; d++) p->normal[3*(size_t)i+d] += w[d];
            if (i != j) p->link[m++] = i < j ? (uint64_t)(uint32_t)i << 32 | (uint32_t)j : (uint64_t)(uint32_t)j << 32 | (uint32_t)i;
        }
    }
    for (size_t i = 0; i < n; i++) {
        double *w = p->normal+3*i, len = sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2])+1e-12; for (size_t d = 0; d < 3; d++) w[d] /= len;
    }
    qsort(p->link, m, sizeof *p->link, ala_key_order);
    for (size_t k = 0; k < m; k++) if (!p->links || p->link[k] != p->link[p->links-1]) p->link[p->links++] = p->link[k];
}

/* the charts of mask in cells; counted first, then filled */
static int ala_climb_mesh(Arena_T arena, const AsmRun *run, const uint8_t *mask, int workers, AlaClimbMesh *M)
{
    size_t nc = run->n_charts; int n = (int)nc, i = 0; memset(M, 0, sizeof *M); if (nc > (size_t)INT_MAX) return -1;
    M->charts = nc; M->first = ARENA_CALLOC(arena, nc+1, sizeof *M->first); M->link_first = ARENA_CALLOC(arena, nc+1, sizeof *M->link_first); M->vertex_first = ARENA_CALLOC(arena, nc+1, sizeof *M->vertex_first);
    for (int fill = 0; fill < 2; fill++) {
#pragma omp parallel num_threads(workers)
        {
            Arena_T scratch = Arena_new();
#pragma omp for schedule(dynamic,64)
            for (i = 0; i < n; i++) {
                if (!mask[i]) continue;
                Arena_Mark mark = Arena_save(scratch); AlaClimbPart p; const AsmChart *c = run->charts+i; ala_climb_part(scratch, c, &p); size_t at = (size_t)i;
                if (!fill) { M->first[at+1] = p.n; M->link_first[at+1] = p.links; M->vertex_first[at+1] = c->nv; }
                else {
                    size_t o = M->first[at], l = M->link_first[at]; memcpy(M->node+M->vertex_first[at], p.node, c->nv*sizeof *p.node);
                    for (size_t k = 0; k < 3*p.n; k++) { M->x[3*o+k] = (float)p.x[k]; M->normal[3*o+k] = (float)p.normal[k]; }
                    for (size_t k = 0; k < p.n; k++) M->area[o+k] = (float)p.area[k];
                    for (size_t k = 0; k < p.links; k++) { M->link[2*(l+k)] = (int32_t)(p.link[k] >> 32); M->link[2*(l+k)+1] = (int32_t)(p.link[k] & 0xffffffffu); }
                }
                Arena_restore(scratch, mark);
            }
            Arena_dispose(&scratch);
        }
        if (fill) break;
        for (size_t c = 0; c < nc; c++) { M->first[c+1] += M->first[c]; M->link_first[c+1] += M->link_first[c]; M->vertex_first[c+1] += M->vertex_first[c]; }
        size_t nn = M->first[nc] ? M->first[nc] : 1, nl = M->link_first[nc] ? M->link_first[nc] : 1, nv = M->vertex_first[nc] ? M->vertex_first[nc] : 1;
        M->x = ARENA_ALLOC(arena, 3*nn*sizeof *M->x); M->normal = ARENA_ALLOC(arena, 3*nn*sizeof *M->normal); M->across = ARENA_CALLOC(arena, 3*nn, sizeof *M->across);
        M->clear = ARENA_CALLOC(arena, nn, sizeof *M->clear); M->area = ARENA_ALLOC(arena, nn*sizeof *M->area);
        M->link = ARENA_ALLOC(arena, 2*nl*sizeof *M->link); M->node = ARENA_ALLOC(arena, nv*sizeof *M->node);
    }
    return 0;
}

/* ---- the scan's direction across the papyrus ------------------------------------- */

/* The halved scan round one 128-vox cube: its 64 cells a side and a margin of 11, nine for the Gaussian and two for the gradient. */
enum { ALA_CLIMB_MARGIN = 11, ALA_CLIMB_SIDE = 64+2*ALA_CLIMB_MARGIN, ALA_CLIMB_GAUSS = 9, ALA_CLIMB_BLOCKS = 12 };

/* out = in folded along an axis (0 z, 1 y, 2 x) with w[0 .. 2r], on the cells lo .. hi-1 of each axis */
static void ala_climb_fold(const float *in, float *out, int axis, const float *w, int r, const int lo[3], const int hi[3])
{
    const size_t n = ALA_CLIMB_SIDE, step = axis == 0 ? n*n : axis == 1 ? n : 1, len = (size_t)(hi[2]-lo[2]);
    for (int z = lo[0]; z < hi[0]; z++) for (int y = lo[1]; y < hi[1]; y++) {
        size_t at = ((size_t)z*n+(size_t)y)*n+(size_t)lo[2]; float *o = out+at; memset(o, 0, len*sizeof *o);
        for (int k = 0; k <= 2*r; k++) {
            const float *s = in+(at+(size_t)k*step-(size_t)r*step); const float c = w[k];
            for (size_t x = 0; x < len; x++) o[x] += c*s[x];
        }
    }
}

/* directions and clearness at the nodes list[0 .. n) of M, all in the cube; work: ALA_CLIMB_BLOCKS blocks of SIDE^3 cells */
static void ala_climb_cube(ZarrU8 *scan, const long cube[3], const size_t *list, size_t n, AlaClimbMesh *M, float *work)
{
    static const float P[5] = {.037659f, .249153f, .426375f, .249153f, .037659f}, D[5] = {-.109604f, -.276691f, 0, .276691f, .109604f};
    static const int pair[6][2] = {{0,0},{1,1},{2,2},{0,1},{0,2},{1,2}};
    const size_t s = ALA_CLIMB_SIDE, cells = s*s*s; float *a = work, *t = work+cells, *u = work+2*cells, *g[3], *q[6], G[2*ALA_CLIMB_GAUSS+1]; double sum = 0;
    for (size_t k = 0; k < 3; k++) g[k] = work+(3+k)*cells;
    for (size_t k = 0; k < 6; k++) q[k] = work+(6+k)*cells;
    for (int k = -ALA_CLIMB_GAUSS; k <= ALA_CLIMB_GAUSS; k++) sum += exp(-.5*k*k/(ASM_LAYER_CLIMB_SIGMA*ASM_LAYER_CLIMB_SIGMA));
    for (int k = -ALA_CLIMB_GAUSS; k <= ALA_CLIMB_GAUSS; k++) G[k+ALA_CLIMB_GAUSS] = (float)(exp(-.5*k*k/(ASM_LAYER_CLIMB_SIGMA*ASM_LAYER_CLIMB_SIGMA))/sum);
    long at[3]; for (int d = 0; d < 3; d++) at[d] = 128*cube[d]-2*ALA_CLIMB_MARGIN;
    for (size_t z = 0; z < s; z++) for (size_t y = 0; y < s; y++) for (size_t x = 0; x < s; x++) {
        uint8_t v[8]; int all = 0; ZarrU8_get8(scan, at[0]+2*(long)z, at[1]+2*(long)y, at[2]+2*(long)x, v);
        for (int k = 0; k < 8; k++) all += v[k];
        a[(z*s+y)*s+x] = (float)all*.125f;
    }
    /* what is needed: the sums at the cube's own cells, so the gradient nine cells farther out and the scan two more */
    enum { N0 = ALA_CLIMB_MARGIN, N1 = ALA_CLIMB_MARGIN+64, G0 = N0-ALA_CLIMB_GAUSS, G1 = N1+ALA_CLIMB_GAUSS, S0 = G0-2, S1 = G1+2 };
    const int z0[3] = {G0,S0,S0}, z1[3] = {G1,S1,S1}, y0[3] = {G0,G0,S0}, y1[3] = {G1,G1,S1}, x0[3] = {G0,G0,G0}, x1[3] = {G1,G1,G1};
    ala_climb_fold(a, t, 0, D, 2, z0, z1); ala_climb_fold(t, u, 1, P, 2, y0, y1); ala_climb_fold(u, g[0], 2, P, 2, x0, x1);
    ala_climb_fold(a, t, 0, P, 2, z0, z1); ala_climb_fold(t, u, 1, D, 2, y0, y1); ala_climb_fold(u, g[1], 2, P, 2, x0, x1);
    ala_climb_fold(t, u, 1, P, 2, y0, y1); ala_climb_fold(u, g[2], 2, D, 2, x0, x1);
    const int p0[3] = {N0,G0,G0}, p1[3] = {N1,G1,G1}, r0[3] = {N0,N0,G0}, r1[3] = {N1,N1,G1};
    for (size_t k = 0; k < 6; k++) {
        const float *e = g[pair[k][0]], *f = g[pair[k][1]];
        for (int z = G0; z < G1; z++) for (int y = G0; y < G1; y++) { size_t o = ((size_t)z*s+(size_t)y)*s; for (size_t x = G0; x < G1; x++) t[o+x] = e[o+x]*f[o+x]; }
        ala_climb_fold(t, u, 0, G, ALA_CLIMB_GAUSS, p0, p1); ala_climb_fold(u, q[k], 1, G, ALA_CLIMB_GAUSS, r0, r1);
    }
    for (size_t i = 0; i < n; i++) {
        size_t node = list[i], o = 0; double t6[6] = {0, 0, 0, 0, 0, 0}, m[3][3], w[3], v[3][3];
        for (int d = 0; d < 3; d++) {
            long c = (long)floor(((double)M->x[3*node+(size_t)d]-(double)at[d]+.5)/2); if (c < N0) c = N0; if (c >= N1) c = N1-1;
            o = o*s+(size_t)c;
        }
        for (size_t k = 0; k < 6; k++) { const float *l = q[k]+(o-ALA_CLIMB_GAUSS); for (int x = 0; x <= 2*ALA_CLIMB_GAUSS; x++) t6[k] += (double)G[x]*(double)l[x]; }
        m[0][0] = t6[0]; m[1][1] = t6[1]; m[2][2] = t6[2]; m[0][1] = m[1][0] = t6[3]; m[0][2] = m[2][0] = t6[4]; m[1][2] = m[2][1] = t6[5];
        Eig3_sym(m, w, v); for (size_t d = 0; d < 3; d++) M->across[3*node+d] = (float)v[d][2];
        M->clear[node] = (float)((w[2]-w[1])/fmax(w[2]+w[1], 1e-9));
    }
}

/* directions and clearness at every node; each thread reads through its own handle.  The number of cubes, or -1 */
static long ala_climb_directions(Arena_T arena, AlaClimbMesh *M, const ZarrU8 *scan, int workers)
{
    size_t nn = M->first[M->charts]; long lo[3] = {LONG_MAX, LONG_MAX, LONG_MAX}, hi[3] = {LONG_MIN, LONG_MIN, LONG_MIN}; if (!nn) return 0;
    for (size_t k = 0; k < nn; k++) for (size_t d = 0; d < 3; d++) { long c = (long)floor(((double)M->x[3*k+d]+.5)/128); if (c < lo[d]) lo[d] = c; if (c > hi[d]) hi[d] = c; }
    size_t m[3], cubes = 1, live = 0; for (size_t d = 0; d < 3; d++) { m[d] = (size_t)(hi[d]-lo[d]+1); cubes *= m[d]; }
    if (cubes > (size_t)INT_MAX) return -1;
    size_t *start = ARENA_CALLOC(arena, cubes+2, sizeof *start), *list = ARENA_ALLOC(arena, nn*sizeof *list);
    for (int fill = 0; fill < 2; fill++) {
        for (size_t k = 0; k < nn; k++) {
            size_t c = 0; for (size_t d = 0; d < 3; d++) c = c*m[d]+(size_t)((long)floor(((double)M->x[3*k+d]+.5)/128)-lo[d]);
            if (fill) list[start[c+1]++] = k; else start[c+2]++;
        }
        if (!fill) for (size_t c = 0; c < cubes; c++) { live += start[c+2] > 0; start[c+2] += start[c+1]; }
    }
    int n = (int)cubes, i = 0, bad = 0;
#pragma omp parallel num_threads(workers) reduction(|:bad)
    {
        ZarrU8 *z = calloc(1, sizeof *z); float *work = malloc((size_t)ALA_CLIMB_BLOCKS*ALA_CLIMB_SIDE*ALA_CLIMB_SIDE*ALA_CLIMB_SIDE*sizeof *work);
        int ready = z && work && !ZarrU8_clone(z, scan); bad |= !ready; if (ready) z->slot_limit = ASM_LAYER_CLIMB_CHUNKS;
#pragma omp for schedule(dynamic,1)
        for (i = 0; i < n; i++) {
            size_t c = (size_t)i; if (!ready || start[c] == start[c+1]) continue;
            const long cube[3] = {lo[0]+(long)(c/(m[1]*m[2])), lo[1]+(long)(c/m[2]%m[1]), lo[2]+(long)(c%m[2])};
            ala_climb_cube(z, cube, list+start[c], start[c+1]-start[c], M, work);
        }
        if (ready) ZarrU8_close(z);
        free(z); free(work);
    }
    return bad ? -1 : (long)live;
}

/* ---- one join ---------------------------------------------------------------------- */

typedef struct AlaClimbPair { double d; int32_t a, b; } AlaClimbPair;
static int ala_climb_pair_order(const void *x, const void *y)
{
    const AlaClimbPair *a = x, *b = y; int c = (a->d > b->d)-(a->d < b->d);
    return c ? c : (a->a > b->a)-(a->a < b->a);
}

/* the vertices of c within r of the box lo .. hi: their places to *x, their numbers to *of */
static size_t ala_climb_near(Arena_T arena, const AsmChart *c, const int32_t *node, const double lo[3], const double hi[3], double r, float **x, int32_t **of)
{
    size_t n = 0; *x = ARENA_ALLOC(arena, (3*c->nv+1)*sizeof **x); *of = ARENA_ALLOC(arena, (c->nv+1)*sizeof **of);
    for (size_t v = 0; v < c->nv; v++) {
        const float *p = c->xyz+3*v; int in = node[v] >= 0; for (size_t d = 0; d < 3 && in; d++) in = (double)p[d] >= lo[d]-r && (double)p[d] <= hi[d]+r;
        if (in) { memcpy(*x+3*n, p, 3*sizeof *p); (*of)[n++] = (int32_t)v; }
    }
    return n;
}

/* The seam as the scan sees it: for every vertex of a the nearest one of b, where they lie no farther apart than the closest pair and 2
 * vox (4 at least), at most the closest ASM_LAYER_CLIMB_PAIRS.  Looked for within 12 vox, then farther. */
static size_t ala_climb_seam(Arena_T arena, const AsmChart *a, const int32_t *na, const AsmChart *b, const int32_t *nb, AlaClimbPair **out)
{
    const AsmChart *c[2] = {a, b}; const int32_t *node[2] = {na, nb}; double lo[2][3], hi[2][3]; size_t n = 0; *out = NULL;
    for (int s = 0; s < 2; s++) {
        for (size_t d = 0; d < 3; d++) { lo[s][d] = INFINITY; hi[s][d] = -INFINITY; }
        for (size_t v = 0; v < c[s]->nv; v++) if (node[s][v] >= 0) for (size_t d = 0; d < 3; d++) { double x = (double)c[s]->xyz[3*v+d]; lo[s][d] = fmin(lo[s][d], x); hi[s][d] = fmax(hi[s][d], x); }
    }
    for (int wider = 0; wider < 4 && !n; wider++) {
        double r = 12*(double)(1 << wider);
        float *xa = NULL, *xb = NULL; int32_t *oa = NULL, *ob = NULL; size_t ka = ala_climb_near(arena, a, na, lo[1], hi[1], r, &xa, &oa), kb = ala_climb_near(arena, b, nb, lo[0], hi[0], r, &xb, &ob);
        if (!ka || !kb) continue;
        KDTree_T tree = KDTree_new(arena, xb, kb); AlaClimbPair *p = ARENA_ALLOC(arena, ka*sizeof *p); double least = INFINITY; size_t m = 0;
        for (size_t k = 0; k < ka; k++) {
            double reach = fmin(r, fmax(4, least+2)); float d2 = 0; size_t j = KDTree_nearest_bounded(tree, xa+3*k, nextafterf((float)(reach*reach), INFINITY), &d2);
            if (j == (size_t)-1) continue;
            p[m].d = sqrt((double)d2); p[m].a = oa[k]; p[m].b = ob[j]; least = fmin(least, p[m++].d);
        }
        if (!(least+2 <= r)) continue;                                     /* a nearer reach would have cut some pairs off */
        for (size_t k = 0; k < m; k++) if (p[k].d <= fmax(4, least+2)) p[n++] = p[k];
        if (n > ASM_LAYER_CLIMB_PAIRS) { qsort(p, n, sizeof *p, ala_climb_pair_order); n = ASM_LAYER_CLIMB_PAIRS; }
        *out = p;
    }
    return n;
}

typedef struct AlaClimbNode { double h, area; } AlaClimbNode;
static int ala_climb_node_order(const void *x, const void *y)
{ const AlaClimbNode *a = x, *b = y; int c = (a->h > b->h)-(a->h < b->h); return c ? c : (a->area > b->area)-(a->area < b->area); }

/* how far apart in height the two parts lie when the nodes are divided where they differ most (8 to 92% of the area each) */
static double ala_climb_levels(AlaClimbNode *q, size_t n)
{
    double all = 0, moment = 0, c = 0, m = 0, best = -1, apart = 0; qsort(q, n, sizeof *q, ala_climb_node_order);
    for (size_t k = 0; k < n; k++) { all += q[k].area; moment += q[k].area*q[k].h; }
    for (size_t k = 0; k < n; k++) {
        c += q[k].area; m += q[k].area*q[k].h; double f = c/all; if (!(f > .08 && f < .92)) continue;
        double d = (moment-m)/fmax(all-c, 1e-9)-m/c, gain = f*(1-f)*d*d; if (gain > best) { best = gain; apart = d; }
    }
    return apart;
}

static int ala_climb_double_order(const void *x, const void *y) { double a = *(const double *)x, b = *(const double *)y; return (a > b)-(a < b); }

/* the mean height of the nodes of side s that lie at least as far from the seam as that side's median */
static double ala_climb_far(Arena_T arena, const double *h, const double *area, const double *dist, const uint8_t *side, int s, size_t n)
{
    double *d = ARENA_ALLOC(arena, n*sizeof *d), sum = 0, all = 0; size_t m = 0; for (size_t k = 0; k < n; k++) if (side[k] == s) d[m++] = dist[k];
    qsort(d, m, sizeof *d, ala_climb_double_order); double middle = m%2 ? d[m/2] : .5*(d[m/2-1]+d[m/2]);
    for (size_t k = 0; k < n; k++) if (side[k] == s && dist[k] >= middle) { sum += area[k]*h[k]; all += area[k]; }
    return sum/all;
}

/* levels and far of the join of charts a and b; NAN for both when there is too little to measure.  0, or -1: the solve failed */
static int ala_climb_join(Arena_T arena, const AlaClimbMesh *M, const AsmRun *run, size_t a, size_t b, double *levels, double *far_)
{
    const size_t c[2] = {a, b}, o[2] = {M->first[a], M->first[b]}, n[2] = {M->first[a+1]-o[0], M->first[b+1]-o[1]}; AlaClimbPair *p = NULL; *levels = *far_ = NAN;
    if (!n[0] || !n[1] || a == b) return 0;
    const int32_t *node[2] = {M->node+M->vertex_first[a], M->node+M->vertex_first[b]}; const AsmChart *A = run->charts+a, *B = run->charts+b;
    size_t np = ala_climb_seam(arena, A, node[0], B, node[1], &p), nn = 0, count[2] = {0, 0}, links = 0, seams = 0; double mid[3] = {0, 0, 0}; if (!np) return 0;
    for (size_t k = 0; k < np; k++) for (size_t d = 0; d < 3; d++) mid[d] += .5*((double)A->xyz[3*(size_t)p[k].a+d]+(double)B->xyz[3*(size_t)p[k].b+d])/(double)np;
    size_t most = n[0]+n[1]; int32_t *place = ARENA_ALLOC(arena, most*sizeof *place); size_t *of = ARENA_ALLOC(arena, most*sizeof *of);
    double *area = ARENA_ALLOC(arena, most*sizeof *area), *dist = ARENA_ALLOC(arena, most*sizeof *dist); uint8_t *side = ARENA_ALLOC(arena, most);
    for (size_t s = 0; s < 2; s++) for (size_t k = 0; k < n[s]; k++) {
        const float *x = M->x+3*(o[s]+k); double e[3], d2 = 0; for (size_t d = 0; d < 3; d++) { e[d] = (double)x[d]-mid[d]; d2 += e[d]*e[d]; }
        place[(s ? n[0] : 0)+k] = d2 < ASM_LAYER_CLIMB_REACH*ASM_LAYER_CLIMB_REACH ? (int32_t)nn : -1;
        if (d2 < ASM_LAYER_CLIMB_REACH*ASM_LAYER_CLIMB_REACH) { of[nn] = o[s]+k; side[nn] = (uint8_t)s; dist[nn] = sqrt(d2); area[nn++] = fmax((double)M->area[o[s]+k], 1e-6); count[s]++; }
    }
    if (nn < 10 || !count[0] || !count[1]) return 0;
    size_t cap = M->link_first[a+1]-M->link_first[a]+M->link_first[b+1]-M->link_first[b]+np; int32_t *link = ARENA_ALLOC(arena, 2*cap*sizeof *link); double same = 0;
    for (size_t s = 0; s < 2; s++) for (size_t k = M->link_first[c[s]]; k < M->link_first[c[s]+1]; k++) {
        int32_t i = place[(s ? n[0] : 0)+(size_t)M->link[2*k]], j = place[(s ? n[0] : 0)+(size_t)M->link[2*k+1]]; if (i >= 0 && j >= 0) { link[2*links] = i; link[2*links+1] = j; links++; }
    }
    for (size_t k = 0; k < np; k++) {
        int32_t i = place[(size_t)node[0][p[k].a]], j = place[n[0]+(size_t)node[1][p[k].b]]; if (i < 0 || j < 0) continue;
        const float *u = M->normal+3*of[i], *v = M->normal+3*of[j]; for (size_t d = 0; d < 3; d++) same += (double)u[d]*(double)v[d];
        link[2*links] = i; link[2*links+1] = j; links++; seams++;
    }
    if (!seams) return 0;
    double *e = ARENA_ALLOC(arena, 3*nn*sizeof *e), *rhs = ARENA_CALLOC(arena, nn, sizeof *rhs), *h = ARENA_CALLOC(arena, nn, sizeof *h), *val = ARENA_ALLOC(arena, (nn+links)*sizeof *val);
    int *row = ARENA_ALLOC(arena, (nn+links)*sizeof *row), *col = ARENA_ALLOC(arena, (nn+links)*sizeof *col);
    for (size_t k = 0; k < nn; k++) {                                      /* every direction to the side of a's normals */
        const float *v = M->across+3*of[k], *w = M->normal+3*of[k]; double t = 0; for (size_t d = 0; d < 3; d++) t += (double)v[d]*(double)w[d];
        if (side[k] && same < 0) t = -t;
        for (size_t d = 0; d < 3; d++) e[3*k+d] = t < 0 ? -(double)v[d] : (double)v[d];
        row[k] = col[k] = (int)k; val[k] = 1e-5;
    }
    for (size_t k = 0; k < links; k++) {
        size_t i = (size_t)link[2*k], j = (size_t)link[2*k+1]; double m[3], len = 0, climb = 0; for (size_t d = 0; d < 3; d++) { m[d] = e[3*i+d]+e[3*j+d]; len += m[d]*m[d]; }
        len = sqrt(len)+1e-9; for (size_t d = 0; d < 3; d++) climb += m[d]/len*((double)M->x[3*of[j]+d]-(double)M->x[3*of[i]+d]);
        double w = fmin(fmax(fmin((double)M->clear[of[i]], (double)M->clear[of[j]]), .02), 1);
        val[i] += w; val[j] += w; rhs[j] += w*climb; rhs[i] -= w*climb; row[nn+k] = (int)(i > j ? i : j); col[nn+k] = (int)(i > j ? j : i); val[nn+k] = -w;
    }
    if (Sparse_solve_sym((int)nn, (int)(nn+links), row, col, val, rhs, h, SPARSE_SPD)) return -1;
    AlaClimbNode *q = ARENA_ALLOC(arena, nn*sizeof *q); for (size_t k = 0; k < nn; k++) { q[k].h = h[k]; q[k].area = area[k]; }
    *levels = ala_climb_levels(q, nn); *far_ = ala_climb_far(arena, h, area, dist, side, 1, nn)-ala_climb_far(arena, h, area, dist, side, 0, nn);
    return 0;
}

/* ---- the odds ------------------------------------------------------------------------ */

/* the logarithm of the odds that a join of this class is WRONG by its seam alone (results/global_rule/join_price_formula.csv) */
static double ala_climb_seam_odds(const AsmRun *run, const AsmRelation *r, int cls)
{
    static const double S[13] = {ASM_LAYER_CLIMB_SEAM_ODDS}; double small = fmax(fmin(run->charts[r->a].area3d, run->charts[r->b].area3d), 1), len = isfinite(r->seam_len) ? r->seam_len : 0, hits = (double)r->corr_count;
    double z = S[cls-1]+S[5]*log(fmax(len, 1))+S[6]*log(fmax(hits, 1))+S[7]*fmin(hits/fmax(len, 1), 3)+S[8]*(isfinite(r->rms) ? fmin(r->rms, 6) : 6);
    return z+S[9]*(isfinite(r->mean_gap) ? fmin(r->mean_gap, 6) : 3)+S[10]*(isfinite(r->normal_gap) ? fmin(r->normal_gap, 4) : 3)+S[11]*log(small)+S[12]*fmin(len/sqrt(small), 4);
}

/* the logarithm of the odds that it is right, with its climb and its own step (NAN = not measured: the medians) */
static double ala_climb_odds(double seam, double levels, double far_, double step)
{
    static const double C[9] = {ASM_LAYER_CLIMB_ODDS}, median[3] = {ASM_LAYER_CLIMB_MEDIANS};
    double p = fmin(fmax(seam, -9.2), 9.2), l = isfinite(levels) ? fmin(levels, 9) : median[0], f = isfinite(far_) ? fmin(fabs(far_), 9) : median[1], s = isfinite(step) ? fmin(step, 5) : median[2];
    return -(C[0]+C[1]*p+C[2]*l+C[3]*fmax(l-4, 0)+C[4]*f+C[5]*fmax(f-4, 0)+C[6]*fmin(s, .3)+C[7]*s+C[8]*fmax(s-2, 0));
}

/* Every candidate join among the charts of mask measured and its odds kept for ala_odds (in place of a table); dir also gets layer_climb.csv.
 * A chart's own cuts keep the price of their class.  0, or -1 */
static int ala_climb_measure(const AsmRun *run, const uint8_t *mask, const char *root, int workers, const char *dir, AlaClimbTotal *total)
{
    double clock = ves_clock_sec(); size_t nr = run->n_rels; int n = (int)nr, i = 0, bad = 0; memset(total, 0, sizeof *total); ala_given_drop(); if (nr > (size_t)INT_MAX) return -1;
    ZarrU8 *scan = calloc(1, sizeof *scan); if (!scan) return -1;
    if (ZarrU8_open(scan, root)) { free(scan); return -1; }
    Arena_T arena = Arena_new(); AlaClimbMesh M; double *value = ARENA_ALLOC(arena, (5*nr+1)*sizeof *value); int8_t *cls = ARENA_ALLOC(arena, nr+1);   /* a row: levels, far, step, seam, odds */
    ala_given.ends = malloc(2*(nr+1)*sizeof *ala_given.ends); ala_given.odds = malloc((nr+1)*sizeof *ala_given.odds); bad = !ala_given.ends || !ala_given.odds;
    if (!bad) {
        ala_given.n = nr; for (size_t k = 0; k < nr; k++) { ala_given.ends[2*k] = run->rels[k].a; ala_given.ends[2*k+1] = run->rels[k].b; ala_given.odds[k] = NAN; cls[k] = (int8_t)ala_class(run, run->rels+k, mask); }
        bad = ala_climb_mesh(arena, run, mask, workers, &M) != 0;
    }
    long cubes = bad ? -1 : ala_climb_directions(arena, &M, scan, workers); bad |= cubes < 0; ZarrU8_close(scan); free(scan);
    if (!bad) {
#pragma omp parallel num_threads(workers) reduction(|:bad)
        {
            Arena_T scratch = Arena_new();
#pragma omp for schedule(dynamic,32)
            for (i = 0; i < n; i++) {
                const AsmRelation *r = run->rels+i; double *v = value+5*(size_t)i; if (cls[i] < 1) continue;
                Arena_Mark mark = Arena_save(scratch); size_t k = (size_t)i;
                bad |= ala_climb_join(scratch, &M, run, (size_t)r->a, (size_t)r->b, v, v+1) != 0;
                v[2] = k < ala_steps.n && ala_steps.ends[2*k] == r->a && ala_steps.ends[2*k+1] == r->b ? (double)ala_steps.step[k] : NAN;
                v[3] = ala_climb_seam_odds(run, r, cls[i]); v[4] = ala_climb_odds(v[3], v[0], v[1], v[2]); ala_given.odds[i] = (float)v[4];
                Arena_restore(scratch, mark);
            }
            Arena_dispose(&scratch);
        }
        total->charts = M.charts; total->nodes = M.first[M.charts]; total->cubes = (size_t)cubes;
        for (size_t k = 0; k < nr; k++) if (cls[k] >= 1) { ala_given.rows++; ala_given.known++; ala_given.against += ala_given.odds[k] < 0; total->measured += isfinite(value[5*k]) != 0; }
        total->joins = ala_given.known; total->against = ala_given.against;
        free(ala_climbs.two); ala_climbs.n = 0; ala_climbs.two = malloc(2*(nr+1)*sizeof *ala_climbs.two); bad = !ala_climbs.two;   /* for the box's own prices (SELF) */
        if (!bad) { ala_climbs.n = nr; for (size_t k = 0; k < nr; k++) for (int c = 0; c < 2; c++) ala_climbs.two[2*k+(size_t)c] = cls[k] >= 1 ? (float)value[5*k+(size_t)c] : NAN; }
    }
    if (!bad && dir) {
        char path[2048]; snprintf(path, sizeof path, "%s/layer_climb.csv", dir); FILE *fp = fopen(path, "wb"); bad = !fp;
        if (fp) {
            bad |= fputs("relation,a,b,class,levels,far_climb,own_step,seam_table,odds\n", fp) < 0;
            for (size_t k = 0; k < nr; k++) if (cls[k] >= 1) {
                const double *v = value+5*k; bad |= fprintf(fp, "%zu,%d,%d,%d", k, (int)run->rels[k].a, (int)run->rels[k].b, (int)cls[k]) < 0;
                for (int c = 0; c < 5; c++) bad |= (isfinite(v[c]) ? fprintf(fp, ",%.4f", v[c]) : fputs(",", fp)) < 0;
                bad |= fputs("\n", fp) < 0;
            }
            bad |= fclose(fp) != 0;
        }
    }
    Arena_dispose(&arena); if (bad) ala_given_drop();
    total->seconds = ves_clock_sec()-clock; return bad ? -1 : 0;
}
