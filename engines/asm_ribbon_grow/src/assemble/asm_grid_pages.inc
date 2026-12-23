/* asm_grid_pages.inc -- (v10, 2026-10-23) a growth grid's node arrays in PAGES, the memory of the sheet on it, not of its
 * box.
 *
 * The user (2026-10-23, on the PHerc0358 32^3 grow-join): "so hierarchical something, then? are we just too dense
 * still?" -- "Do it."  Measured on the worker 21^3 v9t2m run: a piece's or joined group's grid is its layout box and the
 * growth's margin, 8.9e9 nodes in round 1 for 7.4e8 of sheet (8%), 8.8e9 in round 2 for 1.0e9 (12%; 18% on the grids
 * past 50 M nodes).  Every per-node array of the growth and the fill (asm_piece_grow.inc, alf_piece) was W x H.  Leaving
 * the untouched pages to the system cannot help: the worker's pages are 64 KB, a giant group's every row is touched.
 *
 * A grid (AgGeo) keeps its nodes' ROW-MAJOR index with a power-of-two row stride Ws >= W (node = j Ws + i; i < W), so a
 * node's coordinates are a mask and a shift and every order the computation reads -- scans in node order, BFS from them,
 * the band's order, the stencils' first-node rule -- is the dense grid's.  Each node array (AgLayer) is a table of PAGES
 * of S = min(1024, Ws) consecutive nodes (one row's run: pages never straddle rows), a page either of its own or one of
 * the layer's shared IMPLICIT pages (all its nodes one value: state's EMPTY or OUTSIDE, owner's -1, a flag's 0 ...).
 * Reads never branch (an implicit page is a real, read-only page); a write to an implicit page gives the page its own
 * copy first.  Scans in node order visit only the pages that can matter, in order; the floods cross an implicit page as
 * one block (ag_flood_*); the closing (ag_closing) works on the rows' and columns' runs near the sheet.  A flat view
 * (ag_geo_flat / ag_layer_flat) wraps a plain W x H array as one page for the code that still shares these helpers.
 * Nothing allocates a page inside a parallel region: the callers make the pages a parallel phase writes first. */

#define AG_PAGE_SHIFT 10                       /* 1024 nodes a page (a row's run when Ws >= 1024) */

#ifndef _WIN32
#include <sys/mman.h>
#endif

/* the pages' memory straight from the system, so a piece's pages go back to it with the piece (malloc kept a freed
 * multi-GB block in its thread's arena to the phase's end: v9t2m's 174 GiB of cache slots) */
static void *ag_sys_alloc(size_t n)
{
#ifdef _WIN32
    return VirtualAlloc(NULL, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
#endif
}

static void ag_sys_free(void *p, size_t n)
{
    if (!p) return;
#ifdef _WIN32
    (void)n; VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, n);
#endif
}

typedef struct AgGeo {
    size_t W, H, Ws, N;                        /* N = Ws * H: the logical node range */
    int sh;                                    /* log2(Ws); -1 for a flat view (Ws = W, coordinates by division) */
    int psh; size_t S, npages, ppr;            /* the pages: 2^psh = S nodes, npages of them, ppr a row (flat view: 1, 0) */
} AgGeo;

typedef struct AgLayer {
    uint8_t **pg; size_t npages;               /* a page of its own or a shared implicit page */
    uint8_t *imp[2];                           /* the implicit pages (imp[1] NULL when the layer has one) */
    size_t esz, pbytes; int psh; size_t pmask; /* bytes a node, a page; the page of node k: k >> psh, its slot k & pmask */
    uint8_t **chunk; size_t *chunk_bytes, n_chunk, cap_chunk, left, next_pages; uint8_t *at;   /* the own pages' memory */
    uint8_t **spare; size_t n_spare, cap_spare;   /* own pages given back (ag_layer_clear), for the next ones */
    size_t own;                                /* pages of its own */
    int bad;                                   /* a page could not be made: the writes went to `sink` */
    uint8_t *sink;
    uint8_t *flat_pg[1];                       /* a flat view's one page */
} AgLayer;

static int ag_log2(size_t v) { int s = 0; while (((size_t)1 << s) < v) s++; return s; }

/* a paged grid for W x H nodes */
static void ag_geo_init(AgGeo *g, size_t W, size_t H)
{
    memset(g, 0, sizeof *g);
    g->W = W; g->H = H;
    g->sh = ag_log2(W ? W : 1); g->Ws = (size_t)1 << g->sh;
    g->psh = g->sh < AG_PAGE_SHIFT ? g->sh : AG_PAGE_SHIFT; g->S = (size_t)1 << g->psh;
    g->N = g->Ws*H; g->ppr = g->Ws/g->S; g->npages = g->ppr*H;
}

/* a flat view of a plain W x H array (stride W): one page */
static void ag_geo_flat(AgGeo *g, size_t W, size_t H)
{
    memset(g, 0, sizeof *g);
    g->W = W; g->H = H; g->Ws = W; g->N = W*H; g->sh = -1; g->psh = 62; g->S = W*H; g->npages = 1; g->ppr = 0;
}

static inline size_t ag_ci(const AgGeo *g, size_t k) { return g->sh >= 0 ? (k & (g->Ws-1)) : k%g->Ws; }
static inline size_t ag_cj(const AgGeo *g, size_t k) { return g->sh >= 0 ? (k >> g->sh) : k/g->Ws; }
static inline size_t ag_at(const AgGeo *g, size_t i, size_t j) { return j*g->Ws+i; }

/* the 4-neighbours of node x (up to 4), in apg_nb4's order */
static int ag_nb4(const AgGeo *g, size_t x, size_t nb[4])
{
    size_t i = ag_ci(g, x), j = ag_cj(g, x); int m = 0;
    if (i > 0) nb[m++] = x-1;
    if (i+1 < g->W) nb[m++] = x+1;
    if (j > 0) nb[m++] = x-g->Ws;
    if (j+1 < g->H) nb[m++] = x+g->Ws;
    return m;
}

/* page p's valid nodes: [*k0, *k0 + n), n 0 for a page past the grid's width */
static size_t ag_page_nodes(const AgGeo *g, size_t p, size_t *k0)
{
    if (g->sh < 0) { *k0 = 0; return g->W*g->H; }
    *k0 = p << g->psh;
    size_t i0 = *k0 & (g->Ws-1);
    return i0 >= g->W ? 0 : (g->W-i0 < g->S ? g->W-i0 : g->S);
}

/* a layer of esz bytes a node; imp0 (and imp1, nullable) the implicit node values; every page imp0's.  0 ok */
static int ag_layer_init(AgLayer *L, const AgGeo *g, size_t esz, const void *imp0, const void *imp1)
{
    memset(L, 0, sizeof *L);
    L->esz = esz; L->psh = g->psh; L->pmask = g->sh < 0 ? ~(size_t)0 : g->S-1; L->npages = g->npages;
    L->pbytes = g->S*esz;
    const size_t pgb = (L->npages ? L->npages : 1)*sizeof *L->pg, pb = L->pbytes ? L->pbytes : 1;   /* gjheap2: apg_tc */
    L->pg = apg_tc_get(1, pgb);
    L->sink = apg_tc_get(0, pb);
    if (!L->pg || !L->sink) { apg_tc_put(1, L->pg, pgb); apg_tc_put(0, L->sink, pb); memset(L, 0, sizeof *L); return -1; }
    const void *imp[2] = {imp0, imp1};
    for (int q = 0; q < 2; q++) {
        if (!imp[q]) continue;
        L->imp[q] = apg_tc_get(0, pb);
        if (!L->imp[q]) { apg_tc_put(0, L->imp[0], pb); apg_tc_put(1, L->pg, pgb); apg_tc_put(0, L->sink, pb); memset(L, 0, sizeof *L); return -1; }
        for (size_t t = 0; t < g->S; t++) memcpy(L->imp[q]+t*esz, imp[q], esz);
    }
    for (size_t p = 0; p < L->npages; p++) L->pg[p] = L->imp[0];
    L->next_pages = 16;
    return 0;
}

/* a flat view of array (W x H of esz bytes, not owned): one page of its own */
static void ag_layer_flat(AgLayer *L, const AgGeo *g, void *array, size_t esz)
{
    memset(L, 0, sizeof *L);
    L->esz = esz; L->psh = g->psh; L->pmask = ~(size_t)0; L->npages = 1; L->pbytes = g->W*g->H*esz;
    L->flat_pg[0] = (uint8_t *)array; L->pg = L->flat_pg; L->own = 1;
}

static void ag_layer_free(AgLayer *L)
{
    if (L->pg != L->flat_pg) {
        const size_t pgb = (L->npages ? L->npages : 1)*sizeof *L->pg, pb = L->pbytes ? L->pbytes : 1;   /* gjheap2: apg_tc */
        for (size_t c = 0; c < L->n_chunk; c++) apg_tc_put(1, L->chunk[c], L->chunk_bytes[c]);
        free(L->chunk); free(L->chunk_bytes); free(L->spare); apg_tc_put(1, L->pg, pgb); apg_tc_put(0, L->imp[0], pb);
        apg_tc_put(0, L->imp[1], pb); apg_tc_put(0, L->sink, pb);
    }
    memset(L, 0, sizeof *L);
}

static inline int ag_own(const AgLayer *L, size_t p) { return L->pg[p] != L->imp[0] && L->pg[p] != L->imp[1]; }

/* page p of its own (a copy of its implicit page); on failure the layer is bad and its writes go to the sink */
static void ag_page_make(AgLayer *L, size_t p)
{
    uint8_t *page = NULL;
    if (L->n_spare) page = L->spare[--L->n_spare];
    else {
        if (L->left < L->pbytes) {
            size_t pages = L->next_pages, bytes = pages*L->pbytes;
            if (L->n_chunk == L->cap_chunk) {
                size_t cap = L->cap_chunk ? 2*L->cap_chunk : 16; uint8_t **nc = realloc(L->chunk, cap*sizeof *nc);
                size_t *nb = nc ? realloc(L->chunk_bytes, cap*sizeof *nb) : NULL;
                if (nc) L->chunk = nc;
                if (!nc || !nb) { L->bad = 1; L->pg[p] = L->sink; return; }
                L->chunk_bytes = nb; L->cap_chunk = cap;
            }
            uint8_t *c = apg_tc_get(1, bytes);                /* gjheap2: apg_tc */
            if (!c) { L->bad = 1; L->pg[p] = L->sink; return; }
            L->chunk_bytes[L->n_chunk] = bytes; L->chunk[L->n_chunk++] = c; L->at = c; L->left = bytes;
            if (L->next_pages < 1024) L->next_pages *= 2;
        }
        page = L->at; L->at += L->pbytes; L->left -= L->pbytes;
    }
    memcpy(page, L->pg[p], L->pbytes);
    L->pg[p] = page; L->own++;
}

/* every own page back to the implicit page imp (0 or 1); their memory kept for the next */
static void ag_layer_clear(AgLayer *L, int imp)
{
    if (L->pg == L->flat_pg) return;
    for (size_t p = 0; p < L->npages; p++) {
        if (!ag_own(L, p)) { L->pg[p] = L->imp[imp]; continue; }
        if (L->pg[p] != L->sink) {
            if (L->n_spare == L->cap_spare) {
                size_t cap = L->cap_spare ? 2*L->cap_spare : 256; uint8_t **ns = realloc(L->spare, cap*sizeof *ns);
                if (!ns) L->bad = 1; else { L->spare = ns; L->cap_spare = cap; }
            }
            if (L->n_spare < L->cap_spare) L->spare[L->n_spare++] = L->pg[p];
        }
        L->pg[p] = L->imp[imp];
    }
    L->own = 0;
}

/* every own page's nodes set to imp0's value, kept of its own (a flat view: the whole array) */
static void ag_layer_fill0(AgLayer *L)
{
    if (L->pg == L->flat_pg) {
        if (L->imp[0]) return;
        memset(L->flat_pg[0], 0, L->pbytes); return;
    }
    for (size_t p = 0; p < L->npages; p++) if (ag_own(L, p) && L->pg[p] != L->sink) memcpy(L->pg[p], L->imp[0], L->pbytes);
}

static inline uint8_t *ag_w(AgLayer *L, size_t k)
{
    size_t p = k >> L->psh;
    if (!ag_own(L, p)) ag_page_make(L, p);
    return L->pg[p]+(k & L->pmask)*L->esz;
}

static inline uint8_t ag_u8(const AgLayer *L, size_t k) { return L->pg[k >> L->psh][k & L->pmask]; }
static inline void ag_set_u8(AgLayer *L, size_t k, uint8_t v) { *ag_w(L, k) = v; }
static inline int32_t ag_i32(const AgLayer *L, size_t k) { return ((const int32_t *)L->pg[k >> L->psh])[k & L->pmask]; }
static inline void ag_set_i32(AgLayer *L, size_t k, int32_t v) { *(int32_t *)ag_w(L, k) = v; }
static inline float ag_f32(const AgLayer *L, size_t k) { return ((const float *)L->pg[k >> L->psh])[k & L->pmask]; }
static inline void ag_set_f32(AgLayer *L, size_t k, float v) { *(float *)ag_w(L, k) = v; }
static inline const float *ag_p3(const AgLayer *L, size_t k) { return (const float *)L->pg[k >> L->psh]+3*(k & L->pmask); }
static inline float *ag_p3w(AgLayer *L, size_t k) { return (float *)ag_w(L, k); }

/* the bytes the layer holds (its own pages, the implicit ones, the table) */
static double ag_layer_bytes(const AgLayer *L)
{
    if (L->pg == L->flat_pg) return (double)L->pbytes;
    double b = (double)L->npages*sizeof *L->pg+(L->imp[0] ? (double)L->pbytes : 0)+(L->imp[1] ? (double)L->pbytes : 0);
    for (size_t c = 0; c < L->n_chunk; c++) b += (double)L->chunk_bytes[c];
    return b;
}

/* the page p's 4-neighbour pages (row before and after, rows above and below): 1 when one of them is L's own */
static int ag_near_own(const AgGeo *g, const AgLayer *L, size_t p)
{
    if (g->sh < 0) return 1;
    size_t c = p%g->ppr;
    if (c > 0 && ag_own(L, p-1)) return 1;
    if (c+1 < g->ppr && ag_own(L, p+1)) return 1;
    if (p >= g->ppr && ag_own(L, p-g->ppr)) return 1;
    if (p+g->ppr < g->npages && ag_own(L, p+g->ppr)) return 1;
    return 0;
}

/* ---- the floods: from the grid's border through the nodes a test holds for, an implicit page as one block -------- */

/* The OUTSIDE flood of alf_piece: state 0 nodes not in bay (nullable) reached from the border, 4-connected, become 2.  A
 * page whose state and bay are both implicit (EMPTY, 0) is all such nodes: reached, it takes state's OUTSIDE implicit page
 * (imp[1]) whole.  The reached set is the dense flood's (the order never mattered).  0 ok, -1 out of memory. */
static int ag_flood_outside(const AgGeo *g, AgLayer *state, const AgLayer *bay)
{
    ApgFifo nq, pq; memset(&nq, 0, sizeof nq); memset(&pq, 0, sizeof pq); int bad = 0;
    const size_t W = g->W, H = g->H;
#define AGF_BLOCK(p) (g->sh >= 0 && state->pg[(p)] == state->imp[0] && (!bay || !ag_own(bay, (p))))
#define AGF_NODE(y) do { size_t y_ = (y), p_ = y_ >> g->psh; \
        if (AGF_BLOCK(p_)) { state->pg[p_] = state->imp[1]; bad |= apg_fifo_push(&pq, p_); } \
        else if (state->pg[p_] != state->imp[1] && !ag_u8(state, y_) && !(bay && ag_u8(bay, y_))) { ag_set_u8(state, y_, 2); bad |= apg_fifo_push(&nq, y_); } \
    } while (0)
    for (size_t i = 0; i < W && H; i++) { AGF_NODE(ag_at(g, i, 0)); AGF_NODE(ag_at(g, i, H-1)); }
    for (size_t j = 0; j < H && W; j++) { AGF_NODE(ag_at(g, 0, j)); AGF_NODE(ag_at(g, W-1, j)); }
    while (!bad && (nq.n || pq.n)) {
        if (nq.n) {
            size_t x = apg_fifo_pop(&nq), nb[4]; int m = ag_nb4(g, x, nb);
            for (int e = 0; e < m; e++) AGF_NODE(nb[e]);
            continue;
        }
        size_t p = apg_fifo_pop(&pq), k0 = 0, n = ag_page_nodes(g, p, &k0);
        if (!n) continue;
        size_t i0 = ag_ci(g, k0), j = ag_cj(g, k0);
        if (i0 > 0) AGF_NODE(k0-1);
        if (i0+n < W) AGF_NODE(k0+n);
        for (int side = 0; side < 2; side++) {             /* the rows above and below: the same columns' page */
            if (side ? j+1 >= H : j == 0) continue;
            size_t q = side ? p+g->ppr : p-g->ppr;
            if (AGF_BLOCK(q)) { state->pg[q] = state->imp[1]; bad |= apg_fifo_push(&pq, q); continue; }
            if (state->pg[q] == state->imp[1]) continue;
            size_t base = side ? k0+g->Ws : k0-g->Ws;
            for (size_t t = 0; t < n; t++) AGF_NODE(base+t);
        }
    }
#undef AGF_NODE
#undef AGF_BLOCK
    apg_fifo_free(&nq); apg_fifo_free(&pq);
    return bad || state->bad ? -1 : 0;
}

/* The REACH flood of alf_fill_growth: nodes not known (apg_known) and not reached, from the border, 4-connected, get reach
 * 1.  A page whose reach and state are both implicit (reach 0; state EMPTY or OUTSIDE, never known) is all such nodes:
 * reached, it takes reach's implicit 1 page (imp[1]) whole.  (2026-11-02) block (u8, implicit 0; nullable): its nodes
 * are not crossed either (the final fill's bridge closing, alf_piece), and a page it owns is never taken whole.  0 ok, -1
 * out of memory. */
static int ag_flood_reach_blocked(const AgGeo *g, const AgLayer *state, const AgLayer *block, AgLayer *reach)
{
    ApgFifo nq, pq; memset(&nq, 0, sizeof nq); memset(&pq, 0, sizeof pq); int bad = 0;
    const size_t W = g->W, H = g->H;
#define AGR_BLOCK(p) (g->sh >= 0 && reach->pg[(p)] == reach->imp[0] && !ag_own(state, (p)) && (!block || !ag_own(block, (p))))
#define AGR_NODE(y) do { size_t y_ = (y), p_ = y_ >> g->psh; \
        if (AGR_BLOCK(p_)) { reach->pg[p_] = reach->imp[1]; bad |= apg_fifo_push(&pq, p_); } \
        else if (reach->pg[p_] != reach->imp[1] && !apg_known(ag_u8(state, y_)) && !ag_u8(reach, y_) && !(block && ag_u8(block, y_))) { ag_set_u8(reach, y_, 1); bad |= apg_fifo_push(&nq, y_); } \
    } while (0)
    for (size_t i = 0; i < W && H; i++) { AGR_NODE(ag_at(g, i, 0)); AGR_NODE(ag_at(g, i, H-1)); }
    for (size_t j = 0; j < H && W; j++) { AGR_NODE(ag_at(g, 0, j)); AGR_NODE(ag_at(g, W-1, j)); }
    while (!bad && (nq.n || pq.n)) {
        if (nq.n) {
            size_t x = apg_fifo_pop(&nq), nb[4]; int m = ag_nb4(g, x, nb);
            for (int e = 0; e < m; e++) AGR_NODE(nb[e]);
            continue;
        }
        size_t p = apg_fifo_pop(&pq), k0 = 0, n = ag_page_nodes(g, p, &k0);
        if (!n) continue;
        size_t i0 = ag_ci(g, k0), j = ag_cj(g, k0);
        if (i0 > 0) AGR_NODE(k0-1);
        if (i0+n < W) AGR_NODE(k0+n);
        for (int side = 0; side < 2; side++) {
            if (side ? j+1 >= H : j == 0) continue;
            size_t q = side ? p+g->ppr : p-g->ppr;
            if (AGR_BLOCK(q)) { reach->pg[q] = reach->imp[1]; bad |= apg_fifo_push(&pq, q); continue; }
            if (reach->pg[q] == reach->imp[1]) continue;
            size_t base = side ? k0+g->Ws : k0-g->Ws;
            for (size_t t = 0; t < n; t++) AGR_NODE(base+t);
        }
    }
#undef AGR_NODE
#undef AGR_BLOCK
    apg_fifo_free(&nq); apg_fifo_free(&pq);
    return bad || reach->bad ? -1 : 0;
}

static int ag_flood_reach(const AgGeo *g, const AgLayer *state, AgLayer *reach)
{
    return ag_flood_reach_blocked(g, state, NULL, reach);
}

/* ---- the closing ------------------------------------------------------------------------------------------------- */

/* ---- the closing ------------------------------------------------------------------------------------------------- */

/* The lower envelope of the parabolas (y - c[q])^2 + f[q] (centres ascending), apg_edt_1d's sweep on the given centres:
 * built once (ag_env_build: v, z scratch of n, n + 1), then read at ascending integers (ag_env_at, its cursor *k only
 * moving on). */
static void ag_env_build(const double *c, const double *f, size_t n, size_t *v, double *z)
{
    size_t k = 0;
    v[0] = 0; z[0] = -INFINITY; z[1] = INFINITY;
    for (size_t q = 1; q < n; q++) {
        double s = ((f[q]+c[q]*c[q])-(f[v[k]]+c[v[k]]*c[v[k]]))/(2.0*(c[q]-c[v[k]]));
        while (s <= z[k]) {
            k--;
            s = ((f[q]+c[q]*c[q])-(f[v[k]]+c[v[k]]*c[v[k]]))/(2.0*(c[q]-c[v[k]]));
        }
        k++; v[k] = q; z[k] = s; z[k+1] = INFINITY;
    }
}

static double ag_env_at(const double *c, const double *f, const size_t *v, const double *z, size_t *k, long y)
{
    while (z[*k+1] < (double)y) (*k)++;
    double dy = (double)y-c[v[*k]];
    return dy*dy+f[v[*k]];
}

typedef struct AgScratch { double *c, *f, *z; size_t *v; size_t cap; } AgScratch;

static int ag_scratch_need(AgScratch *s, size_t n)
{
    if (n <= s->cap) return 0;
    size_t cap = s->cap ? s->cap : 1024; while (cap < n) cap *= 2;
    double *c = apg_tc_realloc(s->c, s->cap*sizeof *c, cap*sizeof *c); if (!c) return -1; s->c = c;   /* gjheap2: apg_tc */
    double *f = apg_tc_realloc(s->f, s->cap*sizeof *f, cap*sizeof *f); if (!f) return -1; s->f = f;
    double *z = apg_tc_realloc(s->z, (s->cap+1)*sizeof *z, (cap+1)*sizeof *z); if (!z) return -1; s->z = z;
    size_t *v = apg_tc_realloc(s->v, s->cap*sizeof *v, cap*sizeof *v); if (!v) return -1; s->v = v;
    s->cap = cap;
    return 0;
}

static void ag_scratch_free(AgScratch *s)
{
    apg_tc_put(0, s->c, s->cap*sizeof *s->c); apg_tc_put(0, s->f, s->cap*sizeof *s->f);   /* gjheap2: apg_tc */
    apg_tc_put(0, s->z, (s->cap+1)*sizeof *s->z); apg_tc_put(0, s->v, s->cap*sizeof *s->v);
    memset(s, 0, sizeof *s);
}

static int ag_row_has_own(const AgGeo *g, const AgLayer *L, size_t j)
{
    for (size_t c = 0; c < g->ppr; c++) if (ag_own(L, j*g->ppr+c)) return 1;
    return 0;
}

/* the erosion's row offsets over the run [a, end) of dilated nodes: the squared distance to the nearer of its ends' nodes
 * (a - 1 when a > 0, end when end < W), clamped past r^2 */
static void ag_run_ends(const AgGeo *g, AgLayer *g2, size_t j, long a, long end, double r2, float capf)
{
    for (long x = a; x < end; x++) {
        double best = INFINITY;
        if (a > 0) { double d = (double)(x-(a-1)); best = d*d; }
        if (end < (long)g->W) { double d = (double)(end-x); best = fmin(best, d*d); }
        ag_set_f32(g2, ag_at(g, (size_t)x, j), best <= r2 ? (float)best : capf);
    }
}

/* (v10) allowed = closing_r(the known nodes of state) for r > 0 (r^2 under APG_EDT_CAP), each comparison with r^2 decided
 * as apg_allowed's dense transforms decide it.  Only squared distances up to r^2 matter (apg_edt's clamp), and those come
 * from the sheet's neighbourhood:
 *   1. the dilation's rows: along each row with known nodes, the squared distance to the nearest one, at the positions
 *      within r of one (the rest past r^2: the dense pass's offset there is past it too);
 *   2. its columns, strip by strip (a page's columns): each column's points of step 1, their envelope at the rows within
 *      r of one -- the dilation d1 where at most r^2;
 *   3. the erosion's rows: inside each row's runs of dilated nodes, the squared distance to the run's ends (the nodes just
 *      outside, set); a run filling its whole row is past r^2 (the dense transform's big);
 *   4. its columns: each column's runs of dilated nodes, the envelope over the run and its two bounding nodes outside the
 *      dilation (offset 0: every node farther out lies farther than they do) -- allowed where past r^2 and off the grid's
 *      two outermost rings.
 * allowed (u8, implicit 0) is cleared first; its own pages are the closing's.  A paged grid only.  0 ok, -1 out of memory. */
static int ag_closing(const AgGeo *g, const AgLayer *state, double r, AgLayer *allowed)
{
    const size_t W = g->W, H = g->H; const double r2 = r*r; const long R = (long)floor(r);
    const float capf = (float)(floor(r2)+1), zero = 0;
    int rc = -1; size_t *col_n = NULL, *col_at = NULL; double *pts = NULL; size_t cap_pts = 0;
    uint8_t *inrun = NULL; long *rstart = NULL; size_t open = 0;
    AgLayer g1, d1, g2; memset(&g1, 0, sizeof g1); memset(&d1, 0, sizeof d1); memset(&g2, 0, sizeof g2);
    AgScratch sc; memset(&sc, 0, sizeof sc);
    ApgNodes known; memset(&known, 0, sizeof known);
    assert(g->sh >= 0 && r > 0 && r2 <= APG_EDT_CAP);
    ag_layer_clear(allowed, 0);
    if (!W || !H) return 0;
    if (ag_layer_init(&g1, g, sizeof(float), &capf, NULL) || ag_layer_init(&d1, g, sizeof(float), &capf, NULL) ||
        ag_layer_init(&g2, g, sizeof(float), &zero, NULL)) goto done;
    col_n = malloc(g->S*sizeof *col_n); col_at = malloc((g->S+1)*sizeof *col_at);
    inrun = malloc(g->S); rstart = malloc(g->S*sizeof *rstart);
    if (!col_n || !col_at || !inrun || !rstart) goto done;
    /* 1. the dilation's rows */
    for (size_t j = 0; j < H; j++) {
        known.n = 0;
        for (size_t c = 0; c < g->ppr; c++) {
            size_t p = j*g->ppr+c, k0 = 0, n = ag_page_nodes(g, p, &k0);
            if (!n || !ag_own(state, p)) continue;
            for (size_t t = 0; t < n; t++) if (apg_known(ag_u8(state, k0+t)) && apg_nodes_push(&known, ag_ci(g, k0+t))) goto done;
        }
        if (!known.n) continue;
        long next = 0; size_t a = 0;                     /* known.v[a]: the first known node at or after the position */
        for (size_t q = 0; q < known.n; q++) {
            long cq = (long)known.v[q], lo = cq-R > next ? cq-R : next, hi = cq+R < (long)W-1 ? cq+R : (long)W-1;
            for (long i = lo; i <= hi; i++) {
                while (a < known.n && (long)known.v[a] < i) a++;
                double best = INFINITY;
                if (a < known.n) { double d = (double)((long)known.v[a]-i); best = d*d; }
                if (a > 0) { double d = (double)(i-(long)known.v[a-1]); best = fmin(best, d*d); }
                if (best <= r2) ag_set_f32(&g1, ag_at(g, (size_t)i, j), (float)best);
            }
            if (hi+1 > next) next = hi+1;
        }
    }
    /* 2. the dilation's columns */
    for (size_t c = 0; c < g->ppr; c++) {
        size_t i0 = c*g->S; if (i0 >= W) break;
        size_t nc = W-i0 < g->S ? W-i0 : g->S, total = 0;
        memset(col_n, 0, nc*sizeof *col_n);
        for (size_t j = 0; j < H; j++) {
            if (!ag_own(&g1, j*g->ppr+c)) continue;
            for (size_t t = 0; t < nc; t++) if (ag_f32(&g1, ag_at(g, i0+t, j)) <= r2) { col_n[t]++; total++; }
        }
        if (!total) continue;
        if (2*total > cap_pts) {                         /* (gjheap2) powers of two: the sizes come back to apg_tc */
            size_t cap = 4096; while (cap < 2*total) cap *= 2;
            double *np = apg_tc_realloc(pts, cap_pts*sizeof *pts, cap*sizeof *np); if (!np) goto done; pts = np; cap_pts = cap;
        }
        col_at[0] = 0; for (size_t t = 0; t < nc; t++) col_at[t+1] = col_at[t]+col_n[t];
        memset(col_n, 0, nc*sizeof *col_n);
        for (size_t j = 0; j < H; j++) {
            if (!ag_own(&g1, j*g->ppr+c)) continue;
            for (size_t t = 0; t < nc; t++) {
                float v = ag_f32(&g1, ag_at(g, i0+t, j)); if (!(v <= r2)) continue;
                size_t at = col_at[t]+col_n[t]++; pts[2*at] = (double)j; pts[2*at+1] = (double)v;
            }
        }
        for (size_t t = 0; t < nc; t++) {
            size_t n = col_at[t+1]-col_at[t]; if (!n) continue;
            const double *pt = pts+2*col_at[t];
            if (ag_scratch_need(&sc, n)) goto done;
            for (size_t q = 0; q < n; q++) { sc.c[q] = pt[2*q]; sc.f[q] = pt[2*q+1]; }
            ag_env_build(sc.c, sc.f, n, sc.v, sc.z);
            long next = 0; size_t k = 0;
            for (size_t q = 0; q < n; q++) {
                long cq = (long)sc.c[q], lo = cq-R > next ? cq-R : next, hi = cq+R < (long)H-1 ? cq+R : (long)H-1;
                for (long y = lo; y <= hi; y++) {
                    double d = ag_env_at(sc.c, sc.f, sc.v, sc.z, &k, y);
                    if (d <= r2) ag_set_f32(&d1, ag_at(g, i0+t, (size_t)y), (float)d);
                }
                if (hi+1 > next) next = hi+1;
            }
        }
    }
    ag_layer_free(&g1);
    /* 3. the erosion's rows */
    for (size_t j = 0; j < H; j++) {
        if (!ag_row_has_own(g, &d1, j)) continue;
        long a = -1;
        for (size_t c = 0; c < g->ppr; c++) {
            size_t p = j*g->ppr+c, k0 = 0, n = ag_page_nodes(g, p, &k0);
            if (!n) break;
            if (!ag_own(&d1, p)) {                       /* no dilated node here: a run open ends before the page */
                if (a >= 0) { ag_run_ends(g, &g2, j, a, (long)(c*g->S), r2, capf); a = -1; }
                continue;
            }
            for (size_t t = 0; t < n; t++) {
                long i = (long)(c*g->S+t);
                if (ag_f32(&d1, k0+t) <= r2) { if (a < 0) a = i; continue; }
                if (a >= 0) { ag_run_ends(g, &g2, j, a, i, r2, capf); a = -1; }
            }
        }
        if (a >= 0) ag_run_ends(g, &g2, j, a, (long)W, r2, capf);
    }
    /* 4. the erosion's columns */
    for (size_t c = 0; c < g->ppr; c++) {
        size_t i0 = c*g->S; if (i0 >= W) break;
        size_t nc = W-i0 < g->S ? W-i0 : g->S;
        memset(inrun, 0, nc); open = 0;
        size_t j = 0;
        while (j <= H) {
            int own = j < H && ag_own(&d1, j*g->ppr+c);
            if (!own && !open) {                         /* no run open: on to the next row with a page of its own */
                if (j == H) break;
                size_t j2 = j+1; while (j2 < H && !ag_own(&d1, j2*g->ppr+c)) j2++;
                j = j2; continue;
            }
            for (size_t t = 0; t < nc; t++) {
                int member = own && ag_f32(&d1, ag_at(g, i0+t, j)) <= r2;
                if (member) { if (!inrun[t]) { inrun[t] = 1; rstart[t] = (long)j; open++; } continue; }
                if (!inrun[t]) continue;
                inrun[t] = 0; open--;
                long a = rstart[t], b = (long)j-1; size_t n = 0, i = i0+t;
                if (ag_scratch_need(&sc, (size_t)(b-a+3))) goto done;
                if (a > 0) { sc.c[n] = (double)(a-1); sc.f[n] = 0; n++; }
                for (long y = a; y <= b; y++) { sc.c[n] = (double)y; sc.f[n] = (double)ag_f32(&g2, ag_at(g, i, (size_t)y)); n++; }
                if (b+1 < (long)H) { sc.c[n] = (double)(b+1); sc.f[n] = 0; n++; }
                ag_env_build(sc.c, sc.f, n, sc.v, sc.z);
                size_t k = 0;
                for (long y = a; y <= b; y++) {
                    double d = ag_env_at(sc.c, sc.f, sc.v, sc.z, &k, y);
                    if (d > r2 && i >= 2 && y >= 2 && i+2 < W && (size_t)y+2 < H) ag_set_u8(allowed, ag_at(g, i, (size_t)y), 1);
                }
            }
            j++;
        }
    }
    rc = d1.bad || g2.bad || allowed->bad ? -1 : 0;
done:
    ag_layer_free(&g1); ag_layer_free(&d1); ag_layer_free(&g2); ag_scratch_free(&sc); apg_nodes_free(&known);
    free(col_n); free(col_at); apg_tc_put(0, pts, cap_pts*sizeof *pts); free(inrun); free(rstart);   /* gjheap2: pts apg_tc's */
    return rc;
}

/* the closing's allowed of a level, or the whole grid off its two outermost rings (whole: r <= 0, no layer read) */
static inline int ag_allowed_at(const AgGeo *g, const AgLayer *allowed, int whole, size_t k)
{
    if (!whole) return ag_u8(allowed, k);
    size_t i = ag_ci(g, k), j = ag_cj(g, k);
    return i >= 2 && j >= 2 && i+2 < g->W && j+2 < g->H;
}

/* ---- (v10) the paged grid's selftest: every paged pass against its dense twin, node for node ---------------------------- */

static uint64_t ag_test_rand(uint64_t *s) { *s = *s*6364136223846793005ull+1442695040888963407ull; return *s >> 33; }

/* a random sheet on a W x H grid: discs (some with holes), stripes and noise, sparse enough that whole pages stay empty */
static void ag_test_sheet(uint8_t *known, size_t W, size_t H, uint64_t *seed, int kind)
{
    memset(known, 0, W*H);
    int discs = kind == 0 ? 3 : 7;
    for (int d = 0; d < discs; d++) {
        double ci = (double)(ag_test_rand(seed)%W), cj = (double)(ag_test_rand(seed)%H), r = 4+(double)(ag_test_rand(seed)%60);
        double hole = (ag_test_rand(seed)%3 == 0) ? r*0.4 : -1;
        for (size_t j = 0; j < H; j++) for (size_t i = 0; i < W; i++) {
            double dd = hypot((double)i-ci, (double)j-cj);
            if (dd <= r && dd > hole) known[j*W+i] = 1;
        }
    }
    if (kind) {
        size_t row = ag_test_rand(seed)%H, col = ag_test_rand(seed)%W;
        for (size_t i = W/5; i < W-W/7; i++) known[row*W+i] = 1;           /* a long thin row: a filament */
        for (size_t j = 0; j < H; j += 2) known[j*W+col] = 1;              /* a dotted column */
        for (int k = 0; k < 40; k++) known[(ag_test_rand(seed)%H)*W+ag_test_rand(seed)%W] = 1;   /* noise */
    }
}

static int ag_selftest_closing(void)
{
    static const size_t dims[][2] = {{37, 23}, {300, 140}, {2100, 70}, {1100, 260}, {5, 5}, {1, 9}};
    static const double radii[] = {3, 8, 16, 48, 128};
    int fails = 0; uint64_t seed = 0x9e3779b97f4a7c15ull; size_t cases = 0, own = 0, pages = 0;
    for (size_t di = 0; di < sizeof dims/sizeof dims[0]; di++) for (int kind = 0; kind < 2; kind++) {
        size_t W = dims[di][0], H = dims[di][1], N = W*H;
        uint8_t *known = malloc(N), *dense = malloc(N);
        if (!known || !dense) { free(known); free(dense); return fails+1; }
        ag_test_sheet(known, W, H, &seed, kind);
        AgGeo g; ag_geo_init(&g, W, H); AgLayer st, al;
        const uint8_t e0 = 0, o2 = 2;
        if (ag_layer_init(&st, &g, 1, &e0, &o2) || ag_layer_init(&al, &g, 1, &e0, NULL)) { free(known); free(dense); return fails+1; }
        for (size_t j = 0; j < H; j++) for (size_t i = 0; i < W; i++) if (known[j*W+i]) ag_set_u8(&st, ag_at(&g, i, j), 1);
        for (size_t q = 0; q < sizeof radii/sizeof radii[0]; q++) {
            Arena_T a = Arena_new();
            apg_allowed(a, known, W, H, radii[q], dense);
            Arena_dispose(&a);
            if (ag_closing(&g, &st, radii[q], &al)) { fails++; continue; }
            size_t diff = 0;
            for (size_t j = 0; j < H; j++) for (size_t i = 0; i < W; i++) diff += dense[j*W+i] != ag_u8(&al, ag_at(&g, i, j));
            if (diff) { fprintf(stderr, "  paged closing %zux%zu kind %d r %g: %zu nodes differ from the dense closing\n", W, H, kind, radii[q], diff); fails++; }
            cases++; own += al.own; pages += g.npages;
        }
        ag_layer_free(&st); ag_layer_free(&al); free(known); free(dense);
    }
    fprintf(stderr, "  paged closing: %zu cases (6 grids, 2 sheets, r 3..128) equal to the dense closing node for node, %zu of %zu pages "
                    "their own: %s\n", cases, own, pages, fails ? "FAIL" : "ok");
    return fails;
}

/* the dense outside flood and hole search of alf_piece (v9x), for the test */
static void ag_test_dense_holes(uint8_t *state, const uint8_t *bay, size_t W, size_t H, size_t *holes, size_t *n_holes_nodes)
{
    size_t N = W*H, *q = malloc((N ? N : 1)*sizeof *q), head = 0, tail = 0;
    AgGeo fg; ag_geo_flat(&fg, W, H);                    /* the plain grid's neighbours (apg_nb4's) */
    for (size_t i = 0; i < W; i++) for (int e = 0; e < 2; e++) { size_t k = (e ? H-1 : 0)*W+i; if (!state[k] && !(bay && bay[k])) { state[k] = 2; q[tail++] = k; } }
    for (size_t j = 0; j < H; j++) for (int e = 0; e < 2; e++) { size_t k = j*W+(e ? W-1 : 0); if (!state[k] && !(bay && bay[k])) { state[k] = 2; q[tail++] = k; } }
    while (head < tail) {
        size_t k = q[head++], nb[4]; int m = ag_nb4(&fg, k, nb);
        for (int e = 0; e < m; e++) if (!state[nb[e]] && !(bay && bay[nb[e]])) { state[nb[e]] = 2; q[tail++] = nb[e]; }
    }
    size_t n = 0;
    for (size_t seed = 0; seed < N; seed++) {
        if (state[seed]) continue;
        head = tail = 0; state[seed] = 3; q[tail++] = seed;
        while (head < tail) {
            size_t k = q[head++], nb[4]; int m = ag_nb4(&fg, k, nb);
            for (int e = 0; e < m; e++) if (!state[nb[e]]) { state[nb[e]] = 3; q[tail++] = nb[e]; }
        }
        for (size_t t = 0; t < tail; t++) holes[n++] = q[t];
    }
    *n_holes_nodes = n; free(q);
}

static int ag_selftest_floods(void)
{
    static const size_t dims[][2] = {{41, 29}, {2500, 40}, {1300, 300}, {3, 3}};
    int fails = 0; uint64_t seed = 0x51ed2701b0f3c1e5ull; size_t cases = 0, blocks = 0;
    for (size_t di = 0; di < sizeof dims/sizeof dims[0]; di++) for (int kind = 0; kind < 2; kind++) for (int with_bay = 0; with_bay < 2; with_bay++) {
        size_t W = dims[di][0], H = dims[di][1], N = W*H;
        uint8_t *known = malloc(N), *dstate = malloc(N), *dbay = with_bay ? calloc(N, 1) : NULL;
        size_t *dh = malloc((N ? N : 1)*sizeof *dh), ndh = 0;
        if (!known || !dstate || !dh || (with_bay && !dbay)) { free(known); free(dstate); free(dbay); free(dh); return fails+1; }
        ag_test_sheet(known, W, H, &seed, kind);
        if (W > 2200 && H > 30) {                          /* a ring enclosing whole empty pages (columns 1024..2047) */
            for (size_t i = 1000; i <= 2100; i++) { known[10*W+i] = 1; known[25*W+i] = 1; }
            for (size_t j = 10; j <= 25; j++) { known[j*W+1000] = 1; known[j*W+2100] = 1; }
            for (size_t j = 11; j < 25; j++) for (size_t i = 1001; i < 2100; i++) known[j*W+i] = 0;
        }
        memcpy(dstate, known, N);
        AgGeo g; ag_geo_init(&g, W, H); AgLayer st, bl;
        const uint8_t e0 = 0, o2 = 2;
        if (ag_layer_init(&st, &g, 1, &e0, &o2) || ag_layer_init(&bl, &g, 1, &e0, NULL)) { fails++; break; }
        for (size_t j = 0; j < H; j++) for (size_t i = 0; i < W; i++) if (known[j*W+i]) ag_set_u8(&st, ag_at(&g, i, j), 1);
        if (with_bay) {                                     /* the bay: the dense closing's empty nodes, both ways */
            Arena_T a = Arena_new(); apg_allowed(a, known, W, H, 6, dbay); Arena_dispose(&a);
            for (size_t k = 0; k < N; k++) dbay[k] = (uint8_t)(dbay[k] && !known[k]);
            for (size_t j = 0; j < H; j++) for (size_t i = 0; i < W; i++) if (dbay[j*W+i]) ag_set_u8(&bl, ag_at(&g, i, j), 1);
        }
        ag_test_dense_holes(dstate, dbay, W, H, dh, &ndh);
        if (ag_flood_outside(&g, &st, with_bay ? &bl : NULL)) { fails++; goto next; }
        for (size_t p = 0; p < g.npages; p++) blocks += st.pg[p] == st.imp[1];
        /* the hole search as alf_piece runs it, node order kept */
        {
            ApgNodes hq; memset(&hq, 0, sizeof hq); size_t at = 0, diff = 0;
            for (size_t p = 0; p < g.npages; p++) {
                size_t k0 = 0, np = ag_page_nodes(&g, p, &k0);
                if (st.pg[p] == st.imp[1]) continue;
                for (size_t t = 0; t < np; t++) {
                    if (ag_u8(&st, k0+t)) continue;
                    size_t head = hq.n; ag_set_u8(&st, k0+t, 3); apg_nodes_push(&hq, k0+t);
                    while (head < hq.n) {
                        size_t x = hq.v[head++], nb[4]; int m = ag_nb4(&g, x, nb);
                        for (int e = 0; e < m; e++) if (!ag_u8(&st, nb[e])) { ag_set_u8(&st, nb[e], 3); apg_nodes_push(&hq, nb[e]); }
                    }
                }
            }
            if (hq.n != ndh) diff++;
            for (at = 0; at < hq.n && at < ndh; at++) diff += ag_ci(&g, hq.v[at])+W*ag_cj(&g, hq.v[at]) != dh[at];
            for (size_t j = 0; j < H; j++) for (size_t i = 0; i < W; i++) diff += ag_u8(&st, ag_at(&g, i, j)) != dstate[j*W+i];
            if (diff) { fprintf(stderr, "  paged outside flood %zux%zu kind %d bay %d: %zu differences (hole nodes %zu vs %zu)\n", W, H, kind, with_bay, diff, hq.n, ndh); fails++; }
            apg_nodes_free(&hq);
        }
        /* the reach flood of the fill after the growth: a few known nodes more */
        {
            uint8_t *dreach = calloc(N, 1); if (!dreach) { fails++; goto next; }
            const uint8_t z0 = 0, one = 1; AgLayer rl;
            if (ag_layer_init(&rl, &g, 1, &z0, &one)) { free(dreach); fails++; goto next; }
            size_t *q = malloc((N ? N : 1)*sizeof *q), head = 0, tail = 0; AgGeo fg; ag_geo_flat(&fg, W, H);
            for (size_t i = 0; i < W; i++) for (int e = 0; e < 2; e++) { size_t k = (e ? H-1 : 0)*W+i; if (!apg_known(dstate[k]) && !dreach[k]) { dreach[k] = 1; q[tail++] = k; } }
            for (size_t j = 0; j < H; j++) for (int e = 0; e < 2; e++) { size_t k = j*W+(e ? W-1 : 0); if (!apg_known(dstate[k]) && !dreach[k]) { dreach[k] = 1; q[tail++] = k; } }
            while (head < tail) {
                size_t k = q[head++], nb[4]; int m = ag_nb4(&fg, k, nb);
                for (int e = 0; e < m; e++) if (!apg_known(dstate[nb[e]]) && !dreach[nb[e]]) { dreach[nb[e]] = 1; q[tail++] = nb[e]; }
            }
            free(q);
            size_t diff = 0;
            if (ag_flood_reach(&g, &st, &rl)) diff++;
            for (size_t j = 0; j < H; j++) for (size_t i = 0; i < W; i++) diff += ag_u8(&rl, ag_at(&g, i, j)) != dreach[j*W+i];
            if (diff) { fprintf(stderr, "  paged reach flood %zux%zu kind %d bay %d: %zu differences\n", W, H, kind, with_bay, diff); fails++; }
            ag_layer_free(&rl); free(dreach);
        }
        cases++;
next:
        ag_layer_free(&st); ag_layer_free(&bl); free(known); free(dstate); free(dbay); free(dh);
    }
    fprintf(stderr, "  paged floods: %zu cases (outside flood, hole search in node order, reach flood) equal to the dense ones, %zu pages "
                    "crossed as blocks: %s\n", cases, blocks, fails ? "FAIL" : "ok");
    return fails;
}

static int ag_selftest(void)
{
    return ag_selftest_closing()+ag_selftest_floods();
}
