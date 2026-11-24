/* tifxyz_bridge.c -- the crack bridge of record (GrowPatch's standard); see tifxyz_bridge.h. */
#include "tifxyz_bridge.h"
#include "sparse_solve.h"
#include "../common/union_find.h"

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define CELL_CANDIDATE ((uint8_t)4)   /* a cell to bridge, while its component is found and solved */
#define EDT_FAR 1.0e20                /* "no site" in the squared distance transform */
#define BRIDGE_INVALID (-1.0f)        /* the writer's invalid-cell value */

typedef struct { int32_t x0, x1; } Run;   /* cells [x0, x1) of one row */

typedef struct {
    Run *run;
    int32_t *y;        /* the row of each run */
    int64_t *first;    /* the runs of row y: first[y] .. first[y + 1] - 1 */
    int32_t n;
} Runs;

/* The runs of cells whose state is `want`, row by row.  -1 when there are more than INT32_MAX. */
static int runs_of(Arena_T arena, const uint8_t *state, int W, int H, uint8_t want, Runs *r)
{
    int64_t n = 0, k = 0;
    for (int y = 0; y < H; y++) {
        const uint8_t *row = state + (size_t)y * (size_t)W;
        for (int x = 0; x < W; x++)
            if (row[x] == want && (x == 0 || row[x - 1] != want)) n++;
    }
    if (n > INT32_MAX) return -1;
    r->n = (int32_t)n;
    r->run = (Run *)ARENA_ALLOC(arena, (size_t)(n > 0 ? n : 1) * sizeof(Run));
    r->y = (int32_t *)ARENA_ALLOC(arena, (size_t)(n > 0 ? n : 1) * sizeof(int32_t));
    r->first = (int64_t *)ARENA_ALLOC(arena, ((size_t)H + 1) * sizeof(int64_t));
    for (int y = 0; y < H; y++) {
        const uint8_t *row = state + (size_t)y * (size_t)W;
        int x = 0;
        r->first[y] = k;
        while (x < W) {
            if (row[x] != want) { x++; continue; }
            int x0 = x;
            while (x < W && row[x] == want) x++;
            r->run[k].x0 = x0;
            r->run[k].x1 = x;
            r->y[k] = y;
            k++;
        }
    }
    r->first[H] = k;
    return 0;
}

/* Union the runs of consecutive rows that share a column (4-connectivity). */
static void join_rows(UnionFind *uf, const Runs *r, int H)
{
    for (int y = 1; y < H; y++) {
        int64_t a = r->first[y - 1], ae = r->first[y], b = r->first[y], be = r->first[y + 1];
        while (a < ae && b < be) {
            if (r->run[a].x0 < r->run[b].x1 && r->run[b].x0 < r->run[a].x1) uf_union(uf, (int32_t)a, (int32_t)b);
            if (r->run[a].x1 < r->run[b].x1) a++;
            else b++;
        }
    }
}

/* One line of Felzenszwalb & Huttenlocher's squared Euclidean distance transform:
 * d[q] = min_p (q - p)^2 + f[p].  v: [n] ints, z: [n + 1] doubles. */
static void edt_1d(const double *f, int n, double *d, int *v, double *z)
{
    int k = 0;
    v[0] = 0;
    z[0] = -HUGE_VAL;
    z[1] = HUGE_VAL;
    for (int q = 1; q < n; q++) {
        double s = ((f[q] + (double)q * q) - (f[v[k]] + (double)v[k] * v[k])) / (2.0 * (double)(q - v[k]));
        while (s <= z[k]) {
            k--;
            s = ((f[q] + (double)q * q) - (f[v[k]] + (double)v[k] * v[k])) / (2.0 * (double)(q - v[k]));
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = HUGE_VAL;
    }
    k = 0;
    for (int q = 0; q < n; q++) {
        while (z[k + 1] < (double)q) k++;
        double t = (double)(q - v[k]);
        d[q] = t * t + f[v[k]];
    }
}

/* The squared distance transform of g (0 at sites, EDT_FAR elsewhere), in place: columns, then rows. */
static void edt_2d(Arena_T arena, float *g, int W, int H)
{
    int m = W > H ? W : H;
    double *f = (double *)ARENA_ALLOC(arena, (size_t)m * sizeof(double));
    double *d = (double *)ARENA_ALLOC(arena, (size_t)m * sizeof(double));
    double *z = (double *)ARENA_ALLOC(arena, ((size_t)m + 1) * sizeof(double));
    int *v = (int *)ARENA_ALLOC(arena, (size_t)m * sizeof(int));
    for (int x = 0; x < W; x++) {
        for (int y = 0; y < H; y++) f[y] = (double)g[(size_t)y * (size_t)W + (size_t)x];
        edt_1d(f, H, d, v, z);
        for (int y = 0; y < H; y++) g[(size_t)y * (size_t)W + (size_t)x] = (float)d[y];
    }
    for (int y = 0; y < H; y++) {
        float *row = g + (size_t)y * (size_t)W;
        for (int x = 0; x < W; x++) f[x] = (double)row[x];
        edt_1d(f, W, d, v, z);
        for (int x = 0; x < W; x++) row[x] = (float)d[x];
    }
}

/* Mark the candidates: enclosed empty cells, and open empty cells inside the closing by close_px.
 * Returns 0, or -1 when a run count overflowed (nothing marked). */
static int mark_candidates(Arena_T arena, uint8_t *state, int W, int H, double close_px, TifXYZBridgeStats *st)
{
    size_t n = (size_t)W * (size_t)H;
    Arena_Mark mark = Arena_save(arena);
    uint8_t *closed = NULL;
    if (close_px > 0.0) {
        /* the closing of the sheet (sheet or contested cells): dilate by the disk, then erode */
        double r2 = close_px * close_px;
        float *g = (float *)ARENA_ALLOC(arena, n * sizeof(float));
        closed = (uint8_t *)ARENA_CALLOC(arena, n, 1);
        for (size_t i = 0; i < n; i++)
            g[i] = (state[i] == TIFXYZ_CELL_SHEET || state[i] == TIFXYZ_CELL_CONTESTED) ? 0.0f : (float)EDT_FAR;
        edt_2d(arena, g, W, H);
        for (size_t i = 0; i < n; i++) closed[i] = (uint8_t)((double)g[i] <= r2);     /* dilated */
        for (size_t i = 0; i < n; i++) g[i] = closed[i] ? (float)EDT_FAR : 0.0f;
        edt_2d(arena, g, W, H);
        int b = (int)ceil(close_px);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                size_t i = (size_t)y * (size_t)W + (size_t)x;
                /* outside the grid is open: no cell within the radius of its border is closed */
                int inner = x >= b && y >= b && x < W - b && y < H - b;
                closed[i] = (uint8_t)(closed[i] && (double)g[i] > r2 && inner);
            }
    }
    Runs e;
    if (runs_of(arena, state, W, H, TIFXYZ_CELL_EMPTY, &e) != 0) {
        Arena_restore(arena, mark);
        return -1;
    }
    UnionFind uf = UF_new(arena, e.n);
    join_rows(&uf, &e, H);
    uint8_t *open = (uint8_t *)ARENA_CALLOC(arena, (size_t)(e.n > 0 ? e.n : 1), 1);
    for (int32_t k = 0; k < e.n; k++)
        if (e.y[k] == 0 || e.y[k] == H - 1 || e.run[k].x0 == 0 || e.run[k].x1 == W) open[uf_find(&uf, k)] = 1;
    for (int32_t k = 0; k < e.n; k++) {
        int enclosed = !open[uf_find(&uf, k)];
        size_t row = (size_t)e.y[k] * (size_t)W;
        for (int32_t x = e.run[k].x0; x < e.run[k].x1; x++) {
            size_t i = row + (size_t)x;
            if (enclosed) { state[i] = CELL_CANDIDATE; st->enclosed_cells++; }
            else if (closed && closed[i]) { state[i] = CELL_CANDIDATE; st->notch_cells++; }
        }
    }
    Arena_restore(arena, mark);
    return 0;
}

/* Solve one component's harmonic continuation.  cells: its grid indices in row-major order.
 * Returns 0 when solved (the cells hold positions and TIFXYZ_CELL_BRIDGED), 1 when it has no sheet
 * neighbour or the solve failed, 2 when its sheet neighbours belong to two pieces (the cells are
 * TIFXYZ_CELL_EMPTY again). */
static int solve_component(Arena_T arena, float *xg, float *yg, float *zg, uint8_t *state, const int32_t *label,
                           int32_t *idx, int W, int H, const size_t *cells, int n)
{
    int32_t piece = -1;
    int mixed = 0;
    Arena_Mark mark = Arena_save(arena);
    int *rows = (int *)ARENA_ALLOC(arena, (size_t)n * 3 * sizeof(int));
    int *cols = (int *)ARENA_ALLOC(arena, (size_t)n * 3 * sizeof(int));
    double *vals = (double *)ARENA_ALLOC(arena, (size_t)n * 3 * sizeof(double));
    double *B = (double *)ARENA_CALLOC(arena, (size_t)n * 3, sizeof(double));
    double *X = (double *)ARENA_CALLOC(arena, (size_t)n * 3, sizeof(double));
    int nt = 0, rc = 1;
    size_t sheet_neighbours = 0;
    for (int k = 0; k < n; k++) idx[cells[k]] = k;
    for (int k = 0; k < n; k++) {
        size_t i = cells[k];
        int x = (int)(i % (size_t)W), y = (int)(i / (size_t)W);
        int nb[4][2] = {{x - 1, y}, {x + 1, y}, {x, y - 1}, {x, y + 1}};
        double diag = 0.0;
        for (int t = 0; t < 4; t++) {
            int a = nb[t][0], b = nb[t][1];
            if (a < 0 || b < 0 || a >= W || b >= H) continue;
            size_t j = (size_t)b * (size_t)W + (size_t)a;
            if (state[j] == CELL_CANDIDATE) {             /* 4-adjacent candidates share the component */
                diag += 1.0;
                if (idx[j] < k) { rows[nt] = k; cols[nt] = idx[j]; vals[nt] = -1.0; nt++; }
            } else if (state[j] == TIFXYZ_CELL_SHEET) {   /* Dirichlet: the sheet's own position */
                if (label) {                              /* one piece only */
                    if (piece < 0) piece = label[j];
                    else if (label[j] != piece) mixed = 1;
                }
                diag += 1.0;
                B[k] += (double)xg[j];
                B[(size_t)n + (size_t)k] += (double)yg[j];
                B[2 * (size_t)n + (size_t)k] += (double)zg[j];
                sheet_neighbours++;
            }                                             /* contested, open or outside: no flux */
        }
        rows[nt] = k; cols[nt] = k; vals[nt] = diag; nt++;
    }
    if (mixed) {
        rc = 2;
    } else if (sheet_neighbours > 0) {
        SparseFactor_T f = NULL;
        if (Sparse_factor_spd(n, nt, rows, cols, vals, &f) == 0 && Sparse_factor_solve_multi(f, B, X, 3) == 0) {
            rc = 0;
            for (int k = 0; k < n && rc == 0; k++)
                if (!isfinite(X[k]) || !isfinite(X[(size_t)n + (size_t)k]) || !isfinite(X[2 * (size_t)n + (size_t)k])) rc = 1;
        }
        Sparse_factor_free(&f);
    }
    for (int k = 0; k < n; k++) {
        size_t i = cells[k];
        if (rc == 0) {
            xg[i] = (float)X[k];
            yg[i] = (float)X[(size_t)n + (size_t)k];
            zg[i] = (float)X[2 * (size_t)n + (size_t)k];
            state[i] = TIFXYZ_CELL_BRIDGED;
        } else {
            xg[i] = yg[i] = zg[i] = BRIDGE_INVALID;
            state[i] = TIFXYZ_CELL_EMPTY;
        }
    }
    Arena_restore(arena, mark);
    return rc;
}

int TifXYZ_bridge(Arena_T arena, float *xg, float *yg, float *zg, uint8_t *state, const int32_t *label, int W,
                  int H, double close_px, TifXYZBridgeStats *out)
{
    TifXYZBridgeStats st;
    memset(&st, 0, sizeof st);
    assert(arena && xg && yg && zg && state);
    if (out) *out = st;
    if (W <= 0 || H <= 0) return 0;
    size_t n = (size_t)W * (size_t)H;
    Arena_Mark mark = Arena_save(arena);
    if (mark_candidates(arena, state, W, H, close_px, &st) != 0) {
        Arena_restore(arena, mark);
        return -1;
    }
    Runs c;
    if (runs_of(arena, state, W, H, CELL_CANDIDATE, &c) != 0) {
        for (size_t i = 0; i < n; i++)
            if (state[i] == CELL_CANDIDATE) state[i] = TIFXYZ_CELL_EMPTY;
        Arena_restore(arena, mark);
        return -1;
    }
    if (c.n > 0) {
        UnionFind uf = UF_new(arena, c.n);
        join_rows(&uf, &c, H);
        /* the runs of each component, in row-major order: a counting sort by root */
        int32_t *root = (int32_t *)ARENA_ALLOC(arena, (size_t)c.n * sizeof(int32_t));
        int64_t *start = (int64_t *)ARENA_CALLOC(arena, (size_t)c.n + 1, sizeof(int64_t));
        int64_t *cellsof = (int64_t *)ARENA_CALLOC(arena, (size_t)c.n, sizeof(int64_t));
        int32_t *order = (int32_t *)ARENA_ALLOC(arena, (size_t)c.n * sizeof(int32_t));
        for (int32_t k = 0; k < c.n; k++) {
            root[k] = uf_find(&uf, k);
            start[root[k] + 1]++;
            cellsof[root[k]] += c.run[k].x1 - c.run[k].x0;
        }
        for (int32_t k = 0; k < c.n; k++) start[k + 1] += start[k];
        int64_t *fill = (int64_t *)ARENA_ALLOC(arena, (size_t)c.n * sizeof(int64_t));
        memcpy(fill, start, (size_t)c.n * sizeof(int64_t));
        for (int32_t k = 0; k < c.n; k++) order[fill[root[k]]++] = k;
        int32_t *idx = (int32_t *)ARENA_ALLOC(arena, n * sizeof(int32_t));
        for (int32_t r = 0; r < c.n; r++) {
            if (start[r + 1] == start[r]) continue;
            if (cellsof[r] > INT32_MAX) { st.components_unsolved++; continue; }
            Arena_Mark cm = Arena_save(arena);
            int m = (int)cellsof[r], k = 0;
            size_t *cells = (size_t *)ARENA_ALLOC(arena, (size_t)m * sizeof(size_t));
            for (int64_t q = start[r]; q < start[r + 1]; q++) {
                int32_t j = order[q];
                size_t row = (size_t)c.y[j] * (size_t)W;
                for (int32_t x = c.run[j].x0; x < c.run[j].x1; x++) cells[k++] = row + (size_t)x;
            }
            int sc = solve_component(arena, xg, yg, zg, state, label, idx, W, H, cells, m);
            if (sc == 0) {
                st.components++;
                st.cells_bridged += (size_t)m;
            } else if (sc == 2) {
                st.components_mixed++;
            } else {
                st.components_unsolved++;
            }
            Arena_restore(arena, cm);
        }
    }
    for (size_t i = 0; i < n; i++)
        if (state[i] == CELL_CANDIDATE) { state[i] = TIFXYZ_CELL_EMPTY; xg[i] = yg[i] = zg[i] = BRIDGE_INVALID; }
    Arena_restore(arena, mark);
    if (out) *out = st;
    return 0;
}

/* ============================================================================
 * Self-test.
 * ==========================================================================*/

static void plane(int x, int y, float *p)
{
    p[0] = 100.0f + 1.0f * (float)x;
    p[1] = 200.0f + 0.5f * (float)y;
    p[2] = 7.0f + 0.25f * (float)x + 0.4f * (float)y;
}

int TifXYZ_bridge_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    const int W = 80, H = 60;
    size_t n = (size_t)W * (size_t)H;
    float *xg = (float *)ARENA_ALLOC(arena, n * sizeof(float));
    float *yg = (float *)ARENA_ALLOC(arena, n * sizeof(float));
    float *zg = (float *)ARENA_ALLOC(arena, n * sizeof(float));
    uint8_t *state = (uint8_t *)ARENA_CALLOC(arena, n, 1);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            size_t i = (size_t)y * (size_t)W + (size_t)x;
            int sheet = x >= 5 && x < 75 && y >= 5 && y < 55;
            int hole_a = x >= 20 && x < 30 && y >= 20 && y < 30;              /* 10 x 10, enclosed */
            int hole_b = x >= 40 && x < 65 && y >= 12 && y < 41;              /* 25 x 29, enclosed */
            int ring = x >= 10 && x < 15 && y >= 40 && y < 45;                /* contested 5 x 5 ring ... */
            int ring_in = x >= 11 && x < 14 && y >= 41 && y < 44;             /* ... around an empty 3 x 3 */
            int slit = x >= 5 && x < 18 && y >= 46 && y < 49;                 /* a 3-wide notch from the edge */
            int bay = x >= 48 && x < 70 && y >= 47 && y < 55;                 /* a 22-wide bay */
            float p[3];
            plane(x, y, p);
            if (sheet && !hole_a && !hole_b && !slit && !bay) {
                state[i] = TIFXYZ_CELL_SHEET;
                xg[i] = p[0]; yg[i] = p[1]; zg[i] = p[2];
            } else {
                xg[i] = yg[i] = zg[i] = BRIDGE_INVALID;
            }
            if (ring) { state[i] = TIFXYZ_CELL_CONTESTED; xg[i] = yg[i] = zg[i] = BRIDGE_INVALID; }
            if (ring_in) state[i] = TIFXYZ_CELL_EMPTY;
        }
    TifXYZBridgeStats st;
    int rc = TifXYZ_bridge(arena, xg, yg, zg, state, NULL, W, H, 5.0, &st);
    if (rc != 0) { fprintf(stderr, "bridge selftest: rc %d\n", rc); fails++; }
    /* enclosed holes continue the plane exactly */
    double err = 0.0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int hole_a = x >= 20 && x < 30 && y >= 20 && y < 30, hole_b = x >= 40 && x < 65 && y >= 12 && y < 41;
            if (!hole_a && !hole_b) continue;
            size_t i = (size_t)y * (size_t)W + (size_t)x;
            float p[3];
            plane(x, y, p);
            if (state[i] != TIFXYZ_CELL_BRIDGED) { err = 1e9; continue; }
            double e = fabs((double)xg[i] - p[0]) + fabs((double)yg[i] - p[1]) + fabs((double)zg[i] - p[2]);
            if (e > err) err = e;
        }
    if (err > 1e-3) { fprintf(stderr, "bridge selftest: enclosed holes off the plane by %.3g\n", err); fails++; }
    /* the notch fills, finite and between the sheet's values; the wide bay's middle and the margin do not */
    size_t s = (size_t)47 * (size_t)W + 8, bay = (size_t)52 * (size_t)W + 59, margin = (size_t)2 * (size_t)W + 2;
    if (state[s] != TIFXYZ_CELL_BRIDGED || !(xg[s] > 100.0f && xg[s] < 180.0f)) {
        fprintf(stderr, "bridge selftest: the 3-wide notch is not bridged (state %d, x %.2f)\n", state[s], (double)xg[s]);
        fails++;
    }
    if (state[bay] != TIFXYZ_CELL_EMPTY || state[margin] != TIFXYZ_CELL_EMPTY) {
        fprintf(stderr, "bridge selftest: bridged a 22-wide bay (%d) or the margin (%d)\n", state[bay], state[margin]);
        fails++;
    }
    /* contested cells stay; the hole they enclose has no sheet neighbour and stays empty */
    size_t ring = (size_t)40 * (size_t)W + 10, ring_in = (size_t)42 * (size_t)W + 12;
    if (state[ring] != TIFXYZ_CELL_CONTESTED || state[ring_in] != TIFXYZ_CELL_EMPTY || xg[ring_in] != BRIDGE_INVALID ||
        st.components_unsolved < 1) {
        fprintf(stderr, "bridge selftest: contested ring %d, its inside %d, unsolved %zu\n", state[ring], state[ring_in],
                st.components_unsolved);
        fails++;
    }
    if (st.enclosed_cells != 100 + 25 * 29 + 9) {
        fprintf(stderr, "bridge selftest: %zu enclosed cells, expected %d\n", st.enclosed_cells, 100 + 25 * 29 + 9);
        fails++;
    }
    /* enclosed holes only (close_px 0): the notch stays open */
    {
        uint8_t *st2 = (uint8_t *)ARENA_CALLOC(arena, n, 1);
        float *x2 = (float *)ARENA_ALLOC(arena, n * sizeof(float));
        float *y2 = (float *)ARENA_ALLOC(arena, n * sizeof(float));
        float *z2 = (float *)ARENA_ALLOC(arena, n * sizeof(float));
        for (size_t i = 0; i < n; i++) {
            int was = state[i] == TIFXYZ_CELL_BRIDGED;
            st2[i] = was ? TIFXYZ_CELL_EMPTY : state[i];
            x2[i] = was ? BRIDGE_INVALID : xg[i];
            y2[i] = was ? BRIDGE_INVALID : yg[i];
            z2[i] = was ? BRIDGE_INVALID : zg[i];
        }
        TifXYZBridgeStats s2;
        TifXYZ_bridge(arena, x2, y2, z2, st2, NULL, W, H, 0.0, &s2);
        if (st2[s] != TIFXYZ_CELL_EMPTY || s2.notch_cells != 0 || s2.cells_bridged != 100 + 25 * 29) {
            fprintf(stderr, "bridge selftest: close 0 bridged the notch (%d) or %zu cells\n", st2[s], s2.cells_bridged);
            fails++;
        }
    }
    /* empty and trivial grids */
    {
        uint8_t e1[12] = {0};
        float a1[12], b1[12], c1[12];
        for (int i = 0; i < 12; i++) a1[i] = b1[i] = c1[i] = BRIDGE_INVALID;
        TifXYZBridgeStats s3;
        if (TifXYZ_bridge(arena, a1, b1, c1, e1, NULL, 4, 3, 5.0, &s3) != 0 || s3.cells_bridged != 0) {
            fprintf(stderr, "bridge selftest: an empty grid bridged %zu cells\n", s3.cells_bridged);
            fails++;
        }
        uint8_t one = TIFXYZ_CELL_SHEET;
        float p1 = 1.0f, q1 = 2.0f, r1 = 3.0f;
        if (TifXYZ_bridge(arena, &p1, &q1, &r1, &one, NULL, 1, 1, 5.0, &s3) != 0 || s3.cells_bridged != 0) {
            fprintf(stderr, "bridge selftest: a 1 x 1 sheet failed\n");
            fails++;
        }
    }
    /* a hole bordered by two pieces stays empty; the same hole inside one piece is bridged */
    {
        const int w2 = 20, h2 = 12;
        size_t n2 = (size_t)w2 * (size_t)h2, hole_at = (size_t)5 * (size_t)w2 + 9;
        float *a = (float *)ARENA_ALLOC(arena, n2 * sizeof(float));
        float *b = (float *)ARENA_ALLOC(arena, n2 * sizeof(float));
        float *c = (float *)ARENA_ALLOC(arena, n2 * sizeof(float));
        uint8_t *s4 = (uint8_t *)ARENA_ALLOC(arena, n2);
        int32_t *lab = (int32_t *)ARENA_ALLOC(arena, n2 * sizeof(int32_t));
        TifXYZBridgeStats st4;
        for (int pass = 0; pass < 2; pass++) {
            for (int y = 0; y < h2; y++)
                for (int x = 0; x < w2; x++) {
                    size_t i = (size_t)y * (size_t)w2 + (size_t)x;
                    int sheet = x >= 1 && x < 19 && y >= 1 && y < 11, hole = x >= 8 && x < 12 && y >= 4 && y < 8;
                    float p[3];
                    plane(x, y, p);
                    s4[i] = (sheet && !hole) ? TIFXYZ_CELL_SHEET : TIFXYZ_CELL_EMPTY;
                    a[i] = s4[i] ? p[0] : BRIDGE_INVALID;
                    b[i] = s4[i] ? p[1] : BRIDGE_INVALID;
                    c[i] = s4[i] ? p[2] : BRIDGE_INVALID;
                    lab[i] = (pass == 0 && x >= 10) ? 2 : 1;           /* pass 0: two pieces meet at the hole */
                }
            TifXYZ_bridge(arena, a, b, c, s4, lab, w2, h2, 0.0, &st4);
            int want = pass == 0 ? TIFXYZ_CELL_EMPTY : TIFXYZ_CELL_BRIDGED;
            if (s4[hole_at] != want || (pass == 0 && st4.components_mixed != 1) || (pass == 1 && st4.components != 1)) {
                fprintf(stderr, "bridge selftest: piece labels, pass %d: state %d, mixed %zu, solved %zu\n", pass,
                        s4[hole_at], st4.components_mixed, st4.components);
                fails++;
            }
        }
    }
    fprintf(stderr, "tifxyz_bridge selftest: %s (%d failures; bridged %zu: %zu enclosed + %zu notch, %zu components, "
                    "%zu unsolved)\n", fails ? "FAIL" : "PASS", fails, st.cells_bridged, st.enclosed_cells, st.notch_cells,
            st.components, st.components_unsolved);
    Arena_dispose(&arena);
    return fails;
}
