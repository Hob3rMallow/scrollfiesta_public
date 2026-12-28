/* tifxyz_bridge.c -- the crack bridge of record (GrowPatch's standard); see tifxyz_bridge.h. */
#include "tifxyz_bridge.h"
#include "sparse_solve.h"
#include "../common/union_find.h"
#include "../common/pipeline_constants.h"

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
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

/* ---- Overlapping shores (the user, 2026-11-19: "Leave them open"; TIFXYZ_BRIDGE_OVERLAP_VOX) ---- */

/* The sheet's grid direction at cell (x, y) along a line (dx, dy) -- (1, 0) a row, (0, 1) a column: the sum of the
 * sheet-to-sheet differences along the line within TIFXYZ_BRIDGE_TANGENT_CELLS cells, unit length.  Returns 0, or 1
 * when no two adjacent sheet cells lie there. */
static int shore_direction(const float *xg, const float *yg, const float *zg, const uint8_t *state, int W, int H,
                           int x, int y, int dx, int dy, double t[3])
{
    const int r = TIFXYZ_BRIDGE_TANGENT_CELLS;
    t[0] = t[1] = t[2] = 0.0;
    for (int b = y - r; b <= y + r; b++) {
        if (b < 0 || b + dy >= H) continue;
        for (int a = x - r; a <= x + r; a++) {
            if (a < 0 || a + dx >= W) continue;
            size_t i = (size_t)b * (size_t)W + (size_t)a;
            size_t j = (size_t)(b + dy) * (size_t)W + (size_t)(a + dx);
            if (state[i] != TIFXYZ_CELL_SHEET || state[j] != TIFXYZ_CELL_SHEET) continue;
            t[0] += (double)xg[j] - (double)xg[i];
            t[1] += (double)yg[j] - (double)yg[i];
            t[2] += (double)zg[j] - (double)zg[i];
        }
    }
    double len = sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    if (!(len > 0.0) || !isfinite(len)) return 1;
    for (int d = 0; d < 3; d++) t[d] /= len;
    return 0;
}

/* How far sheet cell b lies BEHIND sheet cell a (vox) along the two shores' mean grid direction on the line (dx, dy):
 * negative when b lies ahead (a crack opening forward).  -HUGE_VAL when a shore has no direction or the two cancel. */
static double shore_overlap(const float *xg, const float *yg, const float *zg, const uint8_t *state, int W, int H,
                            size_t a, size_t b, int dx, int dy)
{
    double ta[3], tb[3];
    if (shore_direction(xg, yg, zg, state, W, H, (int)(a % (size_t)W), (int)(a / (size_t)W), dx, dy, ta) != 0 ||
        shore_direction(xg, yg, zg, state, W, H, (int)(b % (size_t)W), (int)(b / (size_t)W), dx, dy, tb) != 0)
        return -HUGE_VAL;
    double t[3] = {ta[0] + tb[0], ta[1] + tb[1], ta[2] + tb[2]};
    double len = sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    if (!(len > 1e-6)) return -HUGE_VAL;
    double along = ((double)xg[b] - (double)xg[a]) * t[0] + ((double)yg[b] - (double)yg[a]) * t[1] +
                   ((double)zg[b] - (double)zg[a]) * t[2];
    return -along / len;
}

/* line o, cells [p0, p1), its shore overlap; cut: how many of its two shores are banks of a cut */
typedef struct { int32_t o, p0, p1; double ov; int cut; } ShoreRun;

/* Shore cell i, or the sheet cell behind it (in = the step into the sheet, inside the grid when behind is set), is marked
 * as a bank: a mesh triangle at the shore may hold its last cell by an edge alone. */
static int at_bank(const uint8_t *bank, const uint8_t *state, size_t i, int behind, size_t j)
{
    return bank != NULL && (bank[i] != 0 || (behind && state[j] == TIFXYZ_CELL_SHEET && bank[j] != 0));
}

/* The runs of candidates along line o (a row when dir == 0, else a column) with sheet at both ends: counted, or
 * stored with their shore overlaps when run != NULL. */
static size_t shore_runs_of_line(const float *xg, const float *yg, const float *zg, const uint8_t *state,
                                 const uint8_t *bank, int W, int H, int dir, int o, ShoreRun *run)
{
    int inner = dir == 0 ? W : H;
    size_t step = dir == 0 ? (size_t)1 : (size_t)W, base = dir == 0 ? (size_t)o * (size_t)W : (size_t)o, k = 0;
    int p = 0;
    while (p < inner) {
        if (state[base + (size_t)p * step] != CELL_CANDIDATE) { p++; continue; }
        int p0 = p;
        while (p < inner && state[base + (size_t)p * step] == CELL_CANDIDATE) p++;
        if (p0 == 0 || p >= inner) continue;                      /* the run meets the grid's edge: one shore */
        size_t a = base + (size_t)(p0 - 1) * step, b = base + (size_t)p * step;
        if (state[a] != TIFXYZ_CELL_SHEET || state[b] != TIFXYZ_CELL_SHEET) continue;
        if (run) {
            run[k].o = o;
            run[k].p0 = p0;
            run[k].p1 = p;
            run[k].ov = shore_overlap(xg, yg, zg, state, W, H, a, b, dir == 0, dir == 1);
            run[k].cut = at_bank(bank, state, a, p0 >= 2, p0 >= 2 ? a - step : a) +
                         at_bank(bank, state, b, p + 1 < inner, p + 1 < inner ? b + step : b);
        }
        k++;
    }
    return k;
}

/* The slits (the user, 2026-11-19: "Leave them open").  Every row and column run of candidates with sheet at both
 * ends has its shore overlap.  A run whose shores overlap beyond TIFXYZ_BRIDGE_OVERLAP_VOX starts a slit; the slit
 * takes in every run of the same direction on a neighbouring line, sharing a cell, whose shores overlap at all, and
 * so on: the whole stretch where the shores pass each other (any fill there turns over).  A run between two banks
 * of a cut starts a slit too, and takes in the runs beside it with one bank: the cut's mouth at the rim.  Its cells get
 * open[i] = 1.  Measured on the candidates as marked, before any component is solved.  Returns the runs in slits. */
static size_t mark_overlapping_lines(Arena_T arena, const float *xg, const float *yg, const float *zg,
                                     const uint8_t *state, const uint8_t *bank, int W, int H, uint8_t *open, size_t *cuts)
{
    size_t total = 0;
    *cuts = 0;
    for (int dir = 0; dir < 2; dir++) {
        Arena_Mark mark = Arena_save(arena);
        int outer = dir == 0 ? H : W;
        size_t step = dir == 0 ? (size_t)1 : (size_t)W;
        size_t *first = (size_t *)ARENA_ALLOC(arena, ((size_t)outer + 1) * sizeof(size_t));
        size_t nr = 0;
        for (int o = 0; o < outer; o++) {
            first[o] = nr;
            nr += shore_runs_of_line(xg, yg, zg, state, bank, W, H, dir, o, NULL);
        }
        first[outer] = nr;
        if (nr > 0) {
            ShoreRun *run = (ShoreRun *)ARENA_ALLOC(arena, nr * sizeof(ShoreRun));
            uint8_t *in = (uint8_t *)ARENA_CALLOC(arena, nr, 1);
            size_t *queue = (size_t *)ARENA_ALLOC(arena, nr * sizeof(size_t));
            size_t qh = 0, qt = 0;
            for (int o = 0; o < outer; o++)
                shore_runs_of_line(xg, yg, zg, state, bank, W, H, dir, o, run + first[o]);
            for (size_t r = 0; r < nr; r++)
                if (run[r].ov > (double)TIFXYZ_BRIDGE_OVERLAP_VOX || run[r].cut == 2) {
                    in[r] = 1;
                    queue[qt++] = r;
                }
            while (qh < qt) {
                size_t r = queue[qh++];
                for (int d = -1; d <= 1; d += 2) {
                    int o2 = run[r].o + d;
                    if (o2 < 0 || o2 >= outer) continue;
                    for (size_t s = first[o2]; s < first[o2 + 1]; s++) {
                        if (in[s] || !(run[s].ov > 0.0 || run[s].cut > 0)) continue;
                        if (run[s].p1 <= run[r].p0 || run[s].p0 >= run[r].p1) continue;   /* no shared cell */
                        in[s] = 1;
                        queue[qt++] = s;
                    }
                }
            }
            for (size_t r = 0; r < nr; r++) {
                if (!in[r]) continue;
                size_t base = dir == 0 ? (size_t)run[r].o * (size_t)W : (size_t)run[r].o;
                for (int q = run[r].p0; q < run[r].p1; q++) open[base + (size_t)q * step] = 1;
                total++;
                *cuts += run[r].cut > 0 ? 1u : 0u;
            }
        }
        Arena_restore(arena, mark);
    }
    return total;
}

static int cmp_size(const void *a, const void *b)
{
    size_t x = *(const size_t *)a, y = *(const size_t *)b;
    return (x > y) - (x < y);
}

static int solve_component(Arena_T arena, float *xg, float *yg, float *zg, uint8_t *state, const int32_t *label,
                           int32_t *idx, int W, int H, const size_t *cells, int n, double step_vox);

/* A component the record would publish, solved again without its lines whose shores overlap (the user,
 * 2026-11-19: "Leave them open"): those cells go back to EMPTY; the rest goes back to candidates and is solved
 * piece by piece (4-connected), the open cells taking no flux and each piece meeting the record's refusals on its
 * own.  The stats count the pieces as the record counts components. */
static void reopen_without_overlap(Arena_T arena, float *xg, float *yg, float *zg, uint8_t *state, const int32_t *label,
                                   int32_t *idx, int W, int H, const size_t *cells, int m, const uint8_t *open,
                                   double step_vox, TifXYZBridgeStats *st)
{
    Arena_Mark mark = Arena_save(arena);
    size_t opened = 0;
    for (int k = 0; k < m; k++) {
        size_t i = cells[k];
        xg[i] = yg[i] = zg[i] = BRIDGE_INVALID;
        state[i] = open[i] ? TIFXYZ_CELL_EMPTY : CELL_CANDIDATE;
        opened += open[i] ? 1u : 0u;
        idx[i] = k;
    }
    st->components_overlapping++;
    st->cells_overlapping += opened;
    uint8_t *seen = (uint8_t *)ARENA_CALLOC(arena, (size_t)m, 1);
    size_t *order = (size_t *)ARENA_ALLOC(arena, (size_t)m * sizeof(size_t));   /* the pieces' cells, piece by piece */
    int *start = (int *)ARENA_ALLOC(arena, ((size_t)m + 1) * sizeof(int));
    int npieces = 0, filled = 0;
    for (int k = 0; k < m; k++) {
        if (seen[k] || open[cells[k]]) continue;
        start[npieces++] = filled;
        int head = filled;
        order[filled++] = cells[k];
        seen[k] = 1;
        while (head < filled) {
            size_t i = order[head++];
            int x = (int)(i % (size_t)W), y = (int)(i / (size_t)W);
            int nb[4][2] = {{x - 1, y}, {x + 1, y}, {x, y - 1}, {x, y + 1}};
            for (int t = 0; t < 4; t++) {
                int a = nb[t][0], b = nb[t][1];
                if (a < 0 || b < 0 || a >= W || b >= H) continue;
                size_t j = (size_t)b * (size_t)W + (size_t)a;
                int32_t kj = idx[j];
                if (kj < 0 || seen[kj] || open[j]) continue;
                seen[kj] = 1;
                order[filled++] = j;
            }
        }
    }
    start[npieces] = filled;
    for (int k = 0; k < m; k++) idx[cells[k]] = -1;
    for (int p = 0; p < npieces; p++) {
        int c = start[p + 1] - start[p];
        qsort(order + start[p], (size_t)c, sizeof(size_t), cmp_size);
        int sc = solve_component(arena, xg, yg, zg, state, label, idx, W, H, order + start[p], c, step_vox);
        if (sc == 0) {
            st->components++;
            st->cells_bridged += (size_t)c;
        } else if (sc == 2) {
            st->components_mixed++;
        } else if (sc == 3) {
            st->components_discontinuous++;
            st->cells_discontinuous += (size_t)c;
        } else {
            st->components_unsolved++;
        }
    }
    Arena_restore(arena, mark);
}

/* Solve one component's harmonic continuation.  cells: its grid indices in row-major order.
 * Returns 0 when solved (the cells hold positions and TIFXYZ_CELL_BRIDGED), 1 when it has no sheet
 * neighbour or the solve failed, 2 when its sheet neighbours belong to two pieces,
 * 3 when the solution violates physical continuity (the cells are EMPTY again). */
static int solve_component(Arena_T arena, float *xg, float *yg, float *zg, uint8_t *state, const int32_t *label,
                           int32_t *idx, int W, int H, const size_t *cells, int n, double step_vox)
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
    /* UV proximity alone cannot authorize a bridge. Inspect the actual float
     * positions before publishing any of this component, including its edges
     * to the fixed banks. Refuse the fill, preserving every measured node. */
    double max_step = TIFXYZ_MAX_GRID_STRETCH * step_vox;
    for (int k = 0; rc == 0 && k < n; k++) {
        size_t i = cells[k];
        int x = (int)(i % (size_t)W), y = (int)(i / (size_t)W);
        int nb[8][2] = {{x-1,y},{x+1,y},{x,y-1},{x,y+1},
                        {x-1,y-1},{x+1,y-1},{x-1,y+1},{x+1,y+1}};
        for (int t = 0; t < 8 && rc == 0; t++) {
            int a = nb[t][0], b = nb[t][1];
            if (a < 0 || b < 0 || a >= W || b >= H) continue;
            size_t j = (size_t)b*(size_t)W+(size_t)a;
            if (state[j] != CELL_CANDIDATE && state[j] != TIFXYZ_CELL_SHEET &&
                state[j] != TIFXYZ_CELL_BRIDGED) continue;
            /* A diagonally adjacent candidate can belong to a later component.
             * That component checks against this one's committed positions. */
            if (state[j] == CELL_CANDIDATE && idx[j] < 0) continue;
            double distance2 = 0.0;
            for (int d = 0; d < 3; d++) {
                double p = (double)(float)X[(size_t)d*(size_t)n+(size_t)k];
                double q = state[j] == CELL_CANDIDATE
                    ? (double)(float)X[(size_t)d*(size_t)n+(size_t)idx[j]]
                    : (double)(d == 0 ? xg[j] : d == 1 ? yg[j] : zg[j]);
                double delta = p-q;
                distance2 += delta*delta;
            }
            if (!isfinite(distance2) || distance2 > max_step*max_step*(t >= 4 ? 2.0 : 1.0)) rc = 3;
        }
    }
    for (int k = 0; k < n; k++) {
        size_t i = cells[k];
        idx[i] = -1;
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

int TifXYZ_bridge(Arena_T arena, float *xg, float *yg, float *zg, uint8_t *state, const int32_t *label,
                  const uint8_t *bank, int W, int H, double close_px, double step_vox, TifXYZBridgeStats *out)
{
    TifXYZBridgeStats st;
    memset(&st, 0, sizeof st);
    assert(arena && xg && yg && zg && state);
    if (out) *out = st;
    if (W <= 0 || H <= 0) return 0;
    if (!isfinite(step_vox) || step_vox <= 0.0) return -1;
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
        for (size_t i = 0; i < n; i++) idx[i] = -1;
        uint8_t *open = (uint8_t *)ARENA_CALLOC(arena, n, 1);
        st.lines_overlapping = mark_overlapping_lines(arena, xg, yg, zg, state, bank, W, H, open, &st.lines_cut);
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
            int has_open = 0;
            for (int q = 0; q < m && !has_open; q++) has_open = open[cells[q]] != 0;
            int sc = solve_component(arena, xg, yg, zg, state, label, idx, W, H, cells, m, step_vox);
            if (sc == 0 && has_open) {      /* the record would publish it: again, without its overlapping lines */
                reopen_without_overlap(arena, xg, yg, zg, state, label, idx, W, H, cells, m, open, step_vox, &st);
            } else if (sc == 0) {
                st.components++;
                st.cells_bridged += (size_t)m;
            } else if (sc == 2) {
                st.components_mixed++;
            } else if (sc == 3) {
                st.components_discontinuous++;
                st.cells_discontinuous += (size_t)m;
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

/* A cut that was made on purpose.  A plane sheet with an enclosed slit (columns 12-15, rows 4-19), its two banks one
 * layer apart (11 vox) for the right half of the sheet beside it, as a cut between two layers leaves it.
 *   pass 0: no banks marked: bridged, as the record does;
 *   pass 1: both banks marked: the whole slit stays open;
 *   pass 2: only the left bank: bridged (a gap beside a cut is a crack like any other);
 *   pass 3: both banks marked on the cell behind the shore: open;
 *   pass 4: both banks marked on rows 4-11 only: those 8 lines stay open, the other half is bridged;
 *   pass 5: a notch from the grid's margin (rows 0-19; the closing takes 14 of them), both banks marked: open;
 *   pass 6: as 4, and the left bank goes on for rows 12-14: these join the open lines, 11 of them, the rest is bridged. */
static int cut_test(Arena_T arena)
{
    enum { CW = 32, CH = 24, CN = CW * CH };
    int fails = 0;
    Arena_Mark mark = Arena_save(arena);
    float *xg = (float *)ARENA_ALLOC(arena, CN * sizeof(float)), *yg = (float *)ARENA_ALLOC(arena, CN * sizeof(float));
    float *zg = (float *)ARENA_ALLOC(arena, CN * sizeof(float)), *was = (float *)ARENA_ALLOC(arena, CN * sizeof(float));
    uint8_t *state = (uint8_t *)ARENA_ALLOC(arena, CN), *bank = (uint8_t *)ARENA_ALLOC(arena, CN);
    for (int pass = 0; pass < 7; pass++) {
        const int y0 = pass == 5 ? 0 : 4, y1 = 20, back = pass == 3 ? 1 : 0, last = pass == 4 || pass == 6 ? 12 : y1;
        for (int y = 0; y < CH; y++)
            for (int x = 0; x < CW; x++) {
                size_t i = (size_t)y * CW + (size_t)x;
                int hole = x >= 12 && x < 16 && y >= y0 && y < y1, row = y >= y0 && y < last && pass != 0;
                state[i] = hole ? TIFXYZ_CELL_EMPTY : TIFXYZ_CELL_SHEET;
                xg[i] = hole ? BRIDGE_INVALID : (float)(100 + x);
                yg[i] = hole ? BRIDGE_INVALID : (float)(200 + y);
                zg[i] = was[i] = hole ? BRIDGE_INVALID : (float)(x >= 16 && y >= y0 && y < y1 ? 61 : 50);
                bank[i] = (uint8_t)((row && (x == 11 - back || (x == 16 + back && pass != 2))) ||
                                    (pass == 6 && x == 11 && y >= last && y < last + 3));
            }
        TifXYZBridgeStats s;
        int rc = TifXYZ_bridge(arena, xg, yg, zg, state, NULL, bank, CW, CH, pass == 5 ? 5.0 : 0.0, 1.0, &s);
        size_t lines = pass == 0 || pass == 2 ? 0 : pass == 5 ? 14 : (size_t)(last - y0) + (pass == 6 ? 3 : 0), open = 0, bridged = 0;
        int bad = rc != 0;
        for (size_t i = 0; i < CN; i++) {
            open += state[i] == TIFXYZ_CELL_EMPTY;
            bridged += state[i] == TIFXYZ_CELL_BRIDGED;
            bad |= state[i] == TIFXYZ_CELL_SHEET && zg[i] != was[i];
        }
        if (bad || s.lines_cut != lines || open != (pass == 5 ? 80 : lines * 4) || bridged != (size_t)(y1 - y0) * 4 - open) {
            fprintf(stderr, "bridge selftest: a cut, pass %d: rc %d, %zu lines between banks (expected %zu), %zu cells open, %zu "
                            "bridged\n", pass, rc, s.lines_cut, lines, open, bridged);
            fails++;
        }
    }
    Arena_restore(arena, mark);
    return fails;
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
    int rc = TifXYZ_bridge(arena, xg, yg, zg, state, NULL, NULL, W, H, 5.0, 1.0, &st);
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
        TifXYZ_bridge(arena, x2, y2, z2, st2, NULL, NULL, W, H, 0.0, 1.0, &s2);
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
        if (TifXYZ_bridge(arena, a1, b1, c1, e1, NULL, NULL, 4, 3, 5.0, 1.0, &s3) != 0 || s3.cells_bridged != 0) {
            fprintf(stderr, "bridge selftest: an empty grid bridged %zu cells\n", s3.cells_bridged);
            fails++;
        }
        uint8_t one = TIFXYZ_CELL_SHEET;
        float p1 = 1.0f, q1 = 2.0f, r1 = 3.0f;
        if (TifXYZ_bridge(arena, &p1, &q1, &r1, &one, NULL, NULL, 1, 1, 5.0, 1.0, &s3) != 0 || s3.cells_bridged != 0) {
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
            TifXYZ_bridge(arena, a, b, c, s4, lab, NULL, w2, h2, 0.0, 1.0, &st4);
            int want = pass == 0 ? TIFXYZ_CELL_EMPTY : TIFXYZ_CELL_BRIDGED;
            if (s4[hole_at] != want || (pass == 0 && st4.components_mixed != 1) || (pass == 1 && st4.components != 1)) {
                fprintf(stderr, "bridge selftest: piece labels, pass %d: state %d, mixed %zu, solved %zu\n", pass,
                        s4[hole_at], st4.components_mixed, st4.components);
                fails++;
            }
        }
    }
    /* PHerc0358's real banks, 1300 vox apart despite a seven-pixel UV gap.
     * One piece can fold back near itself in UV: identical labels do not
     * establish physical adjacency. Check units at two grid spacings. */
    for (int pass = 0; pass < 2; pass++) {
        enum { BW = 32, BH = 24, BN = BW*BH };
        float a[BN], b[BN], c[BN], original[BN*3]; uint8_t states[BN];
        double scale = pass == 0 ? 1.0 : 4.0;
        const double bank[2][3] = {{4717.42822265625,4246.994140625,10390.10546875},
                                   {3506.824951171875,4632.89013671875,9986.548828125}};
        for (int r = 0; r < BH; r++) for (int col = 0; col < BW; col++) {
            int at = r*BW+col, hole = col >= 12 && col < 19;
            int side = col >= 19;
            states[at] = hole ? TIFXYZ_CELL_EMPTY : TIFXYZ_CELL_SHEET;
            a[at] = hole ? BRIDGE_INVALID : (float)(scale*(bank[side][0]+col-(side ? 19 : 11)));
            b[at] = hole ? BRIDGE_INVALID : (float)(scale*(bank[side][1]+r));
            c[at] = hole ? BRIDGE_INVALID : (float)(scale*bank[side][2]);
            original[3*at] = a[at]; original[3*at+1] = b[at]; original[3*at+2] = c[at];
        }
        TifXYZBridgeStats checked;
        if (TifXYZ_bridge(arena,a,b,c,states,NULL,NULL,BW,BH,5.0,scale,&checked) != 0 ||
            checked.cells_bridged || !checked.components_discontinuous || !checked.cells_discontinuous) fails++;
        for (int at = 0; at < BN; at++) {
            if (a[at] != original[3*at] || b[at] != original[3*at+1] || c[at] != original[3*at+2]) fails++;
        }
    }
    /* Overlapping shores (the user, 2026-11-19: "Leave them open").  A plane sheet x = col with an enclosed 7 x 16
     * hole (columns 12-18, rows 4-19); on a SHIFTED hole row the sheet right of the hole runs the same grid direction
     * but starts behind: its column 19 lies BACK vox behind column 11, one layer (10 vox) up.
     *   pass 0: every hole row shifted 8 vox back -- every row's fill would turn over: the whole hole stays open;
     *   pass 1: every hole row 2 vox back, same layer -- within the 4-vox contact bound: bridged as the record does;
     *   pass 2: rows 10-13 shifted 8 vox back (they start the slit), rows 8, 9, 14 and 15 2 vox back (the shores
     *           still pass each other: the slit takes them in), the other hole rows a plain crack -- those 8 lines
     *           stay open and the two pieces above and below the slit are bridged, continuing x = col exactly.
     * Every sheet cell keeps its position. */
    for (int pass = 0; pass < 3; pass++) {
        enum { OW = 32, OH = 24, ON = OW * OH };
        float oa[ON], ob[ON], oc[ON], oorig[ON * 3];
        uint8_t ost[ON];
        for (int r = 0; r < OH; r++)
            for (int col = 0; col < OW; col++) {
                int at = r * OW + col, hole = col >= 12 && col < 19 && r >= 4 && r < 20;
                int shifted = col >= 19 && r >= 4 && r < 20 && (pass < 2 || (r >= 8 && r < 16));
                int far = pass == 0 || (pass == 2 && r >= 10 && r < 14);    /* 8 vox behind, one layer up */
                double shift = !shifted ? 0.0 : far ? 16.0 : 10.0, lift = shifted && far ? 10.0 : 0.0;
                ost[at] = hole ? TIFXYZ_CELL_EMPTY : TIFXYZ_CELL_SHEET;
                oa[at] = hole ? BRIDGE_INVALID : (float)(100.0 + (double)col - shift);
                ob[at] = hole ? BRIDGE_INVALID : (float)(200.0 + (double)r);
                oc[at] = hole ? BRIDGE_INVALID : (float)(50.0 + lift);
                oorig[3 * at] = oa[at]; oorig[3 * at + 1] = ob[at]; oorig[3 * at + 2] = oc[at];
            }
        TifXYZBridgeStats so;
        int rco = TifXYZ_bridge(arena, oa, ob, oc, ost, NULL, NULL, OW, OH, 0.0, 1.0, &so);
        size_t mid = (size_t)10 * (size_t)OW + 15, upper = (size_t)5 * (size_t)OW + 15, lower = (size_t)18 * (size_t)OW + 15;
        int bad = rco != 0;
        if (pass == 0)
            bad |= so.components_overlapping != 1 || so.cells_overlapping != 7 * 16 || so.lines_overlapping != 16 ||
                   so.cells_bridged != 0 || ost[mid] != TIFXYZ_CELL_EMPTY || oa[mid] != BRIDGE_INVALID;
        else if (pass == 1)
            bad |= so.components_overlapping != 0 || so.lines_overlapping != 0 || so.cells_bridged != 7 * 16 ||
                   ost[mid] != TIFXYZ_CELL_BRIDGED || !(oa[mid] > 100.0f && oa[mid] < 120.0f);
        else
            bad |= so.components_overlapping != 1 || so.cells_overlapping != 7 * 8 || so.lines_overlapping != 8 ||
                   so.cells_bridged != 7 * 8 || so.components != 2 || ost[mid] != TIFXYZ_CELL_EMPTY ||
                   ost[upper] != TIFXYZ_CELL_BRIDGED || ost[lower] != TIFXYZ_CELL_BRIDGED ||
                   fabs((double)oa[upper] - 115.0) > 1e-3 || fabs((double)oa[lower] - 115.0) > 1e-3;
        for (int at = 0; at < ON; at++)
            if (ost[at] == TIFXYZ_CELL_SHEET &&
                (oa[at] != oorig[3 * at] || ob[at] != oorig[3 * at + 1] || oc[at] != oorig[3 * at + 2])) {
                bad = 1;
                break;
            }
        if (bad) {
            fprintf(stderr, "bridge selftest: overlapping shores, pass %d: rc %d, reopened %zu components, %zu cells "
                            "open on %zu lines, bridged %zu in %zu components, states %d/%d/%d, x %.3f/%.3f\n", pass, rco,
                    so.components_overlapping, so.cells_overlapping, so.lines_overlapping, so.cells_bridged,
                    so.components, ost[upper], ost[mid], ost[lower], (double)oa[upper], (double)oa[lower]);
            fails++;
        }
    }
    fails += cut_test(arena);
    fprintf(stderr, "tifxyz_bridge selftest: %s (%d failures; bridged %zu: %zu enclosed + %zu notch, %zu components, "
                    "%zu unsolved)\n", fails ? "FAIL" : "PASS", fails, st.cells_bridged, st.enclosed_cells, st.notch_cells,
            st.components, st.components_unsolved);
    Arena_dispose(&arena);
    return fails;
}
