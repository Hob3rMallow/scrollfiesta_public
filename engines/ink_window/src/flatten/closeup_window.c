/* closeup_window.c -- how far a close-up may grow over a sheet laid out in windows (closeup_window.h). */
#include "closeup_window.h"

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/mesh_bin.h"
#include "../common/mesh_chart_index.h"
#include "../common/ves_platform.h"

#define CW_LINE_BYTES ((size_t)1 << 16)    /* the longest table line read */
#define CW_ID_LIMIT ((long)1 << 28)        /* ids from here on are no chart or piece ids: the table is not what it says */

struct CloseupWindow {
    uint8_t *left_out;                     /* [nid] by chart id */
    size_t nid;
    CloseupWindowStats st;
};

/* The position of a column in a table's header line; -1: not there. */
static int cw_column(const char *header, const char *name)
{
    const size_t want = strlen(name);
    const char *p = header;
    int col = 0;
    for (col = 0; p != NULL; col++) {
        const char *q = strchr(p, ',');
        const size_t len = q != NULL ? (size_t)(q - p) : strcspn(p, "\r\n");
        if (len == want && strncmp(p, name, len) == 0) return col;
        p = q != NULL ? q + 1 : NULL;
    }
    return -1;
}

/* A table's column `value` by its column `key`: (*map)[key] = value for every row whose two fields are whole numbers
 * >= 0, -1 for every other key; *n is one more than the largest key.  0; 1 when the file is not there; -1 when it is no
 * such table (a column missing, no row, an id out of range). */
static int cw_read_map(Arena_T arena, const char *path, const char *key, const char *value, int32_t **map, size_t *n)
{
    FILE *fp = fopen(path, "rb");
    char *line = NULL;
    int32_t *m = NULL;
    size_t cap = (size_t)1 << 16, top = 0, rows = 0;
    int ck = -1, cv = -1, rc = -1;
    *map = NULL;
    *n = 0;
    if (fp == NULL) return 1;
    (void)setvbuf(fp, NULL, _IOFBF, (size_t)1 << 20);
    line = (char *)malloc(CW_LINE_BYTES);
    if (line == NULL || fgets(line, (int)CW_LINE_BYTES, fp) == NULL) goto done;
    ck = cw_column(line, key);
    cv = cw_column(line, value);
    if (ck < 0 || cv < 0) goto done;
    m = (int32_t *)ARENA_ALLOC(arena, cap * sizeof *m);
    memset(m, 0xff, cap * sizeof *m);
    while (fgets(line, (int)CW_LINE_BYTES, fp) != NULL) {
        const char *p = line;
        long k = -1, v = -1;
        int col = 0;
        for (col = 0; p != NULL && (col <= ck || col <= cv); col++) {
            const char *q = strchr(p, ',');
            if (col == ck || col == cv) {
                char *end = NULL;
                const long got = strtol(p, &end, 10);
                if (end != p && col == ck) k = got;
                if (end != p && col == cv) v = got;
            }
            p = q != NULL ? q + 1 : NULL;
        }
        if (k >= CW_ID_LIMIT || v >= CW_ID_LIMIT) goto done;
        if (k < 0) continue;
        rows++;
        if ((size_t)k >= cap) {
            int32_t *grown = NULL;
            size_t wide = cap;
            while (wide <= (size_t)k) wide *= 2;
            grown = (int32_t *)ARENA_ALLOC(arena, wide * sizeof *grown);
            memcpy(grown, m, cap * sizeof *m);
            memset(grown + cap, 0xff, (wide - cap) * sizeof *grown);
            m = grown;
            cap = wide;
        }
        if ((size_t)k + 1 > top) top = (size_t)k + 1;
        m[k] = v < 0 ? -1 : (int32_t)v;
    }
    if (rows == 0 || ferror(fp)) goto done;
    *map = m;
    *n = top;
    rc = 0;
done:
    free(line);
    fclose(fp);
    return rc;
}

/* A chart's box in the layout meets the box (its inside, as the seed's selection of charts). */
static int cw_meets(const MeshChartRec *r, const double box[4])
{
    return r->uvhi[0] > box[0] && r->uvlo[0] < box[2] && r->uvhi[1] > box[1] && r->uvlo[1] < box[3];
}

int CloseupWindow_load(Arena_T arena, const char *review, const char *vmesh, const double box[4], double margin_vox,
                       CloseupWindow_T *out)
{
    char path[2700];
    MeshChartIndex ix;
    Arena_Mark mark;
    CloseupWindow_T w = NULL;
    int32_t *piece = NULL, *window = NULL;
    uint8_t *is_window = NULL, *own = NULL;
    double wide[4];
    size_t k = 0, npiece = 0, nwindow = 0, nregion = 0, nid = 0;
    int got = 0;
    assert(arena != NULL && review != NULL && vmesh != NULL && box != NULL && out != NULL);
    *out = NULL;
    memset(&ix, 0, sizeof ix);
    if (!(box[2] > box[0]) || !(box[3] > box[1]) || !isfinite(box[0]) || !isfinite(box[1]) || !isfinite(box[2]) ||
        !isfinite(box[3]) || !(margin_vox >= 0.0) || !isfinite(margin_vox)) {
        fprintf(stderr, "ERROR: close-up window: an empty box or a margin out of range\n");
        return -1;
    }
    wide[0] = box[0] - margin_vox; wide[1] = box[1] - margin_vox;
    wide[2] = box[2] + margin_vox; wide[3] = box[3] + margin_vox;
    if (MeshChartIndex_path(vmesh, path, sizeof path) != 0 || MeshChartIndex_load(path, vmesh, &ix) != 0) return 1;
    if (!(ix.mesh.flags & MESH_BIN_HAS_UV)) {
        fprintf(stderr, "ERROR: close-up window: %s has no flat positions\n", vmesh);
        MeshChartIndex_free(&ix);
        return -1;
    }
    for (k = 0; k < ix.n; k++)
        if (ix.rec[k].chart >= 0 && (size_t)ix.rec[k].chart + 1 > nid) nid = (size_t)ix.rec[k].chart + 1;
    w = (CloseupWindow_T)ARENA_CALLOC(arena, 1, sizeof *w);
    w->left_out = (uint8_t *)ARENA_CALLOC(arena, nid + 1, 1);
    w->nid = nid;
    mark = Arena_save(arena);

    if (snprintf(path, sizeof path, "%s/region_pack.csv", review) >= (int)sizeof path ||
        cw_read_map(arena, path, "chart", "protected_region", &piece, &npiece) != 0) {
        fprintf(stderr, "ERROR: close-up window: cannot read the pieces of the layout from %s/region_pack.csv\n", review);
        goto fail;
    }
    if (snprintf(path, sizeof path, "%s/sheet_windows_charts.csv", review) >= (int)sizeof path ||
        (got = cw_read_map(arena, path, "chart", "window", &window, &nwindow)) < 0) {
        fprintf(stderr, "ERROR: close-up window: cannot read the windows of the cut sheets from "
                "%s/sheet_windows_charts.csv\n", review);
        goto fail;
    }
    for (k = 0; k < npiece; k++) if (piece[k] >= 0 && (size_t)piece[k] + 1 > nregion) nregion = (size_t)piece[k] + 1;
    is_window = (uint8_t *)ARENA_CALLOC(arena, nregion + 1, 1);
    own = (uint8_t *)ARENA_CALLOC(arena, nregion + 1, 1);
    for (k = 0; k < nwindow && k < npiece; k++) if (window[k] >= 0 && piece[k] >= 0) is_window[piece[k]] = 1;
    for (k = 0; k < ix.n; k++) {
        const MeshChartRec *r = &ix.rec[k];
        if (r->chart < 0 || r->f1 == r->f0 || (size_t)r->chart >= npiece || piece[r->chart] < 0) continue;
        if (cw_meets(r, box)) own[piece[r->chart]] = 1;
    }
    for (k = 0; k < nregion; k++) {
        w->st.window_pieces += is_window[k];
        w->st.own_pieces += own[k];
        w->st.own_windows += (size_t)(own[k] && is_window[k]);
    }
    for (k = 0; k < ix.n; k++) {
        const MeshChartRec *r = &ix.rec[k];
        int32_t p = -1;
        if (r->chart < 0 || r->f1 == r->f0) continue;
        w->st.charts++;
        p = (size_t)r->chart < npiece ? piece[r->chart] : -1;
        if (p < 0) continue;
        if (own[p]) {
            const int near_box = cw_meets(r, wide);
            w->st.own_near += (size_t)near_box;
            w->st.own_far += (size_t)!near_box;
            w->left_out[r->chart] = (uint8_t)!near_box;
        } else if (is_window[p]) {
            w->st.other_windows++;
            w->left_out[r->chart] = 1;
        }
    }
    if (w->st.own_pieces == 0) {
        fprintf(stderr, "ERROR: close-up window: no piece of the layout lies under the box %.0f,%.0f..%.0f,%.0f\n", box[0],
                box[1], box[2], box[3]);
        goto fail;
    }
    Arena_restore(arena, mark);
    MeshChartIndex_free(&ix);
    *out = w;
    return 0;
fail:
    Arena_restore(arena, mark);
    MeshChartIndex_free(&ix);
    return -1;
}

int CloseupWindow_leaves_out(CloseupWindow_T w, int32_t chart)
{
    assert(w != NULL);
    return chart >= 0 && (size_t)chart < w->nid && w->left_out[chart];
}

const uint8_t *CloseupWindow_table(CloseupWindow_T w, size_t *n)
{
    assert(w != NULL && n != NULL);
    *n = w->nid;
    return w->left_out;
}

const CloseupWindowStats *CloseupWindow_stats(CloseupWindow_T w)
{
    assert(w != NULL);
    return &w->st;
}

/* ------------------------------------------------------------------ selftest */

typedef struct CwTestChart {
    int32_t id;
    double u, v;             /* the lower corner of its 90 x 90 square in the layout */
    int piece;               /* region_pack.csv's piece; -1: written as -1; -2: not in the table */
    int window;              /* sheet_windows_charts.csv's window; -1: not in the table */
    int left_out;            /* what the rule must say */
} CwTestChart;

static int cw_test_write(const char *dir, const CwTestChart *t, size_t n, int windows)
{
    char path[700];
    FILE *f = NULL;
    size_t k = 0;
    snprintf(path, sizeof path, "%s/region_pack.csv", dir);
    if ((f = fopen(path, "wb")) == NULL) return -1;
    fprintf(f, "chart,protected_region,du\n");
    for (k = 0; k < n; k++) if (t[k].piece > -2) fprintf(f, "%d,%d,0.5\n", (int)t[k].id, t[k].piece);
    if (fclose(f) != 0) return -1;
    snprintf(path, sizeof path, "%s/sheet_windows_charts.csv", dir);
    (void)remove(path);
    if (!windows) return 0;
    if ((f = fopen(path, "wb")) == NULL) return -1;
    fprintf(f, "chart,sheet,window,turn\r\n");
    for (k = 0; k < n; k++) if (t[k].window >= 0) fprintf(f, "%d,7,%d,-0.25\r\n", (int)t[k].id, t[k].window);
    return fclose(f) == 0 ? 0 : -1;
}

/* A made-up layout: a window under the box (piece 100, a row of ten charts), another window of the same sheet (110), an
 * uncut sheet elsewhere (200), an uncut sheet that reaches under the box (300), a chart in no piece, one the table does
 * not name, and a chart of the window table that is in no piece.  Box 210..380 x 10..80, margin 150: a chart is near when
 * its square meets 60..530 x -140..230. */
int CloseupWindow_selftest(void)
{
    static const CwTestChart t[] = {
        { 0, 0, 0, 100, 1, 0 },     { 1, 100, 0, 100, 1, 0 },   { 2, 200, 0, 100, 1, 0 },   { 3, 300, 0, 100, 1, 0 },
        { 4, 400, 0, 100, 1, 0 },   { 5, 500, 0, 100, 1, 0 },   { 6, 600, 0, 100, 1, 1 },   { 7, 700, 0, 100, 1, 1 },
        { 8, 800, 0, 100, 1, 1 },   { 9, 900, 0, 100, 1, 1 },
        { 70010, 0, 1000, 110, 2, 1 }, { 70011, 100, 1000, 110, 2, 1 }, { 70012, 300, 1000, 110, 2, 1 },
        { 20, 0, 2000, 200, -1, 0 },   { 21, 5000, 2000, 200, -1, 0 },
        { 30, 300, 60, 300, -1, 0 },   { 31, 500, 60, 300, -1, 0 },     { 33, 900, 60, 300, -1, 1 },
        { 40, 250, 20, -1, -1, 0 },    { 41, 250, 3000, -2, -1, 0 },    { 42, 260, 3000, -1, 3, 0 },
        { 43, 200, 91000, 110, -1, 1 } };                               /* a joined chart of the other window's piece */
    const size_t n = sizeof t / sizeof t[0];
    const double box[4] = { 210.0, 10.0, 380.0, 80.0 }, off[4] = { 210.0, 50010.0, 380.0, 50080.0 };
    char dir[512], mesh[640], charts[640], path[700];
    float verts[3 * 4 * 32];
    double uv[2 * 4 * 32];
    int32_t faces[6 * 32], vchart[4 * 32];
    Arena_T a = NULL;
    CloseupWindow_T w = NULL;
    FILE *f = NULL;
    size_t k = 0, q = 0, wrong = 0;
    int fails = 0;
    assert(n <= 32);
    if (ves_selftest_dir(dir, sizeof dir, "closeup_window") != 0) return 1;
    a = Arena_new_sized((size_t)1 << 16);
    for (k = 0; k < n; k++) {
        const int32_t b = (int32_t)(k * 4);
        for (q = 0; q < 4; q++) {
            const double du = q == 1 || q == 2 ? 90.0 : 0.0, dv = q >= 2 ? 90.0 : 0.0;
            const size_t at = k * 4 + q;
            verts[at * 3] = (float)dv; verts[at * 3 + 1] = (float)du; verts[at * 3 + 2] = (float)(10 * k);
            uv[at * 2] = t[k].u + du; uv[at * 2 + 1] = t[k].v + dv;
            vchart[at] = t[k].id;
        }
        faces[k * 6] = b; faces[k * 6 + 1] = b + 1; faces[k * 6 + 2] = b + 2;
        faces[k * 6 + 3] = b; faces[k * 6 + 4] = b + 2; faces[k * 6 + 5] = b + 3;
    }
    snprintf(mesh, sizeof mesh, "%s/stage6_repaired.vmesh", dir);
    snprintf(charts, sizeof charts, "%s/stage6_repaired_chart.i32", dir);
    fails += MeshBin_write_uv64(mesh, verts, n * 4, faces, n * 2, uv) != 0;
    f = fopen(charts, "wb");
    if (f == NULL || fwrite(vchart, sizeof vchart[0], n * 4, f) != n * 4) fails++;
    if (f != NULL && fclose(f) != 0) fails++;
    fails += cw_test_write(dir, t, n, 1) != 0;
    if (fails == 0 && CloseupWindow_load(a, dir, mesh, box, 150.0, &w) != 1) {
        fprintf(stderr, "  close-up window selftest FAIL: a mesh without a chart index was not said to have none\n");
        fails++;
    }
    fails += MeshChartIndex_path(mesh, path, sizeof path) != 0 || MeshChartIndex_build(mesh, charts, path) != 0;
    if (fails == 0 && CloseupWindow_load(a, dir, mesh, box, 150.0, &w) != 0) fails++;
    if (fails == 0) {
        const CloseupWindowStats *s = CloseupWindow_stats(w);
        for (k = 0; k < n; k++)
            if (CloseupWindow_leaves_out(w, t[k].id) != t[k].left_out) {
                fprintf(stderr, "  close-up window selftest FAIL: chart %d left out %d, want %d\n", (int)t[k].id,
                        CloseupWindow_leaves_out(w, t[k].id), t[k].left_out);
                wrong++;
            }
        {
            size_t nid = 0;
            const uint8_t *table = CloseupWindow_table(w, &nid);
            for (k = 0; k < nid; k++) wrong += (table[k] != 0) != CloseupWindow_leaves_out(w, (int32_t)k);
            wrong += nid != 70013;
        }
        if (wrong || CloseupWindow_leaves_out(w, -1) || CloseupWindow_leaves_out(w, 15) ||
            CloseupWindow_leaves_out(w, 70013) || s->charts != n || s->window_pieces != 2 || s->own_pieces != 2 ||
            s->own_windows != 1 || s->own_near != 8 || s->own_far != 5 || s->other_windows != 4) {
            fprintf(stderr, "  close-up window selftest FAIL: %zu wrong; charts %zu, windows %zu, own %zu (%zu windows), near "
                    "%zu, far %zu, other windows %zu\n", wrong, s->charts, s->window_pieces, s->own_pieces, s->own_windows,
                    s->own_near, s->own_far, s->other_windows);
            fails++;
        }
    }
    if (fails == 0) {                     /* no sheet was cut: no table, no windows; the pieces under the box as before */
        size_t seen = 0;
        fails += cw_test_write(dir, t, n, 0) != 0 || CloseupWindow_load(a, dir, mesh, box, 150.0, &w) != 0;
        for (k = 0; k < n && fails == 0; k++) seen += (size_t)CloseupWindow_leaves_out(w, t[k].id);
        if (fails || seen != 5 || CloseupWindow_leaves_out(w, 70010) || !CloseupWindow_leaves_out(w, 9)) {
            fprintf(stderr, "  close-up window selftest FAIL: without a window table %zu charts left out, want 5\n", seen);
            fails++;
        }
    }
    if (fails == 0) {                     /* a rule that cannot be told is an error */
        if (CloseupWindow_load(a, dir, mesh, off, 150.0, &w) != -1) fails++;     /* no piece under the box */
        snprintf(path, sizeof path, "%s/region_pack.csv", dir);
        if ((f = fopen(path, "wb")) == NULL) fails++;
        else { fputs("chart,region\n1,2\n", f); fclose(f); }
        if (CloseupWindow_load(a, dir, mesh, box, 150.0, &w) != -1) fails++;     /* not the table's columns */
        (void)remove(path);
        if (CloseupWindow_load(a, dir, mesh, box, 150.0, &w) != -1) fails++;     /* no table */
        if (fails) fprintf(stderr, "  close-up window selftest FAIL: an unreadable rule was taken for a rule\n");
    }
    Arena_dispose(&a);
    fprintf(stderr, "[closeup_window] selftest: %s\n", fails ? "FAIL" : "ok");
    if (fails == 0) (void)ves_selftest_clean(dir);
    return fails ? 1 : 0;
}
