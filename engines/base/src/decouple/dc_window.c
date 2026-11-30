/* dc_window.c -- see dc_window.h. */
#include "dc_window.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#endif

#include "../common/pipeline_constants.h"
#include "../common/tiff_io.h"
#include "../common/ves_platform.h"
#ifdef _OPENMP
#include <omp.h>
#endif

#define DC_ID_LEN 20

static int parse_id(const char *id, int64_t *oz, int64_t *oy, int64_t *ox)
{
    long z = 0, y = 0, x = 0;
    if (strlen(id) != DC_ID_LEN) return -1;
    if (sscanf(id, "z%5ld_y%5ld_x%5ld", &z, &y, &x) != 3) return -1;
    *oz = z; *oy = y; *ox = x;
    return 0;
}

static int id_cmp(const void *a, const void *b) { return strcmp(((const DcCubeId *)a)->id, ((const DcCubeId *)b)->id); }

static int push_id(Arena_T arena, DcCubeId **list, size_t *n, size_t *cap, const char *id)
{
    DcCubeId c;
    memset(&c, 0, sizeof c);
    if (parse_id(id, &c.oz, &c.oy, &c.ox)) return -1;
    memcpy(c.id, id, DC_ID_LEN);
    if (*n == *cap) {
        DcCubeId *g = (DcCubeId *)ARENA_ALLOC(arena, *cap * 2 * sizeof *g);
        memcpy(g, *list, *n * sizeof *g); *list = g; *cap *= 2;
    }
    (*list)[(*n)++] = c;
    return 0;
}

static int read_present(Arena_T arena, const char *path, DcCubeId **list, size_t *n, size_t *cap)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    if (len <= 0) { fclose(f); return -1; }
    char *text = (char *)ARENA_ALLOC(arena, (size_t)len + 1);
    if (fread(text, 1, (size_t)len, f) != (size_t)len) { fclose(f); return -1; }
    fclose(f); text[len] = 0;
    for (char *p = text; (p = strchr(p, '"')) != NULL;) {
        char *q = strchr(p + 1, '"');
        if (!q) break;
        if (q - p - 1 == DC_ID_LEN) {
            char id[DC_ID_LEN + 1]; memcpy(id, p + 1, DC_ID_LEN); id[DC_ID_LEN] = 0;
            push_id(arena, list, n, cap, id);
        }
        p = q + 1;
    }
    return *n ? 0 : -1;
}

/* the ids of cubes_PRED/empty.json's "cubes" array, pushed with .empty = 1: 0 when the file is absent (nothing pushed) or
 * read; -1 when it is present but has no "cubes" array or an entry that is not a cube id */
static int read_empty(Arena_T arena, const char *path, DcCubeId **list, size_t *n, size_t *cap)
{
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    if (len <= 0) { fclose(f); return -1; }
    char *text = (char *)ARENA_ALLOC(arena, (size_t)len + 1);
    if (fread(text, 1, (size_t)len, f) != (size_t)len) { fclose(f); return -1; }
    fclose(f); text[len] = 0;
    char *key = strstr(text, "\"cubes\"");
    char *p = key ? strchr(key + 7, '[') : NULL;
    char *end = p ? strchr(p, ']') : NULL;
    if (!p || !end) return -1;
    for (p = p + 1; p < end;) {
        char *q = strchr(p, '"');
        if (!q || q >= end) break;
        char *r = strchr(q + 1, '"');
        if (!r || r > end || r - q - 1 != DC_ID_LEN) return -1;
        char id[DC_ID_LEN + 1]; memcpy(id, q + 1, DC_ID_LEN); id[DC_ID_LEN] = 0;
        if (push_id(arena, list, n, cap, id)) return -1;
        (*list)[*n - 1].empty = 1;
        p = r + 1;
    }
    return 0;
}

static int list_dir(Arena_T arena, const char *pred_dir, DcCubeId **list, size_t *n, size_t *cap)
{
#ifdef _WIN32
    char glob[2048];
    snprintf(glob, sizeof glob, "%s/*.tif", pred_dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(glob, &fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        size_t len = strlen(fd.cFileName);
        if (len == DC_ID_LEN + 4 && strcmp(fd.cFileName + DC_ID_LEN, ".tif") == 0) {
            char id[DC_ID_LEN + 1]; memcpy(id, fd.cFileName, DC_ID_LEN); id[DC_ID_LEN] = 0;
            push_id(arena, list, n, cap, id);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(pred_dir);
    if (!d) return -1;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        size_t len = strlen(e->d_name);
        if (len == DC_ID_LEN + 4 && strcmp(e->d_name + DC_ID_LEN, ".tif") == 0) {
            char id[DC_ID_LEN + 1]; memcpy(id, e->d_name, DC_ID_LEN); id[DC_ID_LEN] = 0;
            push_id(arena, list, n, cap, id);
        }
    }
    closedir(d);
#endif
    return *n ? 0 : -1;
}

int DcWindow_scan_grid(Arena_T arena, const char *grid_dir, DcCubeId **out_ids, size_t *out_n)
{
    assert(arena && grid_dir && out_ids && out_n);
    size_t cap = 256, n = 0;
    DcCubeId *list = (DcCubeId *)ARENA_ALLOC(arena, cap * sizeof *list);
    char path[2048];
    snprintf(path, sizeof path, "%s/cubes_PRED/present.json", grid_dir);
    if (read_present(arena, path, &list, &n, &cap) != 0) {
        n = 0;
        snprintf(path, sizeof path, "%s/cubes_PRED", grid_dir);
        if (list_dir(arena, path, &list, &n, &cap) != 0) n = 0;          /* a grid may hold listed-empty cubes only */
    }
    qsort(list, n, sizeof *list, id_cmp);
    /* the listed-empty cubes (region_job's F0 with f0.skip_empty): known zeros without a file; none on disk, none twice */
    const size_t n_files = n;
    snprintf(path, sizeof path, "%s/cubes_PRED/empty.json", grid_dir);
    if (read_empty(arena, path, &list, &n, &cap) != 0) { fprintf(stderr, "dc_window: %s is unreadable\n", path); return -1; }
    if (n > n_files) {
        for (size_t k = n_files; k < n; k++)
            if (bsearch(&list[k], list, n_files, sizeof *list, id_cmp)) {
                fprintf(stderr, "dc_window: %s is both a file and listed in %s\n", list[k].id, path);
                return -1;
            }
        qsort(list, n, sizeof *list, id_cmp);
        for (size_t k = 1; k < n; k++)
            if (strcmp(list[k].id, list[k - 1].id) == 0) { fprintf(stderr, "dc_window: %s is listed twice in %s\n", list[k].id, path); return -1; }
    }
    if (!n) return -1;
    *out_ids = list; *out_n = n;
    return 0;
}

size_t DcWindow_count_empty(const DcCubeId *ids, size_t n)
{
    size_t e = 0;
    for (size_t k = 0; k < n; k++) e += ids[k].empty ? 1u : 0u;
    return e;
}

int DcWindow_write_empty(const char *out_dir, const DcCubeId *ids, size_t n)
{
    char path[2048], tmp[2100];
    snprintf(path, sizeof path, "%s/cubes_PRED/empty.json", out_dir);
    snprintf(tmp, sizeof tmp, "%s.tmp%d", path, (int)ves_getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -1;
    fputs("{\"schema\": \"f0-empty-cubes-v1\", \"prediction\": \"all-zero\", \"note\": \"the listed-empty cubes of a sheet_decouple "
          "subgrid run\", \"cubes\": [", fp);
    int first = 1;
    for (size_t k = 0; k < n; k++) {
        if (!ids[k].empty) continue;
        fprintf(fp, "%s\"%s\"", first ? "" : ", ", ids[k].id);
        first = 0;
    }
    fputs("]}\n", fp);
    fclose(fp);
    (void)ves_unlink(path);
    return rename(tmp, path) == 0 ? 0 : -1;
}

int DcWindow_single(Arena_T arena, const DcCubeId *ids, size_t n, DcWin *out)
{
    assert(ids && n && out);
    int64_t lo[3] = { ids[0].oz, ids[0].oy, ids[0].ox }, hi[3] = { ids[0].oz, ids[0].oy, ids[0].ox };
    for (size_t k = 1; k < n; k++) {
        int64_t o[3] = { ids[k].oz, ids[k].oy, ids[k].ox };
        for (int a = 0; a < 3; a++) { if (o[a] < lo[a]) lo[a] = o[a]; if (o[a] > hi[a]) hi[a] = o[a]; }
    }
    memset(out, 0, sizeof *out);
    for (int a = 0; a < 3; a++) {
        out->origin[a] = lo[a];
        out->ncube[a] = (int)((hi[a] - lo[a]) / DC_CUBE) + 1;
        if (out->ncube[a] > DC_WINDOW_SINGLE_MAX_CUBES) return -1;
        out->core_lo[a] = 0;
        out->core_hi[a] = out->ncube[a] * DC_CUBE;
    }
    out->D = out->ncube[0] * DC_CUBE; out->H = out->ncube[1] * DC_CUBE; out->W = out->ncube[2] * DC_CUBE;
    /* voxel indices are DcVox (uint32): a window of 2^32 voxels or more cannot be indexed */
    if ((uint64_t)out->D * (uint64_t)out->H * (uint64_t)out->W > (uint64_t)UINT32_MAX) return -1;
    out->known_cube = (uint8_t *)ARENA_CALLOC(arena, (size_t)out->ncube[0] * out->ncube[1] * out->ncube[2], 1);
    return 0;
}

/* the largest single window must be indexable by DcVox (compile-time: a negative array size fails the build) */
typedef char dc_window_fits_dcvox[((uint64_t)DC_WINDOW_SINGLE_MAX_CUBES * DC_CUBE) * ((uint64_t)DC_WINDOW_SINGLE_MAX_CUBES * DC_CUBE) *
                                  ((uint64_t)DC_WINDOW_SINGLE_MAX_CUBES * DC_CUBE) <= (uint64_t)UINT32_MAX ? 1 : -1];

static int cube_slot(const DcWin *win, const DcCubeId *c, int *cz, int *cy, int *cx)
{
    int64_t dz = c->oz - win->origin[0], dy = c->oy - win->origin[1], dx = c->ox - win->origin[2];
    if (dz < 0 || dy < 0 || dx < 0 || dz % DC_CUBE || dy % DC_CUBE || dx % DC_CUBE) return -1;
    *cz = (int)(dz / DC_CUBE); *cy = (int)(dy / DC_CUBE); *cx = (int)(dx / DC_CUBE);
    if (*cz >= win->ncube[0] || *cy >= win->ncube[1] || *cx >= win->ncube[2]) return -1;
    return 0;
}

int DcWindow_load(Arena_T arena, const char *grid_dir, const DcCubeId *ids, size_t n, DcWin *win, uint8_t **out_vol)
{
    assert(arena && grid_dir && ids && win && out_vol);
    size_t N = (size_t)win->D * (size_t)win->H * (size_t)win->W, HW = (size_t)win->H * (size_t)win->W;
    /* the volume is the caller's to free(): it is read once (the fields copy it) and its N bytes should not stay at the
     * peak (the 10^3 window is 3.6e9 voxels) */
    uint8_t *vol = (uint8_t *)calloc(N, 1);
    if (!vol) { fprintf(stderr, "dc_window: cannot allocate a %zu-voxel window\n", N); return -1; }
    (void)arena;
    /* the cubes in parallel: each thread decodes into its own scratch arena and copies into its cube's own slot (the
     * 10^3 window's 1,728 cubes took 559 s serially, 2026-11-02) */
    int failed = 0;
    long nn = (long)n, k = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(+:failed)
#endif
    {
        Arena_T scratch = Arena_new();
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (k = 0; k < nn; k++) {
            int cz, cy, cx;
            if (cube_slot(win, &ids[k], &cz, &cy, &cx)) continue;
            if (ids[k].empty) {                 /* listed empty: known zeros (the volume is calloc'ed), no file */
                win->known_cube[((size_t)cz * win->ncube[1] + cy) * win->ncube[2] + cx] = 1;
                continue;
            }
            char path[2048];
            snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", grid_dir, ids[k].id);
            uint8_t *cv = NULL; int D = 0, H = 0, W = 0;
            Arena_free(scratch);
            if (TiffIO_load(scratch, path, &cv, &D, &H, &W) != 0 || D != DC_CUBE || H != DC_CUBE || W != DC_CUBE) {
                fprintf(stderr, "dc_window: cannot read %s (%dx%dx%d)\n", path, D, H, W);
                failed++;
                continue;
            }
            for (int z = 0; z < DC_CUBE; z++) for (int y = 0; y < DC_CUBE; y++)
                memcpy(vol + ((size_t)(cz * DC_CUBE + z)) * HW + (size_t)(cy * DC_CUBE + y) * (size_t)win->W + (size_t)cx * DC_CUBE,
                       cv + ((size_t)z * DC_CUBE + (size_t)y) * DC_CUBE, DC_CUBE);
            win->known_cube[((size_t)cz * win->ncube[1] + cy) * win->ncube[2] + cx] = 1;
        }
        Arena_dispose(&scratch);
    }
    *out_vol = vol;
    return failed ? -1 : 0;
}

int DcWindow_write(const char *out_dir, const DcCubeId *ids, size_t n, const DcWin *win, const uint8_t *vol)
{
    assert(out_dir && ids && win && vol);
    char dir[2048];
    snprintf(dir, sizeof dir, "%s/cubes_PRED", out_dir);
    (void)ves_mkdir(out_dir); (void)ves_mkdir(dir);
    size_t HW = (size_t)win->H * (size_t)win->W;
    int failed = 0;
    long nn = (long)n, k = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(+:failed)
#endif
    {
        uint8_t *cube = (uint8_t *)malloc((size_t)DC_CUBE * DC_CUBE * DC_CUBE);
        if (!cube) failed++;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (k = 0; k < nn; k++) {
            int cz, cy, cx;
            if (!cube || cube_slot(win, &ids[k], &cz, &cy, &cx)) continue;
            if (!win->known_cube[((size_t)cz * win->ncube[1] + cy) * win->ncube[2] + cx]) continue;
            if (ids[k].empty) {                 /* never written; the decoupler only erases and recolours, so still all zero */
                int nz = 0;
                for (int z = 0; z < DC_CUBE && !nz; z++) for (int y = 0; y < DC_CUBE && !nz; y++) {
                    const uint8_t *row = vol + ((size_t)(cz * DC_CUBE + z)) * HW + (size_t)(cy * DC_CUBE + y) * (size_t)win->W + (size_t)cx * DC_CUBE;
                    for (int x = 0; x < DC_CUBE; x++) if (row[x]) { nz = 1; break; }
                }
                if (nz) { fprintf(stderr, "dc_window: listed-empty cube %s holds foreground; not written\n", ids[k].id); failed++; }
                continue;
            }
            for (int z = 0; z < DC_CUBE; z++) for (int y = 0; y < DC_CUBE; y++)
                memcpy(cube + ((size_t)z * DC_CUBE + (size_t)y) * DC_CUBE,
                       vol + ((size_t)(cz * DC_CUBE + z)) * HW + (size_t)(cy * DC_CUBE + y) * (size_t)win->W + (size_t)cx * DC_CUBE, DC_CUBE);
            char path[2048];
            snprintf(path, sizeof path, "%s/%s.tif", dir, ids[k].id);
            if (TiffIO_save(path, cube, DC_CUBE, DC_CUBE, DC_CUBE) != 0) { fprintf(stderr, "dc_window: cannot write %s\n", path); failed++; }
        }
        free(cube);
    }
    return failed ? -1 : 0;
}

static void copy_file(const char *src, const char *dst)
{
    FILE *in = fopen(src, "rb");
    if (!in) return;
    FILE *out = fopen(dst, "wb");
    if (!out) { fclose(in); return; }
    char buf[65536]; size_t r;
    while ((r = fread(buf, 1, sizeof buf, in)) > 0) fwrite(buf, 1, r, out);
    fclose(in); fclose(out);
}

void DcWindow_copy_sidecars(const char *src_dir, const char *out_dir)
{
    char a[2048], b[2048];
    snprintf(a, sizeof a, "%s/cubes_PRED/present.json", src_dir); snprintf(b, sizeof b, "%s/cubes_PRED/present.json", out_dir); copy_file(a, b);
    snprintf(a, sizeof a, "%s/cubes_PRED/empty.json", src_dir); snprintf(b, sizeof b, "%s/cubes_PRED/empty.json", out_dir); copy_file(a, b);
    snprintf(a, sizeof a, "%s/manifest.json", src_dir); snprintf(b, sizeof b, "%s/manifest.json", out_dir); copy_file(a, b);
}

int DcWindow_write_present(const char *out_dir, const DcCubeId *ids, size_t n)
{
    char path[2048], tmp[2100];
    snprintf(path, sizeof path, "%s/cubes_PRED/present.json", out_dir);
    snprintf(tmp, sizeof tmp, "%s.tmp%d", path, (int)ves_getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -1;
    fputc('[', fp);
    int first = 1;
    for (size_t k = 0; k < n; k++) {
        if (ids[k].empty) continue;             /* listed empty: no file, so not present */
        fprintf(fp, "%s\"%s\"", first ? "" : ", ", ids[k].id);
        first = 0;
    }
    fputs("]\n", fp);
    fclose(fp);
    (void)ves_unlink(path);
    return rename(tmp, path) == 0 ? 0 : -1;
}

/* the cubes of ids[] that exist under grid_dir/cubes_PRED, kept in place in their order; returns how many. The checks run
 * in parallel and open no file (32,768 serial fopens took ~4 min on C: before the first tile of a 32^3 stitch). */
size_t DcWindow_keep_existing(const char *grid_dir, DcCubeId *ids, size_t n)
{
    uint8_t *keep = (uint8_t *)calloc(n ? n : 1, 1);
    long k = 0, nn = (long)n;
    if (keep) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
        for (k = 0; k < nn; k++) {
            char path[2100];
            snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", grid_dir, ids[k].id);
            keep[k] = (uint8_t)(ids[k].empty ? 1 : ves_file_exists(path));     /* a listed-empty cube has no file */
        }
    }
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        int ok = 0;
        if (keep) ok = keep[i];
        else if (ids[i].empty) ok = 1;
        else {
            char path[2100];
            snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", grid_dir, ids[i].id);
            ok = ves_file_exists(path);
        }
        if (ok) ids[m++] = ids[i];
    }
    free(keep);
    return m;
}

/* ---------------------------------------------------------------- selftest: a 2x1x2 grid round trip */

int DcWindow_selftest(void)
{
    int fails = 0;
    char dir[1024];
    if (ves_selftest_dir(dir, sizeof dir, "dc_window")) { fprintf(stderr, "[selftest] dc_window: no scratch dir\n"); return 1; }
    char pred[1200]; snprintf(pred, sizeof pred, "%s/cubes_PRED", dir); (void)ves_mkdir(pred);
    Arena_T arena = Arena_new();
    uint8_t *cube = (uint8_t *)ARENA_CALLOC(arena, (size_t)DC_CUBE * DC_CUBE * DC_CUBE, 1);
    const char *ids[3] = { "z00128_y00256_x00384", "z00128_y00256_x00512", "z00256_y00256_x00512" };   /* a missing (z00256, x00384) */
    for (int k = 0; k < 3; k++) {
        memset(cube, 0, (size_t)DC_CUBE * DC_CUBE * DC_CUBE);
        cube[(size_t)k * 1000 + 7] = (uint8_t)(k + 1);
        char path[1400]; snprintf(path, sizeof path, "%s/%s.tif", pred, ids[k]);
        if (TiffIO_save(path, cube, DC_CUBE, DC_CUBE, DC_CUBE)) { fails++; fprintf(stderr, "[selftest] dc_window: cannot write fixture\n"); }
    }
    DcCubeId *list = NULL; size_t n = 0;
    DcWin win; uint8_t *vol = NULL;
    if (DcWindow_scan_grid(arena, dir, &list, &n) || n != 3) { fails++; fprintf(stderr, "[selftest] dc_window: scan found %zu cubes\n", n); }
    else if (DcWindow_single(arena, list, n, &win) || win.ncube[0] != 2 || win.ncube[1] != 1 || win.ncube[2] != 2) { fails++; fprintf(stderr, "[selftest] dc_window: window geometry\n"); }
    else if (DcWindow_load(arena, dir, list, n, &win, &vol)) { fails++; fprintf(stderr, "[selftest] dc_window: load failed\n"); }
    else {
        int known = 0;
        for (int k = 0; k < 4; k++) known += win.known_cube[k];
        size_t HW = (size_t)win.H * win.W;
        /* cube 1 (z 128, x 512) is at slot (0, 0, 1): its voxel 1007 -> (z 0, y 7, x 111) */
        uint8_t v1 = vol[(size_t)0 * HW + 7 * (size_t)win.W + (size_t)DC_CUBE + 111];
        uint8_t v2 = vol[(size_t)DC_CUBE * HW + 15 * (size_t)win.W + (size_t)DC_CUBE + 87];     /* cube 2 at slot (1,0,1): index 2007 -> y 15, x 87 */
        if (known != 3 || v1 != 2 || v2 != 3) { fails++; fprintf(stderr, "[selftest] dc_window: known %d, v1 %d, v2 %d\n", known, v1, v2); }
        char out[1200]; snprintf(out, sizeof out, "%s/out", dir);
        vol[(size_t)0 * HW + 7 * (size_t)win.W + (size_t)DC_CUBE + 111] = 42;
        if (DcWindow_write(out, list, n, &win, vol)) { fails++; fprintf(stderr, "[selftest] dc_window: write failed\n"); }
        else {
            char path[1400]; snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", out, ids[1]);
            uint8_t *back = NULL; int D = 0, H = 0, W = 0;
            if (TiffIO_load(arena, path, &back, &D, &H, &W) || D != DC_CUBE || back[1007] != 42) { fails++; fprintf(stderr, "[selftest] dc_window: round trip\n"); }
            snprintf(path, sizeof path, "%s/cubes_PRED/z00256_y00256_x00384.tif", out);
            FILE *f = fopen(path, "rb");
            if (f) { fclose(f); fails++; fprintf(stderr, "[selftest] dc_window: a missing cube was written\n"); }
        }
    }
    {   /* keep_existing: the three fixture cubes kept in their order around a missing one; a directory is not a cube */
        DcCubeId four[4];
        const char *names[4] = { ids[0], "z00256_y00256_x00384", ids[1], ids[2] };
        for (int k = 0; k < 4; k++) { memset(&four[k], 0, sizeof four[k]); snprintf(four[k].id, sizeof four[k].id, "%s", names[k]); }
        char sub[1400]; snprintf(sub, sizeof sub, "%s/z00256_y00256_x00384.tif", pred); (void)ves_mkdir(sub);
        size_t kept = DcWindow_keep_existing(dir, four, 4);
        if (kept != 3 || strcmp(four[0].id, ids[0]) || strcmp(four[1].id, ids[1]) || strcmp(four[2].id, ids[2])) {
            fails++; fprintf(stderr, "[selftest] dc_window: keep_existing kept %zu\n", kept);
        }
        (void)ves_rmdir(sub);
    }
    {   /* empty.json (f0.skip_empty): the missing (z00256, x00384) cube LISTED empty -> scanned with .empty, known, zeros,
         * never written (foreground there refused), left out of present.json, kept by keep_existing; a cube both on disk
         * and listed, or listed twice, is refused */
        char ej[1400]; snprintf(ej, sizeof ej, "%s/empty.json", pred);
        FILE *fp = fopen(ej, "wb");
        if (fp) { fputs("{\"schema\": \"f0-empty-cubes-v1\", \"cubes\": [\"z00256_y00256_x00384\"], \"prediction\": \"all-zero\"}\n", fp); fclose(fp); }
        DcCubeId *l2 = NULL; size_t n2 = 0;
        DcWin w2; uint8_t *v2 = NULL;
        if (!fp || DcWindow_scan_grid(arena, dir, &l2, &n2) || n2 != 4 || DcWindow_count_empty(l2, n2) != 1 ||
            !l2[2].empty || strcmp(l2[2].id, "z00256_y00256_x00384")) {
            fails++; fprintf(stderr, "[selftest] dc_window: empty.json scan gave %zu cubes\n", n2);
        } else if (DcWindow_single(arena, l2, n2, &w2) || DcWindow_load(arena, dir, l2, n2, &w2, &v2)) {
            fails++; fprintf(stderr, "[selftest] dc_window: empty.json load failed\n");
        } else {
            int known = 0;
            for (int k = 0; k < 4; k++) known += w2.known_cube[k];
            size_t HW = (size_t)w2.H * w2.W, nz = 0;
            for (int z = 0; z < DC_CUBE; z++) for (int y = 0; y < DC_CUBE; y++) for (int x = 0; x < DC_CUBE; x++)
                nz += v2[(size_t)(DC_CUBE + z) * HW + (size_t)y * w2.W + (size_t)x] != 0;      /* slot (1, 0, 0) */
            char o2[1200], path[1400];
            snprintf(o2, sizeof o2, "%s/out_empty", dir);
            int wr = DcWindow_write(o2, l2, n2, &w2, v2), wp = wr ? -1 : DcWindow_write_present(o2, l2, n2);
            snprintf(path, sizeof path, "%s/cubes_PRED/z00256_y00256_x00384.tif", o2);
            FILE *f2 = fopen(path, "rb");
            if (f2) fclose(f2);
            DcCubeId *l3 = NULL; size_t n3 = 0;
            int sc = DcWindow_scan_grid(arena, o2, &l3, &n3);                 /* present.json only: the three files */
            if (known != 4 || nz || wr || wp || f2 || sc || n3 != 3 || DcWindow_count_empty(l3, n3)) {
                fails++; fprintf(stderr, "[selftest] dc_window: empty.json: known %d, %zu nonzero, write %d/%d, written %s, rescan %zu\n",
                                 known, nz, wr, wp, f2 ? "yes" : "no", n3);
            }
            v2[(size_t)(DC_CUBE + 5) * HW + 6 * (size_t)w2.W + 7] = 9;         /* foreground in the listed-empty cube */
            char o3[1200]; snprintf(o3, sizeof o3, "%s/out_empty_bad", dir);
            if (DcWindow_write(o3, l2, n2, &w2, v2) == 0) { fails++; fprintf(stderr, "[selftest] dc_window: foreground in a listed-empty cube was accepted\n"); }
            DcCubeId keep4[4];
            memcpy(keep4, l2, sizeof keep4);
            if (DcWindow_keep_existing(dir, keep4, 4) != 4) { fails++; fprintf(stderr, "[selftest] dc_window: keep_existing dropped the listed-empty cube\n"); }
        }
        free(v2);
        /* the same cube on disk too -> refused; listed twice -> refused */
        char both[1400]; snprintf(both, sizeof both, "%s/z00256_y00256_x00384.tif", pred);
        memset(cube, 0, (size_t)DC_CUBE * DC_CUBE * DC_CUBE);
        DcCubeId *l4 = NULL; size_t n4 = 0;
        if (TiffIO_save(both, cube, DC_CUBE, DC_CUBE, DC_CUBE) || DcWindow_scan_grid(arena, dir, &l4, &n4) == 0) {
            fails++; fprintf(stderr, "[selftest] dc_window: a cube both on disk and in empty.json was accepted\n");
        }
        (void)ves_unlink(both);
        fp = fopen(ej, "wb");
        if (fp) { fputs("{\"cubes\": [\"z00256_y00256_x00384\", \"z00256_y00256_x00384\"]}\n", fp); fclose(fp); }
        if (!fp || DcWindow_scan_grid(arena, dir, &l4, &n4) == 0) { fails++; fprintf(stderr, "[selftest] dc_window: a cube listed twice was accepted\n"); }
        (void)ves_unlink(ej);
    }
    free(vol);
    Arena_dispose(&arena);
    if (!fails) (void)ves_selftest_clean(dir);
    fprintf(stderr, "[selftest] dc_window (scan, geometry, load with a missing cube, write round trip, existing cubes in order, "
                    "a listed-empty cube known and never written) -> %s\n", fails ? "FAIL" : "ok");
    return fails;
}
