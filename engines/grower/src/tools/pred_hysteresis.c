/*
 * pred_hysteresis.c -- grow a per-cube prediction grid along the faint ridges
 * of its own sub-threshold probability (src/fixup/hysteresis.h).
 *
 *   pred_hysteresis <prob_dir|-> <strong_dir|-> <out_grid_dir> [--threads N] [--layered]
 *                   [--prob-zarr <uint8 zarr level>] [--strong-threshold T --cube-list present.json]
 *   pred_hysteresis --selftest <scratch_dir>
 *
 * (2026-11-25, assembly fragmentation: grown voxels are written 255 -- the fixer takes 0/255 only; a uint8 zarr
 * probability and a mask from it at the F0 threshold, for boxes whose TIFFs are released; --layered holds three z
 * layers of cubes instead of every cube, with the same output bytes.)
 *
 * strong_dir: <cube_id>.tif uint8 masks (nonzero = foreground), the mesher's
 * input grid.  prob_dir: <cube_id>.tif float16/32 probability of the same
 * cubes.  Writes <out_grid_dir>/cubes_PRED/<cube_id>.tif (255/0, a superset of
 * the input), copies strong_dir/present.json beside them, and writes
 * <out_grid_dir>/hysteresis_report.json.  Refuses an output that already holds
 * cubes.  The profile is PH_* in pipeline_constants.h; no tuning flags.
 *
 * Exactness: strong components are labelled GLOBALLY (per-cube 6-connected
 * labels joined across cube faces by union-find) and each cube grows in a
 * window extended by Hysteresis_margin() voxels, so every cube equals the
 * whole-volume computation -- the selftest checks this on a grid whose two
 * sheets are one component only through a loop outside every window.
 *
 * Exit: 0 ok, 1 IO/data error, 2 usage, 3 selftest failure.
 */
#include "../common/ves_platform.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _OPENMP
  #include <omp.h>
#endif
#ifdef _WIN32
  #include <windows.h>
#else
  #include <dirent.h>
#endif

#include "../common/arena.h"
#include "../common/pipeline_constants.h"
#include "../common/tiff_io.h"
#include "../fixup/hysteresis.h"

typedef struct HcCube {
    char id[64];
    int z, y, x;              /* world origin */
    uint8_t *strong;          /* C^3 */
    float *prob;              /* C^3, or NULL with prob8 */
    uint8_t *prob8;           /* C^3 uint8 probability (p = v / 255; a uint8 zarr source), or NULL with prob */
    Arena_T data;             /* the cube's loaded volumes (hc_load_cube / hc_unload_cube) */
    int32_t n_local;          /* 6-connected components inside the cube */
    int64_t *local_size;      /* [n_local + 1] voxels per local label (malloc) */
    int32_t offset;           /* global id = offset + local label */
    int32_t *face[6];         /* local labels on the faces -x +x -y +y -z +z */
    size_t strong_n, added_n; /* inside the cube */
    HysteresisStats win;      /* the cube's window (overlaps its neighbours) */
    int status;
} HcCube;

typedef struct HcGrid {
    int C;
    int nz, ny, nx;
    int z0, y0, x0;
    int32_t *slot;            /* [nz*ny*nx] cube index or -1 */
    HcCube *cubes;
    size_t n;
} HcGrid;

/* Where a cube's confident mask and probability come from.  (2026-11-25) The probability may be a uint8 zarr level
 * (the prob_c32.zarr every FL box keeps after its float16 TIFFs are released: dtype |u1, no compressor, C order, '/'
 * separator, C^3 chunks on the cube lattice, p = v / 255 -- the zarr holds round(255 p); an absent chunk is the fill
 * value 0), and the confident mask p >= strong_thr of that probability (the F0 recipe's 0.35) when the box's binary
 * cubes are gone; the cube ids then come from a present.json. */
typedef struct HcSource {
    const char *prob_dir;     /* <cube_id>.tif float16/32, or NULL */
    const char *prob_zarr;    /* uint8 zarr level directory, or NULL */
    const char *strong_dir;   /* <cube_id>.tif uint8 masks, or NULL with strong_thr > 0 */
    float strong_thr;         /* > 0: strong = p >= strong_thr */
    const char *cube_list;    /* present.json of the cube ids, or NULL = every <strong_dir>/<id>.tif */
} HcSource;

static inline float hc_p(const float *pf, const uint8_t *p8, size_t i)
{
    return pf ? pf[i] : (float)p8[i] / 255.0f;
}

/* ---- listing ------------------------------------------------------------ */

static int hc_parse_id(const char *name, char *id, size_t id_sz, int *z, int *y, int *x)
{
    size_t len = strlen(name);
    if (len < 5 || strcmp(name + len - 4, ".tif") != 0 || len - 4 >= id_sz) return -1;
    memcpy(id, name, len - 4);
    id[len - 4] = '\0';
    char tail = 0;
    if (sscanf(id, "z%d_y%d_x%d%c", z, y, x, &tail) != 3) return -1;
    return 0;
}

static int hc_cmp(const void *a, const void *b)
{
    return strcmp(((const HcCube *)a)->id, ((const HcCube *)b)->id);
}

/* Every <dir>/z*_y*_x*.tif, sorted by id; caller frees *out. */
static int hc_list(const char *dir, HcCube **out, size_t *n_out)
{
    size_t cap = 256, n = 0;
    HcCube *v = (HcCube *)calloc(cap, sizeof *v);
    if (!v) return -1;
#ifdef _WIN32
    char glob[1024];
    snprintf(glob, sizeof glob, "%s/*.tif", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(glob, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            HcCube c;
            memset(&c, 0, sizeof c);
            if (hc_parse_id(fd.cFileName, c.id, sizeof c.id, &c.z, &c.y, &c.x) != 0) continue;
            if (n == cap) {
                HcCube *t = (HcCube *)realloc(v, 2 * cap * sizeof *v);
                if (!t) { FindClose(h); free(v); return -1; }
                v = t; cap *= 2;
            }
            v[n++] = c;
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
#else
    DIR *d = opendir(dir);
    if (d) {
        struct dirent *e = NULL;
        while ((e = readdir(d)) != NULL) {
            HcCube c;
            memset(&c, 0, sizeof c);
            if (hc_parse_id(e->d_name, c.id, sizeof c.id, &c.z, &c.y, &c.x) != 0) continue;
            if (n == cap) {
                HcCube *t = (HcCube *)realloc(v, 2 * cap * sizeof *v);
                if (!t) { closedir(d); free(v); return -1; }
                v = t; cap *= 2;
            }
            v[n++] = c;
        }
        closedir(d);
    }
#endif
    qsort(v, n, sizeof *v, hc_cmp);
    *out = v;
    *n_out = n;
    return 0;
}

/* ---- global labels -------------------------------------------------------- */

static int32_t hc_find(int32_t *parent, int32_t a)
{
    while (parent[a] != a) { parent[a] = parent[parent[a]]; a = parent[a]; }
    return a;
}

static void hc_union(int32_t *parent, int32_t a, int32_t b)
{
    a = hc_find(parent, a);
    b = hc_find(parent, b);
    if (a == b) return;
    if (a < b) parent[b] = a; else parent[a] = b;
}

static void hc_faces(const int32_t *lab, int C, int32_t *face[6])
{
    const size_t c = (size_t)C;
    for (size_t a = 0; a < c; a++) for (size_t b = 0; b < c; b++) {
        face[0][a * c + b] = lab[(a * c + b) * c];                     /* x = 0:   (z, y) */
        face[1][a * c + b] = lab[(a * c + b) * c + c - 1];             /* x = C-1 */
        face[2][a * c + b] = lab[(a * c) * c + b];                     /* y = 0:   (z, x) */
        face[3][a * c + b] = lab[(a * c + c - 1) * c + b];             /* y = C-1 */
        face[4][a * c + b] = lab[a * c + b];                           /* z = 0:   (y, x) */
        face[5][a * c + b] = lab[((c - 1) * c + a) * c + b];           /* z = C-1 */
    }
}

static int32_t hc_slot(const HcGrid *G, int gz, int gy, int gx)
{
    if (gz < 0 || gy < 0 || gx < 0 || gz >= G->nz || gy >= G->ny || gx >= G->nx) return -1;
    return G->slot[((size_t)gz * (size_t)G->ny + (size_t)gy) * (size_t)G->nx + (size_t)gx];
}

/* ---- one cube's window ------------------------------------------------------ */

static int hc_grow_cube(const HcGrid *G, const int32_t *gmap, const int64_t *gsize, size_t ci,
                        const HysteresisParams *hp, int M, const char *out_dir)
{
    HcCube *c = &G->cubes[ci];
    const int C = G->C, Wn = C + 2 * M;
    const size_t Nw = (size_t)Wn * (size_t)Wn * (size_t)Wn, Nc = (size_t)C * (size_t)C * (size_t)C;
    Arena_T arena = Arena_new_sized((size_t)64 << 20);
    int32_t *lab = (int32_t *)ARENA_CALLOC(arena, Nw, sizeof *lab);
    float *prob = (float *)ARENA_CALLOC(arena, Nw, sizeof *prob);
    uint8_t *win = (uint8_t *)ARENA_ALLOC(arena, Nw);
    uint8_t *valid = (uint8_t *)ARENA_CALLOC(arena, Nw, 1);
    int32_t *nlab = (int32_t *)ARENA_ALLOC(arena, Nc * sizeof *nlab);
    const int gz = (c->z - G->z0) / C, gy = (c->y - G->y0) / C, gx = (c->x - G->x0) / C;
    const int wz = c->z - M, wy = c->y - M, wx = c->x - M;
    for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
        const int32_t s = hc_slot(G, gz + dz, gy + dy, gx + dx);
        if (s < 0) continue;
        const HcCube *n = &G->cubes[s];
        size_t k = 0;
        if (Hysteresis_label6(arena, n->strong, C, C, C, nlab, &k) != 0 || (int32_t)k != n->n_local) {
            Arena_dispose(&arena);
            return -1;
        }
        const int z0 = n->z > wz ? n->z : wz, z1 = n->z + C < wz + Wn ? n->z + C : wz + Wn;
        const int y0 = n->y > wy ? n->y : wy, y1 = n->y + C < wy + Wn ? n->y + C : wy + Wn;
        const int x0 = n->x > wx ? n->x : wx, x1 = n->x + C < wx + Wn ? n->x + C : wx + Wn;
        for (int z = z0; z < z1; z++) for (int y = y0; y < y1; y++) {
            const size_t wi = ((size_t)(z - wz) * (size_t)Wn + (size_t)(y - wy)) * (size_t)Wn + (size_t)(x0 - wx);
            const size_t ni = ((size_t)(z - n->z) * (size_t)C + (size_t)(y - n->y)) * (size_t)C + (size_t)(x0 - n->x);
            for (int x = 0; x < x1 - x0; x++) {
                const int32_t l = nlab[ni + (size_t)x];
                lab[wi + (size_t)x] = l > 0 ? gmap[n->offset + l] : 0;
                prob[wi + (size_t)x] = hc_p(n->prob, n->prob8, ni + (size_t)x);
                valid[wi + (size_t)x] = 1;
            }
        }
    }
    if (Hysteresis_grow(arena, lab, gsize, prob, valid, Wn, Wn, Wn, hp, win, &c->win) != 0) {
        Arena_dispose(&arena);
        return -1;
    }
    uint8_t *cube = (uint8_t *)ARENA_ALLOC(arena, Nc);
    int additive = 1;
    c->strong_n = c->added_n = 0;
    for (int z = 0; z < C; z++) for (int y = 0; y < C; y++) for (int x = 0; x < C; x++) {
        const size_t i = ((size_t)z * (size_t)C + (size_t)y) * (size_t)C + (size_t)x;
        const uint8_t v = win[((size_t)(z + M) * (size_t)Wn + (size_t)(y + M)) * (size_t)Wn + (size_t)(x + M)];
        /* (2026-11-25) a binary 0/255 grid: the fixer's input contract (repair_whole_volume_v1 refuses any other
         * value) and the mesher's (> 0); grown voxels are counted here and in hysteresis_report.json */
        cube[i] = v ? 255 : 0;
        if (c->strong[i]) { c->strong_n++; if (v != 255) additive = 0; }
        else if (v) c->added_n++;
    }
    char path[1200];
    snprintf(path, sizeof path, "%s/%s.tif", out_dir, c->id);
    const int rc = !additive ? -2 : TiffIO_save(path, cube, C, C, C) != 0 ? -1 : 0;
    Arena_dispose(&arena);
    return rc;
}

/* ---- run ------------------------------------------------------------------- */

/* A JSON string literal: quotes, backslashes (Windows paths) and control bytes escaped. */
static void hc_json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') { fputc('\\', f); fputc(*p, f); }
        else if (*p < 0x20) fprintf(f, "\\u%04x", *p);
        else fputc(*p, f);
    }
    fputc('"', f);
}

static int hc_copy_file(const char *src, const char *dst)
{
    FILE *in = fopen(src, "rb");
    if (!in) return 1;                    /* absent: nothing to copy */
    FILE *out = fopen(dst, "wb");
    if (!out) { fclose(in); return -1; }
    char buf[65536];
    size_t got = 0;
    int rc = 0;
    while ((got = fread(buf, 1, sizeof buf, in)) > 0)
        if (fwrite(buf, 1, got, out) != got) { rc = -1; break; }
    fclose(in);
    if (fclose(out) != 0) rc = -1;
    return rc;
}

/* (2026-11-25) A uint8 zarr v2 level's chunk edge (.zarray: dtype |u1, compressor null, no filters, order C, '/'
 * separator, cubic chunks), or 0 when the directory is not one. */
static int hc_zarr_chunk(const char *dir)
{
    char path[1200], buf[4096], flat[4096];
    snprintf(path, sizeof path, "%s/.zarray", dir);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    const size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = '\0';
    size_t k = 0;
    for (size_t i = 0; i < n && k + 1 < sizeof flat; i++)
        if (buf[i] != ' ' && buf[i] != '\n' && buf[i] != '\r' && buf[i] != '\t') flat[k++] = buf[i];
    flat[k] = '\0';
    int a = 0, b = 0, c = 0;
    const char *ch = strstr(flat, "\"chunks\":[");
    if (!ch || sscanf(ch + 10, "%d,%d,%d", &a, &b, &c) != 3 || a != b || b != c || a <= 0) return 0;
    if (!strstr(flat, "\"dtype\":\"|u1\"") || !strstr(flat, "\"compressor\":null") || !strstr(flat, "\"order\":\"C\"") ||
        !strstr(flat, "\"dimension_separator\":\"/\"") || (strstr(flat, "\"filters\":") && !strstr(flat, "\"filters\":null")))
        return 0;
    return a;
}

/* (2026-11-25) The cube ids of a present.json (a JSON array of "zZZZZZ_yYYYYY_xXXXXX" strings), sorted; duplicates
 * refused.  Caller frees *out. */
static int hc_list_json(const char *path, HcCube **out, size_t *n_out)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    const long len = ftell(f);
    if (len < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    char *buf = (char *)malloc((size_t)len + 1);
    if (!buf) { fclose(f); return -1; }
    const size_t got = fread(buf, 1, (size_t)len, f);
    fclose(f);
    buf[got] = '\0';
    size_t cap = 256, n = 0;
    HcCube *v = (HcCube *)calloc(cap, sizeof *v);
    if (!v) { free(buf); return -1; }
    for (char *p = strchr(buf, '"'); p != NULL; ) {
        char *q = strchr(p + 1, '"');
        if (!q) break;
        const size_t L = (size_t)(q - p - 1);
        if (L > 0 && L + 5 < 64) {
            char name[80];
            memcpy(name, p + 1, L);
            memcpy(name + L, ".tif", 5);
            HcCube c;
            memset(&c, 0, sizeof c);
            if (hc_parse_id(name, c.id, sizeof c.id, &c.z, &c.y, &c.x) == 0) {
                if (n == cap) {
                    HcCube *t = (HcCube *)realloc(v, 2 * cap * sizeof *v);
                    if (!t) { free(v); free(buf); return -1; }
                    v = t; cap *= 2;
                }
                v[n++] = c;
            }
        }
        p = strchr(q + 1, '"');
    }
    free(buf);
    qsort(v, n, sizeof *v, hc_cmp);
    for (size_t i = 1; i < n; i++)
        if (strcmp(v[i - 1].id, v[i].id) == 0) { fprintf(stderr, "pred_hysteresis: %s listed twice in %s\n", v[i].id, path); free(v); return -1; }
    *out = v;
    *n_out = n;
    return 0;
}

/* One cube's confident mask (want & 1) and probability (want & 2) into its own arena c->data (created here).
 * 0, or -1 with a message. */
static int hc_load_cube(const HcSource *src, int C, HcCube *c, int want)
{
    char path[1200];
    const size_t N = (size_t)C * (size_t)C * (size_t)C;
    const int need_prob = (want & 2) || ((want & 1) && src->strong_thr > 0.0f);
    float *pf = NULL;
    uint8_t *p8 = NULL;
    if (!c->data) c->data = Arena_new_sized((size_t)1 << 20);
    if (need_prob) {
        if (src->prob_zarr) {
            p8 = (uint8_t *)ARENA_CALLOC(c->data, N, 1);
            snprintf(path, sizeof path, "%s/%d/%d/%d", src->prob_zarr, c->z / C, c->y / C, c->x / C);
            FILE *f = fopen(path, "rb");
            if (f) {                          /* absent = the fill value 0 */
                const size_t got = fread(p8, 1, N, f);
                const int extra = fgetc(f) != EOF;
                fclose(f);
                if (got != N || extra) { fprintf(stderr, "pred_hysteresis: %s is not a %d^3 uint8 chunk\n", path, C); return -1; }
            }
        } else {
            int d = 0, h = 0, w = 0;
            snprintf(path, sizeof path, "%s/%s.tif", src->prob_dir, c->id);
            if (TiffIO_load_float(c->data, path, &pf, &d, &h, &w) != 0 || d != C || h != C || w != C) {
                fprintf(stderr, "pred_hysteresis: cannot read probability %s as %d^3\n", path, C);
                return -1;
            }
        }
    }
    if (want & 1) {
        if (src->strong_thr > 0.0f) {
            uint8_t *s = (uint8_t *)ARENA_ALLOC(c->data, N);
            for (size_t i = 0; i < N; i++) s[i] = hc_p(pf, p8, i) >= src->strong_thr ? 255 : 0;
            c->strong = s;
        } else {
            int d = 0, h = 0, w = 0;
            snprintf(path, sizeof path, "%s/%s.tif", src->strong_dir, c->id);
            if (TiffIO_load(c->data, path, &c->strong, &d, &h, &w) != 0 || d != C || h != C || w != C) {
                fprintf(stderr, "pred_hysteresis: cannot read %s as %d^3\n", path, C);
                return -1;
            }
        }
    }
    if (want & 2) { c->prob = pf; c->prob8 = p8; }
    return 0;
}

static void hc_unload_cube(HcCube *c)
{
    if (c->data) Arena_dispose(&c->data);
    c->data = NULL;
    c->strong = NULL;
    c->prob = NULL;
    c->prob8 = NULL;
}

/* Labels and faces of one loaded cube (its strong mask); faces malloc'd (hc_free_faces). 0 or -1. */
static int hc_label_cube(HcCube *c, int C)
{
    const size_t N = (size_t)C * (size_t)C * (size_t)C;
    Arena_T a = Arena_new_sized((size_t)1 << 20);
    int32_t *lab = (int32_t *)ARENA_ALLOC(a, N * sizeof *lab);
    size_t k = 0;
    int rc = Hysteresis_label6(a, c->strong, C, C, C, lab, &k) != 0 ? -1 : 0;
    if (rc == 0) {
        c->n_local = (int32_t)k;
        c->local_size = (int64_t *)calloc(k + 1, sizeof *c->local_size);
        for (int f = 0; f < 6; f++) c->face[f] = (int32_t *)malloc((size_t)C * (size_t)C * sizeof(int32_t));
        if (!c->local_size || !c->face[0] || !c->face[1] || !c->face[2] || !c->face[3] || !c->face[4] || !c->face[5]) rc = -1;
        else {
            hc_faces(lab, C, c->face);
            for (size_t v = 0; v < N; v++) c->local_size[lab[v]]++;
        }
    }
    Arena_dispose(&a);
    return rc;
}

static void hc_free_faces(HcCube *c)
{
    for (int f = 0; f < 6; f++) { free(c->face[f]); c->face[f] = NULL; }
}

/* parent[] grown to hold labels 0..total (new entries their own roots); 0 or -1 */
static int hc_parent_grow(int32_t **parent, size_t *cap, int64_t total)
{
    if ((size_t)total + 1 <= *cap) return 0;
    size_t nc = *cap ? *cap : 1024;
    while (nc < (size_t)total + 1) nc *= 2;
    int32_t *t = (int32_t *)realloc(*parent, nc * sizeof *t);
    if (!t) return -1;
    for (size_t g = *cap; g < nc; g++) t[g] = (int32_t)g;
    *parent = t;
    *cap = nc;
    return 0;
}

/* The union of cube i's + faces with its neighbours' - faces along the axes in `axes` (bit 0 x, 1 y, 2 z). */
static void hc_union_faces(const HcGrid *G, int32_t *parent, size_t i, int axes)
{
    const HcCube *c = &G->cubes[i];
    const size_t C = (size_t)G->C;
    const int gz = (c->z - G->z0) / G->C, gy = (c->y - G->y0) / G->C, gx = (c->x - G->x0) / G->C;
    const int32_t nb[3] = { hc_slot(G, gz, gy, gx + 1), hc_slot(G, gz, gy + 1, gx), hc_slot(G, gz + 1, gy, gx) };
    for (int ax = 0; ax < 3; ax++) {
        if (!(axes & (1 << ax)) || nb[ax] < 0) continue;
        const HcCube *o = &G->cubes[nb[ax]];
        const int32_t *fa = c->face[2 * ax + 1], *fb = o->face[2 * ax];
        for (size_t p = 0; p < C * C; p++)
            if (fa[p] > 0 && fb[p] > 0) hc_union(parent, c->offset + fa[p], o->offset + fb[p]);
    }
}

/* Load (want: 1 mask, 3 mask + probability) every cube of z layer gz that is not loaded yet, in parallel; 0 or -1. */
static int hc_load_layer(HcGrid *G, const HcSource *src, int gz, int want)
{
    if (gz < 0 || gz >= G->nz) return 0;
    int fail = 0, k = 0;
    const int n = G->ny * G->nx;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:fail)
#endif
    for (k = 0; k < n; k++) {
        const int32_t s = G->slot[(size_t)gz * (size_t)n + (size_t)k];
        if (s < 0 || G->cubes[s].data) continue;
        if (hc_load_cube(src, G->C, &G->cubes[s], want) != 0) fail++;
    }
    return fail ? -1 : 0;
}

static void hc_unload_layer(HcGrid *G, int gz)
{
    if (gz < 0 || gz >= G->nz) return;
    const size_t n = (size_t)G->ny * (size_t)G->nx;
    for (size_t k = 0; k < n; k++) {
        const int32_t s = G->slot[(size_t)gz * n + k];
        if (s >= 0) hc_unload_cube(&G->cubes[s]);
    }
}

/* layered = 0: every cube in memory at once (small grids, the selftest's reference).  layered = 1 (2026-11-25, a
 * 32^3 box's 32,768 cubes do not fit): the same computation one z layer at a time -- labels and the union over the
 * faces layer by layer (two layers of faces held), then the growth of each layer with its two neighbour layers loaded.
 * The cubes, their order, the label offsets and the unions are those of the in-memory run, so the global labels,
 * the component sizes and every output byte are the same (the selftest compares the two). */
static int hc_run(const HcSource *src, const char *out_grid, int threads, int quiet, int layered)
{
    HysteresisParams hp;
    Hysteresis_default_params(&hp);
    const int M = Hysteresis_margin(&hp);
    char out_dir[1100];
    snprintf(out_dir, sizeof out_dir, "%s/cubes_PRED", out_grid);
    ves_mkdir(out_grid);
    ves_mkdir(out_dir);
    {
        HcCube *existing = NULL;
        size_t ne = 0;
        if (hc_list(out_dir, &existing, &ne) != 0) return 1;
        free(existing);
        if (ne > 0) { fprintf(stderr, "pred_hysteresis: %s already holds %zu cubes; refusing to overwrite\n", out_dir, ne); return 1; }
    }
    HcGrid G;
    memset(&G, 0, sizeof G);
    const char *list_from = src->cube_list ? src->cube_list : src->strong_dir;
    if ((src->cube_list ? hc_list_json(src->cube_list, &G.cubes, &G.n) : hc_list(src->strong_dir, &G.cubes, &G.n)) != 0 || G.n == 0) {
        fprintf(stderr, "pred_hysteresis: no cubes in %s\n", list_from ? list_from : "(nothing)");
        free(G.cubes);
        return 1;
    }
    /* the cube edge: the zarr's chunk, else the first cube's TIFF */
    if (src->prob_zarr) G.C = hc_zarr_chunk(src->prob_zarr);
    else {
        Arena_T a = Arena_new_sized((size_t)1 << 20);
        char path[1200];
        int d = 0, h = 0, w = 0;
        uint8_t *s8 = NULL;
        float *pf = NULL;
        if (src->strong_dir && src->strong_thr <= 0.0f) {
            snprintf(path, sizeof path, "%s/%s.tif", src->strong_dir, G.cubes[0].id);
            if (TiffIO_load(a, path, &s8, &d, &h, &w) == 0 && d == h && h == w) G.C = d;
        } else {
            snprintf(path, sizeof path, "%s/%s.tif", src->prob_dir, G.cubes[0].id);
            if (TiffIO_load_float(a, path, &pf, &d, &h, &w) == 0 && d == h && h == w) G.C = d;
        }
        Arena_dispose(&a);
    }
    if (G.C <= 0) { fprintf(stderr, "pred_hysteresis: cannot tell the cube size (zarr chunks or first cube)\n"); free(G.cubes); return 1; }
    Arena_T keep = Arena_new_sized((size_t)1 << 24);
    int rc = 0;
    if (G.C < M) { fprintf(stderr, "pred_hysteresis: cube %d smaller than the margin %d\n", G.C, M); rc = 1; }
    int zmin = 0, ymin = 0, xmin = 0, zmax = 0, ymax = 0, xmax = 0;
    for (size_t i = 0; i < G.n && rc == 0; i++) {
        const HcCube *c = &G.cubes[i];
        if (i == 0 || c->z < zmin) zmin = c->z;
        if (i == 0 || c->y < ymin) ymin = c->y;
        if (i == 0 || c->x < xmin) xmin = c->x;
        if (i == 0 || c->z > zmax) zmax = c->z;
        if (i == 0 || c->y > ymax) ymax = c->y;
        if (i == 0 || c->x > xmax) xmax = c->x;
    }
    if (rc == 0) {
        G.z0 = zmin; G.y0 = ymin; G.x0 = xmin;
        G.nz = (zmax - zmin) / G.C + 1; G.ny = (ymax - ymin) / G.C + 1; G.nx = (xmax - xmin) / G.C + 1;
        G.slot = (int32_t *)ARENA_ALLOC(keep, (size_t)G.nz * (size_t)G.ny * (size_t)G.nx * sizeof(int32_t));
        for (size_t s = 0; s < (size_t)G.nz * (size_t)G.ny * (size_t)G.nx; s++) G.slot[s] = -1;
        for (size_t i = 0; i < G.n && rc == 0; i++) {
            const HcCube *c = &G.cubes[i];
            if ((c->z - zmin) % G.C || (c->y - ymin) % G.C || (c->x - xmin) % G.C ||
                (src->prob_zarr && (c->z % G.C || c->y % G.C || c->x % G.C))) {
                fprintf(stderr, "pred_hysteresis: %s is off the %d-voxel lattice\n", c->id, G.C);
                rc = 1;
                break;
            }
            G.slot[(((size_t)((c->z - zmin) / G.C)) * (size_t)G.ny + (size_t)((c->y - ymin) / G.C)) * (size_t)G.nx +
                   (size_t)((c->x - xmin) / G.C)] = (int32_t)i;
        }
    }
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif
    /* pass 1: per-cube labels and faces, offsets in cube order, unions over the faces */
    int32_t *parent = NULL;
    size_t parent_cap = 0;
    int64_t total = 0;
    if (rc == 0 && !layered) {
        int fail = 0, i = 0;
        const int n = (int)G.n;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:fail)
#endif
        for (i = 0; i < n; i++)
            if (hc_load_cube(src, G.C, &G.cubes[i], 3) != 0 || hc_label_cube(&G.cubes[i], G.C) != 0) fail++;
        if (fail) { fprintf(stderr, "pred_hysteresis: loading / labelling failed on %d cubes\n", fail); rc = 1; }
        for (size_t k = 0; k < G.n && rc == 0; k++) { G.cubes[k].offset = (int32_t)total; total += G.cubes[k].n_local; }
        if (rc == 0 && (total >= INT32_MAX || hc_parent_grow(&parent, &parent_cap, total) != 0)) {
            fprintf(stderr, "pred_hysteresis: %lld components overflow\n", (long long)total); rc = 1;
        }
        for (size_t k = 0; k < G.n && rc == 0; k++) hc_union_faces(&G, parent, k, 7);
        for (size_t k = 0; k < G.n; k++) hc_free_faces(&G.cubes[k]);
    } else if (rc == 0) {
        const size_t per = (size_t)G.ny * (size_t)G.nx;
        for (int gz = 0; gz < G.nz && rc == 0; gz++) {
            if (hc_load_layer(&G, src, gz, 1) != 0) { rc = 1; break; }
            int fail = 0, k = 0;
            const int n = (int)per;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:fail)
#endif
            for (k = 0; k < n; k++) {
                const int32_t s = G.slot[(size_t)gz * per + (size_t)k];
                if (s >= 0 && hc_label_cube(&G.cubes[s], G.C) != 0) fail++;
            }
            hc_unload_layer(&G, gz);
            if (fail) { fprintf(stderr, "pred_hysteresis: labelling failed on %d cubes of layer %d\n", fail, gz); rc = 1; break; }
            /* offsets in cube order: the cubes are sorted by id (z first), so the layers come in the in-memory order */
            for (size_t i = 0; i < G.n; i++) {
                if ((G.cubes[i].z - G.z0) / G.C != gz) continue;
                G.cubes[i].offset = (int32_t)total;
                total += G.cubes[i].n_local;
            }
            if (total >= INT32_MAX || hc_parent_grow(&parent, &parent_cap, total) != 0) {
                fprintf(stderr, "pred_hysteresis: %lld components overflow\n", (long long)total); rc = 1; break;
            }
            /* the previous layer's + z faces with this layer's - z faces, then this layer's own x and y faces --
             * the in-memory run's unions, in another order (the partition does not depend on it) */
            for (size_t kk = 0; gz > 0 && kk < per; kk++) {
                const int32_t s = G.slot[(size_t)(gz - 1) * per + kk];
                if (s >= 0) { hc_union_faces(&G, parent, (size_t)s, 4); hc_free_faces(&G.cubes[s]); }
            }
            for (size_t kk = 0; kk < per; kk++) {
                const int32_t s = G.slot[(size_t)gz * per + kk];
                if (s >= 0) hc_union_faces(&G, parent, (size_t)s, 3);
            }
            if (!quiet && (gz % 4 == 3 || gz + 1 == G.nz))
                printf("pred_hysteresis: labelled layer %d of %d (%lld local components)\n", gz + 1, G.nz, (long long)total);
            fflush(stdout);
        }
        for (size_t k = 0; k < G.n; k++) hc_free_faces(&G.cubes[k]);
    }
    int32_t *gmap = NULL;
    int64_t *gsize = NULL;          /* strong voxels per global component, whole grid */
    size_t n_global = 0, n_growing = 0;
    if (rc == 0) {
        gmap = (int32_t *)ARENA_CALLOC(keep, (size_t)(total + 1), sizeof *gmap);
        int32_t *root_id = (int32_t *)ARENA_CALLOC(keep, (size_t)(total + 1), sizeof *root_id);
        for (int32_t g = 1; g <= (int32_t)total; g++) {
            const int32_t r = hc_find(parent, g);
            if (!root_id[r]) root_id[r] = (int32_t)++n_global;
            gmap[g] = root_id[r];
        }
        gsize = (int64_t *)ARENA_CALLOC(keep, n_global + 1, sizeof *gsize);
        for (size_t i = 0; i < G.n; i++)
            for (int32_t l = 1; l <= G.cubes[i].n_local; l++)
                gsize[gmap[G.cubes[i].offset + l]] += G.cubes[i].local_size[l];
        for (size_t l = 1; l <= n_global; l++) n_growing += gsize[l] >= hp.min_source;
    }
    free(parent);
    /* pass 2: grow every cube in its window */
    if (rc == 0) {
        int fail = 0, bad_additive = 0;
        const size_t per = (size_t)G.ny * (size_t)G.nx;
        for (int gz = 0; gz < (layered ? G.nz : 1) && rc == 0; gz++) {
            if (layered && (hc_load_layer(&G, src, gz - 1, 3) != 0 || hc_load_layer(&G, src, gz, 3) != 0 ||
                            hc_load_layer(&G, src, gz + 1, 3) != 0)) { rc = 1; break; }
            const int n = layered ? (int)per : (int)G.n;
            int k = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:fail, bad_additive)
#endif
            for (k = 0; k < n; k++) {
                const int32_t s = layered ? G.slot[(size_t)gz * per + (size_t)k] : (int32_t)k;
                if (s < 0) continue;
                const int r = hc_grow_cube(&G, gmap, gsize, (size_t)s, &hp, M, out_dir);
                G.cubes[s].status = r;
                if (r == -2) bad_additive++;
                else if (r != 0) fail++;
            }
            if (layered) {
                hc_unload_layer(&G, gz - 1);
                if (!quiet && (gz % 4 == 3 || gz + 1 == G.nz)) { printf("pred_hysteresis: grew layer %d of %d\n", gz + 1, G.nz); fflush(stdout); }
            }
        }
        if (fail || bad_additive) {
            fprintf(stderr, "pred_hysteresis: %d cubes failed, %d lost strong voxels\n", fail, bad_additive);
            rc = 1;
        }
    }
    for (size_t i = 0; i < G.n; i++) hc_unload_cube(&G.cubes[i]);
    if (rc == 0) {
        char srcp[1200], dst[1200];
        if (src->cube_list) snprintf(srcp, sizeof srcp, "%s", src->cube_list);
        else snprintf(srcp, sizeof srcp, "%s/present.json", src->strong_dir);
        snprintf(dst, sizeof dst, "%s/present.json", out_dir);
        if (hc_copy_file(srcp, dst) < 0) { fprintf(stderr, "pred_hysteresis: cannot copy present.json\n"); rc = 1; }
    }
    if (rc == 0) {
        char path[1200];
        snprintf(path, sizeof path, "%s/hysteresis_report.json", out_grid);
        FILE *f = fopen(path, "w");
        if (!f) rc = 1;
        else {
            size_t strong = 0, added = 0;
            for (size_t i = 0; i < G.n; i++) { strong += G.cubes[i].strong_n; added += G.cubes[i].added_n; }
            fprintf(f, "{\n  \"tool\": \"pred_hysteresis\",\n  \"policy\": \"ridge_hysteresis_v1\",\n");
            fprintf(f, "  \"mode\": \"%s\",\n  \"prob_source\": ", layered ? "layered" : "in_memory");
            hc_json_str(f, src->prob_zarr ? src->prob_zarr : src->prob_dir ? src->prob_dir : "");
            fprintf(f, ",\n  \"prob_format\": \"%s\",\n  \"strong_source\": ", src->prob_zarr ? "uint8_zarr_v_over_255" : "float_tiff");
            if (src->strong_thr > 0.0f) fprintf(f, "\"probability >= %.4f\"", (double)src->strong_thr);
            else hc_json_str(f, src->strong_dir ? src->strong_dir : "");
            fprintf(f, ",\n  \"cube_list\": ");
            hc_json_str(f, src->cube_list ? src->cube_list : "");
            fprintf(f, ",\n");
            fprintf(f, "  \"params\": {\"t_low\": %.4f, \"leash\": %d, \"sigma\": %.3f, \"concave_eps\": %.4f, "
                       "\"concave_kappa\": %.3f, \"ridge_centre_max\": %.2f, \"lateral_max\": %d, \"lateral_face\": %d, "
                       "\"min_source_voxels\": %lld},\n",
                    (double)hp.t_low, hp.leash, (double)hp.sigma, (double)hp.concave_eps, (double)hp.concave_kappa,
                    (double)PH_RIDGE_CENTRE_MAX, hp.lateral_max, hp.lateral_face, (long long)hp.min_source);
            fprintf(f, "  \"cube_size\": %d,\n  \"margin\": %d,\n  \"cubes\": %zu,\n  \"global_components\": %zu,\n"
                       "  \"growing_components\": %zu,\n",
                    G.C, M, G.n, n_global, n_growing);
            fprintf(f, "  \"strong_value\": 255,\n  \"grown_value\": 255,\n");
            fprintf(f, "  \"strong_voxels\": %zu,\n  \"added_voxels\": %zu,\n  \"per_cube\": [\n", strong, added);
            for (size_t i = 0; i < G.n; i++) {
                const HcCube *c = &G.cubes[i];
                fprintf(f, "    {\"cube\": \"%s\", \"strong\": %zu, \"added\": %zu, \"window_added\": %zu, "
                           "\"window_contested\": %zu, \"window_lateral\": %zu, \"window_not_ridge\": %zu, "
                           "\"window_max_step\": %d}%s\n",
                        c->id, c->strong_n, c->added_n, c->win.added, c->win.contested, c->win.lateral,
                        c->win.not_ridge, c->win.max_step, i + 1 < G.n ? "," : "");
            }
            fprintf(f, "  ]\n}\n");
            if (fclose(f) != 0) rc = 1;
            if (!quiet)
                printf("pred_hysteresis: %zu cubes, %zu global components (%zu grow), %zu strong + %zu added voxels "
                       "(+%.3f%%), margin %d, %s\n", G.n, n_global, n_growing, strong, added,
                       strong ? 100.0 * (double)added / (double)strong : 0.0, M, layered ? "layered" : "in memory");
        }
    }
    Arena_dispose(&keep);
    for (size_t i = 0; i < G.n; i++) { free(G.cubes[i].local_size); hc_free_faces(&G.cubes[i]); }
    free(G.cubes);
    return rc;
}

/* ---- selftest ---------------------------------------------------------------- */

/* A sheet normal to `across`, spanning [a0, a1) along `along` and all of the
 * third axis; Gaussian profile width w; peak ramps from pa to pb along it. */
static void hc_paint(float *p, int S, int across, float c0, int along, int a0, int a1, float pa, float pb, float w)
{
    const size_t N = (size_t)S * (size_t)S * (size_t)S;
    for (size_t i = 0; i < N; i++) {
        const int c[3] = { (int)(i / ((size_t)S * (size_t)S)), (int)((i / (size_t)S) % (size_t)S), (int)(i % (size_t)S) };
        const float dc = (float)c[across] - c0;
        const int a = c[along];
        const float out = a < a0 ? (float)(a0 - a) : a >= a1 ? (float)(a - a1 + 1) : 0.0f;
        const int ac = a < a0 ? a0 : a >= a1 ? a1 - 1 : a;
        const float t = a1 - 1 > a0 ? (float)(ac - a0) / (float)(a1 - 1 - a0) : 0.0f;
        const float v = (pa + (pb - pa) * t) * expf(-(dc * dc + out * out) / (2.0f * w * w));
        if (v > p[i]) p[i] = v;
    }
}

/* (2026-11-25) the 2x2x2 cubes of two output grids byte for byte; the failure count */
static int hc_same_cubes(Arena_T a, const char *dir_a, const char *dir_b, int oz, int oy, int ox, int C, const char *what)
{
    int fails = 0;
    size_t differ = 0;
    for (int cz = 0; cz < 2; cz++) for (int cy = 0; cy < 2; cy++) for (int cx = 0; cx < 2; cx++) {
        char pa[1300], pb[1300];
        uint8_t *va = NULL, *vb = NULL;
        int d = 0, h = 0, w = 0, d2 = 0, h2 = 0, w2 = 0;
        snprintf(pa, sizeof pa, "%s/cubes_PRED/z%05d_y%05d_x%05d.tif", dir_a, oz + cz * C, oy + cy * C, ox + cx * C);
        snprintf(pb, sizeof pb, "%s/cubes_PRED/z%05d_y%05d_x%05d.tif", dir_b, oz + cz * C, oy + cy * C, ox + cx * C);
        if (TiffIO_load(a, pa, &va, &d, &h, &w) != 0 || TiffIO_load(a, pb, &vb, &d2, &h2, &w2) != 0 ||
            d != C || h != C || w != C || d2 != C || h2 != C || w2 != C) { fails++; continue; }
        for (size_t i = 0; i < (size_t)C * C * C; i++) differ += va[i] != vb[i];
    }
    if (differ) { fprintf(stderr, "  %s: %zu voxels differ from the in-memory run\n", what, differ); fails++; }
    return fails;
}

/* Two sheets on one plane with a faint gap whose middle is the x cube face;
 * with `loop` they are one component through an arch above every window. */
static int hc_grid_case(const char *dir, int loop)
{
    enum { C = 48, S = 96 };
    const int oz = 1024, oy = 2048, ox = 4096;
    const size_t N = (size_t)S * S * S;
    int fails = 0;
    char base[1100], pdir[1200], sdir[1200], odir[1200], path[1300];
    snprintf(base, sizeof base, "%s/pred_hysteresis_grid_%s", dir, loop ? "loop" : "apart");
    snprintf(pdir, sizeof pdir, "%s/prob", base);
    snprintf(sdir, sizeof sdir, "%s/strong", base);
    snprintf(odir, sizeof odir, "%s/out", base);
    ves_mkdir(base); ves_mkdir(pdir); ves_mkdir(sdir); ves_mkdir(odir);
    Arena_T a = Arena_new_sized((size_t)64 << 20);
    float *p = (float *)ARENA_CALLOC(a, N, sizeof *p);
    hc_paint(p, S, 0, 40.0f, 2, 0, 30, 0.95f, 0.95f, 1.5f);
    hc_paint(p, S, 0, 40.0f, 2, 30, 36, 0.95f, 0.28f, 1.5f);
    hc_paint(p, S, 0, 40.0f, 2, 36, 60, 0.28f, 0.28f, 1.5f);
    hc_paint(p, S, 0, 40.0f, 2, 60, 66, 0.28f, 0.95f, 1.5f);
    hc_paint(p, S, 0, 40.0f, 2, 66, 96, 0.95f, 0.95f, 1.5f);
    if (loop) {
        hc_paint(p, S, 2, 10.0f, 0, 40, 92, 0.95f, 0.95f, 1.5f);
        hc_paint(p, S, 0, 91.0f, 2, 10, 87, 0.95f, 0.95f, 1.5f);
        hc_paint(p, S, 2, 86.0f, 0, 40, 92, 0.95f, 0.95f, 1.5f);
    }
    /* a confident speck (under PH_MIN_SOURCE_VOXELS) on a faint ridge across
     * the y cube face: it must not grow, in the tool as in the volume */
    for (size_t i = 0; i < N; i++) {
        const int z = (int)(i / ((size_t)S * S)), y = (int)((i / S) % S), x = (int)(i % S);
        const float dz = (float)z - 20.0f, dx = (float)x - 30.0f;
        const float rim = y < 44 ? (float)(44 - y) : y > 52 ? (float)(y - 52) : 0.0f;
        const float speck = 0.95f * expf(-(dz * dz + dx * dx + rim * rim) / (2.0f * 1.2f * 1.2f));
        const float ridge = x >= 30 && x < 50 ? 0.28f * expf(-dz * dz / (2.0f * 1.5f * 1.5f)) *
                                                expf(-rim * rim / (2.0f * 1.5f * 1.5f)) : 0.0f;
        const float v = speck > ridge ? speck : ridge;
        if (v > p[i]) p[i] = v;
    }
    uint8_t *strong = (uint8_t *)ARENA_ALLOC(a, N);
    for (size_t i = 0; i < N; i++) strong[i] = p[i] >= 0.35f ? 255 : 0;
    float *pc = (float *)ARENA_ALLOC(a, (size_t)C * C * C * sizeof *pc);
    uint8_t *sc = (uint8_t *)ARENA_ALLOC(a, (size_t)C * C * C);
    for (int cz = 0; cz < 2; cz++) for (int cy = 0; cy < 2; cy++) for (int cx = 0; cx < 2; cx++) {
        for (int z = 0; z < C; z++) for (int y = 0; y < C; y++) for (int x = 0; x < C; x++) {
            const size_t gi = ((size_t)(cz * C + z) * S + (size_t)(cy * C + y)) * S + (size_t)(cx * C + x);
            const size_t li = ((size_t)z * C + (size_t)y) * C + (size_t)x;
            pc[li] = p[gi];
            sc[li] = strong[gi];
        }
        char id[64];
        snprintf(id, sizeof id, "z%05d_y%05d_x%05d", oz + cz * C, oy + cy * C, ox + cx * C);
        snprintf(path, sizeof path, "%s/%s.tif", pdir, id);
        if (TiffIO_save_float(path, pc, C, C, C) != 0) fails++;
        snprintf(path, sizeof path, "%s/%s.tif", sdir, id);
        if (TiffIO_save(path, sc, C, C, C) != 0) fails++;
        snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", odir, id);
        ves_unlink(path);
    }
    /* the whole-volume reference */
    HysteresisParams hp;
    Hysteresis_default_params(&hp);
    int32_t *lab = (int32_t *)ARENA_ALLOC(a, N * sizeof *lab);
    uint8_t *ref = (uint8_t *)ARENA_ALLOC(a, N);
    size_t ncomp = 0;
    HysteresisStats st;
    if (Hysteresis_label6(a, strong, S, S, S, lab, &ncomp) != 0 ||
        Hysteresis_grow(a, lab, NULL, p, NULL, S, S, S, &hp, ref, &st) != 0) fails++;
    const HcSource src = { pdir, NULL, sdir, 0.0f, NULL };
    if (hc_run(&src, odir, 2, 1, 0) != 0) { fprintf(stderr, "  grid case: run failed\n"); fails++; }
    /* (2026-11-25) the layered run gives the in-memory run's bytes */
    {
        char odir_l[1200];
        snprintf(odir_l, sizeof odir_l, "%s/out_layered", base);
        ves_mkdir(odir_l);
        for (int cz = 0; cz < 2; cz++) for (int cy = 0; cy < 2; cy++) for (int cx = 0; cx < 2; cx++) {
            snprintf(path, sizeof path, "%s/cubes_PRED/z%05d_y%05d_x%05d.tif", odir_l, oz + cz * C, oy + cy * C, ox + cx * C);
            ves_unlink(path);
        }
        if (hc_run(&src, odir_l, 3, 1, 1) != 0) { fprintf(stderr, "  grid case: layered run failed\n"); fails++; }
        else fails += hc_same_cubes(a, odir, odir_l, oz, oy, ox, C, "layered");
        snprintf(path, sizeof path, "%s/hysteresis_report.json", odir_l);
        ves_unlink(path);
    }
    size_t differ = 0, added = 0;
    for (int cz = 0; cz < 2 && !fails; cz++) for (int cy = 0; cy < 2; cy++) for (int cx = 0; cx < 2; cx++) {
        char id[64];
        uint8_t *got = NULL;
        int d = 0, h = 0, w = 0;
        snprintf(id, sizeof id, "z%05d_y%05d_x%05d", oz + cz * C, oy + cy * C, ox + cx * C);
        snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", odir, id);
        if (TiffIO_load(a, path, &got, &d, &h, &w) != 0 || d != C || h != C || w != C) { fails++; continue; }
        for (int z = 0; z < C; z++) for (int y = 0; y < C; y++) for (int x = 0; x < C; x++) {
            const size_t gi = ((size_t)(cz * C + z) * S + (size_t)(cy * C + y)) * S + (size_t)(cx * C + x);
            const uint8_t v = got[((size_t)z * C + (size_t)y) * C + (size_t)x];
            /* (2026-11-25) the tool writes a binary 0/255 grid; the whole-volume reference marks grown voxels 128 */
            const int bad = (v != 0 && v != 255) || ((v != 0) != (ref[gi] != 0));
            if (bad && differ < 8)
                fprintf(stderr, "    differs at volume (%d,%d,%d): cube %d, volume %d\n",
                        cz * C + z, cy * C + y, cx * C + x, v, ref[gi]);
            differ += (size_t)bad;
            added += v && !strong[gi];
        }
    }
    const uint8_t mid = ref[((size_t)40 * S + 48) * S + 48];
    if (ref[((size_t)20 * S + 48) * S + 36] != 0) {
        fprintf(stderr, "  grid case %s: the speck grew\n", loop ? "loop" : "apart");
        fails++;
    }
    if (differ || added == 0) { fprintf(stderr, "  grid case %s: %zu voxels differ from the volume, %zu added\n",
                                        loop ? "loop" : "apart", differ, added); fails++; }
    if (loop ? (ncomp != 2 || mid != PRED_GROWN_VALUE) : (ncomp != 3 || mid != 0)) {
        fprintf(stderr, "  grid case %s: %zu components, face-middle voxel %d\n", loop ? "loop" : "apart", ncomp, mid);
        fails++;
    }
    snprintf(path, sizeof path, "%s/hysteresis_report.json", odir);
    FILE *f = fopen(path, "r");
    if (!f) fails++;
    else {   /* every backslash inside a string is a valid JSON escape; strings close */
        int ch = 0, in_str = 0, bad = 0;
        while ((ch = fgetc(f)) != EOF) {
            if (!in_str) { if (ch == '"') in_str = 1; continue; }
            if (ch == '"') in_str = 0;
            else if (ch == '\\') {
                const int e = fgetc(f);
                if (e == EOF || !strchr("\"\\/bfnrtu", e)) bad = 1;
            } else if (ch < 0x20) bad = 1;
        }
        fclose(f);
        if (bad || in_str) { fprintf(stderr, "  grid case: report is not valid JSON text\n"); fails++; }
    }
    snprintf(path, sizeof path, "%s/hysteresis_report.json", odir);
    ves_unlink(path);
    Arena_dispose(&a);
    return fails;
}

/* (2026-11-25) The uint8 zarr source with the confident mask from its probability: the loop case's field quantised to
 * round(255 p) in chunks on the cube lattice (one cube's chunk absent, its field zero), the mask p >= 0.35 of v / 255,
 * the cube ids from a present.json; in memory and layered, against the whole-volume computation on the same field. */
static int hc_zarr_case(const char *dir)
{
    enum { C = 48, S = 96 };
    const int oz = 21 * C, oy = 42 * C, ox = 85 * C;
    const size_t N = (size_t)S * S * S;
    int fails = 0;
    char base[1100], zdir[1200], list[1200], om[1200], ol[1200], path[1400];
    snprintf(base, sizeof base, "%s/pred_hysteresis_zarr", dir);
    snprintf(zdir, sizeof zdir, "%s/prob.zarr", base);
    snprintf(list, sizeof list, "%s/present.json", base);
    snprintf(om, sizeof om, "%s/out_memory", base);
    snprintf(ol, sizeof ol, "%s/out_layered", base);
    ves_mkdir(base); ves_mkdir(zdir);
    Arena_T a = Arena_new_sized((size_t)64 << 20);
    float *p = (float *)ARENA_CALLOC(a, N, sizeof *p);
    hc_paint(p, S, 0, 40.0f, 2, 0, 30, 0.95f, 0.95f, 1.5f);
    hc_paint(p, S, 0, 40.0f, 2, 30, 36, 0.95f, 0.28f, 1.5f);
    hc_paint(p, S, 0, 40.0f, 2, 36, 60, 0.28f, 0.28f, 1.5f);
    hc_paint(p, S, 0, 40.0f, 2, 60, 66, 0.28f, 0.95f, 1.5f);
    hc_paint(p, S, 0, 40.0f, 2, 66, 96, 0.95f, 0.95f, 1.5f);
    hc_paint(p, S, 2, 10.0f, 0, 40, 92, 0.95f, 0.95f, 1.5f);
    hc_paint(p, S, 0, 91.0f, 2, 10, 87, 0.95f, 0.95f, 1.5f);
    hc_paint(p, S, 2, 86.0f, 0, 40, 92, 0.95f, 0.95f, 1.5f);
    uint8_t *p8 = (uint8_t *)ARENA_ALLOC(a, N);
    for (size_t i = 0; i < N; i++) {
        const int z = (int)(i / ((size_t)S * S)), y = (int)((i / S) % S), x = (int)(i % S);
        const float v = z >= C && y >= C && x >= C ? 0.0f : p[i] * 255.0f;   /* the last cube: absent, zero */
        p8[i] = (uint8_t)(v <= 0.0f ? 0 : v >= 255.0f ? 255 : (int)lrintf(v));
    }
    FILE *f = NULL;
    snprintf(path, sizeof path, "%s/.zarray", zdir);
    if ((f = fopen(path, "wb")) == NULL) fails++;
    else {
        fprintf(f, "{\"shape\": [4096, 4096, 8192], \"chunks\": [%d, %d, %d], \"dtype\": \"|u1\", \"fill_value\": 0, "
                   "\"order\": \"C\", \"filters\": null, \"dimension_separator\": \"/\", \"compressor\": null, "
                   "\"zarr_format\": 2}", C, C, C);
        fclose(f);
    }
    if ((f = fopen(list, "wb")) == NULL) fails++;
    else fputc('[', f);
    uint8_t *chunk = (uint8_t *)ARENA_ALLOC(a, (size_t)C * C * C);
    for (int cz = 0; cz < 2; cz++) for (int cy = 0; cy < 2; cy++) for (int cx = 0; cx < 2; cx++) {
        const int z0 = oz + cz * C, y0 = oy + cy * C, x0 = ox + cx * C;
        if (f) fprintf(f, "%s\"z%05d_y%05d_x%05d\"", cz + cy + cx ? ", " : "", z0, y0, x0);
        snprintf(path, sizeof path, "%s/cubes_PRED/z%05d_y%05d_x%05d.tif", om, z0, y0, x0); ves_unlink(path);
        snprintf(path, sizeof path, "%s/cubes_PRED/z%05d_y%05d_x%05d.tif", ol, z0, y0, x0); ves_unlink(path);
        snprintf(path, sizeof path, "%s/%d", zdir, z0 / C); ves_mkdir(path);
        snprintf(path, sizeof path, "%s/%d/%d", zdir, z0 / C, y0 / C); ves_mkdir(path);
        snprintf(path, sizeof path, "%s/%d/%d/%d", zdir, z0 / C, y0 / C, x0 / C);
        ves_unlink(path);
        if (cz && cy && cx) continue;                                      /* absent chunk */
        for (int z = 0; z < C; z++) for (int y = 0; y < C; y++) for (int x = 0; x < C; x++)
            chunk[((size_t)z * C + (size_t)y) * C + (size_t)x] =
                p8[((size_t)(cz * C + z) * S + (size_t)(cy * C + y)) * S + (size_t)(cx * C + x)];
        FILE *g = fopen(path, "wb");
        if (!g || fwrite(chunk, 1, (size_t)C * C * C, g) != (size_t)C * C * C) fails++;
        if (g) fclose(g);
    }
    if (f) { fputs("]\n", f); fclose(f); }
    /* the whole-volume reference on the same quantised field */
    HysteresisParams hp;
    Hysteresis_default_params(&hp);
    float *pq = (float *)ARENA_ALLOC(a, N * sizeof *pq);
    uint8_t *strong = (uint8_t *)ARENA_ALLOC(a, N);
    for (size_t i = 0; i < N; i++) { pq[i] = (float)p8[i] / 255.0f; strong[i] = pq[i] >= 0.35f ? 255 : 0; }
    int32_t *lab = (int32_t *)ARENA_ALLOC(a, N * sizeof *lab);
    uint8_t *ref = (uint8_t *)ARENA_ALLOC(a, N);
    size_t ncomp = 0;
    HysteresisStats st;
    if (Hysteresis_label6(a, strong, S, S, S, lab, &ncomp) != 0 ||
        Hysteresis_grow(a, lab, NULL, pq, NULL, S, S, S, &hp, ref, &st) != 0) fails++;
    const HcSource src = { NULL, zdir, NULL, 0.35f, list };
    if (hc_zarr_chunk(zdir) != C) { fprintf(stderr, "  zarr case: .zarray not read as %d^3 uint8 chunks\n", C); fails++; }
    if (hc_run(&src, om, 2, 1, 0) != 0) { fprintf(stderr, "  zarr case: in-memory run failed\n"); fails++; }
    if (hc_run(&src, ol, 3, 1, 1) != 0) { fprintf(stderr, "  zarr case: layered run failed\n"); fails++; }
    size_t differ = 0, added = 0;
    for (int cz = 0; cz < 2 && !fails; cz++) for (int cy = 0; cy < 2; cy++) for (int cx = 0; cx < 2; cx++) {
        uint8_t *got = NULL;
        int d = 0, h = 0, w = 0;
        snprintf(path, sizeof path, "%s/cubes_PRED/z%05d_y%05d_x%05d.tif", om, oz + cz * C, oy + cy * C, ox + cx * C);
        if (TiffIO_load(a, path, &got, &d, &h, &w) != 0 || d != C || h != C || w != C) { fails++; continue; }
        for (int z = 0; z < C; z++) for (int y = 0; y < C; y++) for (int x = 0; x < C; x++) {
            const size_t gi = ((size_t)(cz * C + z) * S + (size_t)(cy * C + y)) * S + (size_t)(cx * C + x);
            const uint8_t v = got[((size_t)z * C + (size_t)y) * C + (size_t)x];
            differ += (v != 0 && v != 255) || ((v != 0) != (ref[gi] != 0));
            added += v && !strong[gi];
        }
    }
    if (!fails) fails += hc_same_cubes(a, om, ol, oz, oy, ox, C, "zarr case layered");
    if (differ || added == 0) { fprintf(stderr, "  zarr case: %zu voxels differ from the volume, %zu added\n", differ, added); fails++; }
    snprintf(path, sizeof path, "%s/hysteresis_report.json", om); ves_unlink(path);
    snprintf(path, sizeof path, "%s/hysteresis_report.json", ol); ves_unlink(path);
    Arena_dispose(&a);
    fprintf(stderr, "  pred_hysteresis uint8 zarr source (2026-11-25): mask from p >= 0.35, an absent chunk, the cube list; "
            "in memory and layered against the whole volume: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

static int hc_selftest(const char *dir)
{
    int fails = Hysteresis_selftest();
    fails += TiffIO_selftest(dir) != 0;
    const int g0 = hc_grid_case(dir, 0), g1 = hc_grid_case(dir, 1);
    fprintf(stderr, "  pred_hysteresis grid cases: %s\n", g0 + g1 ? "FAIL" : "exact against the whole volume, layered too");
    fails += g0 + g1;
    fails += hc_zarr_case(dir);
    fprintf(stderr, "pred_hysteresis selftest: %s (%d failures)\n", fails ? "FAIL" : "all passed", fails);
    return fails;
}

int main(int argc, char **argv)
{
    if (argc == 3 && strcmp(argv[1], "--selftest") == 0) return hc_selftest(argv[2]) ? 3 : 0;
    HcSource src = { NULL, NULL, NULL, 0.0f, NULL };
    int threads = 0, layered = 0, bad = argc < 4;
    for (int i = 4; i < argc && !bad; i++) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prob-zarr") == 0 && i + 1 < argc) src.prob_zarr = argv[++i];
        else if (strcmp(argv[i], "--strong-threshold") == 0 && i + 1 < argc) src.strong_thr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--cube-list") == 0 && i + 1 < argc) src.cube_list = argv[++i];
        else if (strcmp(argv[i], "--layered") == 0) layered = 1;
        else bad = 1;
    }
    if (!bad) {
        src.prob_dir = strcmp(argv[1], "-") ? argv[1] : NULL;
        src.strong_dir = strcmp(argv[2], "-") ? argv[2] : NULL;
        bad = (!src.prob_dir == !src.prob_zarr) ||                       /* exactly one probability source */
              (src.strong_thr > 0.0f ? (src.strong_dir != NULL || !src.cube_list) : !src.strong_dir) ||
              (src.prob_zarr && hc_zarr_chunk(src.prob_zarr) <= 0) || !(src.strong_thr < 1.0f);
    }
    if (bad) {
        fprintf(stderr, "usage: pred_hysteresis <prob_dir|-> <strong_dir|-> <out_grid_dir> [--threads N] [--layered]\n"
                        "                       [--prob-zarr <uint8 zarr level>] [--strong-threshold T --cube-list present.json]\n"
                        "       pred_hysteresis --selftest <scratch_dir>\n"
                        "  one probability: <prob_dir> (float TIFFs) or --prob-zarr (prob_dir '-'); the confident mask:\n"
                        "  <strong_dir> TIFFs, or p >= T with the cube ids from present.json (strong_dir '-')\n");
        return 2;
    }
#ifdef _OPENMP
    if (threads <= 0) threads = omp_get_num_procs() / 2 > 0 ? omp_get_num_procs() / 2 : 1;
#endif
    return hc_run(&src, argv[3], threads, 0, layered);
}
