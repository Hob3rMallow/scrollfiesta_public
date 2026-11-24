#include "annotator_pack.h"
#include "arena.h"
#include "json_read.h"
#include "pipeline_constants.h"
#include "sha256.h"
#include "ves_platform.h"

#include <tiff.h>
#include <tiffio.h>
#include <zlib.h>

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <windows.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

/* ================================================================ fragments and turns */

/* A fragment: its crop [c0, r0, c1, r1] on the region, its source [s0, t0, s1, t1] on the sheet grid, its turn
 * (fragment_turn: the source mirrored left-right when flip, then turned rot degrees clockwise). */
typedef struct {
    long c0, r0, c1, r1, s0, t0, s1, t1;
    int rot, flip;
} ApFrag;

static int ap_identity(const ApFrag *f)
{
    return f->rot == 0 && !f->flip;
}

/* fragment_turn.source_to_crop_local: source-local (u, v) of an (h, w) block -> crop-local (x, y). */
static void ap_crop_local(long u, long v, long h, long w, int rot, int flip, long *x, long *y)
{
    if (flip) u = w - 1 - u;
    if (rot == 0) { *x = u; *y = v; }
    else if (rot == 90) { *x = h - 1 - v; *y = u; }
    else if (rot == 180) { *x = w - 1 - u; *y = h - 1 - v; }
    else { *x = v; *y = w - 1 - u; }
}

/* The source pixels [y0, y1) x [x0, x1) of a fragment (src: their values, row pitch spitch) onto the crop grid of
 * dest (row pitch pitch), through the fragment's turn. */
static void ap_place(uint8_t *dest, size_t pitch, const ApFrag *f, long y0, long y1, long x0, long x1,
                     const uint8_t *src, size_t spitch)
{
    const long bh = f->t1 - f->t0, bw = f->s1 - f->s0;
    if (ap_identity(f)) {
        for (long y = y0; y < y1; y++)
            memcpy(dest + (size_t)(f->r0 + y - f->t0) * pitch + (size_t)(f->c0 + x0 - f->s0),
                   src + (size_t)(y - y0) * spitch, (size_t)(x1 - x0));
        return;
    }
    for (long y = y0; y < y1; y++)
        for (long x = x0; x < x1; x++) {
            long cx = 0, cy = 0;
            ap_crop_local(x - f->s0, y - f->t0, bh, bw, f->rot, f->flip, &cx, &cy);
            dest[(size_t)(f->r0 + cy) * pitch + (size_t)(f->c0 + cx)] =
                src[(size_t)(y - y0) * spitch + (size_t)(x - x0)];
        }
}

/* Fill a fragment's whole crop with v (every layer when planes > 1, each plane plane_bytes apart). */
static void ap_fill_crop(uint8_t *dest, size_t pitch, size_t planes, size_t plane_bytes, const ApFrag *f, uint8_t v)
{
    for (size_t d = 0; d < planes; d++)
        for (long y = f->r0; y < f->r1; y++)
            memset(dest + d * plane_bytes + (size_t)y * pitch + (size_t)f->c0, v, (size_t)(f->c1 - f->c0));
}

/* ================================================================ uint8 TIFF windows */

/* One uint8 TIFF page read window by window: strips or tiles (any codec libtiff decodes), decoded units kept in a
 * small LRU cache. Not thread-safe; one per user. */
typedef struct {
    TIFF *tif;
    char path[2048];
    uint32_t W, H, uw, uh;          /* the image; a unit's (tile's or strip's) width and rows */
    int tiled;
    size_t unit_bytes, n_slots, tick;
    uint8_t *slots;                 /* n_slots x unit_bytes */
    int64_t *slot_unit;
    size_t *slot_used;
} ApTiff;

static void ap_tiff_close(ApTiff *t)
{
    if (t->tif) TIFFClose(t->tif);
    free(t->slots);
    free(t->slot_unit);
    free(t->slot_used);
    memset(t, 0, sizeof *t);
}

static int ap_tiff_open(ApTiff *t, const char *path, size_t cache_bytes)
{
    uint16_t bits = 0, spp = 0, fmt = SAMPLEFORMAT_UINT;
    uint32_t rps = 0;
    memset(t, 0, sizeof *t);
    snprintf(t->path, sizeof t->path, "%s", path);
    t->tif = TIFFOpen(path, "r");
    if (!t->tif) {
        fprintf(stderr, "[annotator_pack] cannot open the raster %s\n", path);
        return -1;
    }
    TIFFGetField(t->tif, TIFFTAG_IMAGEWIDTH, &t->W);
    TIFFGetField(t->tif, TIFFTAG_IMAGELENGTH, &t->H);
    TIFFGetFieldDefaulted(t->tif, TIFFTAG_BITSPERSAMPLE, &bits);
    TIFFGetFieldDefaulted(t->tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetFieldDefaulted(t->tif, TIFFTAG_SAMPLEFORMAT, &fmt);
    if (bits != 8 || spp != 1 || (fmt != SAMPLEFORMAT_UINT && fmt != SAMPLEFORMAT_VOID) || !t->W || !t->H) {
        fprintf(stderr, "[annotator_pack] %s is not a uint8 single-sample page (%u bits, %u samples)\n", path,
                (unsigned)bits, (unsigned)spp);
        ap_tiff_close(t);
        return -1;
    }
    t->tiled = TIFFIsTiled(t->tif);
    if (t->tiled) {
        TIFFGetField(t->tif, TIFFTAG_TILEWIDTH, &t->uw);
        TIFFGetField(t->tif, TIFFTAG_TILELENGTH, &t->uh);
    } else {
        TIFFGetFieldDefaulted(t->tif, TIFFTAG_ROWSPERSTRIP, &rps);
        if (rps == 0 || rps > t->H) rps = t->H;
        t->uw = t->W;
        t->uh = rps;
    }
    if (!t->uw || !t->uh) {
        fprintf(stderr, "[annotator_pack] %s: no strip or tile size\n", path);
        ap_tiff_close(t);
        return -1;
    }
    t->unit_bytes = (size_t)t->uw * t->uh;
    t->n_slots = cache_bytes / t->unit_bytes;
    if (t->n_slots < 2) t->n_slots = 2;
    if (t->n_slots > 4096) t->n_slots = 4096;
    t->slots = (uint8_t *)malloc(t->n_slots * t->unit_bytes);
    t->slot_unit = (int64_t *)malloc(t->n_slots * sizeof *t->slot_unit);
    t->slot_used = (size_t *)calloc(t->n_slots, sizeof *t->slot_used);
    if (!t->slots || !t->slot_unit || !t->slot_used) {
        fprintf(stderr, "[annotator_pack] %s: out of memory for %zu decoded units\n", path, t->n_slots);
        ap_tiff_close(t);
        return -1;
    }
    for (size_t i = 0; i < t->n_slots; i++) t->slot_unit[i] = -1;
    return 0;
}

static const uint8_t *ap_tiff_unit(ApTiff *t, uint32_t unit)
{
    size_t best = 0;
    uint8_t *buf = NULL;
    tmsize_t n = 0;
    for (size_t i = 0; i < t->n_slots; i++)
        if (t->slot_unit[i] == (int64_t)unit) {
            t->slot_used[i] = ++t->tick;
            return t->slots + i * t->unit_bytes;
        }
    for (size_t i = 1; i < t->n_slots; i++)
        if (t->slot_used[i] < t->slot_used[best]) best = i;
    buf = t->slots + best * t->unit_bytes;
    n = t->tiled ? TIFFReadEncodedTile(t->tif, unit, buf, (tmsize_t)t->unit_bytes)
                 : TIFFReadEncodedStrip(t->tif, unit, buf, (tmsize_t)t->unit_bytes);
    if (n < 0) {
        fprintf(stderr, "[annotator_pack] %s: cannot decode %s %u\n", t->path, t->tiled ? "tile" : "strip",
                (unsigned)unit);
        t->slot_unit[best] = -1;
        return NULL;
    }
    t->slot_unit[best] = (int64_t)unit;
    t->slot_used[best] = ++t->tick;
    return buf;
}

/* The page's [r0, r1) x [c0, c1) (inside the image) into dst (row pitch pitch). */
static int ap_tiff_rect(ApTiff *t, size_t r0, size_t r1, size_t c0, size_t c1, uint8_t *dst, size_t pitch)
{
    for (size_t uy = r0 / t->uh; uy * t->uh < r1; uy++) {
        const size_t y0 = r0 > uy * t->uh ? r0 : uy * t->uh;
        const size_t y1 = r1 < (uy + 1) * t->uh ? r1 : (uy + 1) * t->uh;
        for (size_t ux = c0 / t->uw; ux * t->uw < c1; ux++) {
            const size_t x0 = c0 > ux * t->uw ? c0 : ux * t->uw;
            const size_t x1 = c1 < (ux + 1) * t->uw ? c1 : (ux + 1) * t->uw;
            const uint32_t unit = t->tiled ? TIFFComputeTile(t->tif, (uint32_t)x0, (uint32_t)y0, 0, 0) : (uint32_t)uy;
            const uint8_t *u = ap_tiff_unit(t, unit);
            if (!u) return -1;
            for (size_t y = y0; y < y1; y++)
                memcpy(dst + (y - r0) * pitch + (x0 - c0), u + (y - uy * t->uh) * t->uw + (x0 - ux * t->uw), x1 - x0);
        }
    }
    return 0;
}

/* ================================================================ rasters */

/* A part of a raster: a block mask's block (rows x cols at col0) or an appended close-up window (col0, its TIFF's
 * own size, from row 0). Opened on first use; at most AP_OPEN_PARTS stay open. */
typedef struct {
    size_t col0, rows, cols;
    char path[2048];
    ApTiff t;
    int open;
    size_t used;
} ApPart;

#define AP_OPEN_PARTS 8

typedef struct {
    size_t H, W;                    /* the logical shape: what to_crop clips to */
    int has_tiff;                   /* a TIFF page (else a block-mask manifest) */
    ApTiff base;
    size_t bH, bW;                  /* the base's own shape */
    ApPart *blocks;
    size_t n_blocks;
    ApPart *app;                    /* close-up windows (Appended), in order: a later one on top */
    size_t n_app;
    size_t tick, cache_bytes;
} ApRaster;

static int ap_part_open(ApRaster *r, ApPart *p, int check_shape)
{
    if (p->open) {
        p->used = ++r->tick;
        return 0;
    }
    size_t opened = 0, lru = SIZE_MAX;
    ApPart *victim = NULL;
    ApPart *lists[2] = {r->blocks, r->app};
    size_t counts[2] = {r->n_blocks, r->n_app};
    for (size_t l = 0; l < 2; l++)
        for (size_t i = 0; i < counts[l]; i++)
            if (lists[l][i].open) {
                opened++;
                if (lists[l][i].used < lru) { lru = lists[l][i].used; victim = &lists[l][i]; }
            }
    if (opened >= AP_OPEN_PARTS && victim) {
        ap_tiff_close(&victim->t);
        victim->open = 0;
    }
    if (ap_tiff_open(&p->t, p->path, r->cache_bytes / AP_OPEN_PARTS)) return -1;
    if (check_shape && (p->t.H != p->rows || p->t.W != p->cols)) {
        fprintf(stderr, "[annotator_pack] %s: block mask changed shape (%u x %u, the manifest says %zu x %zu)\n",
                p->path, (unsigned)p->t.H, (unsigned)p->t.W, p->rows, p->cols);
        ap_tiff_close(&p->t);
        return -1;
    }
    p->open = 1;
    p->used = ++r->tick;
    return 0;
}

static void ap_raster_close(ApRaster *r)
{
    if (r->has_tiff) ap_tiff_close(&r->base);
    for (size_t i = 0; i < r->n_blocks; i++) if (r->blocks[i].open) ap_tiff_close(&r->blocks[i].t);
    for (size_t i = 0; i < r->n_app; i++) if (r->app[i].open) ap_tiff_close(&r->app[i].t);
    free(r->blocks);
    free(r->app);
    memset(r, 0, sizeof *r);
}

static int ap_json_size(const JsonValue *v, size_t *out)
{
    double d = Json_as_double(v, -1.0);
    if (Json_type(v) != JSON_NUMBER || d < 0.0 || d > 9.0e15 || d != (double)(size_t)d) return -1;
    *out = (size_t)d;
    return 0;
}

static int ap_part_cmp(const void *a, const void *b)
{
    const ApPart *p = a, *q = b;
    return p->col0 < q->col0 ? -1 : p->col0 > q->col0 ? 1 : 0;
}

/* RASTER = {"tiff": path} | {"blocks": {"shape": [H, W], "blocks": [[col0, rows, cols, path], ...]}},
 * plus "appended": [[col0, path], ...]. */
static int ap_raster_open(ApRaster *r, const JsonValue *spec, size_t cache_bytes)
{
    const JsonValue *tiff = Json_object_get(spec, "tiff"), *blocks = Json_object_get(spec, "blocks");
    const JsonValue *app = Json_object_get(spec, "appended");
    memset(r, 0, sizeof *r);
    r->cache_bytes = cache_bytes;
    if (tiff && Json_as_string(tiff)) {
        if (ap_tiff_open(&r->base, Json_as_string(tiff), cache_bytes)) return -1;
        r->has_tiff = 1;
        r->bH = r->base.H;
        r->bW = r->base.W;
    } else if (blocks && Json_type(blocks) == JSON_OBJECT) {
        const JsonValue *shape = Json_object_get(blocks, "shape"), *list = Json_object_get(blocks, "blocks");
        size_t end = 0;
        if (Json_array_len(shape) != 2 || ap_json_size(Json_array_get(shape, 0), &r->bH) ||
            ap_json_size(Json_array_get(shape, 1), &r->bW) || Json_type(list) != JSON_ARRAY) {
            fprintf(stderr, "[annotator_pack] a block-mask raster needs shape [H, W] and blocks\n");
            return -1;
        }
        r->n_blocks = Json_array_len(list);
        r->blocks = (ApPart *)calloc(r->n_blocks + 1, sizeof *r->blocks);
        if (!r->blocks) return -1;
        for (size_t i = 0; i < r->n_blocks; i++) {
            const JsonValue *b = Json_array_get(list, i);
            ApPart *p = &r->blocks[i];
            const char *path = Json_as_string(Json_array_get(b, 3));
            if (Json_array_len(b) != 4 || ap_json_size(Json_array_get(b, 0), &p->col0) ||
                ap_json_size(Json_array_get(b, 1), &p->rows) || ap_json_size(Json_array_get(b, 2), &p->cols) ||
                !path) {
                fprintf(stderr, "[annotator_pack] block-mask block %zu is not [col0, rows, cols, path]\n", i);
                ap_raster_close(r);
                return -1;
            }
            snprintf(p->path, sizeof p->path, "%s", path);
        }
        qsort(r->blocks, r->n_blocks, sizeof *r->blocks, ap_part_cmp);
        for (size_t i = 0; i < r->n_blocks; i++) {          /* block_mask.BlockMask's manifest checks */
            const ApPart *p = &r->blocks[i];
            if (p->col0 < end || !p->rows || !p->cols || p->rows > r->bH || p->col0 + p->cols > r->bW) {
                fprintf(stderr, "[annotator_pack] overlapping or out-of-bounds mask block at column %zu\n", p->col0);
                ap_raster_close(r);
                return -1;
            }
            end = p->col0 + p->cols;
        }
    } else {
        fprintf(stderr, "[annotator_pack] a raster is {\"tiff\": path} or {\"blocks\": ...}\n");
        return -1;
    }
    r->H = r->bH;
    r->W = r->bW;
    if (app && Json_type(app) == JSON_ARRAY && Json_array_len(app)) {
        r->n_app = Json_array_len(app);
        r->app = (ApPart *)calloc(r->n_app, sizeof *r->app);
        if (!r->app) { ap_raster_close(r); return -1; }
        for (size_t i = 0; i < r->n_app; i++) {
            const JsonValue *b = Json_array_get(app, i);
            ApPart *p = &r->app[i];
            const char *path = Json_as_string(Json_array_get(b, 1));
            if (Json_array_len(b) != 2 || ap_json_size(Json_array_get(b, 0), &p->col0) || !path) {
                fprintf(stderr, "[annotator_pack] appended window %zu is not [col0, path]\n", i);
                ap_raster_close(r);
                return -1;
            }
            snprintf(p->path, sizeof p->path, "%s", path);
            if (ap_part_open(r, p, 0)) { ap_raster_close(r); return -1; }
            p->rows = p->t.H;
            p->cols = p->t.W;
            if (p->rows > r->H) r->H = p->rows;              /* Appended.shape: the max over base and windows */
            if (p->col0 + p->cols > r->W) r->W = p->col0 + p->cols;
        }
    }
    return 0;
}

/* raster[r0:r1, c0:c1] (zero where no source covers it) into dst (row pitch pitch): the base, then each appended
 * window on top (readerv2_annotate.Appended / block_mask.BlockMask). */
static int ap_raster_rect(ApRaster *r, size_t r0, size_t r1, size_t c0, size_t c1, uint8_t *dst, size_t pitch)
{
    for (size_t y = r0; y < r1; y++) memset(dst + (y - r0) * pitch, 0, c1 - c0);
    if (r->has_tiff) {
        const size_t b1 = r1 < r->bH ? r1 : r->bH, a1 = c1 < r->bW ? c1 : r->bW;
        if (r0 < b1 && c0 < a1 && ap_tiff_rect(&r->base, r0, b1, c0, a1, dst, pitch)) return -1;
    } else {
        const size_t cb = c1 < r->bW ? c1 : r->bW, rb = r1 < r->bH ? r1 : r->bH;
        for (size_t i = 0; i < r->n_blocks && r0 < rb; i++) {
            ApPart *p = &r->blocks[i];
            const size_t a = c0 > p->col0 ? c0 : p->col0, z = cb < p->col0 + p->cols ? cb : p->col0 + p->cols;
            const size_t bottom = rb < p->rows ? rb : p->rows;
            if (p->col0 >= cb) break;
            if (a >= z || bottom <= r0) continue;
            if (ap_part_open(r, p, 1) ||
                ap_tiff_rect(&p->t, r0, bottom, a - p->col0, z - p->col0, dst + (a - c0), pitch)) return -1;
        }
    }
    for (size_t i = 0; i < r->n_app; i++) {
        ApPart *p = &r->app[i];
        const size_t a0 = c0 > p->col0 ? c0 : p->col0, a1 = c1 < p->col0 + p->cols ? c1 : p->col0 + p->cols;
        const size_t b1 = r1 < p->rows ? r1 : p->rows;
        if (a0 >= a1 || r0 >= b1) continue;
        if (ap_part_open(r, p, 0) ||
            ap_tiff_rect(&p->t, r0, b1, a0 - p->col0, a1 - p->col0, dst + (a0 - c0), pitch)) return -1;
    }
    return 0;
}

/* readerv2_annotate.to_crop: the raster moved onto the (h, w) crop grid through the fragments in order (a later one
 * overwrites an earlier one; a turned fragment takes its whole source block, zeros past the raster); 0 elsewhere. */
static int ap_to_crop(ApRaster *r, const ApFrag *frs, size_t nf, size_t w, size_t h, uint8_t *out)
{
    memset(out, 0, w * h);
    for (size_t i = 0; i < nf; i++) {
        const ApFrag *f = &frs[i];
        const long a1 = f->s1 < (long)r->W ? f->s1 : (long)r->W, b1 = f->t1 < (long)r->H ? f->t1 : (long)r->H;
        if (!(f->s0 < a1 && f->t0 < b1)) continue;
        if (ap_identity(f)) {
            if (ap_raster_rect(r, (size_t)f->t0, (size_t)b1, (size_t)f->s0, (size_t)a1,
                               out + (size_t)f->r0 * w + (size_t)f->c0, w)) return -1;
        } else {
            const size_t bw = (size_t)(f->s1 - f->s0), bh = (size_t)(f->t1 - f->t0);
            uint8_t *block = (uint8_t *)calloc(bw * bh, 1);
            int rc = 0;
            if (!block) return -1;
            rc = ap_raster_rect(r, (size_t)f->t0, (size_t)b1, (size_t)f->s0, (size_t)a1, block, bw);
            if (!rc) ap_place(out, w, f, f->t0, f->t1, f->s0, f->s1, block, bw);
            free(block);
            if (rc) return -1;
        }
    }
    return 0;
}

/* ================================================================ the sheet volume */

typedef struct {
    char dir[2048];
    size_t D, H, W, ch, cw;
    char sep;
    uint8_t fill;
} ApVolume;

static int ap_string_is(const JsonValue *v, const char *want)
{
    const char *s = v ? Json_as_string(v) : NULL;
    return s && strcmp(s, want) == 0;
}

/* readerv2_annotate.one_pass_ready: uncompressed uint8 Zarr v2, C order, chunks holding the whole depth. */
static int ap_volume_open(ApVolume *v, const char *dir)
{
    char path[2100];
    const char *err = NULL;
    const JsonValue *m = NULL, *shape = NULL, *chunks = NULL, *sep = NULL, *fill = NULL;
    size_t cz = 0;
    int rc = -1;
    Arena_T arena = Arena_new_sized(1 << 16);
    memset(v, 0, sizeof *v);
    snprintf(v->dir, sizeof v->dir, "%s", dir);
    snprintf(path, sizeof path, "%s/.zarray", dir);
    m = Json_parse_file(arena, path, &err);
    if (m) {
        shape = Json_object_get(m, "shape");
        chunks = Json_object_get(m, "chunks");
        sep = Json_object_get(m, "dimension_separator");
        fill = Json_object_get(m, "fill_value");
    }
    if (!m || Json_member_long(m, "zarr_format", 0) != 2 || !ap_string_is(Json_object_get(m, "dtype"), "|u1") ||
        Json_type(Json_object_get(m, "compressor")) != JSON_NULL ||
        (Json_object_get(m, "filters") && Json_type(Json_object_get(m, "filters")) != JSON_NULL) ||
        (Json_object_get(m, "order") && !ap_string_is(Json_object_get(m, "order"), "C")) ||
        Json_array_len(shape) != 3 || Json_array_len(chunks) != 3 || ap_json_size(Json_array_get(shape, 0), &v->D) ||
        ap_json_size(Json_array_get(shape, 1), &v->H) || ap_json_size(Json_array_get(shape, 2), &v->W) ||
        ap_json_size(Json_array_get(chunks, 0), &cz) || ap_json_size(Json_array_get(chunks, 1), &v->ch) ||
        ap_json_size(Json_array_get(chunks, 2), &v->cw) || cz != v->D || !v->D || !v->ch || !v->cw ||
        (sep && Json_type(sep) != JSON_NULL && !ap_string_is(sep, ".") && !ap_string_is(sep, "/"))) {
        fprintf(stderr, "[annotator_pack] %s: not an uncompressed uint8 Zarr v2 sheet volume with whole-depth chunks "
                        "(%s)\n", path, err ? err : "metadata");
        goto done;
    }
    v->sep = ap_string_is(sep, "/") ? '/' : '.';
    v->fill = (uint8_t)(fill && Json_type(fill) == JSON_NUMBER ? Json_as_long(fill, 0) : 0);
    rc = 0;
done:
    Arena_dispose(&arena);
    return rc;
}

static void ap_chunk_path(const ApVolume *v, size_t cy, size_t cx, char *out, size_t cap)
{
    snprintf(out, cap, "%s/0%c%zu%c%zu", v->dir, v->sep, cy, v->sep, cx);
}

/* The chunk file's id (NTFS file index / st_ino: the order its creator wrote it), 0 and *exists 0 for none. */
#ifdef _WIN32
typedef struct {
    LARGE_INTEGER FileId, CreationTime, LastAccessTime, LastWriteTime, ChangeTime, AllocationSize, EndOfFile;
    ULONG FileAttributes, ReparseTag, NumberOfLinks;
    ACCESS_MASK EffectiveAccess;
} ApFileStat;                               /* FILE_STAT_INFORMATION (FileStatByNameInfo = 0) */
typedef BOOL (WINAPI *ApStatByName)(PCWSTR, int, PVOID, ULONG);
static ApStatByName ap_stat_by_name(void)
{
    static volatile LONG ready = 0;
    static ApStatByName fn = NULL;
    if (!ready) {
        HMODULE k = GetModuleHandleA("kernelbase.dll");
        ApStatByName f = k ? (ApStatByName)(void (*)(void))GetProcAddress(k, "GetFileInformationByName") : NULL;
        fn = f;
        InterlockedExchange(&ready, 1);
    }
    return fn;
}
#endif

static uint64_t ap_file_id(const char *path, int *exists)
{
#ifdef _WIN32
    ApStatByName byname = ap_stat_by_name();
    *exists = 0;
    if (byname) {
        wchar_t wpath[2100];
        ApFileStat st;
        if (MultiByteToWideChar(CP_ACP, 0, path, -1, wpath, 2100) > 0) {
            if (byname(wpath, 0, &st, (ULONG)sizeof st)) {
                *exists = 1;
                return (uint64_t)st.FileId.QuadPart;
            }
            if (GetLastError() == ERROR_FILE_NOT_FOUND || GetLastError() == ERROR_PATH_NOT_FOUND) return 0;
        }
    }
    {
        HANDLE h = CreateFileA(path, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
        BY_HANDLE_FILE_INFORMATION info;
        uint64_t id = 0;
        if (h == INVALID_HANDLE_VALUE) return 0;
        if (GetFileInformationByHandle(h, &info)) {
            *exists = 1;
            id = ((uint64_t)info.nFileIndexHigh << 32) | info.nFileIndexLow;
        }
        CloseHandle(h);
        return id;
    }
#else
    struct stat st;
    *exists = stat(path, &st) == 0;
    return *exists ? (uint64_t)st.st_ino : 0;
#endif
}

/* bytes of a chunk file from offset, the file exactly `size` bytes long (np.fromfile(...).reshape(D, ch, cw)).
 * 1 = no such file (the fill value), 0 = read, -1 = error. */
static int ap_read_at(const char *path, uint64_t size, uint64_t offset, uint8_t *buf, size_t bytes)
{
    FILE *f = fopen(path, "rb");
    int ok = 0;
    if (!f) return errno == ENOENT ? 1 : -1;
#ifdef _WIN32
    {
        struct _stat64 st;
        ok = _fstat64(_fileno(f), &st) == 0 && (uint64_t)st.st_size == size;
    }
    ok = ok && _fseeki64(f, (long long)offset, SEEK_SET) == 0;
#else
    {
        struct stat st;
        ok = fstat(fileno(f), &st) == 0 && (uint64_t)st.st_size == size;
    }
    ok = ok && fseeko(f, (off_t)offset, SEEK_SET) == 0;
#endif
    ok = ok && fread(buf, 1, bytes, f) == bytes;
    fclose(f);
    if (!ok) fprintf(stderr, "[annotator_pack] %s is not a chunk of %llu bytes (read %zu at %llu)\n", path,
                     (unsigned long long)size, bytes, (unsigned long long)offset);
    return ok ? 0 : -1;
}

/* ================================================================ regions */

typedef struct {
    const char *name, *dir, *volume, *mode, *ct_view;
    const JsonValue *mask, *ct_page;
    size_t w, h;
    ApFrag *frs;
    size_t nf;
    int window, disjoint, needs_volume;
    uint8_t *dest;              /* the read volume: the stack (D x h x w) or the window's CT view (h x w) */
    ApVolume vol;
} ApRegion;

/* The centre layers of a CT view: [lo, hi) about D / 2. */
static void ap_ct_layers(size_t D, size_t *lo, size_t *hi)
{
    const size_t c = D / 2;
    *lo = c >= ANNOTATOR_PACK_CT_HALF ? c - ANNOTATOR_PACK_CT_HALF : 0;
    *hi = c + ANNOTATOR_PACK_CT_HALF + 1 < D ? c + ANNOTATOR_PACK_CT_HALF + 1 : D;
}

/* A chunk's part of one fragment (global source rows [y0, y1), columns [x0, x1)) into the region's destination.
 * chunk: the D x ch x cw chunk (stack mode) or its CT span already reduced to ch x cw maxima (window mode). */
static void ap_scatter(ApRegion *g, const ApFrag *f, size_t cy, size_t cx, const uint8_t *chunk, int ct_only)
{
    const ApVolume *v = &g->vol;
    const long gy0 = (long)(cy * v->ch), gx0 = (long)(cx * v->cw);
    const long y0 = f->t0 > gy0 ? f->t0 : gy0, y1 = f->t1 < gy0 + (long)v->ch ? f->t1 : gy0 + (long)v->ch;
    const long x0 = f->s0 > gx0 ? f->s0 : gx0, x1 = f->s1 < gx0 + (long)v->cw ? f->s1 : gx0 + (long)v->cw;
    if (y0 >= y1 || x0 >= x1) return;
    if (ct_only) {
        ap_place(g->dest, g->w, f, y0, y1, x0, x1, chunk + (size_t)(y0 - gy0) * v->cw + (size_t)(x0 - gx0), v->cw);
        return;
    }
    for (size_t d = 0; d < v->D; d++)
        ap_place(g->dest + d * g->w * g->h, g->w, f, y0, y1, x0, x1,
                 chunk + (d * v->ch + (size_t)(y0 - gy0)) * v->cw + (size_t)(x0 - gx0), v->cw);
}

/* The CT span of a chunk read from file (layers [lo, hi)) reduced to its per-pixel maximum, in place. */
static void ap_span_max(uint8_t *span, size_t layers, size_t px)
{
    for (size_t d = 1; d < layers; d++) {
        const uint8_t *s = span + d * px;
        for (size_t i = 0; i < px; i++)
            if (s[i] > span[i]) span[i] = s[i];
    }
}

/* Read one chunk for the destination's mode into buf: the whole chunk, or the CT span reduced to its maximum.
 * 1 = absent (the fill value), 0 = read, -1 = error. */
static int ap_read_chunk(const ApVolume *v, size_t cy, size_t cx, int ct_only, uint8_t *buf)
{
    char path[2200];
    size_t lo = 0, hi = 0;
    const size_t px = v->ch * v->cw;
    const uint64_t size = (uint64_t)v->D * px;
    int r = 0;
    ap_chunk_path(v, cy, cx, path, sizeof path);
    if (!ct_only) return ap_read_at(path, size, 0, buf, v->D * px);
    ap_ct_layers(v->D, &lo, &hi);
    r = ap_read_at(path, size, (uint64_t)lo * px, buf, (hi - lo) * px);
    if (r == 0) ap_span_max(buf, hi - lo, px);
    return r;
}

typedef struct {
    size_t cy, cx;
    uint32_t reg, frag;
} ApNeed;

typedef struct {
    size_t cy, cx, first, count;
    uint64_t id;
    int exists;
} ApChunk;

static int ap_need_cmp(const void *pa, const void *pb)
{
    const ApNeed *a = pa, *b = pb;
    if (a->cy != b->cy) return a->cy < b->cy ? -1 : 1;
    if (a->cx != b->cx) return a->cx < b->cx ? -1 : 1;
    if (a->reg != b->reg) return a->reg < b->reg ? -1 : 1;
    return a->frag < b->frag ? -1 : a->frag > b->frag ? 1 : 0;
}

static int ap_chunk_cmp(const void *pa, const void *pb)
{
    const ApChunk *a = pa, *b = pb;
    if (a->exists != b->exists) return a->exists ? -1 : 1;
    if (a->id != b->id) return a->id < b->id ? -1 : 1;
    if (a->cy != b->cy) return a->cy < b->cy ? -1 : 1;
    return a->cx < b->cx ? -1 : a->cx > b->cx ? 1 : 0;
}

typedef struct {
    size_t chunks, missing;
    uint64_t bytes;
    double seconds;
} ApPassStats;

/* readerv2_annotate.stacks_one_pass for the regions [first, first + n) of regs that read this volume in one pass:
 * every chunk file under their fragments read once, in file-id order, on pass_threads threads. */
static int ap_one_pass(ApRegion *regs, const size_t *ids, size_t n, int pass_threads, ApPassStats *st)
{
    const ApVolume *v = &regs[ids[0]].vol;
    const int ct_only = regs[ids[0]].window;
    size_t n_need = 0, cap = 1024, n_chunks = 0, lo = 0, hi = 0;
    ApNeed *needs = (ApNeed *)malloc(cap * sizeof *needs);
    ApChunk *chunks = NULL;
    double t0 = ves_clock_sec();
    int failed = 0;
    if (!needs) return -1;
    for (size_t k = 0; k < n; k++) {
        const ApRegion *g = &regs[ids[k]];
        for (size_t i = 0; i < g->nf; i++) {
            const ApFrag *f = &g->frs[i];
            for (size_t cy = (size_t)f->t0 / v->ch; cy <= (size_t)(f->t1 - 1) / v->ch; cy++)
                for (size_t cx = (size_t)f->s0 / v->cw; cx <= (size_t)(f->s1 - 1) / v->cw; cx++) {
                    if (n_need == cap) {
                        ApNeed *grown = (ApNeed *)realloc(needs, 2 * cap * sizeof *needs);
                        if (!grown) { free(needs); return -1; }
                        needs = grown;
                        cap *= 2;
                    }
                    needs[n_need].cy = cy; needs[n_need].cx = cx;
                    needs[n_need].reg = (uint32_t)ids[k]; needs[n_need].frag = (uint32_t)i;
                    n_need++;
                }
        }
    }
    qsort(needs, n_need, sizeof *needs, ap_need_cmp);
    chunks = (ApChunk *)malloc((n_need + 1) * sizeof *chunks);
    if (!chunks) { free(needs); return -1; }
    for (size_t i = 0; i < n_need; i++) {
        if (i == 0 || needs[i].cy != needs[i - 1].cy || needs[i].cx != needs[i - 1].cx) {
            chunks[n_chunks].cy = needs[i].cy; chunks[n_chunks].cx = needs[i].cx;
            chunks[n_chunks].first = i; chunks[n_chunks].count = 0;
            chunks[n_chunks].id = 0; chunks[n_chunks].exists = 0;
            n_chunks++;
        }
        chunks[n_chunks - 1].count++;
    }
    {
        int64_t i = 0;
        const int64_t nc = (int64_t)n_chunks;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) num_threads(pass_threads)
#endif
        for (i = 0; i < nc; i++) {
            char path[2200];
            ap_chunk_path(v, chunks[i].cy, chunks[i].cx, path, sizeof path);
            chunks[i].id = ap_file_id(path, &chunks[i].exists);
        }
    }
    qsort(chunks, n_chunks, sizeof *chunks, ap_chunk_cmp);       /* present ones first, in on-disk order */
    st->chunks = 0;
    st->missing = 0;
    st->bytes = 0;
    for (size_t i = 0; i < n_chunks; i++) {
        if (chunks[i].exists) st->chunks++;
        else st->missing++;
    }
    ap_ct_layers(v->D, &lo, &hi);
    {
        const size_t px = v->ch * v->cw, buf_bytes = (ct_only ? hi - lo : v->D) * px;
        const int64_t nc = (int64_t)st->chunks;
        uint64_t bytes = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(pass_threads) reduction(|:failed) reduction(+:bytes)
#endif
        {
            uint8_t *buf = (uint8_t *)malloc(buf_bytes);
            int64_t i = 0;
            if (!buf) failed = 1;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (i = 0; i < nc; i++) {
                const ApChunk *c = &chunks[i];
                int r = 0;
                if (failed || !buf) continue;
                r = ap_read_chunk(v, c->cy, c->cx, ct_only, buf);
                if (r < 0) { failed = 1; continue; }
                if (r > 0) continue;                         /* removed since the id sweep: the fill value */
                bytes += (uint64_t)buf_bytes;
                for (size_t k = c->first; k < c->first + c->count; k++) {
                    ApRegion *g = &regs[needs[k].reg];
                    ap_scatter(g, &g->frs[needs[k].frag], c->cy, c->cx, buf, ct_only);
                }
            }
            free(buf);
        }
        st->bytes = bytes;
    }
    st->seconds = ves_clock_sec() - t0;
    free(needs);
    free(chunks);
    return failed ? -1 : 0;
}

/* build_region's per-fragment read (read_rect) for a region whose crops overlap: each fragment's crop becomes the
 * fill value, then its chunks' values, in fragment order (a later fragment overwrites an earlier one). */
static int ap_fragment_reads(ApRegion *g)
{
    const ApVolume *v = &g->vol;
    size_t lo = 0, hi = 0;
    const size_t px = v->ch * v->cw;
    uint8_t *buf = NULL;
    ap_ct_layers(v->D, &lo, &hi);
    buf = (uint8_t *)malloc((g->window ? hi - lo : v->D) * px);
    if (!buf) return -1;
    for (size_t i = 0; i < g->nf; i++) {
        const ApFrag *f = &g->frs[i];
        ap_fill_crop(g->dest, g->w, g->window ? 1 : v->D, g->w * g->h, f, v->fill);
        for (size_t cy = (size_t)f->t0 / v->ch; cy <= (size_t)(f->t1 - 1) / v->ch; cy++)
            for (size_t cx = (size_t)f->s0 / v->cw; cx <= (size_t)(f->s1 - 1) / v->cw; cx++) {
                const int r = ap_read_chunk(v, cy, cx, g->window, buf);
                if (r < 0) { free(buf); return -1; }
                if (r == 0) ap_scatter(g, f, cy, cx, buf, g->window);
            }
    }
    free(buf);
    return 0;
}

/* ================================================================ writers */

static int ap_replace(const char *from, const char *to)
{
#ifdef _WIN32
    return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
#else
    return rename(from, to) == 0 ? 0 : -1;
#endif
}

size_t AnnPack_npy_header(char *buf, size_t cap, const char *descr, const size_t *shape, int ndim)
{
    char dict[256], tup[160], d0[32];
    size_t grow = 0, hlen = 0, pad = 0, total = 0, at = 0;
    int n = 0;
    if (ndim < 1 || ndim > 3 || !descr) return 0;
    tup[0] = 0;
    for (int k = 0; k < ndim; k++)                          /* repr(shape): (a,) (a, b) (a, b, c) */
        at += (size_t)snprintf(tup + at, sizeof tup - at, k ? ", %zu" : "%zu", shape[k]);
    if (ndim == 1) snprintf(tup + at, sizeof tup - at, ",");
    n = snprintf(dict, sizeof dict, "{'descr': '%s', 'fortran_order': False, 'shape': (%s), }", descr, tup);
    snprintf(d0, sizeof d0, "%zu", shape[0]);
    grow = strlen(d0) < 21 ? 21 - strlen(d0) : 0;          /* numpy GROWTH_AXIS_MAX_DIGITS */
    hlen = (size_t)n + grow + 1;
    pad = 64 - ((8 + 2 + hlen) % 64);
    total = 10 + hlen + pad;
    if (n < 0 || (size_t)n >= sizeof dict || total > cap || hlen + pad > 65535) return 0;
    memcpy(buf, "\x93NUMPY\x01\x00", 8);
    buf[8] = (char)((hlen + pad) & 0xff);
    buf[9] = (char)((hlen + pad) >> 8);
    memcpy(buf + 10, dict, (size_t)n);
    memset(buf + 10 + n, ' ', grow + pad);
    buf[total - 1] = '\n';
    return total;
}

/* save_npy: the header and the array's bytes as large sequential unbuffered writes (Windows), the file truncated to
 * its exact length and its size and header checked; an ordinary buffered write when that fails or elsewhere. */
int AnnPack_write_npy(const char *path, const void *data_, size_t bytes, const char *descr, const size_t *shape,
                      int ndim)
{
    const uint8_t *data = (const uint8_t *)data_;
    char head[256];
    const size_t hl = AnnPack_npy_header(head, sizeof head, descr, shape, ndim);
    FILE *f = NULL;
    int ok = 0;
    if (!hl) return -1;
#ifdef _WIN32
    {
        const size_t step = ANNOTATOR_PACK_NPY_STEP;
        HANDLE hf = CreateFileA(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                                FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH, NULL);
        uint8_t *stage = hf != INVALID_HANDLE_VALUE ? (uint8_t *)VirtualAlloc(NULL, step, MEM_COMMIT | MEM_RESERVE,
                                                                               PAGE_READWRITE) : NULL;
        const uint64_t total = (uint64_t)hl + bytes;
        uint64_t pos = 0;
        ok = stage != NULL;
        while (ok && pos < total) {
            const size_t nb = (size_t)(total - pos < step ? total - pos : step);
            size_t at = 0, padded = (nb + 4095) / 4096 * 4096;
            DWORD done = 0;
            if (pos < hl) {
                memcpy(stage, head, hl);
                at = hl;
            }
            memcpy(stage + at, data + (pos + at - hl), nb - at);
            if (padded > nb) memset(stage + nb, 0, padded - nb);
            ok = WriteFile(hf, stage, (DWORD)padded, &done, NULL) && done == padded;
            pos += nb;
        }
        if (hf != INVALID_HANDLE_VALUE) CloseHandle(hf);
        if (stage) VirtualFree(stage, 0, MEM_RELEASE);
        if (ok) {
            HANDLE t = CreateFileA(path, GENERIC_WRITE, 0, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
            LARGE_INTEGER end;
            end.QuadPart = (LONGLONG)total;
            ok = t != INVALID_HANDLE_VALUE && SetFilePointerEx(t, end, NULL, FILE_BEGIN) && SetEndOfFile(t);
            if (t != INVALID_HANDLE_VALUE) CloseHandle(t);
        }
        if (ok) {                                            /* the size and the header, as save_npy checks */
            char back[256];
            struct _stat64 st;
            f = fopen(path, "rb");
            ok = f && fread(back, 1, hl, f) == hl && memcmp(back, head, hl) == 0;
            if (f) fclose(f);
            f = NULL;
            ok = ok && _stat64(path, &st) == 0 && (uint64_t)st.st_size == total;
        }
        if (ok) return 0;
        fprintf(stderr, "[annotator_pack] %s: the direct write failed or did not verify; writing it buffered\n", path);
    }
#endif
    f = fopen(path, "wb");
    ok = f && fwrite(head, 1, hl, f) == hl;
    for (size_t at = 0; ok && at < bytes; at += (size_t)1 << 30) {
        const size_t nb = bytes - at < ((size_t)1 << 30) ? bytes - at : ((size_t)1 << 30);
        ok = fwrite(data + at, 1, nb, f) == nb;
    }
    if (f && fclose(f) != 0) ok = 0;
    if (!ok) fprintf(stderr, "[annotator_pack] cannot write %s\n", path);
    return ok ? 0 : -1;
}

/* ---- PNG: 8-bit gray, non-interlaced, one zlib stream in IDAT chunks of ANNOTATOR_PACK_PNG_IDAT bytes ---- */

typedef struct {
    FILE *f;
    VesSha256 sha;
    int ok;
} ApOut;

static void ap_out(ApOut *o, const void *p, size_t n)
{
    if (!o->ok) return;
    if (fwrite(p, 1, n, o->f) != n) { o->ok = 0; return; }
    VesSha256_update(&o->sha, p, n);
}

static void ap_be32(uint8_t *b, uint32_t v)
{
    b[0] = (uint8_t)(v >> 24); b[1] = (uint8_t)(v >> 16); b[2] = (uint8_t)(v >> 8); b[3] = (uint8_t)v;
}

static void ap_png_chunk(ApOut *o, const char type[4], const uint8_t *data, size_t n)
{
    uint8_t b[4];
    uLong crc = crc32(0L, (const Bytef *)type, 4);
    if (n) crc = crc32(crc, data, (uInt)n);
    ap_be32(b, (uint32_t)n);
    ap_out(o, b, 4);
    ap_out(o, type, 4);
    if (n) ap_out(o, data, n);
    ap_be32(b, (uint32_t)crc);
    ap_out(o, b, 4);
}

int AnnPack_write_png(const char *path, const uint8_t *img, size_t w, size_t h, int mask01, char sha_hex[65])
{
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    uint8_t ihdr[13], *row = NULL, *idat = NULL;
    z_stream z;
    ApOut o;
    int zrc = Z_OK, zinit = 0;
    memset(&z, 0, sizeof z);
    memset(&o, 0, sizeof o);
    if (w > 0x7fffffffu || h > 0x7fffffffu || !w || !h) return -1;
    o.f = fopen(path, "wb");
    o.ok = o.f != NULL;
    VesSha256_init(&o.sha);
    row = (uint8_t *)malloc(w + 1);
    idat = (uint8_t *)malloc(ANNOTATOR_PACK_PNG_IDAT);
    if (!row || !idat) o.ok = 0;
    if (o.ok && deflateInit(&z, ANNOTATOR_PACK_DEFLATE_LEVEL) == Z_OK) zinit = 1;
    else o.ok = 0;
    ap_out(&o, sig, 8);
    ap_be32(ihdr, (uint32_t)w);
    ap_be32(ihdr + 4, (uint32_t)h);
    ihdr[8] = 8; ihdr[9] = 0; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
    ap_png_chunk(&o, "IHDR", ihdr, 13);
    z.next_out = idat;
    z.avail_out = ANNOTATOR_PACK_PNG_IDAT;
    for (size_t y = 0; o.ok && y <= h; y++) {
        const int last = y == h;
        if (!last) {
            const uint8_t *cur = img + y * w, *prev = y ? img + (y - 1) * w : NULL;
            row[0] = prev ? 2 : 0;
            if (mask01 && prev)
                for (size_t x = 0; x < w; x++) row[1 + x] = (uint8_t)((cur[x] ? 255 : 0) - (prev[x] ? 255 : 0));
            else if (mask01)
                for (size_t x = 0; x < w; x++) row[1 + x] = cur[x] ? 255 : 0;
            else if (prev)
                for (size_t x = 0; x < w; x++) row[1 + x] = (uint8_t)(cur[x] - prev[x]);
            else
                memcpy(row + 1, cur, w);
            z.next_in = row;
            z.avail_in = (uInt)(w + 1);
        }
        do {
            zrc = deflate(&z, last ? Z_FINISH : Z_NO_FLUSH);
            if (zrc == Z_STREAM_ERROR) { o.ok = 0; break; }
            if (z.avail_out == 0 || (last && zrc == Z_STREAM_END && z.avail_out < ANNOTATOR_PACK_PNG_IDAT)) {
                ap_png_chunk(&o, "IDAT", idat, ANNOTATOR_PACK_PNG_IDAT - z.avail_out);
                z.next_out = idat;
                z.avail_out = ANNOTATOR_PACK_PNG_IDAT;
            }
        } while (o.ok && (last ? zrc != Z_STREAM_END : z.avail_in > 0));
    }
    ap_png_chunk(&o, "IEND", NULL, 0);
    if (zinit) deflateEnd(&z);
    free(row);
    free(idat);
    if (o.f && fclose(o.f) != 0) o.ok = 0;
    if (!o.ok) {
        fprintf(stderr, "[annotator_pack] cannot write %s\n", path);
        return -1;
    }
    if (sha_hex) VesSha256_hex(&o.sha, sha_hex);
    return 0;
}

/* ---- TIFF: deflated strips (classic) or tiles (BigTIFF), compressed in parallel, written in order ---- */

typedef struct {
    z_stream z;
    uint8_t *in, *out;
    size_t out_bytes;
    int status;
} ApSlot;

/* An 8-bit gray page as tifffile writes it: strips of max(1, ANNOTATOR_PACK_STRIP_BYTES / w) rows (tile == 0) or
 * tile x tile tiles padded with zeros, `compression` (8 or 32946) deflate at ANNOTATOR_PACK_DEFLATE_LEVEL, the
 * description desc; written to path, which the caller renames into place. */
int AnnPack_write_tiff(const char *path, const uint8_t *img, size_t w, size_t h, size_t tile, int bigtiff,
                       int compression, const char *desc)
{
    TIFF *tif = NULL;
    size_t rows = 0, n_units = 0, across = 1, unit_bytes = 0, bound = 0, workers = 1, init = 0;
    ApSlot *slots = NULL;
    int rc = -1;
    if (!w || !h || w > UINT32_MAX || h > UINT32_MAX) return -1;
    tif = TIFFOpen(path, bigtiff ? "w8" : "w");
    if (!tif) {
        fprintf(stderr, "[annotator_pack] cannot create %s\n", path);
        return -1;
    }
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)w);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)h);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, (uint16_t)compression);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_IMAGEDESCRIPTION, desc);
    TIFFSetField(tif, TIFFTAG_XRESOLUTION, 1.0);
    TIFFSetField(tif, TIFFTAG_YRESOLUTION, 1.0);
    TIFFSetField(tif, TIFFTAG_RESOLUTIONUNIT, RESUNIT_NONE);
    TIFFSetField(tif, TIFFTAG_SOFTWARE, "sheet_layers --annotator-pack");
    if (tile) {
        TIFFSetField(tif, TIFFTAG_TILEWIDTH, (uint32_t)tile);
        TIFFSetField(tif, TIFFTAG_TILELENGTH, (uint32_t)tile);
        across = (w + tile - 1) / tile;
        n_units = across * ((h + tile - 1) / tile);
        unit_bytes = tile * tile;
    } else {
        rows = ANNOTATOR_PACK_STRIP_BYTES / w;
        if (rows < 1) rows = 1;
        if (rows > h) rows = h;
        TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, (uint32_t)rows);
        n_units = (h + rows - 1) / rows;
        unit_bytes = rows * w;
    }
    if (unit_bytes > UINT_MAX / 2) goto done;
    bound = (size_t)compressBound((uLong)unit_bytes);
#ifdef _OPENMP
    if (!omp_in_parallel()) workers = (size_t)omp_get_max_threads();
#endif
    if (workers > ANNOTATOR_PACK_DEFLATE_BUFFER / (bound + unit_bytes)) workers = ANNOTATOR_PACK_DEFLATE_BUFFER / (bound + unit_bytes);
    if (workers < 1) workers = 1;
    if (workers > n_units) workers = n_units;
    slots = (ApSlot *)calloc(workers, sizeof *slots);
    if (!slots) goto done;
    for (size_t i = 0; i < workers; i++) {
        slots[i].in = (uint8_t *)malloc(unit_bytes);
        slots[i].out = (uint8_t *)malloc(bound);
        if (!slots[i].in || !slots[i].out || deflateInit(&slots[i].z, ANNOTATOR_PACK_DEFLATE_LEVEL) != Z_OK) goto done;
        init++;
    }
    for (size_t start = 0; start < n_units; start += workers) {
        const size_t count = n_units - start < workers ? n_units - start : workers;
        int64_t j = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads((int)workers)
#endif
        for (j = 0; j < (int64_t)count; j++) {
            ApSlot *s = &slots[j];
            const size_t u = start + (size_t)j;
            const uint8_t *src = NULL;
            size_t n = 0;
            if (tile) {
                const size_t ty = u / across, tx = u % across, y0 = ty * tile, x0 = tx * tile;
                const size_t th = h - y0 < tile ? h - y0 : tile, tw = w - x0 < tile ? w - x0 : tile;
                memset(s->in, 0, unit_bytes);
                for (size_t y = 0; y < th; y++) memcpy(s->in + y * tile, img + (y0 + y) * w + x0, tw);
                src = s->in;
                n = unit_bytes;
            } else {
                const size_t y0 = u * rows, nr = h - y0 < rows ? h - y0 : rows;
                src = img + y0 * w;
                n = nr * w;
            }
            s->status = deflateReset(&s->z);
            if (s->status != Z_OK) continue;
            s->z.next_in = (Bytef *)src;
            s->z.avail_in = (uInt)n;
            s->z.next_out = s->out;
            s->z.avail_out = (uInt)bound;
            s->status = deflate(&s->z, Z_FINISH);
            s->out_bytes = (size_t)s->z.total_out;
        }
        for (size_t i = 0; i < count; i++) {
            const ApSlot *s = &slots[i];
            const tmsize_t want = (tmsize_t)s->out_bytes;
            if (s->status != Z_STREAM_END) goto done;
            if ((tile ? TIFFWriteRawTile(tif, (ttile_t)(start + i), s->out, want)
                      : TIFFWriteRawStrip(tif, (tstrip_t)(start + i), s->out, want)) != want) goto done;
        }
    }
    rc = 0;
done:
    for (size_t i = 0; i < init; i++) deflateEnd(&slots[i].z);
    if (slots) {
        for (size_t i = 0; i < workers; i++) { free(slots[i].in); free(slots[i].out); }
        free(slots);
    }
    TIFFClose(tif);
    if (rc) {
        fprintf(stderr, "[annotator_pack] cannot write %s\n", path);
        remove(path);
    }
    return rc;
}

void AnnPack_ct_view(const uint8_t *stack, size_t D, size_t hw, const uint8_t *valid01, uint8_t *ct)
{
    size_t lo = 0, hi = 0;
    int64_t i = 0;
    const int64_t n = (int64_t)hw;
    ap_ct_layers(D, &lo, &hi);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i = 0; i < n; i++) {
        uint8_t m = stack[lo * hw + (size_t)i];
        for (size_t d = lo + 1; d < hi; d++)
            if (stack[d * hw + (size_t)i] > m) m = stack[d * hw + (size_t)i];
        ct[i] = valid01[i] ? m : 0;
    }
}

/* ================================================================ one region */

static void ap_json_escape(FILE *out, const char *s)
{
    fputc('"', out);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fprintf(out, "\\%c", *s);
        else if ((unsigned char)*s < 0x20) fprintf(out, "\\u%04x", (unsigned)(unsigned char)*s);
        else fputc(*s, out);
    }
    fputc('"', out);
}

/* The region's files after its volume read: valid mask, stack.npy (or the window's removals), valid.png,
 * valid.tif, sheet_ct.tif -- build_region's order. */
static int ap_region_files(ApRegion *g, size_t cache_bytes, FILE *out, int first)
{
    const size_t hw = g->w * g->h;
    uint8_t *valid = (uint8_t *)malloc(hw), *ct = NULL;
    ApRaster mask, page;
    char path[2300], tmp[2400], sha[65], desc[512];
    size_t surface = 0;
    double t0 = ves_clock_sec(), t_mask = 0, t_stack = 0, t_png = 0, t_vtif = 0, t_ct = 0;
    int rc = -1, mask_open = 0, page_open = 0, ct_page = strcmp(g->ct_view, "stack") != 0;
    static int64_t serial = 0;
    memset(&mask, 0, sizeof mask);
    memset(&page, 0, sizeof page);
    if (!valid) goto done;
    if (ap_raster_open(&mask, g->mask, cache_bytes)) goto done;
    mask_open = 1;
    if (ap_to_crop(&mask, g->frs, g->nf, g->w, g->h, valid)) goto done;
    ap_raster_close(&mask);
    mask_open = 0;
    {
        int64_t i = 0;
        const int64_t n = (int64_t)hw;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:surface)
#endif
        for (i = 0; i < n; i++) {
            valid[i] = valid[i] ? 1 : 0;
            surface += valid[i];
        }
    }
    t_mask = ves_clock_sec() - t0;
    t0 = ves_clock_sec();
    if (!g->window) {
        snprintf(tmp, sizeof tmp, "%s/stack.part.npy", g->dir);
        snprintf(path, sizeof path, "%s/stack.npy", g->dir);
        const size_t shape[3] = {g->vol.D, g->h, g->w};
        if (AnnPack_write_npy(tmp, g->dest, g->vol.D * hw, "|u1", shape, 3) || ap_replace(tmp, path)) {
            fprintf(stderr, "[annotator_pack] %s: cannot publish %s\n", g->name, path);
            goto done;
        }
    } else {
        snprintf(path, sizeof path, "%s/stack.npy", g->dir);
        remove(path);                                       /* a rebuilt pack keeps no stale copy */
        snprintf(path, sizeof path, "%s/stack.part.npy", g->dir);
        remove(path);
    }
    t_stack = ves_clock_sec() - t0;
    t0 = ves_clock_sec();
    snprintf(path, sizeof path, "%s/valid.png", g->dir);
    if (AnnPack_write_png(path, valid, g->w, g->h, 1, sha)) goto done;
    t_png = ves_clock_sec() - t0;
    t0 = ves_clock_sec();
    snprintf(desc, sizeof desc, "{\"shape\": [%zu, %zu], \"schema\": \"ink-validity-tiles-v1\", "
                                "\"source_png_sha256\": \"%s\", \"axes\": \"YX\"}", g->h, g->w, sha);
    serial++;
    snprintf(tmp, sizeof tmp, "%s/valid.tif.%d_%lld.partial", g->dir, ves_getpid(), (long long)serial);
    snprintf(path, sizeof path, "%s/valid.tif", g->dir);
    if (AnnPack_write_tiff(tmp, valid, g->w, g->h, ANNOTATOR_PACK_VALID_TILE, 1, COMPRESSION_DEFLATE, desc) ||
        ap_replace(tmp, path)) {
        remove(tmp);
        goto done;
    }
    t_vtif = ves_clock_sec() - t0;
    t0 = ves_clock_sec();
    if (ct_page) {                                          /* the set's own CT page through the fragments */
        ct = (uint8_t *)malloc(hw);
        if (!ct || !g->ct_page || ap_raster_open(&page, g->ct_page, cache_bytes)) goto done;
        page_open = 1;
        if (ap_to_crop(&page, g->frs, g->nf, g->w, g->h, ct)) goto done;
    } else if (g->window) {
        ct = g->dest;                                       /* the one pass's CT view */
        g->dest = NULL;
    } else {
        ct = (uint8_t *)malloc(hw);
        if (!ct) goto done;
        AnnPack_ct_view(g->dest, g->vol.D, hw, valid, ct);
    }
    if (!ct_page && g->window) {
        int64_t i = 0;
        const int64_t n = (int64_t)hw;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (i = 0; i < n; i++) if (!valid[i]) ct[i] = 0;    /* zero off the surface */
    }
    snprintf(desc, sizeof desc, "{\"shape\": [%zu, %zu]}", g->h, g->w);
    snprintf(tmp, sizeof tmp, "%s/sheet_ct.tif.partial", g->dir);
    snprintf(path, sizeof path, "%s/sheet_ct.tif", g->dir);
    if (AnnPack_write_tiff(tmp, ct, g->w, g->h, 0, 0, COMPRESSION_ADOBE_DEFLATE, desc) || ap_replace(tmp, path)) {
        remove(tmp);
        goto done;
    }
    t_ct = ves_clock_sec() - t0;
    fprintf(out, "%s{\"name\": ", first ? "" : ", ");
    ap_json_escape(out, g->name);
    fprintf(out, ", \"surface_px\": %zu, \"valid_png_sha256\": \"%s\", \"ct_view\": ", surface, sha);
    ap_json_escape(out, g->ct_view);
    fprintf(out, ", \"stack\": \"%s\", \"seconds\": {\"mask\": %.2f, \"stack\": %.2f, \"png\": %.2f, \"valid_tif\": "
                 "%.2f, \"ct\": %.2f}}", g->window ? "window" : "npy", t_mask, t_stack, t_png, t_vtif, t_ct);
    fflush(out);
    rc = 0;
done:
    if (mask_open) ap_raster_close(&mask);
    if (page_open) ap_raster_close(&page);
    free(valid);
    free(ct);
    free(g->dest);
    g->dest = NULL;
    if (rc) fprintf(stderr, "[annotator_pack] %s: the pack failed\n", g->name ? g->name : "?");
    return rc;
}

/* ================================================================ the job */

static int ap_parse_region(const JsonValue *r, ApRegion *g)
{
    const JsonValue *frs = Json_object_get(r, "fragments");
    memset(g, 0, sizeof *g);
    g->name = Json_as_string(Json_object_get(r, "name"));
    g->dir = Json_as_string(Json_object_get(r, "dir"));
    g->volume = Json_as_string(Json_object_get(r, "volume"));
    g->mode = Json_as_string(Json_object_get(r, "mode"));
    g->ct_view = Json_as_string(Json_object_get(r, "ct_view"));
    g->mask = Json_object_get(r, "mask");
    g->ct_page = Json_object_get(r, "ct_page");
    if (g->ct_page && Json_type(g->ct_page) == JSON_NULL) g->ct_page = NULL;
    g->disjoint = Json_as_bool(Json_object_get(r, "disjoint"), 0);
    if (!g->name || !g->dir || !g->mode || !g->ct_view || !g->mask || Json_type(frs) != JSON_ARRAY ||
        ap_json_size(Json_object_get(r, "w"), &g->w) || ap_json_size(Json_object_get(r, "h"), &g->h) ||
        !g->w || !g->h || (strcmp(g->mode, "stack") && strcmp(g->mode, "window")) ||
        (strcmp(g->ct_view, "stack") && strcmp(g->ct_view, "page") && strcmp(g->ct_view, "bake"))) {
        fprintf(stderr, "[annotator_pack] region %s: name, dir, w, h, mode (stack|window), ct_view (stack|page|bake), "
                        "mask and fragments are required\n", g->name ? g->name : "?");
        return -1;
    }
    g->window = strcmp(g->mode, "window") == 0;
    g->needs_volume = !g->window || strcmp(g->ct_view, "stack") == 0;
    if (g->needs_volume && (!g->volume || ap_volume_open(&g->vol, g->volume))) return -1;
    if (strcmp(g->ct_view, "stack") && !g->ct_page) {
        fprintf(stderr, "[annotator_pack] region %s: ct_view %s needs ct_page\n", g->name, g->ct_view);
        return -1;
    }
    g->nf = Json_array_len(frs);
    g->frs = (ApFrag *)calloc(g->nf + 1, sizeof *g->frs);
    if (!g->frs) return -1;
    for (size_t i = 0; i < g->nf; i++) {
        const JsonValue *f = Json_array_get(frs, i);
        long v[10];
        ApFrag *q = &g->frs[i];
        long bh = 0, bw = 0, ch = 0, cw = 0;
        if (Json_array_len(f) != 10) goto bad;
        for (size_t k = 0; k < 10; k++) {
            const JsonValue *x = Json_array_get(f, k);
            if (Json_type(x) == JSON_BOOL) v[k] = Json_as_bool(x, 0);
            else if (Json_type(x) == JSON_NUMBER) v[k] = Json_as_long(x, -1);
            else goto bad;
        }
        q->c0 = v[0]; q->r0 = v[1]; q->c1 = v[2]; q->r1 = v[3];
        q->s0 = v[4]; q->t0 = v[5]; q->s1 = v[6]; q->t1 = v[7];
        q->rot = (int)(((v[8] % 360) + 360) % 360);
        q->flip = v[9] != 0;
        bh = q->t1 - q->t0; bw = q->s1 - q->s0;
        ch = q->r1 - q->r0; cw = q->c1 - q->c0;
        if (q->rot % 90 || q->c0 < 0 || q->r0 < 0 || q->s0 < 0 || q->t0 < 0 || bh <= 0 || bw <= 0 ||
            (size_t)q->c1 > g->w || (size_t)q->r1 > g->h ||
            ((q->rot == 90 || q->rot == 270) ? (ch != bw || cw != bh) : (ch != bh || cw != bw))) goto bad;
        continue;
bad:
        fprintf(stderr, "[annotator_pack] region %s fragment %zu: not [c0, r0, c1, r1, s0, t0, s1, t1, rot, flip] "
                        "with a crop of its turned source's size inside the region\n", g->name, i);
        return -1;
    }
    return 0;
}

int AnnPack_run(const char *job_path, FILE *out)
{
    Arena_T arena = Arena_new();
    const char *err = NULL;
    const JsonValue *job = Json_parse_file(arena, job_path, &err), *list = NULL;
    ApRegion *regs = NULL;
    size_t n = 0, *ids = NULL;
    int pass_threads = ANNOTATOR_PACK_PASS_THREADS, rc = 1;
    double t0 = ves_clock_sec();
    ApPassStats pass = {0, 0, 0, 0.0};
    if (!job || Json_type(job) != JSON_OBJECT ||
        !ap_string_is(Json_object_get(job, "schema"), "annotator-pack-job-v1")) {
        fprintf(stderr, "[annotator_pack] %s: not an annotator-pack-job-v1 (%s)\n", job_path, err ? err : "schema");
        Arena_dispose(&arena);
        return 1;
    }
    list = Json_object_get(job, "regions");
    n = Json_array_len(list);
    if (Json_member_long(job, "pass_threads", 0) > 0) pass_threads = (int)Json_member_long(job, "pass_threads", 0);
    regs = (ApRegion *)calloc(n + 1, sizeof *regs);
    ids = (size_t *)calloc(n + 1, sizeof *ids);
    if (!regs || !ids) goto done;
    for (size_t i = 0; i < n; i++)
        if (ap_parse_region(Json_array_get(list, i), &regs[i])) goto done;
    /* the one pass over each volume (the disjoint regions reading it); the rest read fragment by fragment */
    for (size_t i = 0; i < n; i++) {
        ApRegion *g = &regs[i];
        const size_t hw = g->w * g->h;
        if (!g->needs_volume) continue;
        g->dest = (uint8_t *)malloc(g->window ? hw : g->vol.D * hw);
        if (!g->dest) {
            fprintf(stderr, "[annotator_pack] %s: out of memory for its %s (%zu x %zu)\n", g->name,
                    g->window ? "CT view" : "stack", g->h, g->w);
            goto done;
        }
        /* stacks_one_pass starts from the fill value, build_region's per-fragment read from zeros */
        memset(g->dest, g->disjoint ? g->vol.fill : 0, g->window ? hw : g->vol.D * hw);
    }
    for (size_t i = 0; i < n; i++) {
        size_t m = 0;
        if (!regs[i].needs_volume || !regs[i].disjoint || regs[i].vol.D == 0) continue;
        int done_before = 0;
        for (size_t j = 0; j < i; j++)
            if (regs[j].needs_volume && regs[j].disjoint && strcmp(regs[j].volume, regs[i].volume) == 0)
                done_before = 1;
        if (done_before) continue;
        for (size_t j = i; j < n; j++)
            if (regs[j].needs_volume && regs[j].disjoint && strcmp(regs[j].volume, regs[i].volume) == 0) {
                if (regs[j].window != regs[i].window) {
                    fprintf(stderr, "[annotator_pack] %s: its lines mix window-mode and stack-mode packs\n",
                            regs[i].volume);
                    goto done;
                }
                ids[m++] = j;
            }
        {
            ApPassStats st = {0, 0, 0, 0.0};
            if (ap_one_pass(regs, ids, m, pass_threads, &st)) goto done;
            pass.chunks += st.chunks;
            pass.missing += st.missing;
            pass.bytes += st.bytes;
            pass.seconds += st.seconds;
        }
    }
    fprintf(out, "{\"regions\": [");
    for (size_t i = 0; i < n; i++) {
        ApRegion *g = &regs[i];
        if (g->needs_volume && !g->disjoint && ap_fragment_reads(g)) goto done;
        if (ap_region_files(g, ANNOTATOR_PACK_CACHE_BYTES, out, i == 0)) goto done;
    }
    fprintf(out, "], \"pass\": {\"chunks\": %zu, \"missing\": %zu, \"bytes\": %llu, \"seconds\": %.1f}, "
                 "\"seconds\": %.1f}\n", pass.chunks, pass.missing, (unsigned long long)pass.bytes, pass.seconds,
            ves_clock_sec() - t0);
    rc = 0;
done:
    if (regs)
        for (size_t i = 0; i < n; i++) {
            free(regs[i].frs);
            free(regs[i].dest);
        }
    free(regs);
    free(ids);
    Arena_dispose(&arena);
    if (rc) fprintf(stderr, "[annotator_pack] %s failed\n", job_path);
    return rc;
}

/* ================================================================ selftest */

#include "annotator_pack_test.inc"
