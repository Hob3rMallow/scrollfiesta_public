/* tile_pyramid.c -- very large tiled TIFF pages with half-size levels (see tile_pyramid.h). */

#include "tile_pyramid.h"

#include <stdio.h>
#include <string.h>

#include <tiffio.h>
#include <zlib.h>

#include "pipeline_constants.h"
#include "ves_omp.h"

enum { MAX_LEVELS = 8 };

/* ---------------------------------------------------------------- reading */

static int info_of(TIFF *t, TilePageInfo *info)
{
    uint32_t w = 0, h = 0, tw = 0, tl = 0;
    uint16_t bits = 1, spp = 1, planar = PLANARCONFIG_CONTIG;
    if (!t || !TIFFIsTiled(t)) return -1;
    TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(t, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetField(t, TIFFTAG_TILEWIDTH, &tw);
    TIFFGetField(t, TIFFTAG_TILELENGTH, &tl);
    TIFFGetFieldDefaulted(t, TIFFTAG_BITSPERSAMPLE, &bits);
    TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetFieldDefaulted(t, TIFFTAG_PLANARCONFIG, &planar);
    const int known = (bits == 8 && (spp == 1 || spp == 3)) || (bits == 16 && spp == 1);
    if (!known || planar != PLANARCONFIG_CONTIG || tw != tl || tw == 0 || w == 0 || h == 0 || w > INT32_MAX || h > INT32_MAX) return -1;
    info->w = (int32_t)w;
    info->h = (int32_t)h;
    info->tile = (int32_t)tw;
    info->bytes = bits / 8 * spp;
    return 0;
}

int TilePyramid_info(const char *path, TilePageInfo *info)
{
    TIFF *t = TIFFOpen(path, "r");
    const int status = info_of(t, info);
    if (t) TIFFClose(t);
    return status;
}

int TilePyramid_each(const char *const *path, int n_paths, int32_t y0, int32_t y1, TileFn fn, void *ctx)
{
    TilePageInfo a[TILE_PYRAMID_SIDE_MAX];
    if (n_paths < 1 || n_paths > TILE_PYRAMID_SIDE_MAX) return -1;
    for (int k = 0; k < n_paths; k++) {
        if (TilePyramid_info(path[k], &a[k]) != 0) return -1;
        if (a[k].w != a[0].w || a[k].tile != a[0].tile) return -1;
        if (a[k].h < y1) y1 = a[k].h;                       /* a page may end earlier: only the shared lines */
    }
    if (y0 < 0) y0 = 0;
    if (y0 >= y1) return 0;
    const int32_t tile = a[0].tile, nx = (a[0].w + tile - 1) / tile, r0 = y0 / tile, r1 = (y1 - 1) / tile;
    const int32_t n = (r1 - r0 + 1) * nx;
    int bad = 0;
#pragma omp parallel num_threads(TILE_PYRAMID_THREADS) reduction(+ : bad)
    {
        Arena_T arena = Arena_new();
        TIFF *t[TILE_PYRAMID_SIDE_MAX] = {NULL};
        uint8_t *px[TILE_PYRAMID_SIDE_MAX] = {NULL};
        int ok = 1;
        for (int k = 0; k < n_paths; k++) {                 /* libtiff handles are not shared between threads */
            t[k] = TIFFOpen(path[k], "r");
            px[k] = ARENA_ALLOC(arena, (size_t)tile * (size_t)tile * (size_t)a[k].bytes);
            ok = ok && t[k] != NULL;
        }
        if (!ok) bad++;
        int32_t i;
#pragma omp for schedule(dynamic, 4)
        for (i = 0; i < n; i++) {
            if (!ok) continue;                              /* this thread has failed: the page is refused below */
            const int32_t ty = r0 + i / nx, tx = i % nx, x = tx * tile, y = ty * tile;
            int h = a[0].h;
            for (int k = 0; k < n_paths && ok; k++) {
                const tmsize_t want = (tmsize_t)tile * tile * a[k].bytes;
                ok = TIFFReadEncodedTile(t[k], TIFFComputeTile(t[k], (uint32_t)x, (uint32_t)y, 0, 0), px[k], want) == want;
                if (a[k].h < h) h = a[k].h;
            }
            if (!ok) {
                bad++;
                continue;
            }
            fn(ctx, x, y, a[0].w - x < tile ? a[0].w - x : tile, h - y < tile ? h - y : tile, (const uint8_t *const *)px);
        }
        for (int k = 0; k < n_paths; k++) if (t[k]) TIFFClose(t[k]);
        Arena_dispose(&arena);
    }
    return bad ? -1 : 0;
}

/* ---------------------------------------------------------------- writing */

typedef struct Blob { uint8_t *data; size_t bytes; } Blob;

typedef struct Level {
    int32_t  w, h, nx, ny;              /* px; tiles */
    int32_t  filled, done;              /* lines waiting in buf; tile rows finished */
    uint8_t *buf;                       /* one tile row of lines */
    Blob    *tile;                      /* deflated tiles, kept for the levels under the first (it is written at once) */
} Level;

struct TilePyramid {
    Arena_T  arena;
    TIFF    *tif;
    int32_t  bytes, side, n;            /* per px; tile side; levels */
    int      failed;
    uint8_t *cell, *out;                /* scratch: per thread one tile; per tile of a row its deflated bytes */
    size_t   bound, *got;
    char     path[1024], part[1040];
    Level    level[MAX_LEVELS];
};

static int describe(const struct TilePyramid *p, const Level *l, const char *description)
{
    TIFF *t = p->tif;
    int ok = TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)l->w) && TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)l->h);
    ok = ok && TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, p->bytes == 2 ? 16 : 8) &&
         TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, p->bytes == 3 ? 3 : 1);
    ok = ok && TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
    ok = ok && TIFFSetField(t, TIFFTAG_PHOTOMETRIC, p->bytes == 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
    ok = ok && TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) && TIFFSetField(t, TIFFTAG_RESOLUTIONUNIT, RESUNIT_NONE);
    ok = ok && TIFFSetField(t, TIFFTAG_XRESOLUTION, 1.0) && TIFFSetField(t, TIFFTAG_YRESOLUTION, 1.0);
    ok = ok && TIFFSetField(t, TIFFTAG_TILEWIDTH, (uint32_t)p->side) && TIFFSetField(t, TIFFTAG_TILELENGTH, (uint32_t)p->side);
    if (description) {                                      /* the full page, which announces its levels */
        uint64_t none[MAX_LEVELS] = {0};
        ok = ok && TIFFSetField(t, TIFFTAG_IMAGEDESCRIPTION, description) && TIFFSetField(t, TIFFTAG_SUBFILETYPE, 0);
        if (p->n > 1) ok = ok && TIFFSetField(t, TIFFTAG_SUBIFD, (uint16_t)(p->n - 1), none);
    } else {
        ok = ok && TIFFSetField(t, TIFFTAG_SUBFILETYPE, FILETYPE_REDUCEDIMAGE);
        /* tifffile reads each RGB SubIFD as a shaped image when the parent
         * declares a shape. Its dimensions differ from the full page. */
        if (p->bytes == 3) {
            char shape[96];
            snprintf(shape, sizeof shape, "{\"axes\": \"YXS\", \"shape\": [%d, %d, 3]}", l->h, l->w);
            ok = ok && TIFFSetField(t, TIFFTAG_IMAGEDESCRIPTION, shape);
        }
    }
    return ok ? 0 : -1;
}

int TilePyramid_open(Arena_T arena, const char *path, int32_t w, int32_t h, int32_t bytes, int32_t tile,
                     const char *description, TilePyramid_T *out)
{
    *out = NULL;
    if (w <= 0 || h <= 0 || (bytes < 1 || bytes > 3) || tile < 16 || tile % 16 != 0) return -1;
    struct TilePyramid *p = ARENA_CALLOC(arena, 1, sizeof *p);
    if (snprintf(p->path, sizeof p->path, "%s", path) >= (int)sizeof p->path) return -1;
    snprintf(p->part, sizeof p->part, "%s.part", path);
    p->arena = arena;
    p->bytes = bytes;
    p->side = tile;
    for (int32_t lw = w, lh = h; p->n < MAX_LEVELS; lw = (lw + 1) / 2, lh = (lh + 1) / 2) {
        Level *l = &p->level[p->n++];
        l->w = lw;
        l->h = lh;
        l->nx = (lw + tile - 1) / tile;
        l->ny = (lh + tile - 1) / tile;
        l->buf = ARENA_ALLOC(arena, (size_t)lw * (size_t)tile * (size_t)bytes);
        if (p->n > 1) l->tile = ARENA_CALLOC(arena, (size_t)l->nx * (size_t)l->ny, sizeof *l->tile);
        if ((l->nx <= 4 && l->ny <= 4) || bytes == 2) break;
    }
    const size_t raw = (size_t)tile * (size_t)tile * (size_t)bytes;
    p->bound = (size_t)compressBound((uLong)raw);
    p->cell = ARENA_ALLOC(arena, raw * TILE_PYRAMID_THREADS);
    p->out = ARENA_ALLOC(arena, p->bound * (size_t)p->level[0].nx);
    p->got = ARENA_ALLOC(arena, (size_t)p->level[0].nx * sizeof *p->got);
    p->tif = TIFFOpen(p->part, "w8");
    if (!p->tif) return -1;
    if (describe(p, &p->level[0], description ? description : "") != 0) {
        TIFFClose(p->tif);
        remove(p->part);
        return -1;
    }
    *out = p;
    return 0;
}

/* 2 x 2 px -> 1, or the px there are at an odd edge. */
static void halve(const Level *a, int32_t lines, Level *b, int32_t bytes)
{
    const int32_t n = (lines + 1) / 2;
    int32_t y;
#pragma omp parallel for schedule(static) num_threads(TILE_PYRAMID_THREADS)
    for (y = 0; y < n; y++) {
        const size_t line = (size_t)a->w * (size_t)bytes;
        const uint8_t *s = a->buf + 2 * (size_t)y * line, *t = 2 * y + 1 < lines ? s + line : NULL;
        uint8_t *d = b->buf + (size_t)(b->filled + y) * (size_t)b->w * (size_t)bytes;
        for (int32_t x = 0; x < b->w; x++)
            for (int32_t c = 0; c < bytes; c++) {
                const size_t i = (size_t)(2 * x) * (size_t)bytes + (size_t)c;
                const int two = 2 * x + 1 < a->w;
                uint32_t sum = s[i], many = 1;
                if (two) { sum += s[i + (size_t)bytes]; many++; }
                if (t) { sum += t[i]; many++; }
                if (t && two) { sum += t[i + (size_t)bytes]; many++; }
                *d++ = (uint8_t)((sum + many / 2) / many);
            }
    }
}

static int flush(struct TilePyramid *p, int k)
{
    Level *l = &p->level[k];
    const int32_t lines = l->filled;
    const size_t line = (size_t)l->w * (size_t)p->bytes, cell_line = (size_t)p->side * (size_t)p->bytes;
    int bad = 0;
    if (lines == 0) return 0;
    if (l->done >= l->ny) return -1;
    int32_t i;
#pragma omp parallel for schedule(dynamic, 1) num_threads(TILE_PYRAMID_THREADS) reduction(+ : bad)
    for (i = 0; i < l->nx; i++) {
        const int me = omp_get_thread_num();
        uint8_t *cell = p->cell + (size_t)me * cell_line * (size_t)p->side;
        const size_t from = (size_t)i * cell_line, w = line - from < cell_line ? line - from : cell_line;
        for (int32_t y = 0; y < p->side; y++) {
            uint8_t *d = cell + (size_t)y * cell_line;
            const size_t have = y < lines ? w : 0;
            if (have) memcpy(d, l->buf + (size_t)y * line + from, have);
            memset(d + have, 0, cell_line - have);
        }
        uLongf n = (uLongf)p->bound;
        bad += compress2(p->out + (size_t)i * p->bound, &n, cell, (uLong)(cell_line * (size_t)p->side), TILE_PYRAMID_DEFLATE_LEVEL) != Z_OK;
        p->got[i] = (size_t)n;
    }
    for (i = 0; i < l->nx && !bad; i++) {
        const int32_t at = l->done * l->nx + i;
        uint8_t *z = p->out + (size_t)i * p->bound;
        if (k == 0) {
            bad = TIFFWriteRawTile(p->tif, (uint32_t)at, z, (tmsize_t)p->got[i]) != (tmsize_t)p->got[i];
        } else {
            l->tile[at].bytes = p->got[i];
            l->tile[at].data = ARENA_ALLOC(p->arena, p->got[i]);
            memcpy(l->tile[at].data, z, p->got[i]);
        }
    }
    l->done++;
    if (!bad && k + 1 < p->n) {
        Level *b = &p->level[k + 1];
        halve(l, lines, b, p->bytes);
        b->filled += (lines + 1) / 2;
        l->filled = 0;
        if (b->filled == p->side) bad = flush(p, k + 1) != 0;
    }
    l->filled = 0;
    return bad ? -1 : 0;
}

int TilePyramid_lines(TilePyramid_T p, const uint8_t *px, int32_t n, size_t stride)
{
    Level *l = &p->level[0];
    const size_t line = (size_t)l->w * (size_t)p->bytes;
    if (p->failed || n < 0 || (int64_t)l->done * p->side + l->filled + n > l->h) return -1;
    for (int32_t y = 0; y < n && !p->failed; y++) {
        memcpy(l->buf + (size_t)l->filled * line, px + (size_t)y * stride, line);
        if (++l->filled == p->side) p->failed = flush(p, 0) != 0;
    }
    return p->failed ? -1 : 0;
}

int TilePyramid_close(TilePyramid_T *pp)
{
    struct TilePyramid *p = *pp;
    *pp = NULL;
    if (!p) return -1;
    int ok = !p->failed && (int64_t)p->level[0].done * p->side + p->level[0].filled == p->level[0].h;
    for (int k = 0; k < p->n && ok; k++) ok = flush(p, k) == 0;
    ok = ok && TIFFWriteDirectory(p->tif);
    for (int k = 1; k < p->n && ok; k++) {
        const Level *l = &p->level[k];
        ok = describe(p, l, NULL) == 0;
        for (int32_t i = 0; i < l->nx * l->ny && ok; i++)
            ok = l->tile[i].data && TIFFWriteRawTile(p->tif, (uint32_t)i, l->tile[i].data, (tmsize_t)l->tile[i].bytes) == (tmsize_t)l->tile[i].bytes;
        ok = ok && TIFFWriteDirectory(p->tif);
    }
    TIFFClose(p->tif);
    if (!ok) {
        remove(p->part);
        return -1;
    }
    remove(p->path);
    return rename(p->part, p->path) == 0 ? 0 : -1;
}

/* ---------------------------------------------------------------- selftest */

typedef struct Copy { uint8_t *px; int32_t w; int bytes, tile; } Copy;

static void copy_tile(void *ctx, int32_t x, int32_t y, int32_t w, int32_t h, const uint8_t *const *px)
{
    const Copy *c = ctx;
    const size_t b = (size_t)c->bytes;
    for (int32_t r = 0; r < h; r++)
        memcpy(c->px + ((size_t)(y + r) * (size_t)c->w + (size_t)x) * b, px[0] + (size_t)r * (size_t)c->tile * b, (size_t)w * b);
}

int TilePyramid_selftest(const char *dir)
{
    enum { W = 299, H = 173, B = 3, TILE = 32 };
    Arena_T arena = Arena_new();
    uint8_t *a = ARENA_ALLOC(arena, W * H * B), *b = ARENA_CALLOC(arena, W * H, B);
    char path[1024];
    uint32_t s = 11u;
    int bad = snprintf(path, sizeof path, "%s/tile_pyramid_selftest.tif", dir) >= (int)sizeof path;
    for (size_t i = 0; i < W * H * B; i++) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        a[i] = (uint8_t)(i / B % W < 80 ? 0u : s & 255u);
    }
    TilePyramid_T p = NULL;
    TilePageInfo info;
    const char *one[1] = {path};
    Copy c = {b, W, B, TILE};
    bad += TilePyramid_open(arena, path, W, H, B, TILE, "{\"test\": 1}", &p) != 0;
    if (!bad) {
        bad += TilePyramid_lines(p, a, 40, W * B) != 0 || TilePyramid_lines(p, a + 40 * W * B, H - 40, W * B) != 0;
        bad += TilePyramid_lines(p, a, 1, W * B) != -1;     /* no line too many */
        bad += TilePyramid_close(&p) != 0;
        bad += TilePyramid_info(path, &info) != 0 || info.w != W || info.h != H || info.tile != TILE || info.bytes != B;
        bad += TilePyramid_each(one, 1, 0, H, copy_tile, &c) != 0 || memcmp(a, b, W * H * B) != 0;
        TIFF *t = TIFFOpen(path, "r");                      /* the first level: 150 x 87, its last px is the page's last px */
        uint64_t *sub = NULL, first = 0;
        uint16_t n = 0;
        if (t && TIFFGetField(t, TIFFTAG_SUBIFD, &n, &sub) && n > 0) first = sub[0];
        bad += n != 2;                                      /* 299 x 173 -> 150 x 87 (5 tiles) -> 75 x 44 (3 x 2 tiles) */
        if (first && TIFFSetSubDirectory(t, first)) {
            uint8_t cell[TILE * TILE * B];
            uint32_t lw = 0, lh = 0;
            TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &lw);
            TIFFGetField(t, TIFFTAG_IMAGELENGTH, &lh);
            bad += lw != 150 || lh != 87;
            bad += TIFFReadEncodedTile(t, TIFFComputeTile(t, 100, 50, 0, 0), cell, sizeof cell) != (tmsize_t)sizeof cell;
            const uint8_t *q = a + (100 * W + 200) * B + 1;
            bad += cell[((50 % TILE) * TILE + 100 % TILE) * B + 1] != (q[0] + q[B] + q[W * B] + q[W * B + B] + 2) / 4;
            bad += TIFFReadEncodedTile(t, TIFFComputeTile(t, 149, 86, 0, 0), cell, sizeof cell) != (tmsize_t)sizeof cell;
            bad += cell[((86 % TILE) * TILE + 149 % TILE) * B] != a[(172 * W + 298) * B];
        } else {
            bad++;
        }
        if (t) TIFFClose(t);
    }
    /* a page of codes: 16 bits, one level */
    Copy two = {b, W, 2, TILE};
    bad += TilePyramid_open(arena, path, W, H, 2, TILE, "", &p) != 0 || TilePyramid_lines(p, a, H, W * 2) != 0 || TilePyramid_close(&p) != 0;
    bad += TilePyramid_info(path, &info) != 0 || info.bytes != 2 || info.w != W;
    bad += TilePyramid_each(one, 1, 0, H, copy_tile, &two) != 0 || memcmp(a, b, W * H * 2) != 0;
    bad += TilePyramid_open(arena, path, W, H, B, TILE, "", &p) != 0;
    if (p) bad += TilePyramid_lines(p, a, 40, W * B) != 0 || TilePyramid_close(&p) != -1;    /* lines are missing */
    remove(path);
    Arena_dispose(&arena);
    fprintf(stderr, "  tile_pyramid selftest: %s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
