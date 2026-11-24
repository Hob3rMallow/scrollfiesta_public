#include "sheet_depth_restore.h"
#include "rawtex_tifxyz.h"
#include "../common/arena.h"
#include "../common/json_read.h"
#include "../common/tiff_io.h"
#include "../common/ves_platform.h"
#include "tiffio.h"

#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

/* I/O buffers are bounded by the requested crop, never the full sheet. */
static int sdr_roi(Arena_T arena, const char *path, unsigned bits, size_t x0, size_t y0,
                   size_t w, size_t h, void *out)
{
    TIFF *t = TIFFOpen(path, "r");
    uint32_t W = 0, H = 0;
    uint16_t b = 0, samples = 0, fmt = SAMPLEFORMAT_UINT, compression = 0;
    const size_t bytes = bits / 8;
    size_t row = 0;
    int rc = -1;
    if (t == NULL) return -1;
    TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &W); TIFFGetField(t, TIFFTAG_IMAGELENGTH, &H);
    TIFFGetFieldDefaulted(t, TIFFTAG_BITSPERSAMPLE, &b);
    TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLESPERPIXEL, &samples);
    TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLEFORMAT, &fmt);
    TIFFGetFieldDefaulted(t, TIFFTAG_COMPRESSION, &compression);
    if (b != bits || samples != 1 || x0 > W || y0 > H || w > W-x0 || h > H-y0 ||
        (bits == 32 && fmt != SAMPLEFORMAT_IEEEFP)) goto done;
    if (TIFFIsTiled(t)) {
        uint32_t tw = 0, th = 0;
        uint8_t *buf = NULL;
        size_t ty = 0;
        TIFFGetField(t, TIFFTAG_TILEWIDTH, &tw); TIFFGetField(t, TIFFTAG_TILELENGTH, &th);
        if (!tw || !th || TIFFTileSize(t) < (tmsize_t)((size_t)tw*th*bytes)) goto done;
        buf = ARENA_ALLOC(arena, (long)TIFFTileSize(t));
        for (ty = y0/th*th; ty < y0+h; ty += th) {
            size_t tx = 0;
            for (tx = x0/tw*tw; tx < x0+w; tx += tw) {
                size_t ry = ty > y0 ? ty : y0, ex = tx+tw < x0+w ? tx+tw : x0+w;
                const size_t sx = tx > x0 ? tx : x0, ey = ty+th < y0+h ? ty+th : y0+h;
                if (TIFFReadTile(t, buf, (uint32_t)tx, (uint32_t)ty, 0, 0) < 0) goto done;
                for (; ry < ey; ry++)
                    memcpy((uint8_t *)out+((ry-y0)*w+sx-x0)*bytes,
                           buf+((ry-ty)*tw+sx-tx)*bytes, (ex-sx)*bytes);
            }
        }
    } else {
        uint32_t rps = 0;
        uint8_t *buf = ARENA_ALLOC(arena, (long)TIFFScanlineSize(t));
        TIFFGetFieldDefaulted(t, TIFFTAG_ROWSPERSTRIP, &rps);
        if (!rps || TIFFScanlineSize(t) < (tmsize_t)((size_t)W*bytes)) goto done;
        /* Start at the strip boundary for codecs without random row access. */
        row = compression == COMPRESSION_NONE ? y0 : y0/rps*rps;
        for (; row < y0+h; row++) {
            if (TIFFReadScanline(t, buf, (uint32_t)row, 0) < 0) goto done;
            if (row >= y0) memcpy((uint8_t *)out+(row-y0)*w*bytes, buf+x0*bytes, w*bytes);
        }
    }
    rc = 0;
done:
    TIFFClose(t);
    if (rc) fprintf(stderr, "ERROR: depth restoration cannot read ROI from %s\n", path);
    return rc;
}

static int sdr_write(const char *path, const void *data, size_t n)
{
    FILE *fp = NULL;
    int ok = 0;
    if (ves_ensure_parent_dir(path) != 0 || (fp = fopen(path, "wb")) == NULL) return -1;
    ok = fwrite(data, 1, n, fp) == n;
    if (fclose(fp) != 0) ok = 0;
    return ok ? 0 : -1;
}

static int sdr_text(const char *path, const char *text)
{
    return sdr_write(path, text, strlen(text));
}

static size_t sdr_integer(const JsonValue *j)
{
    const double d = Json_as_double(j, -1);
    return isfinite(d) && d >= 0 && d <= INT32_MAX && floor(d) == d ? (size_t)d : SIZE_MAX;
}

static int sdr_load_volume(Arena_T arena, const char *dir, const JsonValue *meta,
                           size_t x0, size_t y0, size_t w, size_t h,
                           size_t D, size_t W, size_t H, uint8_t *volume)
{
    const JsonValue *chunks = Json_object_get(meta, "chunks");
    const char *dtype = Json_as_string(Json_object_get(meta, "dtype"));
    const char *order = Json_as_string(Json_object_get(meta, "order"));
    const char *sep = Json_as_string(Json_object_get(meta, "dimension_separator"));
    size_t C = sdr_integer(Json_array_get(chunks, 1)), cy = 0;
    uint8_t *chunk = NULL;
    if (sep == NULL) sep = ".";
    if (Json_member_long(meta, "zarr_format", 0) != 2 || dtype == NULL || strcmp(dtype, "|u1") ||
        order == NULL || strcmp(order, "C") || (strcmp(sep, "/") && strcmp(sep, ".")) ||
        Json_type(Json_object_get(meta, "compressor")) != JSON_NULL ||
        Json_type(Json_object_get(meta, "filters")) != JSON_NULL ||
        Json_member_double(meta, "fill_value", -1) != 0 ||
        Json_array_len(chunks) != 3 || sdr_integer(Json_array_get(chunks, 0)) != D ||
        C == 0 || C > 4096 || sdr_integer(Json_array_get(chunks, 2)) != C) return -1;
    chunk = ARENA_ALLOC(arena, (long)(D*C*C));
    for (cy = y0/C; cy*C < y0+h; cy++) {
        size_t cx = 0;
        for (cx = x0/C; cx*C < x0+w; cx++) {
            char path[2400];
            FILE *fp = NULL;
            size_t r = 0, k = 0;
            const size_t sy = cy*C > y0 ? cy*C : y0, ey = (cy+1)*C < y0+h ? (cy+1)*C : y0+h;
            const size_t sx = cx*C > x0 ? cx*C : x0, ex = (cx+1)*C < x0+w ? (cx+1)*C : x0+w;
            snprintf(path, sizeof path, "%s/0%c%zu%c%zu", dir, sep[0], cy, sep[0], cx);
            fp = fopen(path, "rb");
            /* Missing chunks are fill 0. Support verification below fails if a
             * purportedly usable cell has no samples. */
            if (fp == NULL) continue;
            if (fread(chunk, 1, D*C*C, fp) != D*C*C || fgetc(fp) != EOF) {
                fclose(fp); return -1;
            }
            fclose(fp);
            for (k = 0; k < D; k++)
                for (r = sy; r < ey; r++)
                    memcpy(volume+(k*H+r-y0)*W+sx-x0, chunk+(k*C+r-cy*C)*C+sx-cx*C, ex-sx);
        }
    }
    return 0;
}

static int sdr_normalize(uint8_t *volume, const uint8_t *inward, const uint8_t *support,
                          const float *xyz, size_t W, size_t H, size_t D,
                          uint8_t *ct, uint8_t *reversed, size_t *kept, size_t *restored)
{
    size_t i = 0, p = W*H;
    *kept = 0; *restored = 0;
    for (i = 0; i < p; i++) {
        size_t k = 0;
        int any = 0;
        if (inward[i] && !support[i]) return -1;
        if (!support[i]) {
            for (k = 0; k < D; k++) volume[k*p+i] = 0;
            continue;
        }
        if (i/W+1 >= H || i%W+1 >= W) return -1;
        for (k = 0; k < 3; k++) {
            size_t j = 0;
            const size_t corners[4] = {i, i+1, i+W, i+W+1};
            for (j = 0; j < 4; j++)
                if (!isfinite(xyz[k*p+corners[j]]) || xyz[k*p+corners[j]] < 0) return -1;
        }
        for (k = 0; k < D; k++) any |= volume[k*p+i];
        if (!any) return -1;
        if (!inward[i]) {
            for (k = 0; k < D/2; k++) {
                const uint8_t v = volume[k*p+i];
                volume[k*p+i] = volume[(D-1-k)*p+i]; volume[(D-1-k)*p+i] = v;
            }
            reversed[i] = 255; (*restored)++;
        } else (*kept)++;
        for (k = D/2-4; k <= D/2+4; k++)
            if (volume[k*p+i] > ct[i]) ct[i] = volume[k*p+i];
    }
    return 0;
}

static int sdr_save_volume(Arena_T arena, const char *dir, const uint8_t *v, size_t W, size_t H, size_t D)
{
    const size_t C = 128;
    char path[2400], text[1024];
    size_t cy = 0;
    uint8_t *chunk = ARENA_ALLOC(arena, (long)(D*C*C));
    for (cy = 0; cy*C < H; cy++) {
        size_t cx = 0;
        for (cx = 0; cx*C < W; cx++) {
            size_t k = 0, r = 0;
            const size_t h = H-cy*C < C ? H-cy*C : C, w = W-cx*C < C ? W-cx*C : C;
            memset(chunk, 0, D*C*C);
            for (k = 0; k < D; k++) for (r = 0; r < h; r++)
                memcpy(chunk+(k*C+r)*C, v+(k*H+cy*C+r)*W+cx*C, w);
            snprintf(path, sizeof path, "%s/0/0.%zu.%zu", dir, cy, cx);
            if (sdr_write(path, chunk, D*C*C)) return -1;
        }
    }
    snprintf(path, sizeof path, "%s/0/.zarray", dir);
    snprintf(text, sizeof text, "{\"zarr_format\":2,\"shape\":[%zu,%zu,%zu],\"chunks\":[%zu,128,128],"
             "\"dtype\":\"|u1\",\"compressor\":null,\"fill_value\":0,\"order\":\"C\",\"filters\":null,"
             "\"dimension_separator\":\".\"}\n", D,H,W,D);
    if (sdr_text(path, text)) return -1;
    snprintf(path, sizeof path, "%s/.zgroup", dir);
    if (sdr_text(path, "{\"zarr_format\":2}\n")) return -1;
    snprintf(path, sizeof path, "%s/.zattrs", dir);
    return sdr_text(path, "{\"depth_order\":\"inward\",\"method\":\"supported_cell_depth_permutation_v1\"}\n");
}

int SheetDepthRestore_run(const char *config_path)
{
    Arena_T arena = Arena_new();
    const JsonValue *cfg = Json_parse_file(arena, config_path, NULL), *ledger = NULL, *meta = NULL;
    const char *lp = Json_as_string(Json_object_get(cfg, "ledger")), *canvas = Json_as_string(Json_object_get(cfg, "canvas"));
    const char *out = Json_as_string(Json_object_get(cfg, "out_dir")), *id = Json_as_string(Json_object_get(cfg, "id"));
    const JsonValue *rect = Json_object_get(cfg, "rect"), *shape = NULL, *pieces = NULL, *render = NULL;
    const char *segment = NULL, *inward_path = NULL, *support_path = NULL;
    char path[2400], partial[2400], text[4096];
    size_t x0 = sdr_integer(Json_array_get(rect,0)), y0 = sdr_integer(Json_array_get(rect,1));
    size_t x1 = sdr_integer(Json_array_get(rect,2)), y1 = sdr_integer(Json_array_get(rect,3));
    size_t W = 0, H = 0, D = 0, plane = 0, i = 0, kept = 0, restored = 0;
    uint8_t *inward = NULL, *support = NULL, *volume = NULL, *ct = NULL, *reversed = NULL;
    float *xyz = NULL;
    int rc = -1;
    if (!cfg || !lp || !canvas || !out || !id || !id[0] || strspn(id,"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != strlen(id) ||
        Json_array_len(rect) != 4 || x1 == SIZE_MAX || y1 == SIZE_MAX || x0 >= x1 || y0 >= y1) goto done;
    ledger = Json_parse_file(arena, lp, NULL);
    shape = Json_object_get(Json_object_get(ledger,"node_grid"),"shape_hw");
    segment = Json_as_string(Json_object_get(ledger,"segment"));
    inward_path = Json_as_string(Json_object_get(ledger,"canvas_mask"));
    support_path = Json_as_string(Json_object_get(ledger,"canvas_ct_mask"));
    render = Json_object_get(ledger,"render");
    D = sdr_integer(Json_object_get(render,"num_slices"));
    if (!segment || !inward_path || !support_path || Json_array_len(shape) != 2 ||
        x1 >= sdr_integer(Json_array_get(shape,1)) || y1 >= sdr_integer(Json_array_get(shape,0)) ||
        D < 9 || D > 255 || D%2 != 1 || Json_member_double(render,"slice_step",0) != 1 ||
        !Json_as_bool(Json_object_get(render,"flip_normals"),0)) goto done;
    pieces = Json_object_get(ledger,"pieces");
    for (i = 0; i < Json_array_len(pieces); i++) {
        const JsonValue *p = Json_array_get(pieces,i);
        size_t a = sdr_integer(Json_array_get(p,0)), b = sdr_integer(Json_array_get(p,1));
        if (Json_array_len(p) != 7 || a == SIZE_MAX || b == SIZE_MAX || a == 0 || a >= b) goto done;
        if (Json_as_long(Json_array_get(p,6),0) && a-1 < x1+1 && b > x0) {
            fprintf(stderr,"ERROR: depth restoration of a reflected window needs a separate sheet mapping\n"); goto done;
        }
    }
    W = x1-x0+1; H = y1-y0+1;
    if (W > SIZE_MAX/H || W*H > (size_t)LONG_MAX/(D+3*sizeof(float)+4)) goto done;
    plane = W*H;
    inward = ARENA_CALLOC(arena,(long)plane,1); support = ARENA_CALLOC(arena,(long)plane,1);
    volume = ARENA_CALLOC(arena,(long)(D*plane),1); ct = ARENA_CALLOC(arena,(long)plane,1);
    reversed = ARENA_CALLOC(arena,(long)plane,1); xyz = ARENA_ALLOC(arena,(long)(3*plane*sizeof *xyz));
    if (sdr_roi(arena,inward_path,8,x0,y0,W,H,inward) || sdr_roi(arena,support_path,8,x0,y0,W,H,support)) goto done;
    for (i = 0; i < W; i++) inward[(H-1)*W+i] = support[(H-1)*W+i] = 0;
    for (i = 0; i < H; i++) inward[i*W+W-1] = support[i*W+W-1] = 0;
    for (i = 0; i < 3; i++) {
        snprintf(path,sizeof path,"%s/%c.tif",segment,"zyx"[i]);
        if (sdr_roi(arena,path,32,x0,y0,W,H,xyz+i*plane)) goto done;
    }
    snprintf(path,sizeof path,"%s/.zarray",canvas); meta = Json_parse_file(arena,path,NULL);
    {
        const JsonValue *vs = Json_object_get(meta,"shape");
        if (Json_array_len(vs) != 3 || sdr_integer(Json_array_get(vs,0)) != D ||
            sdr_integer(Json_array_get(vs,1)) != sdr_integer(Json_array_get(shape,0)) ||
            sdr_integer(Json_array_get(vs,2)) != sdr_integer(Json_array_get(shape,1))) goto done;
    }
    if (sdr_load_volume(arena,canvas,meta,x0,y0,W-1,H-1,D,W,H,volume) ||
        sdr_normalize(volume,inward,support,xyz,W,H,D,ct,reversed,&kept,&restored)) goto done;
    /* No publication on an incomplete or unsupported crop. The entire directory
     * appears atomically after files and the receipt have been closed. */
    {
        struct stat st;
        if (stat(out,&st) == 0) { fprintf(stderr,"ERROR: refusing existing %s\n",out); goto done; }
    }
    snprintf(partial,sizeof partial,"%s.partial",out);
    if (ves_ensure_parent_dir(partial) || ves_mkdir(partial)) goto done;
    snprintf(path,sizeof path,"%s/render/%s_layers.zarr",partial,id);
    if (sdr_save_volume(arena,path,volume,W,H,D)) goto done;
    snprintf(path,sizeof path,"%s/render/%s_ct_composite.tif",partial,id);
    if (RawtexTifxyz_save_gray(path,ct,W,H)) goto done;
    snprintf(path,sizeof path,"%s/support.tif",partial);
    if (RawtexTifxyz_save_gray(path,support,W,H)) goto done;
    snprintf(path,sizeof path,"%s/reversed.tif",partial);
    if (RawtexTifxyz_save_gray(path,reversed,W,H)) goto done;
    snprintf(path,sizeof path,"%s/mesh/%s_p000",partial,id);
    for (i = 0; i < plane; i++)
        if (!isfinite(xyz[i]) || !isfinite(xyz[plane+i]) || !isfinite(xyz[2*plane+i]) ||
            xyz[i] < 0 || xyz[plane+i] < 0 || xyz[2*plane+i] < 0)
            xyz[i] = xyz[plane+i] = xyz[2*plane+i] = NAN;
    if (RawtexTifxyz_write(path,id,xyz,W,H,"\"source\":\"exact corner-grid crop; depth permutation only\"")) goto done;
    snprintf(path,sizeof path,"%s/render/orient.json",partial);
    if (sdr_text(path,"{\"inward_is_reversed\":false,\"method\":\"supported_cell_depth_permutation_v1\",\"local_reversals\":\"../reversed.tif\"}\n")) goto done;
    snprintf(path,sizeof path,"%s/render/render.json",partial);
    snprintf(text,sizeof text,"{\"settings\":{\"num_slices\":%zu,\"slice_step\":1,\"ct_composite\":[-4,4]},\"reused_render\":true}\n",D);
    if (sdr_text(path,text)) goto done;
    snprintf(path,sizeof path,"%s/restoration.json",partial);
    snprintf(text,sizeof text,"{\"schema\":\"supported-cell-depth-restoration-v1\",\"shape\":[%zu,%zu,%zu],"
             "\"rect\":[%zu,%zu,%zu,%zu],\"kept_pixels\":%zu,\"restored_pixels\":%zu,"
             "\"world_coordinates_changed\":0,\"filled_cells\":0,\"method\":\"reverse depth only where CT support exists and inward mask is zero\"}\n",
             D,H,W,x0,y0,x1,y1,kept,restored);
    if (sdr_text(path,text) || rename(partial,out)) goto done;
    fprintf(stderr,"[depth restore] %zux%zu: %zu original cells kept, %zu supported cells restored; world grid unchanged\n",W,H,kept,restored);
    rc = 0;
done:
    if (rc) fprintf(stderr,"ERROR: supported-cell depth restoration failed; no replacement published\n");
    Arena_dispose(&arena);
    return rc;
}

/* ------------------------------------------------------------------ render-order repair of served sheet volumes */

/* 2026-11-04 (the user: "yes, fix the layer reversal (obviously!)"): sheet volumes converted with
 * "depth_normalization" (sheet_layers --canvas-to-sheet-zarr, 10-19..11-04) serve every supported cell outside the
 * export's inward mask with its layers REVERSED. On turned-over papyrus that mirrors the material: the papyrus profile
 * and the ink models agree with the render's order, not the reversed one (output/closeup_depth_scale_20261104/README.md).
 * The repair reverses exactly those cells once more -- an involution, so they end in the render's order, what the fixed
 * converter writes -- in the served zarr v2 array (raw |u1 chunks, depth unchunked), chunk file by chunk file:
 *     chunk -> <chunk>.render.tmp -> <chunk>.render, journal "staged <cy>.<cx>", <chunk>.render -> <chunk>.
 * A restart first completes every journalled chunk whose .render is still there, then redoes the others from their
 * untouched originals (an unjournalled .render or .render.tmp is dropped), so no cell is ever reversed twice. A chunk
 * that is shared by hard link with another volume keeps that volume's file (the rename replaces this entry only).
 * Job: {"schema": "sheet-render-order-repair-job-v1", "array": <zarr v2 array dir>, "journal": <path>,
 *       "receipt": <path>, "threads": n, "dry_run": bool,
 *       "blocks": [{"k", "col0", "col1", "support": <tif>, "inward": <tif>}, ...]}  (sorted by col0, disjoint)
 * A block's restored cells: support && !inward in its frame (row v, column u - col0); both masks are the block's
 * sheet grid (the converter's canvas_sheet_depth_masks, which mapped them through the piece reflections). */
typedef struct RoCell { uint32_t v; uint16_t x; } RoCell;

typedef struct RoCtx {
    const char *array;
    char sep;
    size_t D, H, W, ch, cw;
    int dry_run, threads;
    uint64_t *done;              /* journalled chunk keys (cy << 32 | cx), sorted */
    size_t ndone;
    FILE *journal;
    int stop_after, stop_phase;  /* selftest only: stop after this many rewritten chunks (phase 1: the journal line is
                                    written, the final rename not done; phase 2: .render written, no journal line) */
    long long rewritten, unchanged, missing, cells, cells_changed, chunks_planned;
    int failed, stopped;
} RoCtx;

static int ro_cmp_key(const void *a, const void *b)
{
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int ro_journalled(const RoCtx *c, uint64_t key)
{
    return c->ndone && bsearch(&key, c->done, c->ndone, sizeof *c->done, ro_cmp_key) != NULL;
}

static int ro_exists(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0;
}

/* rename over an existing file; a reader that holds the destination open briefly is waited for */
static int ro_replace(const char *src, const char *dst)
{
#ifdef _WIN32
    int tries = 0;
    for (tries = 0; tries < 200; tries++) {
        if (MoveFileExA(src, dst, MOVEFILE_REPLACE_EXISTING)) return 0;
        Sleep(25);
    }
    return -1;
#else
    return rename(src, dst);
#endif
}

static void ro_chunk_path(const RoCtx *c, size_t cy, size_t cx, char *out, size_t n)
{
    snprintf(out, n, "%s/0%c%zu%c%zu", c->array, c->sep, cy, c->sep, cx);
}

/* one chunk: its restored cells' stacks reversed (offsets in the chunk plane), published through the journal */
static int ro_chunk(RoCtx *c, size_t cy, size_t cx, const uint32_t *off, size_t n, uint8_t *buf, long long *rew,
                    long long *unch, long long *miss, long long *cch)
{
    char path[2400], tmp[2448], ren[2448];
    const size_t plane = c->ch * c->cw, bytes = c->D * plane;
    const uint64_t key = ((uint64_t)cy << 32) | (uint64_t)cx;
    size_t i = 0, d = 0;
    long long changed = 0;
    FILE *fp = NULL;
    if (ro_journalled(c, key)) return 0;                      /* done before (completed by the recovery pass) */
    ro_chunk_path(c, cy, cx, path, sizeof path);
    snprintf(tmp, sizeof tmp, "%s.render.tmp", path);
    snprintf(ren, sizeof ren, "%s.render", path);
    if (!c->dry_run) { remove(tmp); remove(ren); }            /* an unjournalled attempt: the original is intact */
    if ((fp = fopen(path, "rb")) == NULL) { (*miss)++; return 0; }   /* never written: fill 0, nothing to reverse */
    if (fread(buf, 1, bytes, fp) != bytes || fgetc(fp) != EOF) {
        fclose(fp);
        fprintf(stderr, "ERROR: render-order repair: %s is not a raw %zu-byte chunk\n", path, bytes);
        return -1;
    }
    fclose(fp);
    for (i = 0; i < n; i++) {
        int cell = 0;
        for (d = 0; d < c->D / 2; d++) {
            uint8_t *a = buf + d * plane + off[i], *b = buf + (c->D - 1 - d) * plane + off[i];
            if (*a != *b) { const uint8_t t = *a; *a = *b; *b = t; cell = 1; }
        }
        changed += cell;
    }
    *cch += changed;
    if (!changed) { (*unch)++; return 0; }                    /* zero or palindromic stacks: the file stays */
    if (c->dry_run) { (*rew)++; return 0; }
    if (sdr_write(tmp, buf, bytes) != 0 || ro_replace(tmp, ren) != 0) {
        fprintf(stderr, "ERROR: render-order repair: cannot write %s\n", ren);
        return -1;
    }
    {
        int stop = 0, bad = 0;
#pragma omp critical(ro_journal)
        {
            if (c->stop_after >= 0 && c->rewritten >= c->stop_after) stop = 1;
            if (!(stop && c->stop_phase == 2)) {
                bad = fprintf(c->journal, "staged %zu.%zu\n", cy, cx) < 0 || fflush(c->journal) != 0;
                if (!bad) c->rewritten++;
            }
        }
        if (bad) { fprintf(stderr, "ERROR: render-order repair: the journal cannot be written\n"); return -1; }
        if (stop) { c->stopped = 1; return 0; }
    }
    if (ro_replace(ren, path) != 0) {
        fprintf(stderr, "ERROR: render-order repair: cannot replace %s (its repaired copy stays as %s; a rerun finishes it)\n",
                path, ren);
        return -1;
    }
    (*rew)++;
    return 0;
}

/* the cells of chunk column cx, bucketed by chunk row; the chunks of one column in parallel */
static int ro_flush_column(RoCtx *c, size_t cx, const RoCell *cells, size_t n)
{
    const size_t ny = (c->H + c->ch - 1) / c->ch;
    size_t *start = NULL, i = 0;
    uint32_t *off = NULL;
    long long rew = 0, unch = 0, miss = 0, cch = 0;
    int failed = 0, y = 0;
    if (!n) return 0;
    start = (size_t *)calloc(ny + 1, sizeof *start);
    off = (uint32_t *)malloc(n * sizeof *off);
    if (start == NULL || off == NULL) { free(start); free(off); return -1; }
    for (i = 0; i < n; i++) start[cells[i].v / c->ch + 1]++;
    for (i = 0; i < ny; i++) start[i + 1] += start[i];
    {
        size_t *fill = (size_t *)malloc((ny + 1) * sizeof *fill);
        if (fill == NULL) { free(start); free(off); return -1; }
        memcpy(fill, start, (ny + 1) * sizeof *fill);
        for (i = 0; i < n; i++) {
            const size_t cy = cells[i].v / c->ch;
            off[fill[cy]++] = (uint32_t)((cells[i].v % c->ch) * c->cw + cells[i].x);
        }
        free(fill);
    }
    for (i = 0; i < ny; i++) c->chunks_planned += start[i + 1] > start[i];
#pragma omp parallel num_threads(c->threads) reduction(+:rew,unch,miss,cch)
    {
        uint8_t *buf = (uint8_t *)malloc(c->D * c->ch * c->cw);
#pragma omp for schedule(dynamic, 1)
        for (y = 0; y < (int)ny; y++) {
            if (start[y + 1] == start[y] || failed || c->stopped) continue;
            if (buf == NULL || ro_chunk(c, (size_t)y, cx, off + start[y], start[y + 1] - start[y], buf, &rew, &unch,
                                        &miss, &cch) != 0) {
#pragma omp critical(ro_fail)
                failed = 1;
            }
        }
        free(buf);
    }
    c->unchanged += unch; c->missing += miss; c->cells_changed += cch;
    if (c->dry_run) c->rewritten += rew;
    free(start);
    free(off);
    return failed ? -1 : 0;
}

static int ro_add_cell(RoCell **cells, size_t *n, size_t *cap, size_t v, size_t x)
{
    if (*n == *cap) {
        const size_t nc = *cap ? 2 * *cap : 65536;
        RoCell *g = (RoCell *)realloc(*cells, nc * sizeof *g);
        if (g == NULL) return -1;
        *cells = g; *cap = nc;
    }
    (*cells)[*n].v = (uint32_t)v;
    (*cells)[*n].x = (uint16_t)x;
    (*n)++;
    return 0;
}

static int ro_load_journal(RoCtx *c, const char *path)
{
    FILE *fp = fopen(path, "rb");
    char line[256];
    size_t cap = 0;
    if (fp == NULL) return 0;
    while (fgets(line, sizeof line, fp) != NULL) {
        unsigned long long cy = 0, cx = 0;
        if (sscanf(line, "staged %llu.%llu", &cy, &cx) != 2) continue;
        if (c->ndone == cap) {
            const size_t nc = cap ? 2 * cap : 4096;
            uint64_t *g = (uint64_t *)realloc(c->done, nc * sizeof *g);
            if (g == NULL) { fclose(fp); return -1; }
            c->done = g; cap = nc;
        }
        c->done[c->ndone++] = ((uint64_t)cy << 32) | (uint64_t)cx;
    }
    fclose(fp);
    qsort(c->done, c->ndone, sizeof *c->done, ro_cmp_key);
    return 0;
}

static int ro_run(const char *job_path, int stop_after, int stop_phase)
{
    Arena_T arena = Arena_new();
    const JsonValue *job = Json_parse_file(arena, job_path, NULL), *meta = NULL, *blocks = NULL;
    const char *array = NULL, *jpath = NULL, *rpath = NULL, *schema = NULL, *sep = NULL, *dtype = NULL, *order = NULL;
    char path[2400], tmp[2448];
    RoCtx c;
    RoCell *cells = NULL;
    size_t ncell = 0, capcell = 0, b = 0, cur = SIZE_MAX, recovered = 0;
    long long *per_block = NULL;
    char *receipt = NULL;
    double t0 = ves_clock_sec();
    int rc = -1;
    memset(&c, 0, sizeof c);
    c.stop_after = stop_after; c.stop_phase = stop_phase;
    schema = Json_as_string(Json_object_get(job, "schema"));
    array = Json_as_string(Json_object_get(job, "array"));
    jpath = Json_as_string(Json_object_get(job, "journal"));
    rpath = Json_as_string(Json_object_get(job, "receipt"));
    blocks = Json_object_get(job, "blocks");
    if (job == NULL || schema == NULL || strcmp(schema, "sheet-render-order-repair-job-v1") || array == NULL ||
        jpath == NULL || rpath == NULL || Json_type(blocks) != JSON_ARRAY) {
        fprintf(stderr, "ERROR: %s is not a sheet-render-order-repair-job-v1\n", job_path);
        goto done;
    }
    c.array = array;
    c.dry_run = Json_as_bool(Json_object_get(job, "dry_run"), 0);
    c.threads = (int)Json_member_long(job, "threads", 1);
    if (c.threads < 1 || c.threads > 64) c.threads = 1;
    snprintf(path, sizeof path, "%s/.zarray", array);
    meta = Json_parse_file(arena, path, NULL);
    sep = Json_as_string(Json_object_get(meta, "dimension_separator"));
    dtype = Json_as_string(Json_object_get(meta, "dtype"));
    order = Json_as_string(Json_object_get(meta, "order"));
    {
        const JsonValue *shape = Json_object_get(meta, "shape"), *chunks = Json_object_get(meta, "chunks");
        c.D = sdr_integer(Json_array_get(shape, 0));
        c.H = sdr_integer(Json_array_get(shape, 1));
        c.W = (size_t)Json_as_double(Json_array_get(shape, 2), -1);
        c.ch = sdr_integer(Json_array_get(chunks, 1));
        c.cw = sdr_integer(Json_array_get(chunks, 2));
        c.sep = sep == NULL ? '.' : sep[0];
        if (meta == NULL || Json_member_long(meta, "zarr_format", 0) != 2 || dtype == NULL || strcmp(dtype, "|u1") ||
            (order != NULL && strcmp(order, "C")) || (c.sep != '.' && c.sep != '/') ||
            Json_type(Json_object_get(meta, "compressor")) != JSON_NULL ||
            (Json_object_get(meta, "filters") && Json_type(Json_object_get(meta, "filters")) != JSON_NULL) ||
            Json_array_len(shape) != 3 || Json_array_len(chunks) != 3 || c.D < 3 || c.D == SIZE_MAX ||
            sdr_integer(Json_array_get(chunks, 0)) != c.D || c.H == SIZE_MAX || c.ch == SIZE_MAX || c.cw == SIZE_MAX ||
            !c.ch || !c.cw || c.ch > 4096 || c.cw > 65535 || !(Json_as_double(Json_array_get(shape, 2), -1) > 0)) {
            fprintf(stderr, "ERROR: %s is not a raw |u1 zarr v2 array with unchunked depth\n", path);
            goto done;
        }
    }
    if (ro_load_journal(&c, jpath) != 0) goto done;
    /* recovery: a journalled chunk whose repaired copy was not yet moved in */
    if (!c.dry_run)
        for (b = 0; b < c.ndone; b++) {
            char ren[2448];
            ro_chunk_path(&c, (size_t)(c.done[b] >> 32), (size_t)(c.done[b] & 0xFFFFFFFFu), path, sizeof path);
            snprintf(ren, sizeof ren, "%s.render", path);
            if (!ro_exists(ren)) continue;
            if (ro_replace(ren, path) != 0) { fprintf(stderr, "ERROR: render-order repair: cannot finish %s\n", path); goto done; }
            recovered++;
        }
    if (!c.dry_run && (c.journal = fopen(jpath, "ab")) == NULL) {
        fprintf(stderr, "ERROR: render-order repair: cannot open the journal %s\n", jpath);
        goto done;
    }
    per_block = (long long *)calloc(Json_array_len(blocks) + 1, sizeof *per_block);
    if (per_block == NULL) goto done;
    {
        long long prev_end = -1;
        for (b = 0; b < Json_array_len(blocks) && !c.stopped; b++) {
            const JsonValue *bj = Json_array_get(blocks, b);
            const char *sp = Json_as_string(Json_object_get(bj, "support")), *ip = Json_as_string(Json_object_get(bj, "inward"));
            const double c0d = Json_as_double(Json_object_get(bj, "col0"), -1), c1d = Json_as_double(Json_object_get(bj, "col1"), -1);
            uint8_t *sup = NULL, *inw = NULL;
            size_t sw = 0, sh = 0, iw = 0, ih = 0, col0 = 0, col1 = 0, w = 0, cx = 0;
            if (sp == NULL || ip == NULL || !(c0d >= 0) || !(c1d > c0d) || c0d != floor(c0d) || c1d != floor(c1d) ||
                c1d > (double)c.W || (long long)c0d < prev_end) {
                fprintf(stderr, "ERROR: render-order repair: block %zu lacks masks or its columns are out of order\n", b);
                goto done;
            }
            col0 = (size_t)c0d; col1 = (size_t)c1d; w = col1 - col0; prev_end = (long long)col1;
            if (RawtexTifxyz_load_gray(sp, &sup, &sw, &sh) != 0 || RawtexTifxyz_load_gray(ip, &inw, &iw, &ih) != 0 ||
                sw != w || iw != w || sh != ih || sh > c.H) {
                fprintf(stderr, "ERROR: render-order repair: block %zu masks %s (%zux%zu) / %s (%zux%zu) are not its %zu "
                        "columns of one grid\n", b, sp, sw, sh, ip, iw, ih, w);
                free(sup); free(inw);
                goto done;
            }
            for (cx = col0 / c.cw; cx * c.cw < col1; cx++) {
                const size_t u0 = cx * c.cw > col0 ? cx * c.cw : col0, u1 = (cx + 1) * c.cw < col1 ? (cx + 1) * c.cw : col1;
                size_t r = 0, u = 0;
                if (cx != cur) {
                    if (cur != SIZE_MAX && ro_flush_column(&c, cur, cells, ncell) != 0) { free(sup); free(inw); goto done; }
                    ncell = 0; cur = cx;
                    if (c.stopped) break;
                }
                for (r = 0; r < sh; r++)
                    for (u = u0; u < u1; u++) {
                        const size_t i = r * w + (u - col0);
                        if (sup[i] && !inw[i]) {
                            if (ro_add_cell(&cells, &ncell, &capcell, r, u % c.cw) != 0) { free(sup); free(inw); goto done; }
                            per_block[b]++;
                            c.cells++;
                        }
                    }
            }
            free(sup); free(inw);
        }
        if (!c.stopped && cur != SIZE_MAX && ro_flush_column(&c, cur, cells, ncell) != 0) goto done;
    }
    if (c.stopped) { rc = 3; goto done; }                      /* selftest stop: the journal stays as it is */
    if (c.journal != NULL) {
        fprintf(c.journal, "done %.3f\n", ves_clock_sec());
        if (fflush(c.journal) != 0) goto done;
    }
    {
        const size_t cap = 1024 + 24 * (Json_array_len(blocks) + 1);
        size_t o = 0;
        receipt = (char *)malloc(cap);
        if (receipt == NULL) goto done;
        o += (size_t)snprintf(receipt + o, cap - o,
            "{\"schema\": \"sheet-render-order-repair-v1\", \"dry_run\": %s, \"blocks\": %zu, \"cells\": %lld, "
            "\"cells_changed\": %lld, \"chunks_planned\": %lld, \"chunks_rewritten\": %lld, \"chunks_unchanged\": %lld, "
            "\"chunks_missing\": %lld, \"chunks_journalled_before\": %zu, \"chunks_recovered\": %zu, \"seconds\": %.1f, "
            "\"cells_per_block\": [", c.dry_run ? "true" : "false", Json_array_len(blocks), c.cells, c.cells_changed,
            c.chunks_planned, c.rewritten, c.unchanged, c.missing, c.ndone, recovered, ves_clock_sec() - t0);
        for (b = 0; b < Json_array_len(blocks); b++)
            o += (size_t)snprintf(receipt + o, cap - o, "%s%lld", b ? ", " : "", per_block[b]);
        snprintf(receipt + o, cap - o, "]}\n");
    }
    snprintf(tmp, sizeof tmp, "%s.partial", rpath);
    if (sdr_text(tmp, receipt) != 0 || ro_replace(tmp, rpath) != 0) goto done;
    fprintf(stderr, "[render-order repair] %s: %lld restored cells in %zu blocks, %lld changed; %lld chunks %s, %lld unchanged, "
            "%lld never written, %zu journalled before (%zu finished now) (%.1fs)\n", array, c.cells, Json_array_len(blocks),
            c.cells_changed, c.rewritten, c.dry_run ? "would be rewritten" : "rewritten", c.unchanged, c.missing, c.ndone,
            recovered, ves_clock_sec() - t0);
    rc = 0;
done:
    if (c.journal != NULL) fclose(c.journal);
    free(c.done);
    free(cells);
    free(per_block);
    free(receipt);
    Arena_dispose(&arena);
    return rc;
}

int SheetDepthRestore_render_order_repair(const char *job_path)
{
    return ro_run(job_path, -1, 0);
}

/* a 21 x 300 x 400 raw array (one chunk never written), two blocks meeting inside chunk column 1, restored cells in
 * every chunk column; the repair equals the cells reversed once, through a stop after the journal line, a stop before
 * it, a stale .render.tmp, a rerun and a dry run */
static int ro_selftest(void)
{
    enum { D = 21, H = 300, W = 400, C = 128 };
    char dir[1024], path[1400], job[1400], text[4096];
    uint8_t *vol = (uint8_t *)malloc((size_t)D * H * W), *want = (uint8_t *)malloc((size_t)D * H * W);
    uint8_t *sup[2] = {NULL, NULL}, *inw[2] = {NULL, NULL}, *buf = (uint8_t *)malloc((size_t)D * C * C);
    const size_t cols[3] = {0, 200, 400};
    int f = 0, round = 0;
    if (vol == NULL || want == NULL || buf == NULL || ves_selftest_dir(dir, sizeof dir, "sheet_render_order")) {
        free(vol); free(want); free(buf);
        return -1;
    }
    for (round = 0; round < 3 && !f; round++) {
        size_t k = 0, y = 0, x = 0, cy = 0, cx = 0, b = 0;
        int r = 0;
        snprintf(path, sizeof path, "%s/r%d/arr", dir, round);
        for (k = 0; k < D; k++) for (y = 0; y < H; y++) for (x = 0; x < W; x++)
            vol[(k * H + y) * W + x] = (uint8_t)((k * 37 + y * 11 + x * 5 + round) % 251 + 1);
        memcpy(want, vol, (size_t)D * H * W);
        for (b = 0; b < 2; b++) {
            const size_t w = cols[b + 1] - cols[b];
            sup[b] = (uint8_t *)malloc(w * H); inw[b] = (uint8_t *)malloc(w * H);
            if (sup[b] == NULL || inw[b] == NULL) { f++; break; }
            for (y = 0; y < H; y++) for (x = 0; x < w; x++) {
                const size_t u = cols[b] + x;
                sup[b][y * w + x] = (uint8_t)((y + u) % 13 ? 255 : 0);
                inw[b][y * w + x] = (uint8_t)((y * 3 + u) % 7 ? 255 : 0);
                if (sup[b][y * w + x] && !inw[b][y * w + x] && !(y / C == 2 && u / C == 3))
                    for (k = 0; k < D / 2; k++) {
                        const uint8_t t = want[(k * H + y) * W + u];
                        want[(k * H + y) * W + u] = want[((D - 1 - k) * H + y) * W + u];
                        want[((D - 1 - k) * H + y) * W + u] = t;
                    }
            }
            snprintf(text, sizeof text, "%s/r%d/sup%zu.tif", dir, round, b);
            f += RawtexTifxyz_save_gray(text, sup[b], w, H) != 0;
            snprintf(text, sizeof text, "%s/r%d/inw%zu.tif", dir, round, b);
            f += RawtexTifxyz_save_gray(text, inw[b], w, H) != 0;
        }
        /* the chunk (2, 3) was never written: its cells stay zero, so the expected volume holds zeros there */
        for (k = 0; k < D; k++) for (y = 2 * C; y < H; y++) for (x = 3 * C; x < W; x++) want[(k * H + y) * W + x] = 0;
        for (cy = 0; cy * C < H; cy++) for (cx = 0; cx * C < W; cx++) {
            if (cy == 2 && cx == 3) continue;
            memset(buf, 0, (size_t)D * C * C);
            for (k = 0; k < D; k++) for (y = 0; y < C && cy * C + y < H; y++) for (x = 0; x < C && cx * C + x < W; x++)
                buf[(k * C + y) * C + x] = vol[(k * H + cy * C + y) * W + cx * C + x];
            snprintf(text, sizeof text, "%s/0.%zu.%zu", path, cy, cx);
            f += sdr_write(text, buf, (size_t)D * C * C) != 0;
        }
        snprintf(text, sizeof text, "%s/.zarray", path);
        f += sdr_text(text, "{\"zarr_format\":2,\"shape\":[21,300,400],\"chunks\":[21,128,128],\"dtype\":\"|u1\","
                            "\"compressor\":null,\"fill_value\":0,\"order\":\"C\",\"filters\":null,"
                            "\"dimension_separator\":\".\"}\n") != 0;
        snprintf(job, sizeof job, "%s/r%d/job.json", dir, round);
        snprintf(text, sizeof text, "{\"schema\": \"sheet-render-order-repair-job-v1\", \"array\": \"%s\", "
                 "\"journal\": \"%s/r%d/journal.txt\", \"receipt\": \"%s/r%d/receipt.json\", \"threads\": %d, "
                 "\"blocks\": [{\"k\": 0, \"col0\": 0, \"col1\": 200, \"support\": \"%s/r%d/sup0.tif\", "
                 "\"inward\": \"%s/r%d/inw0.tif\"}, {\"k\": 1, \"col0\": 200, \"col1\": 400, "
                 "\"support\": \"%s/r%d/sup1.tif\", \"inward\": \"%s/r%d/inw1.tif\"}]}", path, dir, round, dir, round,
                 round == 2 ? 3 : 1, dir, round, dir, round, dir, round, dir, round);
        f += sdr_text(job, text) != 0;
        if (round == 0) {          /* stopped after the journal line of its 3rd rewrite, then finished */
            r = ro_run(job, 2, 1);
            f += r != 3;
        } else if (round == 1) {   /* stopped before the journal line (an orphan .render), plus a stale .tmp */
            r = ro_run(job, 2, 2);
            f += r != 3;
            snprintf(text, sizeof text, "%s/0.1.1.render.tmp", path);
            f += sdr_text(text, "partial") != 0;
        } else {                   /* a dry run first: it counts the work and changes no file */
            char dry[1400], rec[1400];
            Arena_T ra = Arena_new();
            const JsonValue *rj = NULL;
            snprintf(dry, sizeof dry, "%s/r2/job_dry.json", dir);
            snprintf(rec, sizeof rec, "%s/r2/receipt_dry.json", dir);
            snprintf(text, sizeof text, "{\"schema\": \"sheet-render-order-repair-job-v1\", \"array\": \"%s\", "
                     "\"journal\": \"%s/r2/journal_dry.txt\", \"receipt\": \"%s\", \"threads\": 2, \"dry_run\": true, "
                     "\"blocks\": [{\"k\": 0, \"col0\": 0, \"col1\": 200, \"support\": \"%s/r2/sup0.tif\", "
                     "\"inward\": \"%s/r2/inw0.tif\"}, {\"k\": 1, \"col0\": 200, \"col1\": 400, "
                     "\"support\": \"%s/r2/sup1.tif\", \"inward\": \"%s/r2/inw1.tif\"}]}", path, dir, rec, dir, dir, dir, dir);
            f += sdr_text(dry, text) != 0;
            f += ro_run(dry, -1, 0) != 0;
            rj = Json_parse_file(ra, rec, NULL);
            f += rj == NULL || Json_member_long(rj, "chunks_rewritten", 0) < 1 || Json_member_long(rj, "cells", 0) < 1;
            snprintf(text, sizeof text, "%s/0.0.0", path);
            {
                FILE *fp = fopen(text, "rb");
                size_t yy = 0, xx = 0, kk = 0;
                if (fp == NULL || fread(buf, 1, (size_t)D * C * C, fp) != (size_t)D * C * C) f++;
                else
                    for (kk = 0; kk < D; kk++) for (yy = 0; yy < C; yy++) for (xx = 0; xx < C; xx++)
                        f += buf[(kk * C + yy) * C + xx] != vol[(kk * H + yy) * W + xx];
                if (fp) fclose(fp);
            }
            Arena_dispose(&ra);
            if (f) fprintf(stderr, "  FAIL render-order repair dry run\n");
        }
        f += ro_run(job, -1, 0) != 0;
        f += ro_run(job, -1, 0) != 0;                          /* a rerun changes nothing */
        for (cy = 0; cy * C < H && !f; cy++) for (cx = 0; cx * C < W && !f; cx++) {
            FILE *fp = NULL;
            snprintf(text, sizeof text, "%s/0.%zu.%zu", path, cy, cx);
            fp = fopen(text, "rb");
            if (cy == 2 && cx == 3) { f += fp != NULL; if (fp) fclose(fp); continue; }
            if (fp == NULL || fread(buf, 1, (size_t)D * C * C, fp) != (size_t)D * C * C) { f++; if (fp) fclose(fp); break; }
            fclose(fp);
            for (k = 0; k < D; k++) for (y = 0; y < C && cy * C + y < H; y++) for (x = 0; x < C && cx * C + x < W; x++)
                if (buf[(k * C + y) * C + x] != want[(k * H + cy * C + y) * W + cx * C + x]) { f++; k = D; break; }
            snprintf(text, sizeof text, "%s/0.%zu.%zu.render", path, cy, cx);
            f += ro_exists(text);
            snprintf(text, sizeof text, "%s/0.%zu.%zu.render.tmp", path, cy, cx);
            f += ro_exists(text);
        }
        if (f) fprintf(stderr, "  FAIL render-order repair round %d\n", round);
        for (b = 0; b < 2; b++) { free(sup[b]); free(inw[b]); sup[b] = inw[b] = NULL; }
    }
    free(vol); free(want); free(buf);
    if (!f) ves_selftest_clean(dir);
    return f ? -1 : 0;
}

int SheetDepthRestore_selftest(void)
{
    uint8_t volume[21*12] = {0}, old[21*12] = {0}, inward[12] = {255,0}, support[12] = {255,255};
    uint8_t ct[12] = {0}, reverse[12] = {0};
    float xyz[36];
    size_t i = 0, k = 0, kept = 0, restored = 0;
    int failures = 0;
    for (i = 0; i < 36; i++) xyz[i] = (float)i;
    for (i = 0; i < 12; i++) for (k = 0; k < 21; k++) volume[k*12+i] = (uint8_t)(1+k*3+i);
    memcpy(old,volume,sizeof old);
    failures += sdr_normalize(volume,inward,support,xyz,4,3,21,ct,reverse,&kept,&restored) != 0;
    failures += kept != 1 || restored != 1 || reverse[0] || reverse[1] != 255 || ct[0] != old[14*12] || ct[1] != old[14*12+1];
    for (k = 0; k < 21; k++) {
        failures += volume[k*12] != old[k*12] || volume[k*12+1] != old[(20-k)*12+1];
        for (i = 2; i < 12; i++) failures += volume[k*12+i] != 0;
    }
    inward[2] = 255;
    failures += sdr_normalize(volume,inward,support,xyz,4,3,21,ct,reverse,&kept,&restored) == 0;
    inward[2] = 0; xyz[5] = -1;
    failures += sdr_normalize(volume,inward,support,xyz,4,3,21,ct,reverse,&kept,&restored) == 0;
    failures += ro_selftest() != 0;
    fprintf(stderr,"[selftest] sheet depth restoration + render-order repair %s (%d failures)\n",failures ? "FAIL" : "PASS",failures);
    return failures ? -1 : 0;
}
