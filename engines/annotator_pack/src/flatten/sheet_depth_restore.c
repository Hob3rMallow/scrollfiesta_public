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
    fprintf(stderr,"[selftest] sheet depth restoration %s (%d failures)\n",failures ? "FAIL" : "PASS",failures);
    return failures ? -1 : 0;
}
