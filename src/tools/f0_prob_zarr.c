/*
 * f0_prob_zarr.c -- the F0 probability cubes as an uncompressed uint8 zarr (2026-10-21).
 *
 *   f0_prob_zarr <probability_dir> <reference_zarr_root> <out_zarr_root>
 *   f0_prob_zarr --selftest
 *
 * The frozen F0 inference writes one float16 multi-page TIFF per 128^3 cube (<probability_dir>/z#####_y#####_x#####.tif,
 * cube id = voxel origin).  The native tools read volumes through src/common/zarr_u8 (the RAW CT, the fibre field), so
 * the post-layout repair (sheet_assemble's ribbon growth, the user 2026-10-21: "going back to the volumetric data and
 * also the predictions") reads the probability the same way: every cube becomes the chunk <out>/0/<cz>/<cy>/<cx> holding
 * round(255 * clamp(p, 0, 1)), on the reference zarr's shape and 128^3 chunk grid (the scan's RAW, so voxel (z, y, x)
 * means the same in both).  Chunks without a cube are absent (the reader's fill value 0).  Nothing else is changed:
 * the served masks stay what F0 wrote.  Writes <out>/.zgroup, <out>/0/.zarray and <out>/f0_prob_zarr.json (counts,
 * sources, encoding).
 *
 * Exit: 0 ok, 1 IO error, 2 usage error, 3 selftest failure.
 */
#include "../common/ves_platform.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <tiffio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/zarr_u8.h"

#define FPZ_CUBE 128
#define FPZ_ID_LEN 20                 /* z#####_y#####_x##### */

/* float16 -> float (pred_fold's / pred_dip's decoder) */
static float fpz_half(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) << 31, exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits = 0;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else { int e = -1; do { e++; man <<= 1; } while ((man & 0x400) == 0); bits = sign | ((uint32_t)(127 - 15 - e) << 23) | ((man & 0x3ff) << 13); }
    } else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float f = 0.0f; memcpy(&f, &bits, sizeof f);
    return f;
}

/* float -> float16 (round to nearest; the selftest's writer) */
static uint16_t fpz_to_half(float f)
{
    uint32_t b = 0; memcpy(&b, &f, sizeof b);
    uint32_t sign = (b >> 16) & 0x8000u; int32_t e = (int32_t)((b >> 23) & 0xff) - 127 + 15; uint32_t m = b & 0x7fffffu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t h = sign | ((uint32_t)e << 10) | (m >> 13);
    if (m & 0x1000u) h++;
    return (uint16_t)h;
}

/* one float16 cube -> uint8 round(255 p); 0 ok */
static int fpz_load(const char *path, uint8_t *out)
{
    TIFF *tif = TIFFOpen(path, "rb");
    if (!tif) return -1;
    uint16_t *row = (uint16_t *)malloc((size_t)FPZ_CUBE * sizeof *row);
    if (!row) { TIFFClose(tif); return -1; }
    int page = 0, rc = 0;
    do {
        uint32_t w = 0, h = 0; uint16_t bps = 0, fmt = 0;
        TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w); TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
        TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bps); TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &fmt);
        if (w != FPZ_CUBE || h != FPZ_CUBE || bps != 16 || fmt != SAMPLEFORMAT_IEEEFP || page >= FPZ_CUBE) { rc = -1; break; }
        for (uint32_t y = 0; y < h && rc == 0; y++) {
            if (TIFFReadScanline(tif, row, y, 0) < 0) { rc = -1; break; }
            uint8_t *dst = out + ((size_t)page * FPZ_CUBE + y) * FPZ_CUBE;
            for (uint32_t x = 0; x < w; x++) {
                float p = fpz_half(row[x]);
                if (!(p > 0.0f)) p = 0.0f;           /* NaN and negatives -> 0 */
                if (p > 1.0f) p = 1.0f;
                dst[x] = (uint8_t)lrintf(255.0f * p);
            }
        }
        page++;
    } while (rc == 0 && TIFFReadDirectory(tif));
    free(row); TIFFClose(tif);
    return rc == 0 && page == FPZ_CUBE ? 0 : -1;
}

static int fpz_write_file(const char *path, const void *data, size_t n)
{
    char tmp[2100];
    snprintf(tmp, sizeof tmp, "%s.tmp%d", path, ves_getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    int ok = fwrite(data, 1, n, f) == n;
    if (fclose(f)) ok = 0;
    if (!ok) { ves_unlink(tmp); return -1; }
    ves_unlink(path);
    if (rename(tmp, path)) { ves_unlink(tmp); return -1; }
    return 0;
}

/* the cube ids (file stems) of a directory's *.tif, sorted */
static int fpz_cmp(const void *a, const void *b) { return strcmp((const char *)a, (const char *)b); }

static char *fpz_list(const char *dir, size_t *n_out)
{
    size_t cap = 1024, n = 0;
    char *ids = (char *)malloc(cap * (FPZ_ID_LEN + 1));
    if (!ids) return NULL;
#ifdef _WIN32
    char pattern[2100]; snprintf(pattern, sizeof pattern, "%s\\*.tif", dir);
    WIN32_FIND_DATAA fd; HANDLE h = FindFirstFileA(pattern, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            size_t len = strlen(fd.cFileName);
            if (len != FPZ_ID_LEN + 4) continue;
            if (n == cap) { char *g = (char *)realloc(ids, 2 * cap * (FPZ_ID_LEN + 1)); if (!g) { FindClose(h); free(ids); return NULL; } ids = g; cap *= 2; }
            memcpy(ids + n * (FPZ_ID_LEN + 1), fd.cFileName, FPZ_ID_LEN); ids[n * (FPZ_ID_LEN + 1) + FPZ_ID_LEN] = 0; n++;
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
#else
    DIR *d = opendir(dir);
    if (d) {
        struct dirent *e;
        while ((e = readdir(d)) != NULL) {
            size_t len = strlen(e->d_name);
            if (len != FPZ_ID_LEN + 4 || strcmp(e->d_name + FPZ_ID_LEN, ".tif")) continue;
            if (n == cap) { char *g = (char *)realloc(ids, 2 * cap * (FPZ_ID_LEN + 1)); if (!g) { closedir(d); free(ids); return NULL; } ids = g; cap *= 2; }
            memcpy(ids + n * (FPZ_ID_LEN + 1), e->d_name, FPZ_ID_LEN); ids[n * (FPZ_ID_LEN + 1) + FPZ_ID_LEN] = 0; n++;
        }
        closedir(d);
    }
#endif
    qsort(ids, n, FPZ_ID_LEN + 1, fpz_cmp);
    *n_out = n;
    return ids;
}

static int fpz_run(const char *prob_dir, const char *reference, const char *out)
{
    double started = ves_clock_sec();
    ZarrU8 ref;
    if (ZarrU8_open(&ref, reference)) { fprintf(stderr, "[f0_prob_zarr] %s is not an uncompressed uint8 zarr v2\n", reference); return 1; }
    if (ref.chunk[0] != FPZ_CUBE || ref.chunk[1] != FPZ_CUBE || ref.chunk[2] != FPZ_CUBE) {
        fprintf(stderr, "[f0_prob_zarr] %s has chunks %ld x %ld x %ld, not %d^3\n", reference, ref.chunk[0], ref.chunk[1], ref.chunk[2], FPZ_CUBE);
        ZarrU8_close(&ref); return 1;
    }
    long shape[3] = { ref.shape[0], ref.shape[1], ref.shape[2] };
    ZarrU8_close(&ref);
    char path[2100];
    ves_mkdir(out);
    snprintf(path, sizeof path, "%s/0", out); ves_mkdir(path);
    snprintf(path, sizeof path, "%s/.zgroup", out);
    const char *zg = "{\"zarr_format\": 2}";
    if (fpz_write_file(path, zg, strlen(zg))) return 1;
    char zarray[512];
    int zn = snprintf(zarray, sizeof zarray, "{\"shape\": [%ld, %ld, %ld], \"chunks\": [%d, %d, %d], \"dtype\": \"|u1\", \"fill_value\": 0, "
                      "\"order\": \"C\", \"filters\": null, \"dimension_separator\": \"/\", \"compressor\": null, \"zarr_format\": 2}",
                      shape[0], shape[1], shape[2], FPZ_CUBE, FPZ_CUBE, FPZ_CUBE);
    snprintf(path, sizeof path, "%s/0/.zarray", out);
    if (zn <= 0 || fpz_write_file(path, zarray, (size_t)zn)) return 1;
    size_t n = 0;
    char *ids = fpz_list(prob_dir, &n);
    if (!ids) return 1;
    long written = 0, failed = 0, outside = 0;
    double sum = 0; long long above35 = 0, voxels = 0;
    int i = 0;
#pragma omp parallel for schedule(dynamic, 4) reduction(+:written, failed, outside, sum, above35, voxels)
    for (i = 0; i < (int)n; i++) {
        const char *id = ids + (size_t)i * (FPZ_ID_LEN + 1);
        int oz = 0, oy = 0, ox = 0;
        if (sscanf(id, "z%5d_y%5d_x%5d", &oz, &oy, &ox) != 3 || oz % FPZ_CUBE || oy % FPZ_CUBE || ox % FPZ_CUBE) { failed++; continue; }
        if (oz >= shape[0] || oy >= shape[1] || ox >= shape[2]) { outside++; continue; }
        uint8_t *cube = (uint8_t *)malloc((size_t)FPZ_CUBE * FPZ_CUBE * FPZ_CUBE);
        char in[2100], dir[2100], dst[2100];
        if (!cube) { failed++; continue; }
        snprintf(in, sizeof in, "%s/%s.tif", prob_dir, id);
        if (fpz_load(in, cube)) { failed++; free(cube); fprintf(stderr, "[f0_prob_zarr] %s: not a float16 %d^3 cube\n", in, FPZ_CUBE); continue; }
        snprintf(dir, sizeof dir, "%s/0/%d", out, oz / FPZ_CUBE); ves_mkdir(dir);
        snprintf(dir, sizeof dir, "%s/0/%d/%d", out, oz / FPZ_CUBE, oy / FPZ_CUBE); ves_mkdir(dir);
        snprintf(dst, sizeof dst, "%s/%d", dir, ox / FPZ_CUBE);
        size_t nb = (size_t)FPZ_CUBE * FPZ_CUBE * FPZ_CUBE;
        for (size_t k = 0; k < nb; k++) { sum += cube[k]; above35 += cube[k] >= 89; }   /* 89/255 = 0.349 */
        voxels += (long long)nb;
        if (fpz_write_file(dst, cube, nb)) { failed++; fprintf(stderr, "[f0_prob_zarr] cannot write %s\n", dst); }
        else written++;
        free(cube);
    }
    free(ids);
    snprintf(path, sizeof path, "%s/f0_prob_zarr.json", out);
    FILE *js = fopen(path, "wb");
    if (!js) return 1;
    int ok = fprintf(js, "{\"schema\": \"f0-probability-zarr-v1\", \"cubes_found\": %zu, \"chunks_written\": %ld, \"failed\": %ld, "
                         "\"outside_reference\": %ld, \"shape\": [%ld, %ld, %ld], \"chunk\": %d, \"mean_u8\": %.4f, \"share_at_or_above_0_35\": %.6f, "
                         "\"encoding\": \"u8 = round(255 * clamp(p, 0, 1)) of the F0 float16 probability\", \"seconds\": %.1f}\n",
                     n, written, failed, outside, shape[0], shape[1], shape[2], FPZ_CUBE, voxels ? sum / (double)voxels : 0.0,
                     voxels ? (double)above35 / (double)voxels : 0.0, ves_clock_sec() - started) > 0;
    if (fclose(js)) ok = 0;
    fprintf(stderr, "[f0_prob_zarr] %zu cubes: %ld chunks written, %ld failed, %ld outside the reference, %.1f s\n",
            n, written, failed, outside, ves_clock_sec() - started);
    return ok && !failed ? 0 : 1;
}

/* ---- selftest ------------------------------------------------------------------------------------------------- */

static int fpz_write_half_cube(const char *path, float (*field)(int z, int y, int x))
{
    TIFF *tif = TIFFOpen(path, "w");
    if (!tif) return -1;
    uint16_t row[FPZ_CUBE];
    for (int z = 0; z < FPZ_CUBE; z++) {
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, FPZ_CUBE); TIFFSetField(tif, TIFFTAG_IMAGELENGTH, FPZ_CUBE);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16); TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1); TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG); TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, FPZ_CUBE);
        TIFFSetField(tif, TIFFTAG_SUBFILETYPE, FILETYPE_PAGE); TIFFSetField(tif, TIFFTAG_PAGENUMBER, z, FPZ_CUBE);
        for (int y = 0; y < FPZ_CUBE; y++) {
            for (int x = 0; x < FPZ_CUBE; x++) row[x] = fpz_to_half(field(z, y, x));
            if (TIFFWriteScanline(tif, row, (uint32_t)y, 0) < 0) { TIFFClose(tif); return -1; }
        }
        if (!TIFFWriteDirectory(tif)) { TIFFClose(tif); return -1; }
    }
    TIFFClose(tif);
    return 0;
}

static float fpz_field(int z, int y, int x) { return (float)((z + 2 * y + 3 * x) % 101) / 100.0f; }   /* 0 .. 1 */
static float fpz_odd(int z, int y, int x) { return z == 0 && y == 0 && x < 2 ? (x ? 1.7f : -0.3f) : 0.25f; }

static int fpz_selftest(void)
{
    char dir[512], prob[700], ref[700], out[700], path[900];
    int fails = 0;
    if (ves_selftest_dir(dir, sizeof dir, "f0_prob_zarr")) return 1;
    snprintf(prob, sizeof prob, "%s/probability", dir); ves_mkdir(prob);
    snprintf(ref, sizeof ref, "%s/raw.zarr", dir); ves_mkdir(ref);
    snprintf(path, sizeof path, "%s/0", ref); ves_mkdir(path);
    snprintf(path, sizeof path, "%s/0/.zarray", ref);
    const char *za = "{\"shape\": [256, 128, 384], \"chunks\": [128, 128, 128], \"dtype\": \"|u1\", \"fill_value\": 0, \"order\": \"C\", "
                     "\"filters\": null, \"dimension_separator\": \"/\", \"compressor\": null, \"zarr_format\": 2}";
    if (fpz_write_file(path, za, strlen(za))) return 1;
    /* two cubes on the grid, one past the reference's extent (skipped) */
    snprintf(path, sizeof path, "%s/z00128_y00000_x00256.tif", prob); fails += fpz_write_half_cube(path, fpz_field) != 0;
    snprintf(path, sizeof path, "%s/z00000_y00000_x00000.tif", prob); fails += fpz_write_half_cube(path, fpz_odd) != 0;
    snprintf(path, sizeof path, "%s/z00256_y00000_x00000.tif", prob); fails += fpz_write_half_cube(path, fpz_field) != 0;
    snprintf(out, sizeof out, "%s/prob.zarr", dir);
    int rc = fpz_run(prob, ref, out);
    fails += rc != 0;          /* the cube past the reference's extent is skipped and counted, not a failure */
    ZarrU8 z;
    if (ZarrU8_open(&z, out)) { fprintf(stderr, "  f0_prob_zarr: output not readable: FAIL\n"); return fails + 1; }
    int bad = 0;
    for (int k = 0; k < 2000; k++) {                       /* the field cube: round(255 p) of the float16 value */
        int zz = (k * 37) % 128, yy = (k * 53) % 128, xx = (k * 71) % 128;
        float p = fpz_half(fpz_to_half(fpz_field(zz, yy, xx)));
        uint8_t want = (uint8_t)lrintf(255.0f * (p > 1 ? 1 : p < 0 ? 0 : p));
        if (ZarrU8_get(&z, 128 + zz, yy, 256 + xx) != want) bad++;
    }
    bad += ZarrU8_get(&z, 0, 0, 0) != 0;                   /* negative -> 0 */
    bad += ZarrU8_get(&z, 0, 0, 1) != 255;                 /* past 1 -> 255 */
    bad += ZarrU8_get(&z, 5, 5, 5) != (uint8_t)lrintf(255.0f * fpz_half(fpz_to_half(0.25f)));
    bad += ZarrU8_get(&z, 0, 0, 200) != 0;                 /* a chunk without a cube reads the fill value */
    ZarrU8_close(&z);
    snprintf(path, sizeof path, "%s/f0_prob_zarr.json", out);
    FILE *f = fopen(path, "rb"); char text[1024] = { 0 };
    if (f) { size_t got = fread(text, 1, sizeof text - 1, f); text[got] = 0; fclose(f); }
    bad += !strstr(text, "\"chunks_written\": 2,") || !strstr(text, "\"outside_reference\": 1,");
    fails += bad != 0;
    fprintf(stderr, "  f0_prob_zarr: float16 cubes -> uint8 chunks, clamp, fill value, record: %s\n", bad ? "FAIL" : "ok");
    if (!fails) ves_selftest_clean(dir);
    return fails;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--selftest")) {
        int f = fpz_selftest();
        fprintf(stderr, "f0_prob_zarr selftest: %d failure(s)\n", f);
        return f ? 3 : 0;
    }
    if (argc != 4) {
        fprintf(stderr, "usage: f0_prob_zarr <probability_dir> <reference_zarr_root> <out_zarr_root>\n       f0_prob_zarr --selftest\n");
        return 2;
    }
    return fpz_run(argv[1], argv[2], argv[3]);
}
