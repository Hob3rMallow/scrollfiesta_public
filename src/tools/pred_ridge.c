/*
 * pred_ridge.c -- the F0 probability's sheet centres as a thin-band binary prediction grid (2026-11-06).
 *
 *   pred_ridge <probability_dir> <out_grid_dir> <z0> <z1> <y0> <y1> <x0> <x1> [--threads N]
 *   pred_ridge --selftest
 *
 * Reads the frozen F0 inference's float16 probability cubes (<probability_dir>/z#####_y#####_x#####.tif, 128^3, cube id
 * = voxel origin) over the box [z0, z1) x [y0, y1) x [x0, x1) (multiples of 128) and writes a grid dir that the
 * decoupler and grid_pipeline read like any F0 prediction: <out>/cubes_PRED/z#####_y#####_x#####.tif (128^3 uint8, 0
 * or 255, one per cube of the box), <out>/cubes_PRED/present.json (every cube id of the box) and <out>/pred_ridge.json
 * (inputs, box, constants, counts).  The band is src/fixup/pred_ridge.c's (PRED_RIDGE_* in pipeline_constants.h):
 * sheet centres of the smoothed probability, under the F0 threshold too.  Bricks of 2^3 cubes run in parallel, each
 * with PredRidge_halo voxels of context read from its neighbours (absent cubes read as 0), so the output is exactly
 * the whole box's computation (the selftest checks this byte for byte).  Nothing is read or written outside the box's
 * own cubes and their neighbours.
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

#include "../common/arena.h"
#include "../common/pipeline_constants.h"
#include "../common/tiff_io.h"
#include "../fixup/pred_ridge.h"

#define PRC 128                      /* cube edge */
#define PR_BRICK 2                   /* cubes per brick edge */

/* float -> float16 (round half up on the dropped bits; the selftest's writer) */
static uint16_t pr_to_half(float f)
{
    uint32_t b = 0, sign = 0, m = 0, hb = 0;
    int32_t e = 0;
    memcpy(&b, &f, sizeof b);
    sign = (b >> 16) & 0x8000u; e = (int32_t)((b >> 23) & 0xffu) - 127 + 15; m = b & 0x7fffffu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    hb = sign | ((uint32_t)e << 10) | (m >> 13);
    if (m & 0x1000u) hb++;
    return (uint16_t)hb;
}

/* the window [z0, z1) x [y0, y1) x [x0, x1) (cube-local) of one float16 cube into dst (dims dD dH dW) at (oz, oy, ox);
 * 0 ok (an absent file is 0 and leaves dst alone), -1 a cube that is not a float16 128^3 multi-page TIFF */
static int pr_read_window(const char *path, int z0, int z1, int y0, int y1, int x0, int x1,
                          float *dst, int dH, int dW, int oz, int oy, int ox)
{
    TIFF *tif = NULL;
    uint16_t *row = NULL;
    int p = 0, rc = 0;
    if (!ves_file_exists(path)) return 0;
    tif = TIFFOpen(path, "rb");
    if (!tif) return -1;
    row = (uint16_t *)malloc((size_t)PRC * sizeof *row);
    if (!row) { TIFFClose(tif); return -1; }
    for (p = z0; p < z1 && rc == 0; p++) {
        uint32_t w = 0, hh = 0;
        uint16_t bps = 0, fmt = 0, spp = 1;
        int y = 0, x = 0;
        if (!TIFFSetDirectory(tif, (tdir_t)p)) { rc = -1; break; }
        TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w); TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &hh);
        TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bps); TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &fmt);
        TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
        if (w != PRC || hh != PRC || bps != 16 || fmt != SAMPLEFORMAT_IEEEFP || spp != 1) { rc = -1; break; }
        for (y = 0; y < y1 && rc == 0; y++) {               /* scanlines in order: valid for any strip layout */
            if (TIFFReadScanline(tif, row, (uint32_t)y, 0) < 0) { rc = -1; break; }
            if (y < y0) continue;
            for (x = x0; x < x1; x++) {
                float v = PredRidge_half(row[x]);
                if (!(v > 0.0f)) v = 0.0f;                  /* NaN and negatives */
                if (v > 1.0f) v = 1.0f;
                dst[((size_t)(oz + p - z0) * (size_t)dH + (size_t)(oy + y - y0)) * (size_t)dW + (size_t)(ox + x - x0)] = v;
            }
        }
    }
    free(row); TIFFClose(tif);
    return rc;
}

typedef struct PrRun {
    const char *prob, *out;
    long box[6];                     /* z0 z1 y0 y1 x0 x1 */
    int brick;                       /* cubes per brick edge */
    PredRidgeOpts o;
    long cubes, failed, absent_inputs, skipped_bricks;
    size_t centres, band;
    int skip_existing;               /* --skip-existing: a brick whose cubes are all written already is left alone (the
                                      * output is the whole box's computation, so a grown box reuses what it holds) */
} PrRun;

/* one brick: cubes [c0, c1) per axis (cube indices: origin / 128) */
static int pr_brick(PrRun *R, const long c0[3], const long c1[3], long *absent)
{
    const int h = PredRidge_halo(&R->o);
    long lo[3], hi[3], cz = 0, cy = 0, cx = 0;
    int dims[3], q = 0, rc = 0;
    float *P = NULL;
    uint8_t *core = NULL, *cube = NULL;
    Arena_T arena = NULL;
    PredRidgeStats st;
    memset(&st, 0, sizeof st);
    if (R->skip_existing) {
        int all = 1;
        for (cz = c0[0]; cz < c1[0] && all; cz++)
            for (cy = c0[1]; cy < c1[1] && all; cy++)
                for (cx = c0[2]; cx < c1[2] && all; cx++) {
                    char path[2200];
                    snprintf(path, sizeof path, "%s/cubes_PRED/z%05ld_y%05ld_x%05ld.tif", R->out, cz * PRC, cy * PRC, cx * PRC);
                    all = ves_file_exists(path);
                }
        if (all) {
#ifdef _OPENMP
#pragma omp atomic
#endif
            R->skipped_bricks++;
            return 0;
        }
    }
    for (q = 0; q < 3; q++) { lo[q] = c0[q] * PRC - h; hi[q] = c1[q] * PRC + h; dims[q] = (int)(hi[q] - lo[q]); }
    P = (float *)calloc((size_t)dims[0] * (size_t)dims[1] * (size_t)dims[2], sizeof *P);
    core = (uint8_t *)malloc((size_t)(dims[0] - 2 * h) * (size_t)(dims[1] - 2 * h) * (size_t)(dims[2] - 2 * h));
    cube = (uint8_t *)malloc((size_t)PRC * PRC * PRC);
    if (!P || !core || !cube) { free(P); free(core); free(cube); return -1; }
    /* every cube the padded brick touches */
    for (cz = (lo[0] - (PRC - 1) * (lo[0] < 0)) / PRC; cz * PRC < hi[0] && rc == 0; cz++)
        for (cy = (lo[1] - (PRC - 1) * (lo[1] < 0)) / PRC; cy * PRC < hi[1] && rc == 0; cy++)
            for (cx = (lo[2] - (PRC - 1) * (lo[2] < 0)) / PRC; cx * PRC < hi[2] && rc == 0; cx++) {
                long a[3] = { cz * PRC, cy * PRC, cx * PRC }, w0[3], w1[3];
                char path[2200];
                int k = 0;
                for (k = 0; k < 3; k++) {
                    w0[k] = (lo[k] > a[k] ? lo[k] : a[k]) - a[k];
                    w1[k] = (hi[k] < a[k] + PRC ? hi[k] : a[k] + PRC) - a[k];
                }
                if (w0[0] >= w1[0] || w0[1] >= w1[1] || w0[2] >= w1[2] || a[0] < 0 || a[1] < 0 || a[2] < 0) continue;
                snprintf(path, sizeof path, "%s/z%05ld_y%05ld_x%05ld.tif", R->prob, a[0], a[1], a[2]);
                if (!ves_file_exists(path)) { (*absent)++; continue; }
                rc = pr_read_window(path, (int)w0[0], (int)w1[0], (int)w0[1], (int)w1[1], (int)w0[2], (int)w1[2],
                                    P, dims[1], dims[2], (int)(a[0] + w0[0] - lo[0]), (int)(a[1] + w0[1] - lo[1]),
                                    (int)(a[2] + w0[2] - lo[2]));
                if (rc) fprintf(stderr, "[pred_ridge] %s: not a float16 %d^3 cube\n", path, PRC);
            }
    if (rc == 0) {
        arena = Arena_new();
        rc = PredRidge_brick(arena, P, dims[0], dims[1], dims[2], &R->o, core, &st);
        Arena_dispose(&arena);
    }
    free(P);
    /* the core's cubes */
    for (cz = c0[0]; cz < c1[0] && rc == 0; cz++)
        for (cy = c0[1]; cy < c1[1] && rc == 0; cy++)
            for (cx = c0[2]; cx < c1[2] && rc == 0; cx++) {
                const long cd1 = dims[1] - 2 * h, cd2 = dims[2] - 2 * h;
                char path[2200], tmp[2300];
                int z = 0, y = 0;
                for (z = 0; z < PRC; z++)
                    for (y = 0; y < PRC; y++)
                        memcpy(cube + ((size_t)z * PRC + (size_t)y) * PRC,
                               core + (((size_t)((cz - c0[0]) * PRC + z) * (size_t)cd1 + (size_t)((cy - c0[1]) * PRC + y)) * (size_t)cd2 +
                                       (size_t)((cx - c0[2]) * PRC)), PRC);
                snprintf(path, sizeof path, "%s/cubes_PRED/z%05ld_y%05ld_x%05ld.tif", R->out, cz * PRC, cy * PRC, cx * PRC);
                snprintf(tmp, sizeof tmp, "%s.tmp%d", path, (int)ves_getpid());
                /* deflated: a 0/255 band cube shrinks many-fold (2026-11-06: 59 MB/s of plain cubes saturated D:, the 2-HDD
                 * RAID, and stalled the own-sheet ink); every reader (TiffIO_load, TIFFReadScanline in order) decodes it */
                if (TiffIO_save_deflate(tmp, cube, PRC, PRC, PRC) != 0) { rc = -1; fprintf(stderr, "[pred_ridge] cannot write %s\n", tmp); break; }
                ves_unlink(path);
                if (rename(tmp, path) != 0) { ves_unlink(tmp); rc = -1; fprintf(stderr, "[pred_ridge] cannot rename %s\n", tmp); break; }
            }
    free(core); free(cube);
    if (rc == 0) {
#ifdef _OPENMP
#pragma omp critical(pred_ridge_stats)
#endif
        { R->centres += st.centres; R->band += st.band; }
    }
    return rc;
}

static int pr_run(PrRun *R, int write_records)
{
    double t0 = ves_clock_sec();
    long n[3], nb[3], total = 0, k = 0, failed = 0, absent = 0;
    char path[2200];
    int q = 0;
    for (q = 0; q < 3; q++) {
        n[q] = (R->box[2 * q + 1] - R->box[2 * q]) / PRC;
        nb[q] = (n[q] + R->brick - 1) / R->brick;
    }
    ves_mkdir(R->out);
    snprintf(path, sizeof path, "%s/cubes_PRED", R->out); ves_mkdir(path);
    total = nb[0] * nb[1] * nb[2];
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : failed, absent)
#endif
    for (k = 0; k < total; k++) {
        long b[3] = { k / (nb[1] * nb[2]), (k / nb[2]) % nb[1], k % nb[2] }, c0[3], c1[3], a = 0;
        int j = 0;
        for (j = 0; j < 3; j++) {
            c0[j] = R->box[2 * j] / PRC + b[j] * R->brick;
            c1[j] = c0[j] + R->brick;
            if (c1[j] > R->box[2 * j + 1] / PRC) c1[j] = R->box[2 * j + 1] / PRC;
        }
        if (pr_brick(R, c0, c1, &a) != 0) failed++;
        absent += a;
    }
    R->cubes = n[0] * n[1] * n[2]; R->failed = failed; R->absent_inputs = absent;
    if (!write_records) return failed ? 1 : 0;
    {   /* present.json: every cube id of the box */
        FILE *f = NULL;
        long z = 0, y = 0, x = 0, i = 0;
        snprintf(path, sizeof path, "%s/cubes_PRED/present.json", R->out);
        f = fopen(path, "wb");
        if (!f) return 1;
        fprintf(f, "[\n");
        for (z = 0; z < n[0]; z++) for (y = 0; y < n[1]; y++) for (x = 0; x < n[2]; x++, i++)
            fprintf(f, " \"z%05ld_y%05ld_x%05ld\"%s\n", R->box[0] + z * PRC, R->box[2] + y * PRC, R->box[4] + x * PRC,
                    i + 1 < R->cubes ? "," : "");
        fprintf(f, "]\n");
        if (fclose(f) != 0) return 1;
    }
    {
        FILE *f = NULL;
        snprintf(path, sizeof path, "%s/pred_ridge.json", R->out);
        f = fopen(path, "wb");
        if (!f) return 1;
        fprintf(f, "{\n \"schema\": \"pred-ridge-v1\",\n \"probability\": \"");
        for (q = 0; R->prob[q]; q++) fputc(R->prob[q] == '\\' ? '/' : R->prob[q], f);
        fprintf(f, "\",\n \"skipped_bricks_already_written\": %ld,", R->skipped_bricks);
        fprintf(f, "\n \"box_zyx\": [%ld, %ld, %ld, %ld, %ld, %ld],\n \"cubes\": %ld,\n \"failed_bricks\": %ld,\n"
                   " \"absent_probability_cubes_read\": %ld,\n \"centre_voxels\": %zu,\n \"band_voxels\": %zu,\n"
                   " \"band_share\": %.6f,\n \"sigma\": %.3f, \"p_lo\": %.3f, \"ratio\": %.3f, \"prominence\": %.3f, \"tangent\": %.3f, \"half_thick\": %d,\n"
                   " \"halo\": %d, \"brick_cubes\": %d,\n \"rule\": \"PredRidge_brick: sheet centres of the Gaussian-smoothed F0 probability "
                   "(Hessian l1 < 0, |l2| <= ratio |l1|, in-plane gradient <= tangent |l1|, a maximum along n, prominence over "
                   "g(x +- 2n) when > 0), banded +-half_thick along n; "
                   "0/255 like an F0 prediction\",\n \"seconds\": %.1f\n}\n",
                R->box[0], R->box[1], R->box[2], R->box[3], R->box[4], R->box[5], R->cubes, R->failed, R->absent_inputs,
                R->centres, R->band, R->cubes ? (double)R->band / ((double)R->cubes * PRC * PRC * PRC) : 0.0,
                R->o.sigma, R->o.p_lo, R->o.ratio, R->o.prominence, R->o.tangent, R->o.half_thick, PredRidge_halo(&R->o), R->brick,
                ves_clock_sec() - t0);
        if (fclose(f) != 0) return 1;
    }
    fprintf(stderr, "[pred_ridge] %ld cubes, %zu centre voxels, %zu band voxels (%.3f%% of the cubes computed), %ld absent probability "
                    "cubes read, %ld failed bricks, %ld bricks already written, %.1f s\n", R->cubes, R->centres, R->band,
            R->cubes ? 100.0 * (double)R->band / ((double)R->cubes * PRC * PRC * PRC) : 0.0, R->absent_inputs, R->failed,
            R->skipped_bricks, ves_clock_sec() - t0);
    return failed ? 1 : 0;
}

/* ---------------------------------------------------------------- selftest */

static int pr_write_half_cube(const char *path, const float *v)
{
    TIFF *tif = TIFFOpen(path, "w");
    uint16_t *row = (uint16_t *)malloc((size_t)PRC * sizeof *row);
    int z = 0, y = 0, x = 0, rc = 0;
    if (!tif || !row) { if (tif) TIFFClose(tif); free(row); return -1; }
    for (z = 0; z < PRC && rc == 0; z++) {
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)PRC); TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)PRC);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16); TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1); TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, (uint32_t)PRC); TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(tif, TIFFTAG_SUBFILETYPE, FILETYPE_PAGE); TIFFSetField(tif, TIFFTAG_PAGENUMBER, (uint16_t)z, (uint16_t)PRC);
        for (y = 0; y < PRC && rc == 0; y++) {
            for (x = 0; x < PRC; x++) row[x] = pr_to_half(v[((size_t)z * PRC + y) * PRC + x]);
            if (TIFFWriteScanline(tif, row, (uint32_t)y, 0) < 0) rc = -1;
        }
        if (!TIFFWriteDirectory(tif)) rc = -1;
    }
    TIFFClose(tif); free(row);
    return rc;
}

/* the synthetic probability at voxel (z, y, x): packed sub-threshold sheets crossing the cube faces, a strong curved
 * sheet, a 0.2 haze */
/* --recompress: the grid's cubes of the box copied, decoded and written deflated, to another grid dir (2026-11-06: the
 * bay fill's 24k plain cubes sat on D:, the 2-HDD RAID the own-sheet ink needs; the copy goes to the NVMe at a fraction
 * of the size).  Cubes already in dst are left alone (rerunnable), absent ones counted; each write is atomic (tmp +
 * rename).  0, or -1 when a cube could not be read or written */
static int pr_recompress(const char *src, const char *dst, const long box[6], long *copied, long *skipped, long *absent)
{
    const long ny = (box[3] - box[2]) / PRC, nx = (box[5] - box[4]) / PRC, n = ((box[1] - box[0]) / PRC) * ny * nx;
    long c = 0, s = 0, a = 0, bad = 0, t = 0;
    char d[1400];
    snprintf(d, sizeof d, "%s", dst); ves_mkdir(d);
    snprintf(d, sizeof d, "%s/cubes_PRED", dst); ves_mkdir(d);
#ifdef _OPENMP
#pragma omp parallel reduction(+ : c, s, a, bad)
#endif
    {
        Arena_T arena = Arena_new();
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
        for (t = 0; t < n; t++) {
            const long z = box[0] + (t / (ny * nx)) * PRC, y = box[2] + ((t / nx) % ny) * PRC, x = box[4] + (t % nx) * PRC;
            char sp[1400], dp[1400], tp[1460];
            uint8_t *cube = NULL;
            int D = 0, Hh = 0, W = 0;
            Arena_Mark m = Arena_save(arena);
            snprintf(sp, sizeof sp, "%s/cubes_PRED/z%05ld_y%05ld_x%05ld.tif", src, z, y, x);
            snprintf(dp, sizeof dp, "%s/cubes_PRED/z%05ld_y%05ld_x%05ld.tif", dst, z, y, x);
            if (ves_file_exists(dp)) { s++; continue; }
            if (!ves_file_exists(sp)) { a++; continue; }
            snprintf(tp, sizeof tp, "%s.tmp%d", dp, (int)ves_getpid());
            if (TiffIO_load(arena, sp, &cube, &D, &Hh, &W) != 0 || D != PRC || Hh != PRC || W != PRC) {
                fprintf(stderr, "[pred_ridge] cannot read %s as a 128^3 cube\n", sp); bad++;
            } else if (TiffIO_save_deflate(tp, cube, PRC, PRC, PRC) != 0) {
                fprintf(stderr, "[pred_ridge] cannot write %s\n", tp); ves_unlink(tp); bad++;
            } else if (rename(tp, dp) != 0) {
                fprintf(stderr, "[pred_ridge] cannot rename %s\n", tp); ves_unlink(tp); bad++;
            } else c++;
            Arena_restore(arena, m);
        }
        Arena_dispose(&arena);
    }
    *copied = c; *skipped = s; *absent = a;
    return bad ? -1 : 0;
}

static float pr_field(long z, long y, long x)
{
    double v = 0.2, d = 0.0, r = 0.0;
    int s = 0;
    for (s = -2; s <= 2; s++) { d = (z + 0.3 * y - 150.0 - 4.0 * s); v += 0.12 * exp(-0.5 * d * d); }
    r = sqrt((double)(y - 128) * (y - 128) + (double)(x - 128) * (x - 128) + (double)(z - 40) * (z - 40));
    d = r - 70.0; v += 0.6 * exp(-0.5 * d * d / 1.3);
    return (float)(v > 1.0 ? 1.0 : v);
}

static int pr_selftest(void)
{
    char dir[1024], prob[1200], out[1200], path[1400];
    int fails = 0, cz = 0, cy = 0, cx = 0;
    PrRun R;
    if (PredRidge_selftest() != 0) return 3;
    if (ves_selftest_dir(dir, sizeof dir, "pred_ridge") != 0) { fprintf(stderr, "[pred_ridge] selftest: no scratch dir\n"); return 3; }
    snprintf(prob, sizeof prob, "%s/prob", dir); snprintf(out, sizeof out, "%s/out", dir);
    ves_mkdir(prob);
    {   /* a 2x2x2-cube probability grid; cube (1, 1, 1) is absent (reads as 0) */
        float *v = (float *)malloc((size_t)PRC * PRC * PRC * sizeof *v);
        if (!v) return 3;
        for (cz = 0; cz < 2; cz++) for (cy = 0; cy < 2; cy++) for (cx = 0; cx < 2; cx++) {
            long z = 0, y = 0, x = 0;
            if (cz == 1 && cy == 1 && cx == 1) continue;
            for (z = 0; z < PRC; z++) for (y = 0; y < PRC; y++) for (x = 0; x < PRC; x++)
                v[((size_t)z * PRC + y) * PRC + x] = pr_field(cz * PRC + z, cy * PRC + y, cx * PRC + x);
            snprintf(path, sizeof path, "%s/z%05d_y%05d_x%05d.tif", prob, cz * PRC, cy * PRC, cx * PRC);
            if (pr_write_half_cube(path, v) != 0) { fprintf(stderr, "[pred_ridge] selftest: cannot write %s\n", path); free(v); return 3; }
        }
        free(v);
    }
    memset(&R, 0, sizeof R);
    R.prob = prob; R.out = out; R.brick = 1;                      /* one-cube bricks: every cube face is a brick face */
    R.box[0] = 0; R.box[1] = 2 * PRC; R.box[2] = 0; R.box[3] = 2 * PRC; R.box[4] = 0; R.box[5] = 2 * PRC;
    PredRidgeOpts_default(&R.o);
    if (pr_run(&R, 1) != 0 || R.cubes != 8 || R.failed != 0) { fprintf(stderr, "[pred_ridge] selftest: the grid run failed\n"); fails++; }
    if (R.band == 0) { fprintf(stderr, "[pred_ridge] selftest: the grid run banded nothing\n"); fails++; }
    {   /* the whole box in one brick, from the same float16 values: byte-identical to the bricks */
        const int h = PredRidge_halo(&R.o), N = 2 * PRC + 2 * h;
        float *P = (float *)calloc((size_t)N * N * N, sizeof *P);
        uint8_t *core = (uint8_t *)malloc((size_t)2 * PRC * 2 * PRC * 2 * PRC), *cube = NULL;
        Arena_T arena = Arena_new();
        long z = 0, y = 0, x = 0, diff = 0;
        if (!P || !core) return 3;
        for (z = 0; z < 2 * PRC; z++) for (y = 0; y < 2 * PRC; y++) for (x = 0; x < 2 * PRC; x++) {
            float f = (z >= PRC && y >= PRC && x >= PRC) ? 0.0f : PredRidge_half(pr_to_half(pr_field(z, y, x)));
            P[((size_t)(z + h) * N + (size_t)(y + h)) * N + (size_t)(x + h)] = f;
        }
        if (PredRidge_brick(arena, P, N, N, N, &R.o, core, NULL) != 0) fails++;
        for (cz = 0; cz < 2 && !fails; cz++) for (cy = 0; cy < 2; cy++) for (cx = 0; cx < 2; cx++) {
            int D = 0, Hh = 0, W = 0;
            Arena_Mark m = Arena_save(arena);
            snprintf(path, sizeof path, "%s/cubes_PRED/z%05d_y%05d_x%05d.tif", out, cz * PRC, cy * PRC, cx * PRC);
            if (TiffIO_load(arena, path, &cube, &D, &Hh, &W) != 0 || D != PRC || Hh != PRC || W != PRC) {
                fprintf(stderr, "[pred_ridge] selftest: cannot read %s\n", path); fails++; Arena_restore(arena, m); continue;
            }
            for (z = 0; z < PRC; z++) for (y = 0; y < PRC; y++) for (x = 0; x < PRC; x++)
                diff += cube[((size_t)z * PRC + y) * PRC + x] !=
                        core[((size_t)(cz * PRC + z) * 2 * PRC + (size_t)(cy * PRC + y)) * 2 * PRC + (size_t)(cx * PRC + x)];
            Arena_restore(arena, m);
        }
        if (diff) {
            /* diagnosis: brick (1, 0, 0) from the field in memory (no TIFF read) against the whole box */
            const int Nb = PRC + 2 * h;
            float *Pb = (float *)calloc((size_t)Nb * Nb * Nb, sizeof *Pb);
            uint8_t *cb = (uint8_t *)malloc((size_t)PRC * PRC * PRC);
            long d2 = 0, bz = 0, by = 0, bx = 0;
            if (Pb && cb) {
                for (bz = 0; bz < Nb; bz++) for (by = 0; by < Nb; by++) for (bx = 0; bx < Nb; bx++) {
                    long az = PRC + bz - h, ay = by - h, ax = bx - h;
                    float f = 0.0f;
                    if (az >= 0 && ay >= 0 && ax >= 0 && az < 2 * PRC && ay < 2 * PRC && ax < 2 * PRC &&
                        !(az >= PRC && ay >= PRC && ax >= PRC))
                        f = PredRidge_half(pr_to_half(pr_field(az, ay, ax)));
                    Pb[((size_t)bz * Nb + (size_t)by) * Nb + (size_t)bx] = f;
                }
                if (PredRidge_brick(arena, Pb, Nb, Nb, Nb, &R.o, cb, NULL) == 0)
                    for (z = 0; z < PRC; z++) for (y = 0; y < PRC; y++) for (x = 0; x < PRC; x++)
                        d2 += cb[((size_t)z * PRC + y) * PRC + x] != core[((size_t)(PRC + z) * 2 * PRC + (size_t)y) * 2 * PRC + (size_t)x];
                fprintf(stderr, "[pred_ridge] selftest diagnosis: brick (1, 0, 0) from memory differs from the whole box in %ld voxels\n", d2);
                {   /* the smoothed fields over the brick's core +- 8 */
                    float *gw = (float *)malloc((size_t)N * N * N * sizeof *gw), *gb = (float *)malloc((size_t)Nb * Nb * Nb * sizeof *gb);
                    double worst = 0.0;
                    long wz = -1, wy = -1, wx = -1, cnt = 0;
                    if (gw && gb && PredRidge_smooth(arena, P, N, N, N, &R.o, gw) == 0 && PredRidge_smooth(arena, Pb, Nb, Nb, Nb, &R.o, gb) == 0) {
                        for (bz = 6; bz < Nb - 6; bz++) for (by = 6; by < Nb - 6; by++) for (bx = 6; bx < Nb - 6; bx++) {
                            /* brick voxel (bz, by, bx) = absolute (PRC + bz - h, by - h, bx - h) = whole (PRC + bz, by, bx) */
                            double dv = fabs((double)gb[((size_t)bz * Nb + (size_t)by) * Nb + (size_t)bx] -
                                             (double)gw[((size_t)(PRC + bz) * N + (size_t)by) * N + (size_t)bx]);
                            if (dv > 0.0) cnt++;
                            if (dv > worst) { worst = dv; wz = bz; wy = by; wx = bx; }
                        }
                        fprintf(stderr, "[pred_ridge] selftest diagnosis: smoothed fields differ at %ld voxels of the core +- 8, worst %.3g at brick (%ld, %ld, %ld)\n",
                                cnt, worst, wz, wy, wx);
                    }
                    free(gw); free(gb);
                }
            }
            free(Pb); free(cb);
            fprintf(stderr, "[pred_ridge] selftest: bricks differ from the whole box in %ld voxels\n", diff); fails++;
            snprintf(path, sizeof path, "%s/whole_core_256.u8", dir);       /* kept with the scratch, for diagnosis */
            {
                FILE *f = fopen(path, "wb");
                if (f) { fwrite(core, 1, (size_t)2 * PRC * 2 * PRC * 2 * PRC, f); fclose(f); }
            }
        }
        free(P); free(core); Arena_dispose(&arena);
    }
    {   /* --recompress: the grid copied to another dir decodes to the same bytes; a second run writes nothing */
        char rdir[1300], rpath[1400];
        long c1 = 0, s1 = 0, a1 = 0, c2 = 0, s2 = 0, a2 = 0, diff = 0;
        const long box[6] = { 0, 2 * PRC, 0, 2 * PRC, 0, 2 * PRC };
        Arena_T arena = Arena_new();
        snprintf(rdir, sizeof rdir, "%s/recomp", dir);
        if (pr_recompress(out, rdir, box, &c1, &s1, &a1) != 0 || c1 != 8 || s1 != 0 || a1 != 0 ||
            pr_recompress(out, rdir, box, &c2, &s2, &a2) != 0 || c2 != 0 || s2 != 8) {
            fprintf(stderr, "[pred_ridge] selftest: recompress wrote %ld then %ld, skipped %ld then %ld, absent %ld then %ld\n",
                    c1, c2, s1, s2, a1, a2);
            fails++;
        }
        for (cz = 0; cz < 2 && !fails; cz++) for (cy = 0; cy < 2; cy++) for (cx = 0; cx < 2; cx++) {
            uint8_t *c0 = NULL, *cr = NULL;
            int D0 = 0, H0 = 0, W0 = 0, D1 = 0, H1 = 0, W1 = 0;
            size_t i = 0;
            Arena_Mark m = Arena_save(arena);
            snprintf(path, sizeof path, "%s/cubes_PRED/z%05d_y%05d_x%05d.tif", out, cz * PRC, cy * PRC, cx * PRC);
            snprintf(rpath, sizeof rpath, "%s/cubes_PRED/z%05d_y%05d_x%05d.tif", rdir, cz * PRC, cy * PRC, cx * PRC);
            if (TiffIO_load(arena, path, &c0, &D0, &H0, &W0) != 0 || TiffIO_load(arena, rpath, &cr, &D1, &H1, &W1) != 0 ||
                D0 != PRC || H0 != PRC || W0 != PRC || D1 != PRC || H1 != PRC || W1 != PRC) diff++;
            else for (i = 0; i < (size_t)PRC * PRC * PRC; i++) diff += c0[i] != cr[i];
            Arena_restore(arena, m);
        }
        if (diff) { fprintf(stderr, "[pred_ridge] selftest: the recompressed grid differs in %ld voxels\n", diff); fails++; }
        Arena_dispose(&arena);
    }
    snprintf(path, sizeof path, "%s/cubes_PRED/present.json", out);
    if (!ves_file_exists(path)) { fprintf(stderr, "[pred_ridge] selftest: no present.json\n"); fails++; }
    if (fails) { fprintf(stderr, "[pred_ridge] selftest: FAILED (scratch kept: %s)\n", dir); return 3; }
    ves_selftest_clean(dir);
    fprintf(stderr, "[pred_ridge] selftest: ok (one-cube bricks over a 2^3 grid with an absent cube equal the whole box byte for "
                    "byte; present.json written)\n");
    return 0;
}

int main(int argc, char **argv)
{
    PrRun R;
    int i = 0, q = 0;
    if (argc >= 2 && strcmp(argv[1], "--selftest") == 0) return pr_selftest();
    if (argc >= 2 && strcmp(argv[1], "--recompress") == 0) {
        long box[6], c = 0, s = 0, a = 0;
        const double t0 = ves_clock_sec();
        int rc = 0;
        char rec[1400];
        FILE *f = NULL;
        if (argc < 10) { fprintf(stderr, "usage: pred_ridge --recompress <src_grid_dir> <dst_grid_dir> <z0> <z1> <y0> <y1> <x0> <x1> [--threads N]\n"); return 2; }
        for (q = 0; q < 6; q++) {
            char *end = NULL;
            box[q] = strtol(argv[4 + q], &end, 10);
            if (!end || *end || box[q] < 0 || box[q] % PRC) { fprintf(stderr, "pred_ridge: box values must be multiples of %d\n", PRC); return 2; }
        }
        for (q = 0; q < 3; q++) if (box[2 * q + 1] <= box[2 * q]) { fprintf(stderr, "pred_ridge: an empty box\n"); return 2; }
        for (i = 10; i < argc; i++) {
            if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
#ifdef _OPENMP
                omp_set_num_threads(atoi(argv[++i]));
#else
                i++;
#endif
            } else { fprintf(stderr, "pred_ridge: unknown option %s\n", argv[i]); return 2; }
        }
        rc = pr_recompress(argv[2], argv[3], box, &c, &s, &a);
        fprintf(stderr, "[pred_ridge] recompress %s -> %s: %ld written, %ld already there, %ld absent%s (%.1f s)\n", argv[2], argv[3],
                c, s, a, rc ? ", WITH ERRORS" : "", ves_clock_sec() - t0);
        snprintf(rec, sizeof rec, "%s/pred_ridge_recompress.json", argv[3]);
        f = fopen(rec, "wb");
        if (f) {
            fprintf(f, "{\"src\": \"%s\", \"box_zyx\": [%ld, %ld, %ld, %ld, %ld, %ld], \"written\": %ld, \"already_there\": %ld, "
                       "\"absent\": %ld, \"errors\": %s, \"seconds\": %.1f}\n", argv[2], box[0], box[1], box[2], box[3], box[4], box[5],
                    c, s, a, rc ? "true" : "false", ves_clock_sec() - t0);
            fclose(f);
        }
        return rc ? 1 : 0;
    }
    if (argc < 9) {
        fprintf(stderr, "usage: pred_ridge <probability_dir> <out_grid_dir> <z0> <z1> <y0> <y1> <x0> <x1> [--threads N] [--skip-existing]\n"
                        "       pred_ridge --selftest\n");
        return 2;
    }
    memset(&R, 0, sizeof R);
    R.prob = argv[1]; R.out = argv[2]; R.brick = PR_BRICK;
    for (q = 0; q < 6; q++) {
        char *end = NULL;
        R.box[q] = strtol(argv[3 + q], &end, 10);
        if (!end || *end || R.box[q] < 0 || R.box[q] % PRC) { fprintf(stderr, "pred_ridge: box values must be multiples of %d\n", PRC); return 2; }
    }
    for (q = 0; q < 3; q++) if (R.box[2 * q + 1] <= R.box[2 * q]) { fprintf(stderr, "pred_ridge: an empty box\n"); return 2; }
    for (i = 9; i < argc; i++) {
        if (strcmp(argv[i], "--skip-existing") == 0) R.skip_existing = 1;
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
#ifdef _OPENMP
            omp_set_num_threads(atoi(argv[++i]));
#else
            i++;
#endif
        } else { fprintf(stderr, "pred_ridge: unknown option %s\n", argv[i]); return 2; }
    }
    {   /* a directory holding at least one cube of the box: a wrong path must fail, not read as an empty probability */
        char probe[2200];
        long z = 0, y = 0, x = 0, found = 0;
        for (z = R.box[0]; z < R.box[1] && !found; z += PRC)
            for (y = R.box[2]; y < R.box[3] && !found; y += PRC)
                for (x = R.box[4]; x < R.box[5] && !found; x += PRC) {
                    snprintf(probe, sizeof probe, "%s/z%05ld_y%05ld_x%05ld.tif", R.prob, z, y, x);
                    found = ves_file_exists(probe);
                }
        if (!found) { fprintf(stderr, "pred_ridge: no probability cube of the box in %s\n", R.prob); return 1; }
    }
    PredRidgeOpts_default(&R.o);
    return pr_run(&R, 1);
}
