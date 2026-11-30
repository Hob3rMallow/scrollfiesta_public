/*
 * holder_wall_tool.c (holder_wall.exe) -- remove the scroll holder's wall from a grid's surface predictions (src/fixup/holder_wall.h).
 *
 *   holder_wall <cubes_RAW dir> <cubes_PRED dir> <out cubes_PRED dir> <grid manifest.json> [z0:z1]
 *   holder_wall --selftest
 *
 * The manifest gives the RAW context box (bbox_l0_zyx: the planes the wall is traced in, so the outside air and the mask
 * must lie inside it) and the predicted box (target_bbox_l0_zyx, else bbox_l0_zyx). Each 128-plane layer of the
 * predicted box: the RAW layer over the whole context (every RAW cube of it must exist; a missing one would read as
 * mask and make outside air in the plane, so the layer fails instead), HolderWall_plane per plane,
 * then every prediction cube of the layer has its voxels in the remove mask zeroed. A changed cube is written to the
 * output dir, an unchanged one hard-linked (copied if the link fails), so the output is a whole grid the fixer and the
 * mesher read unchanged; present.json is copied. Resumable per layer (<out>/../holder_wall_layers/z#####.done).
 * Writes <out>/../holder_wall_report.json and, per layer, <out>/../holder_wall_png/z#####.png (its middle plane at 1/4:
 * CT grey, the removed region shaded blue, predictions kept orange, predictions removed red). [z0:z1] limits the layers
 * (a band). Parameters: HolderWall_defaults (calibrated on PHerc0211); no tuning on the command line.
 * Exit: 0 ok, 1 IO error, 2 usage, 3 selftest failure.
 */
#include "../common/ves_platform.h"
#include "../common/arena.h"
#include "../common/json_read.h"
#include "../common/tiff_io.h"
#include "../common/ves_png.h"
#include "../fixup/holder_wall.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#define HW_CUBE 128
#define HW_PNG_STEP 4

static int hw_exists(const char *p)
{
    struct stat st;
    return stat(p, &st) == 0;
}

static int hw_link_or_copy(const char *src, const char *dst)
{
#ifdef _WIN32
    if (CreateHardLinkA(dst, src, NULL)) return 0;
#else
    if (link(src, dst) == 0) return 0;
#endif
    FILE *in = fopen(src, "rb"), *out = in ? fopen(dst, "wb") : NULL;
    int ok = in && out;
    char buf[1 << 16];
    size_t k;
    while (ok && (k = fread(buf, 1, sizeof buf, in)) > 0) ok = fwrite(buf, 1, k, out) == k;
    if (in) fclose(in);
    if (out && fclose(out)) ok = 0;
    return ok ? 0 : -1;
}

static int hw_box(const JsonValue *m, const char *key, long b[6])
{
    const JsonValue *a = Json_object_get(m, key);
    if (!a || Json_array_len(a) != 6) return -1;
    for (size_t i = 0; i < 6; i++) b[i] = Json_as_long(Json_array_get(a, i), -1);
    for (int i = 0; i < 3; i++)
        if (b[2 * i] < 0 || b[2 * i + 1] <= b[2 * i] || b[2 * i] % HW_CUBE || b[2 * i + 1] % HW_CUBE) return -1;
    return 0;
}

typedef struct {
    long long z, pred_vox, removed_vox, cubes, changed;   /* 64-bit: Windows long is 32 */
    double seconds;
} HwLayer;

static int hw_layer(const char *raw_dir, const char *pred_dir, const char *out_dir, const char *png_dir, const long ctx[6],
                    const long box[6], long zc, const HolderWallParams *p, HwLayer *rep)
{
    const int H = (int)(ctx[3] - ctx[2]), W = (int)(ctx[5] - ctx[4]);
    const size_t plane = (size_t)H * (size_t)W;
    const int ny = H / HW_CUBE, nx = W / HW_CUBE;
    uint8_t *vol = calloc((size_t)HW_CUBE * plane, 1);          /* RAW, then (plane by plane) the remove mask */
    uint8_t *mid = malloc(plane);
    const int pw = W / HW_PNG_STEP, ph = H / HW_PNG_STEP;
    uint8_t *pv = calloc((size_t)pw * (size_t)ph, 1);           /* 1 kept, 2 removed (preview, middle plane) */
    int bad = 0;
    if (!vol || !mid || !pv) { free(vol); free(mid); free(pv); return -1; }
    memset(rep, 0, sizeof *rep);
    rep->z = zc;
    const double t0 = ves_clock_sec();
    /* 1. the RAW layer over the context (all of it, or the layer fails) */
    const int n_raw = ny * nx;
    int c;
#pragma omp parallel for schedule(dynamic, 1) reduction(+:bad)
    for (c = 0; c < n_raw; c++) {
        const long yc = ctx[2] + (long)(c / nx) * HW_CUBE, xc = ctx[4] + (long)(c % nx) * HW_CUBE;
        char path[2048];
        snprintf(path, sizeof path, "%s/z%05ld_y%05ld_x%05ld.tif", raw_dir, zc, yc, xc);
        if (!hw_exists(path)) {           /* never read a missing cube as mask: it would make outside air in the plane */
            fprintf(stderr, "[holder_wall] missing RAW cube %s (every cube of the context layer must exist)\n", path);
            bad++;
            continue;
        }
        Arena_T a = Arena_new();
        uint8_t *cube = NULL;
        int d = 0, h = 0, w = 0;
        if (TiffIO_load(a, path, &cube, &d, &h, &w) || d != HW_CUBE || h != HW_CUBE || w != HW_CUBE) {
            fprintf(stderr, "[holder_wall] bad RAW cube %s\n", path);
            bad++;
        } else {
            for (int k = 0; k < HW_CUBE; k++)
                for (int y = 0; y < HW_CUBE; y++)
                    memcpy(vol + (size_t)k * plane + (size_t)(yc - ctx[2] + y) * (size_t)W + (size_t)(xc - ctx[4]),
                           cube + ((size_t)k * HW_CUBE + (size_t)y) * HW_CUBE, HW_CUBE);
        }
        Arena_dispose(&a);
    }
    if (bad) { free(vol); free(mid); free(pv); return -1; }
    memcpy(mid, vol + (size_t)(HW_CUBE / 2) * plane, plane);
    /* 2. the remove mask, plane by plane, written over the plane's RAW */
    int kp;
#pragma omp parallel for schedule(dynamic, 1) reduction(+:bad)
    for (kp = 0; kp < HW_CUBE; kp++) {
        const int k = kp;
        Arena_T a = Arena_new();
        uint8_t *rem = ARENA_ALLOC(a, plane);
        if (HolderWall_plane(a, vol + (size_t)k * plane, H, W, p, rem)) bad++;
        else memcpy(vol + (size_t)k * plane, rem, plane);
        Arena_dispose(&a);
    }
    if (bad) { free(vol); free(mid); free(pv); return -1; }
    /* 3. the prediction cubes of the layer */
    const int by0 = (int)((box[2] - ctx[2]) / HW_CUBE), by1 = (int)((box[3] - ctx[2]) / HW_CUBE);
    const int bx0 = (int)((box[4] - ctx[4]) / HW_CUBE), bx1 = (int)((box[5] - ctx[4]) / HW_CUBE);
    const int bnx = bx1 - bx0, nb = (by1 - by0) * bnx;
    long long pred_vox = 0, removed_vox = 0, cubes = 0, changed = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+:bad, pred_vox, removed_vox, cubes, changed)
    for (c = 0; c < nb; c++) {
        const int iy = by0 + c / bnx, ix = bx0 + c % bnx;
        const long yc = ctx[2] + (long)iy * HW_CUBE, xc = ctx[4] + (long)ix * HW_CUBE;
        char src[2048], dst[2048], tmp[2100];
        snprintf(src, sizeof src, "%s/z%05ld_y%05ld_x%05ld.tif", pred_dir, zc, yc, xc);
        snprintf(dst, sizeof dst, "%s/z%05ld_y%05ld_x%05ld.tif", out_dir, zc, yc, xc);
        if (!hw_exists(src)) continue;
        Arena_T a = Arena_new();
        uint8_t *cube = NULL;
        int d = 0, h = 0, w = 0;
        long long n_pred = 0, n_rem = 0;
        if (TiffIO_load(a, src, &cube, &d, &h, &w) || d != HW_CUBE || h != HW_CUBE || w != HW_CUBE) {
            fprintf(stderr, "[holder_wall] bad PRED cube %s\n", src);
            bad++;
            Arena_dispose(&a);
            continue;
        }
        for (int k = 0; k < HW_CUBE; k++) {
            const uint8_t *rem = vol + (size_t)k * plane;
            for (int y = 0; y < HW_CUBE; y++) {
                const size_t row = (size_t)(iy * HW_CUBE + y) * (size_t)W + (size_t)(ix * HW_CUBE);
                uint8_t *v = cube + ((size_t)k * HW_CUBE + (size_t)y) * HW_CUBE;
                for (int x = 0; x < HW_CUBE; x++) {
                    if (!v[x]) continue;
                    n_pred++;
                    const int gone = rem[row + (size_t)x] != 0;
                    if (gone) { v[x] = 0; n_rem++; }
                    if (k == HW_CUBE / 2) {
                        const int py = (iy * HW_CUBE + y) / HW_PNG_STEP, px = (ix * HW_CUBE + x) / HW_PNG_STEP;
                        if (py < ph && px < pw) {
                            uint8_t *s = pv + (size_t)py * (size_t)pw + (size_t)px;
                            if (gone || !*s) *s = (uint8_t)(gone ? 2 : 1);
                        }
                    }
                }
            }
        }
        int rc;
        if (n_rem) {
            snprintf(tmp, sizeof tmp, "%s.partial", dst);
            rc = TiffIO_save(tmp, cube, HW_CUBE, HW_CUBE, HW_CUBE);
            if (!rc) { ves_unlink(dst); rc = rename(tmp, dst) ? -1 : 0; }
        } else {
            ves_unlink(dst);
            rc = hw_link_or_copy(src, dst);
        }
        if (rc) { fprintf(stderr, "[holder_wall] cannot write %s\n", dst); bad++; }
        pred_vox += n_pred;
        removed_vox += n_rem;
        cubes++;
        changed += n_rem > 0;
        Arena_dispose(&a);
    }
    /* 4. the preview: the middle plane at 1/4 */
    if (!bad && png_dir) {
        uint8_t *rgb = malloc((size_t)pw * (size_t)ph * 3);
        if (rgb) {
            const uint8_t *rem = vol + (size_t)(HW_CUBE / 2) * plane;
            for (int py = 0; py < ph; py++) {
                for (int px = 0; px < pw; px++) {
                    const size_t i = (size_t)(py * HW_PNG_STEP) * (size_t)W + (size_t)(px * HW_PNG_STEP);
                    uint8_t *o = rgb + ((size_t)py * (size_t)pw + (size_t)px) * 3;
                    const uint8_t g = mid[i], s = pv[(size_t)py * (size_t)pw + (size_t)px];
                    if (s == 2) { o[0] = 255; o[1] = 30; o[2] = 30; }
                    else if (s == 1) { o[0] = 255; o[1] = 150; o[2] = 0; }
                    else if (rem[i] && g) { o[0] = (uint8_t)(g / 2); o[1] = (uint8_t)(g / 2); o[2] = (uint8_t)(g / 2 + 90); }
                    else { o[0] = o[1] = o[2] = g; }
                }
            }
            char path[2200];
            snprintf(path, sizeof path, "%s/z%05ld.png", png_dir, zc + HW_CUBE / 2);
            if (VesPng_write_rgb(path, rgb, pw, ph)) fprintf(stderr, "[holder_wall] preview not written: %s\n", path);
            free(rgb);
        }
    }
    rep->pred_vox = pred_vox;
    rep->removed_vox = removed_vox;
    rep->cubes = cubes;
    rep->changed = changed;
    rep->seconds = ves_clock_sec() - t0;
    free(vol);
    free(mid);
    free(pv);
    return bad ? -1 : 0;
}

/* a JSON string: quotes and backslashes (Windows paths) escaped */
static void hw_json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', f);
        fputc(*s, f);
    }
    fputc('"', f);
}

static int hw_parent(const char *path, char out[2048])
{
    size_t n = strlen(path);
    while (n > 1 && (path[n - 1] == '/' || path[n - 1] == '\\')) n--;
    while (n > 0 && path[n - 1] != '/' && path[n - 1] != '\\') n--;
    if (n == 0) { strcpy(out, "."); return 0; }
    if (n >= 2048) return -1;
    memcpy(out, path, n - 1);
    out[n - 1] = 0;
    return 0;
}

/* End to end on a synthetic 2 x 2-cube grid (one 128-plane layer, 256 x 256 planes): the walled scene of the module
 * selftest, a predicted sheet on the wall (left cubes only) and one on the papyrus (everywhere). The wall sheet must go,
 * the papyrus sheet must stay, the right cubes (no wall sheet) must be hard links of their input, a missing RAW cube
 * must fail the layer, and the JSON string writer must escape a Windows path. Scratch under selftest/. */
static double hw_r(int y, int x)
{
    const double dy = y - 128.0, dx = x - 128.0;
    return sqrt(dy * dy + dx * dx);
}

static int hw_tool_selftest(void)
{
    int fail = 0;
    char dir[600], raw[700], pred[700], out[700], png[700], path[900];
    if (ves_selftest_dir(dir, sizeof dir, "holder_wall")) return 1;
    snprintf(raw, sizeof raw, "%s/raw", dir);
    snprintf(pred, sizeof pred, "%s/pred", dir);
    snprintf(out, sizeof out, "%s/out", dir);
    snprintf(png, sizeof png, "%s/png", dir);
    ves_mkdir(raw); ves_mkdir(pred); ves_mkdir(out); ves_mkdir(png);
    const size_t nc = (size_t)HW_CUBE * HW_CUBE * HW_CUBE;
    uint8_t *r = malloc(nc), *p = malloc(nc);
    if (!r || !p) { free(r); free(p); return 1; }
    for (int cy = 0; cy < 2; cy++) {
        for (int cx = 0; cx < 2; cx++) {
            for (int k = 0; k < HW_CUBE; k++) {
                for (int y = 0; y < HW_CUBE; y++) {
                    for (int x = 0; x < HW_CUBE; x++) {
                        const double rr = hw_r(cy * HW_CUBE + y, cx * HW_CUBE + x);
                        const size_t i = ((size_t)k * HW_CUBE + (size_t)y) * HW_CUBE + (size_t)x;
                        r[i] = rr > 120.0 ? 0 : rr > 108.0 ? 50 : rr > 96.0 ? 140 : rr > 84.0 ? 50 : (((int)rr % 8) < 3 ? 140 : 50);
                        p[i] = (uint8_t)(((cx == 0 && fabs(rr - 102.0) < 1.5) || fabs(rr - 60.0) < 1.5) ? 255 : 0);
                    }
                }
            }
            snprintf(path, sizeof path, "%s/z00000_y%05d_x%05d.tif", raw, cy * HW_CUBE, cx * HW_CUBE);
            if (TiffIO_save(path, r, HW_CUBE, HW_CUBE, HW_CUBE)) fail++;
            snprintf(path, sizeof path, "%s/z00000_y%05d_x%05d.tif", pred, cy * HW_CUBE, cx * HW_CUBE);
            if (TiffIO_save(path, p, HW_CUBE, HW_CUBE, HW_CUBE)) fail++;
        }
    }
    HolderWallParams prm;
    HolderWall_defaults(&prm);
    const long box[6] = { 0, HW_CUBE, 0, 2 * HW_CUBE, 0, 2 * HW_CUBE };
    HwLayer rep;
    if (hw_layer(raw, pred, out, png, box, box, 0, &prm, &rep)) { fprintf(stderr, "  holder_wall tool FAIL: layer\n"); fail++; }
    if (rep.changed != 2 || rep.cubes != 4) { fprintf(stderr, "  holder_wall tool FAIL: %lld of %lld cubes changed (want 2 of 4)\n", rep.changed, rep.cubes); fail++; }
    for (int cy = 0; cy < 2 && !fail; cy++) {
        for (int cx = 0; cx < 2; cx++) {
            Arena_T a = Arena_new();
            uint8_t *v = NULL;
            int d = 0, h = 0, w = 0;
            snprintf(path, sizeof path, "%s/z00000_y%05d_x%05d.tif", out, cy * HW_CUBE, cx * HW_CUBE);
            if (TiffIO_load(a, path, &v, &d, &h, &w)) { fprintf(stderr, "  holder_wall tool FAIL: no output %s\n", path); fail++; Arena_dispose(&a); continue; }
            long wall_left = 0, papyrus_lost = 0;
            for (int k = 0; k < HW_CUBE; k++) {
                for (int y = 0; y < HW_CUBE; y++) {
                    for (int x = 0; x < HW_CUBE; x++) {
                        const double rr = hw_r(cy * HW_CUBE + y, cx * HW_CUBE + x);
                        const uint8_t o = v[((size_t)k * HW_CUBE + (size_t)y) * HW_CUBE + (size_t)x];
                        if (fabs(rr - 102.0) < 1.5 && o) wall_left++;
                        if (fabs(rr - 60.0) < 1.5 && !o) papyrus_lost++;
                    }
                }
            }
            if (wall_left) { fprintf(stderr, "  holder_wall tool FAIL: %ld wall-sheet voxels left in %s\n", wall_left, path); fail++; }
            if (papyrus_lost) { fprintf(stderr, "  holder_wall tool FAIL: %ld papyrus-sheet voxels lost in %s\n", papyrus_lost, path); fail++; }
            Arena_dispose(&a);
        }
    }
    /* a missing RAW cube fails the layer instead of reading as mask */
    snprintf(path, sizeof path, "%s/z00000_y00128_x00128.tif", raw);
    ves_unlink(path);
    snprintf(path, sizeof path, "%s/out2", dir);
    ves_mkdir(path);
    if (!hw_layer(raw, pred, path, NULL, box, box, 0, &prm, &rep)) { fprintf(stderr, "  holder_wall tool FAIL: a missing RAW cube was accepted\n"); fail++; }
    /* the report's strings: a Windows path stays valid JSON */
    snprintf(path, sizeof path, "%s/s.json", dir);
    FILE *f = fopen(path, "wb");
    if (f) { fputs("{\"p\": ", f); hw_json_str(f, "C:\\vesuvius\\a \"b\""); fputs("}", f); fclose(f); }
    Arena_T a = Arena_new();
    const char *err = NULL;
    const JsonValue *js = Json_parse_file(a, path, &err);
    const char *back = js ? Json_as_string(Json_object_get(js, "p")) : NULL;
    if (!back || strcmp(back, "C:\\vesuvius\\a \"b\"")) { fprintf(stderr, "  holder_wall tool FAIL: JSON string escaping\n"); fail++; }
    Arena_dispose(&a);
    free(r);
    free(p);
    fprintf(stderr, "[selftest] holder_wall tool: %d failure(s)\n", fail);
    if (!fail) ves_selftest_clean(dir);
    return fail;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) {
        int f = HolderWall_selftest();
        f += hw_tool_selftest();
        return f ? 3 : 0;
    }
    if (argc != 5 && argc != 6) {
        fprintf(stderr, "usage: holder_wall <cubes_RAW dir> <cubes_PRED dir> <out cubes_PRED dir> <grid manifest.json> [z0:z1]\n"
                        "       holder_wall --selftest\n");
        return 2;
    }
    const char *raw_dir = argv[1], *pred_dir = argv[2], *out_dir = argv[3], *manifest = argv[4];
    Arena_T arena = Arena_new();
    const char *err = NULL;
    const JsonValue *m = Json_parse_file(arena, manifest, &err);
    long ctx[6], box[6];
    if (!m || hw_box(m, "bbox_l0_zyx", ctx)) {
        fprintf(stderr, "[holder_wall] %s: no bbox_l0_zyx (%s)\n", manifest, err ? err : "bad box");
        return 2;
    }
    if (hw_box(m, "target_bbox_l0_zyx", box)) memcpy(box, ctx, sizeof box);
    for (int i = 0; i < 3; i++)
        if (box[2 * i] < ctx[2 * i] || box[2 * i + 1] > ctx[2 * i + 1]) { fprintf(stderr, "[holder_wall] box outside the context\n"); return 2; }
    long z0 = box[0], z1 = box[1];
    if (argc == 6 && (sscanf(argv[5], "%ld:%ld", &z0, &z1) != 2 || z0 < box[0] || z1 > box[1] || z0 >= z1 ||
                      z0 % HW_CUBE || z1 % HW_CUBE)) {
        fprintf(stderr, "[holder_wall] bad layer range %s (128-aligned, inside z %ld-%ld)\n", argv[5], box[0], box[1]);
        return 2;
    }
    char root[2048], layers[2100], png[2100], report[2100];
    if (hw_parent(out_dir, root)) return 2;
    snprintf(layers, sizeof layers, "%s/holder_wall_layers", root);
    snprintf(png, sizeof png, "%s/holder_wall_png", root);
    snprintf(report, sizeof report, "%s/holder_wall_report.json", root);
    ves_mkdir(root);
    ves_mkdir(out_dir);
    ves_mkdir(layers);
    ves_mkdir(png);
    {   /* the grid's present.json travels with the predictions */
        char a[2100], b[2100];
        snprintf(a, sizeof a, "%s/present.json", pred_dir);
        snprintf(b, sizeof b, "%s/present.json", out_dir);
        if (hw_exists(a) && !hw_exists(b) && hw_link_or_copy(a, b)) { fprintf(stderr, "[holder_wall] present.json not copied\n"); return 1; }
    }
    HolderWallParams p;
    HolderWall_defaults(&p);
    const size_t n_layers = (size_t)((z1 - z0) / HW_CUBE);
    HwLayer *rep = ARENA_CALLOC(arena, n_layers, sizeof *rep);
    long long tot_pred = 0, tot_rem = 0, tot_cubes = 0, tot_changed = 0;
    int rc = 0;
    for (size_t li = 0; li < n_layers; li++) {
        const long zc = z0 + (long)li * HW_CUBE;
        char done[2200];
        snprintf(done, sizeof done, "%s/z%05ld.done", layers, zc);
        if (hw_exists(done)) {
            FILE *f = fopen(done, "rb");
            if (f) {
                if (fscanf(f, "%lld %lld %lld %lld %lf", &rep[li].pred_vox, &rep[li].removed_vox, &rep[li].cubes, &rep[li].changed,
                           &rep[li].seconds) != 5) memset(&rep[li], 0, sizeof rep[li]);
                fclose(f);
            }
            rep[li].z = zc;
        } else {
            if (hw_layer(raw_dir, pred_dir, out_dir, png, ctx, box, zc, &p, &rep[li])) {
                fprintf(stderr, "[holder_wall] layer z%05ld failed\n", zc);
                rc = 1;
                break;
            }
            FILE *f = fopen(done, "wb");
            if (!f || fprintf(f, "%lld %lld %lld %lld %.1f\n", rep[li].pred_vox, rep[li].removed_vox, rep[li].cubes, rep[li].changed,
                              rep[li].seconds) < 0 || fclose(f)) { rc = 1; break; }
        }
        tot_pred += rep[li].pred_vox;
        tot_rem += rep[li].removed_vox;
        tot_cubes += rep[li].cubes;
        tot_changed += rep[li].changed;
        fprintf(stderr, "[holder_wall] z%05ld: %lld of %lld predicted voxels removed (%.3f%%), %lld of %lld cubes changed\n", zc,
                rep[li].removed_vox, rep[li].pred_vox, rep[li].pred_vox ? 100.0 * (double)rep[li].removed_vox / (double)rep[li].pred_vox : 0.0,
                rep[li].changed, rep[li].cubes);
        printf("[orch] progress %zu/%zu\n", li + 1, n_layers);
        fflush(stdout);
    }
    FILE *f = fopen(report, "wb");
    if (f) {
        fprintf(f, "{\n \"schema\": \"holder-wall-v1\",\n \"raw\": ");
        hw_json_str(f, raw_dir);
        fprintf(f, ",\n \"pred\": ");
        hw_json_str(f, pred_dir);
        fprintf(f, ",\n \"out\": ");
        hw_json_str(f, out_dir);
        fprintf(f, ",\n");
        fprintf(f, " \"context_l0_zyx\": [%ld, %ld, %ld, %ld, %ld, %ld],\n \"box_l0_zyx\": [%ld, %ld, %ld, %ld, %ld, %ld],\n",
                ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], ctx[5], box[0], box[1], box[2], box[3], box[4], box[5]);
        fprintf(f, " \"params\": {\"air_max\": %d, \"seal_px\": %d, \"reach_px\": %d, \"wall_px\": %d, \"pred_px\": %d},\n",
                p.air_max, p.seal_px, p.reach_px, p.wall_px, p.pred_px);
        fprintf(f, " \"complete\": %s,\n \"predicted_voxels\": %lld,\n \"removed_voxels\": %lld,\n \"cubes\": %lld,\n \"cubes_changed\": %lld,\n \"layers\": [\n",
                rc ? "false" : "true", tot_pred, tot_rem, tot_cubes, tot_changed);
        for (size_t li = 0; li < n_layers; li++)
            fprintf(f, "  {\"z\": %lld, \"predicted\": %lld, \"removed\": %lld, \"cubes\": %lld, \"changed\": %lld, \"seconds\": %.1f}%s\n",
                    rep[li].z, rep[li].pred_vox, rep[li].removed_vox, rep[li].cubes, rep[li].changed, rep[li].seconds,
                    li + 1 < n_layers ? "," : "");
        fprintf(f, " ]\n}\n");
        fclose(f);
    }
    fprintf(stderr, "[holder_wall] %s: %lld of %lld predicted voxels removed in %lld of %lld cubes; report %s\n", rc ? "FAILED" : "done",
            tot_rem, tot_pred, tot_changed, tot_cubes, report);
    Arena_dispose(&arena);
    return rc;
}
