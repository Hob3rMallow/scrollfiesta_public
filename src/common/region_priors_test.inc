/* region_priors_test.inc -- RegionPriors_selftest (included by region_priors.c).
 *
 * numpy's float32 cos / sin bit for bit on reference values (numpy 2.4.6 on SPICYBOY), scipy's gaussian kernels
 * (scipy.ndimage._filters._gaussian_kernel1d, sigma 1 and 4), numpy's pairwise sums against a direct small case, and
 * both stages end to end on synthetic data: concentric papyrus rings about a known centre (the umbilicus rows find
 * it) and prediction cubes of rings every 12 vox (the pitch's quartiles are 12). The exact agreement with the Python
 * stages on real boxes is scripts/first_letters/region_priors_test.py's. */

#include "tiff_io.h"

static int rpt_ring_raw(const char *dir, double cy, double cx, long side)
{
    const long C = REGION_PRIORS_CUBE;
    uint8_t *chunk = (uint8_t *)malloc((size_t)(C * C * C));
    if (!chunk) return -1;
    for (long by = 0; by < side / C; by++)
        for (long bx = 0; bx < side / C; bx++) {
            char path[1200];
            FILE *f = NULL;
            for (long z = 0; z < C; z++)
                for (long y = 0; y < C; y++)
                    for (long x = 0; x < C; x++) {
                        const double r = hypot((double)(by * C + y) + 0.5 - cy, (double)(bx * C + x) + 0.5 - cx);
                        chunk[(z * C + y) * C + x] = (uint8_t)(fmod(r, 14.0) < 5.0 ? 210 : 25);
                    }
            snprintf(path, sizeof path, "%s/0/0/%ld/%ld", dir, by, bx);        /* <RAW>/0/<zc>/<cy>/<cx> */
            if (ves_ensure_parent_dir(path)) { free(chunk); return -1; }
            f = fopen(path, "wb");
            if (!f || fwrite(chunk, 1, (size_t)(C * C * C), f) != (size_t)(C * C * C)) {
                if (f) fclose(f);
                free(chunk);
                return -1;
            }
            fclose(f);
        }
    free(chunk);
    return 0;
}

static int rpt_ring_pred(const char *dir, double cy, double cx, long side)
{
    const long C = REGION_PRIORS_CUBE;
    uint8_t *cube = (uint8_t *)malloc((size_t)(C * C * C));
    if (!cube) return -1;
    for (long by = 0; by < side / C; by++)
        for (long bx = 0; bx < side / C; bx++) {
            char path[1200];
            for (long z = 0; z < C; z++)
                for (long y = 0; y < C; y++)
                    for (long x = 0; x < C; x++) {
                        const double r = hypot((double)(by * C + y) - cy, (double)(bx * C + x) - cx);
                        cube[(z * C + y) * C + x] = (uint8_t)(fmod(r, 12.0) < 4.0 ? 255 : 0);
                    }
            snprintf(path, sizeof path, "%s/z00000_y%05ld_x%05ld.tif", dir, by * C, bx * C);
            if (ves_ensure_parent_dir(path) || TiffIO_save(path, cube, (int)C, (int)C, (int)C)) {
                free(cube);
                return -1;
            }
        }
    free(cube);
    return 0;
}

static char *rpt_read(const char *path)
{
    FILE *f = fopen(path, "rb");
    long n = 0;
    char *s = NULL;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    s = (char *)calloc((size_t)n + 1, 1);
    if (s && fread(s, 1, (size_t)n, f) != (size_t)n) { free(s); s = NULL; }
    fclose(f);
    return s;
}

int RegionPriors_selftest(void)
{
    static const uint32_t trig[12][3] = {     /* x, np.cos(x), np.sin(x) as float32 bits */
        {0x3dcccccdu, 0x3f7eb898u, 0x3dcc7577u}, {0xbf490fdbu, 0x3f3504f3u, 0xbf3504f3u},
        {0x3fc90fdbu, 0xb33bbd2eu, 0x3f800000u}, {0x40000000u, 0xbed51132u, 0x3f68c7b7u},
        {0xc0466666u, 0xbf7fc752u, 0xbd2a5096u}, {0x3e800000u, 0x3f780aa5u, 0x3e7d5777u},
        {0x3a83126fu, 0x3f7ffff8u, 0x3a83126eu}, {0x40f00000u, 0x3eb17a30u, 0x3f7020c4u},
        {0xc1440000u, 0x3f734b81u, 0x3e9f4b09u}, {0x42c90000u, 0x3f7fe095u, 0xbcfd9fc2u},
        {0x47435000u, 0xbc927353u, 0xbf7ff587u}, {0x47afc800u, 0x3f70cc91u, 0xbeadcd5eu}};
    char dir[512], raw[700], pred[700], job[800], out[800];
    double k1[64], k4[64];
    int fails = 0;
    for (int i = 0; i < 12; i++) {
        float x = 0, c = 0, s = 0;
        uint32_t cb = 0, sb = 0;
        memcpy(&x, &trig[i][0], 4);
        c = RegionPriors_np_cosf(x);
        s = RegionPriors_np_sinf(x);
        memcpy(&cb, &c, 4);
        memcpy(&sb, &s, 4);
        if (cb != trig[i][1] || sb != trig[i][2]) {
            fprintf(stderr, "  FAIL: region_priors: numpy float32 trig of %08x: cos %08x (want %08x), sin %08x (want "
                            "%08x)\n", trig[i][0], cb, trig[i][1], sb, trig[i][2]);
            fails++;
        }
    }
    if (rp_kernel(1.0, k1, 64) != 4 || rp_kernel(4.0, k4, 64) != 16 || k1[4] != 0x1.9884a307594fbp-2 ||
        k1[5] != 0x1.ef8eb9ad499bap-3 || k1[8] != 0x1.18a9c4fd536c6p-13 || k4[16] != 0x1.988806a9e3a2ep-4 ||
        k4[17] != 0x1.8bf65056bb619p-4 || k4[32] != 0x1.18ac19141d621p-15) {
        fprintf(stderr, "  FAIL: region_priors: the gaussian kernels are not scipy's\n");
        fails++;
    }
    {                                          /* pairwise: 9 values = ((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7)) + a8 */
        const double a[9] = {1e16, 1.0, -1e16, 1.0, 3.0, 5.0, 7.0, 11.0, 0.5};
        const double want = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])) + a[8];
        if (rp_pairwise(a, 9) != want || rp_pairwise(a, 3) != (0. + a[0] + a[1]) + a[2]) {
            fprintf(stderr, "  FAIL: region_priors: pairwise sums\n");
            fails++;
        }
    }
    if (ves_selftest_dir(dir, sizeof dir, "region_priors")) return 1;
    snprintf(raw, sizeof raw, "%s/raw", dir);
    snprintf(pred, sizeof pred, "%s/pred", dir);
    if (!fails && (rpt_ring_raw(raw, 300.5, 280.25, 640) || rpt_ring_pred(pred, 320.0, 310.0, 640))) {
        fprintf(stderr, "  FAIL: region_priors: cannot write the synthetic inputs\n");
        fails++;
    }
    if (!fails) {                              /* the umbilicus rows find the rings' centre */
        FILE *f = NULL;
        char *text = NULL;
        double y = 0, x = 0;
        long n = 0;
        snprintf(job, sizeof job, "%s/umb.json", dir);
        snprintf(out, sizeof out, "%s/umb_out.json", dir);
        f = fopen(job, "wb");
        if (f) {
            fprintf(f, "{\"schema\": \"region-umbilicus-job-v1\", \"raw\": \"%s/0\", \"context_yx\": [0, 640, 0, 640], "
                       "\"box_z\": [0, 128], \"seed_yx\": [320.0, 320.0]}\n", raw);
            fclose(f);
        }
        if (RegionPriors_umbilicus(job, out) || !(text = rpt_read(out)) ||
            sscanf(strstr(text, "\"y\": ") ? strstr(text, "\"y\": ") : "", "\"y\": %lf, \"x\": %lf, \"n\": %ld",
                   &y, &x, &n) != 3 || fabs(y - 300.5) > 1.5 || fabs(x - 280.25) > 1.5 || n < REGION_PRIORS_MIN_PX) {
            fprintf(stderr, "  FAIL: region_priors: umbilicus row (%.3f, %.3f) from %ld px, want ~(300.5, 280.25): %s\n",
                    y, x, n, text ? text : "no output");
            fails++;
        }
        free(text);
    }
    if (!fails) {                              /* the pitch of rings every 12 vox */
        FILE *f = NULL;
        char *text = NULL;
        double p10 = 0, p25 = 0, p50 = 0, p75 = 0;
        long n = 0;
        snprintf(job, sizeof job, "%s/pitch.json", dir);
        snprintf(out, sizeof out, "%s/pitch_out.json", dir);
        f = fopen(job, "wb");
        if (f) {
            fprintf(f, "{\"schema\": \"region-pitch-job-v1\", \"pred\": \"%s\", \"box\": [0, 128, 0, 640, 0, 640], "
                       "\"axis\": [[64, 320.0, 310.0]]}\n", pred);
            fclose(f);
        }
        if (RegionPriors_pitch(job, out) || !(text = rpt_read(out)) ||
            sscanf(text, "{\"samples\": %ld, \"p10\": %lf, \"p25\": %lf, \"p50\": %lf, \"p75\": %lf", &n, &p10, &p25,
                   &p50, &p75) != 5 || n < REGION_PRIORS_PITCH_MIN_SAMPLES || fabs(p25 - 12.0) > 0.5 ||
            fabs(p50 - 12.0) > 0.5) {
            fprintf(stderr, "  FAIL: region_priors: pitch %s\n", text ? text : "no output");
            fails++;
        }
        free(text);
    }
    if (!fails) {                              /* f0.skip_empty: a cube LISTED in empty.json == the same cube as a zero file */
        const long C = REGION_PRIORS_CUBE;
        char pz[700], pe[700], pm[700], path[900], oz[800], oe[800], om[800], jz[800], je[800], jm[800];
        char *tz = NULL, *te = NULL;
        uint8_t *zero = (uint8_t *)calloc((size_t)(C * C * C), 1);
        int ok = zero != NULL, rz = -1, re = -1, rm = 0;
        snprintf(pz, sizeof pz, "%s/pred_zero", dir); snprintf(pe, sizeof pe, "%s/pred_listed", dir);
        snprintf(pm, sizeof pm, "%s/pred_missing", dir);
        ok = ok && !rpt_ring_pred(pz, 320.0, 310.0, 640) && !rpt_ring_pred(pe, 320.0, 310.0, 640) &&
             !rpt_ring_pred(pm, 320.0, 310.0, 640);
        snprintf(path, sizeof path, "%s/z00000_y00512_x00512.tif", pz);
        ok = ok && !TiffIO_save(path, zero, (int)C, (int)C, (int)C);              /* Z: the corner cube a zero file */
        snprintf(path, sizeof path, "%s/z00000_y00512_x00512.tif", pe);
        ok = ok && !ves_unlink(path);                                             /* E: no file, listed */
        snprintf(path, sizeof path, "%s/empty.json", pe);
        {
            FILE *f = fopen(path, "wb");
            if (f) { fputs("{\"schema\": \"f0-empty-cubes-v1\", \"cubes\": [\"z00000_y00512_x00512\"]}\n", f); fclose(f); }
            ok = ok && f != NULL;
        }
        snprintf(path, sizeof path, "%s/z00000_y00512_x00512.tif", pm);
        ok = ok && !ves_unlink(path);                                             /* M: no file, not listed */
        const char *preds[3] = { pz, pe, pm };
        char *jobs[3] = { jz, je, jm }, *outs[3] = { oz, oe, om };
        for (int v = 0; v < 3 && ok; v++) {
            FILE *f = NULL;
            snprintf(jobs[v], 800, "%s/pitch_%d.json", dir, v);
            snprintf(outs[v], 800, "%s/pitch_out_%d.json", dir, v);
            f = fopen(jobs[v], "wb");
            if (f) {
                fprintf(f, "{\"schema\": \"region-pitch-job-v1\", \"pred\": \"%s\", \"box\": [0, 128, 0, 640, 0, 640], "
                           "\"axis\": [[64, 320.0, 310.0]]}\n", preds[v]);
                fclose(f);
            }
        }
        if (ok) {
            rz = RegionPriors_pitch(jz, oz);
            re = RegionPriors_pitch(je, oe);
            fprintf(stderr, "  (one refusal follows: a missing, unlisted cube)\n");
            rm = RegionPriors_pitch(jm, om);
            tz = rpt_read(oz);
            te = rpt_read(oe);
        }
        if (!ok || rz || re || !rm || !tz || !te || strcmp(tz, te)) {
            fprintf(stderr, "  FAIL: region_priors: pitch with a listed-empty cube (rc zero file %d, listed %d, missing %d): "
                            "%s vs %s\n", rz, re, rm, tz ? tz : "-", te ? te : "-");
            fails++;
        }
        free(tz); free(te); free(zero);
    }
    if (!fails) {                              /* refused: a job of the other schema */
        FILE *f = NULL;
        snprintf(job, sizeof job, "%s/bad.json", dir);
        f = fopen(job, "wb");
        if (f) { fputs("{\"schema\": \"region-pitch-job-v1\"}", f); fclose(f); }
        fprintf(stderr, "  (one refusal follows)\n");
        if (RegionPriors_umbilicus(job, out) == 0) {
            fprintf(stderr, "  FAIL: region_priors: accepted a pitch job as an umbilicus job\n");
            fails++;
        }
    }
    if (fails == 0) ves_selftest_clean(dir);
    fprintf(stderr, "  region_priors: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
