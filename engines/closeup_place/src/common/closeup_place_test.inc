/* closeup_place.c selftest (included at its end): CPython's numbers, the exact searches, frames and turns, and the
 * stage on synthetic scenes -- a plain placement, a mirrored close-up, a close-up missing a leaving piece, and whole
 * lines read through the PNG and the frozen TIFF masks.  The expected values of the first block are CPython's own
 * (repr, round, round-half-even, np.median, format '+.0f'), computed on 2026-10-28. */
#include "ves_png.h"

static int cpt_repr(double x, const char *want)
{
    char got[48];
    py_repr(x, got);
    if (strcmp(got, want)) { fprintf(stderr, "  FAIL repr: %s, not %s\n", got, want); return 1; }
    return 0;
}

static int cpt_round(double x, int nd, const char *want)
{
    double got = py_round(x, nd), w = strtod(want, NULL);
    char a[48];
    py_repr(got, a);
    if (memcmp(&got, &w, sizeof got) || strcmp(a, want)) { fprintf(stderr, "  FAIL round(%.17g, %d): %s, not %s\n", x, nd, a, want); return 1; }
    return 0;
}

static int cpt_numbers(void)
{
    int f = 0;
    f += cpt_repr(0.1, "0.1") + cpt_repr(1e-05, "1e-05") + cpt_repr(0.0001, "0.0001") + cpt_repr(100.0, "100.0");
    f += cpt_repr(1e16, "1e+16") + cpt_repr(1e15, "1000000000000000.0") + cpt_repr(-0.0, "-0.0");
    f += cpt_repr(0.1 + 0.2, "0.30000000000000004") + cpt_repr(123.456, "123.456") + cpt_repr(-2.5e-07, "-2.5e-07");
    f += cpt_repr(1.5e300, "1.5e+300") + cpt_repr(0.5, "0.5") + cpt_repr(2.0 / 3.0, "0.6666666666666666");
    f += cpt_repr(1234567.0, "1234567.0") + cpt_repr(98765.4321, "98765.4321") + cpt_repr(5e-324, "5e-324");
    f += cpt_round(0.03125, 4, "0.0312") + cpt_round(0.125, 2, "0.12") + cpt_round(0.375, 2, "0.38");
    f += cpt_round(2.675, 2, "2.67") + cpt_round(1.0005, 3, "1.0") + cpt_round(-0.00001, 4, "-0.0");
    f += cpt_round(0.99995, 4, "1.0") + cpt_round(0.09375, 4, "0.0938") + cpt_round(1.0 / 3.0, 4, "0.3333");
    f += cpt_round(2.0 / 3.0, 3, "0.667") + cpt_round(-1.25, 1, "-1.2") + cpt_round(99.995, 2, "100.0");
    f += cpt_round(0.5, 0, "0.0") + cpt_round(1.5, 0, "2.0") + cpt_round(2.5, 0, "2.0") + cpt_round(-0.5, 0, "-0.0");
    long long ri[8] = {py_round_int(2.5), py_round_int(3.5), py_round_int(-2.5), py_round_int(-3.5),
                       py_round_int(0.49999999999999994), py_round_int(1e15 + 0.5), py_round_int(7.0), py_round_int(-7.4)};
    long long rw[8] = {2, 4, -2, -4, 0, 1000000000000000LL, 7, -7};
    for (int i = 0; i < 8; i++) if (ri[i] != rw[i]) { fprintf(stderr, "  FAIL round-int %d: %lld\n", i, ri[i]); f++; }
    double m1[3] = {3, 1, 2}, m2[4] = {4, 1, 3, 2}, m3[2] = {-1.5, 2.25};
    if (np_median(m1, 3) != 2.0 || np_median(m2, 4) != 2.5 || np_median(m3, 2) != 0.375) { fprintf(stderr, "  FAIL median\n"); f++; }
    const char *fw[4] = {"+92", "+94", "-0", "-93"};
    double fv[4] = {92.5, 93.5, -0.4, -92.8};
    for (int i = 0; i < 4; i++) {
        char b[32];
        snprintf(b, sizeof b, "%+.0f", py_round(fv[i], 0));
        if (strcmp(b, fw[i])) { fprintf(stderr, "  FAIL format %g: %s, not %s\n", fv[i], b, fw[i]); f++; }
    }
    return f;
}

/* the exact search against brute force: k nearest strictly inside the bound, nearest first, ties by index */
static int cpt_search(void)
{
    Arena_T a = Arena_new();
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = a;
    size_t n = 3000, fails = 0;
    double *P = ARENA_ALLOC(a, n * 3 * sizeof *P);
    unsigned s = 99u;
    for (size_t i = 0; i < 3 * n; i++) { s = s * 1103515245u + 12345u; P[i] = (double)((s >> 8) % 4000u) / 80.0; }
    P[3 * 7] = P[3 * 8]; P[3 * 7 + 1] = P[3 * 8 + 1]; P[3 * 7 + 2] = P[3 * 8 + 2];       /* a duplicate: the tie */
    P[3 * 9] = NAN;                                                                         /* never found */
    CpHash h;
    double bounds[2] = {4.0, 6.0};
    for (int b = 0; b < 2; b++) {
        if (cp_hash_build(&cp, a, &h, P, n, bounds[b])) { fails++; break; }
        for (size_t q = 0; q < 400; q++) {
            double x[3];
            for (int k = 0; k < 3; k++) { s = s * 1103515245u + 12345u; x[k] = (double)((s >> 8) % 4000u) / 80.0; }
            if (q == 0) memcpy(x, P + 3 * 8, sizeof x);
            size_t want[8], got[8], m = 0;
            double wd[8], gd[8];
            for (size_t i = 0; i < n; i++) {
                double d = cp_sqdist(P + 3 * i, x);
                if (!(d < bounds[b] * bounds[b])) continue;
                if (m == 8 && (d > wd[7] || (d == wd[7] && i > want[7]))) continue;
                size_t at = m < 8 ? m++ : 7;
                while (at > 0 && (wd[at - 1] > d || (wd[at - 1] == d && want[at - 1] > i))) { wd[at] = wd[at - 1]; want[at] = want[at - 1]; at--; }
                wd[at] = d;
                want[at] = i;
            }
            size_t g = cp_hash_knearest(&h, x, bounds[b] * bounds[b], 8, got, gd);
            if (g != m) { fails++; continue; }
            for (size_t i = 0; i < m; i++) fails += got[i] != want[i] || gd[i] != wd[i];
            size_t one[1];
            double od[1];
            size_t g1 = cp_hash_knearest(&h, x, bounds[b] * bounds[b], 1, one, od);
            fails += g1 != (m ? 1u : 0u) || (m && one[0] != want[0]);
            if (q == 0) fails += !m || want[0] != 7;                                    /* the duplicate's lower index */
        }
    }
    Arena_dispose(&a);
    if (fails) fprintf(stderr, "  FAIL exact search: %zu mismatches against brute force\n", fails);
    return fails != 0;
}

/* frames: a flat cell's centre and inward normal; a seam (an edge over CONTINUITY) has none */
static int cpt_frames(void)
{
    double a[3] = {10, 100, 50}, b[3] = {11, 100, 50}, c[3] = {10, 101, 50}, d[3] = {11, 101, 50}, P[3], n[3];
    cp_frame(a, b, c, d, P, n);
    int f = P[0] != 10.5 || P[1] != 100.5 || P[2] != 50 || n[0] != 0 || n[1] != 0 || n[2] != -1;
    d[2] = 54;
    cp_frame(a, b, c, d, P, n);
    f |= !isnan(P[0]) || !isnan(n[2]);
    if (f) fprintf(stderr, "  FAIL frames\n");
    return f;
}

/* the eight fragment turns against the arrays fragment_turn.apply builds: mirror left-right, then np.rot90 clockwise */
static int cpt_turns(void)
{
    int fails = 0;
    const long long w = 3, h = 2;
    for (int t = 0; t < 8; t++) {
        int rot = 90 * (t % 4), flip = t / 4;
        long long src[2][3], mir[2][3], crop[3][3];
        for (long long v = 0; v < h; v++) for (long long u = 0; u < w; u++) src[v][u] = v * w + u;
        for (long long v = 0; v < h; v++) for (long long u = 0; u < w; u++) mir[v][u] = flip ? src[v][w - 1 - u] : src[v][u];
        long long ch = rot == 90 || rot == 270 ? w : h, cw = rot == 90 || rot == 270 ? h : w;
        for (long long i = 0; i < ch; i++)
            for (long long j = 0; j < cw; j++)
                crop[i][j] = rot == 0 ? mir[i][j] : rot == 90 ? mir[h - 1 - j][i] : rot == 180 ? mir[h - 1 - i][w - 1 - j] : mir[j][w - 1 - i];
        CpFrag f;
        memset(&f, 0, sizeof f);
        f.crop[0] = 10; f.crop[1] = 20; f.crop[2] = 10 + cw; f.crop[3] = 20 + ch;
        f.source[0] = 100; f.source[1] = 200; f.source[2] = 100 + w; f.source[3] = 200 + h;
        f.rot = rot;
        f.flip = flip;
        for (long long i = 0; i < ch; i++)
            for (long long j = 0; j < cw; j++) {
                long long u, v;
                cp_crop_to_source(&f, 10 + j, 20 + i, &u, &v);
                if ((v - 200) * w + (u - 100) != crop[i][j]) fails++;
            }
    }
    if (fails) fprintf(stderr, "  FAIL fragment turns: %d px\n", fails);
    return fails;
}

/* a synthetic sheet (one block, node (r, c) at (c, r + 100, 50)), a strip line of two pieces (crop x = sheet u - 20)
 * and a close-up canvas of 60 x 150 nodes at (c + 10, r + 96, 50): the box's papyrus sits at dx 10, dy 4.
 * variant 1 mirrors the canvas's columns; variant 2 leaves out the canvas columns of piece 7. */
static int cpt_scene(const char *dir, int variant)
{
    char p[1400];
    int R = 41, C = 161, H = 60, W = 150, bad = 0;
    float *g = malloc((size_t)H * (size_t)W * sizeof *g);
    float *s = malloc((size_t)R * (size_t)C * sizeof *s);
    uint8_t *m = malloc((size_t)H * (size_t)W), *valid = malloc(120 * 40);
    if (!g || !s || !m || !valid) { free(g); free(s); free(m); free(valid); return 1; }
    snprintf(p, sizeof p, "%s/seg", dir); ves_mkdir(p);
    snprintf(p, sizeof p, "%s/grid", dir); ves_mkdir(p);
    for (int k = 0; k < 3 && !bad; k++) {
        for (int r = 0; r < R; r++) for (int c = 0; c < C; c++) s[r * C + c] = k == 0 ? (float)c : k == 1 ? (float)(r + 100) : 50.0f;
        snprintf(p, sizeof p, "%s/seg/%c.tif", dir, "xyz"[k]);
        bad |= TiffIO_save_float2d(p, s, C, R) != 0;
        for (int r = 0; r < H; r++)
            for (int c = 0; c < W; c++) {
                int cc = variant == 1 ? W - 1 - c : c;
                g[r * W + c] = k == 0 ? (float)(cc + 10) : k == 1 ? (float)(r + 96) : 50.0f;
            }
        snprintf(p, sizeof p, "%s/grid/%c.tif", dir, "xyz"[k]);
        bad |= TiffIO_save_float2d(p, g, W, H) != 0;
    }
    for (int r = 0; r < H; r++) for (int c = 0; c < W; c++) m[r * W + c] = (uint8_t)(variant == 2 && c < 70 ? 0 : 255);
    snprintf(p, sizeof p, "%s/grid/mask.tif", dir);
    bad |= TiffIO_save(p, m, 1, H, W) != 0;
    memset(valid, 255, 120 * 40);
    snprintf(p, sizeof p, "%s/valid.png", dir);
    bad |= VesPng_write_gray(p, valid, 120, 40) != 0;
    snprintf(p, sizeof p, "%s/ledger.json", dir);
    FILE *fp = fopen(p, "wb");
    bad |= !fp || fprintf(fp, "{\"segment\": \"%s/seg\", \"window\": {\"col0\": 0, \"col1\": 160}, \"node_grid\": {\"shape_hw\": [41, 161]}, "
                              "\"piece_fields\": [\"col0\", \"col1\", \"row0\", \"row1\", \"px_team\", \"px_mirror\", \"reflected\"], "
                              "\"pieces\": [[1, 80, 0, 40, 0, 0, 0], [81, 160, 0, 40, 0, 0, 0]]}", dir) < 0;
    if (fp && fclose(fp)) bad = 1;
    snprintf(p, sizeof p, "%s/report.json", dir);
    fp = fopen(p, "wb");
    bad |= !fp || fprintf(fp, "{\"blocks\": [{\"k\": 0, \"col0\": 0, \"col1\": 160, \"ledger\": \"%s/ledger.json\"}]}", dir) < 0;
    if (fp && fclose(fp)) bad = 1;
    free(g); free(s); free(m); free(valid);
    return bad;
}

static int cpt_job(const char *dir, const char *name, int whole, const char *frozen, int turned)
{
    char p[1400];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *fp = fopen(p, "wb");
    if (!fp) return 1;
    int bad = fprintf(fp, "{\"schema\": \"closeup-place-job-v1\", \"cid\": \"cuTEST\", \"grid\": \"%s/grid\", "
                          "\"rect\": %s, \"page_box\": [0, 0, 120, 40], \"drop_pieces\": [7], \"whole_region\": %s, "
                          "\"operation\": \"align-closeup\", \"region\": {\"name\": \"line\", \"width\": 120, \"height\": 40, "
                          "\"fragments\": [{\"piece\": 7, \"crop\": [0, 0, 60, 40], \"source\": [20, 0, 80, 40]%s}, "
                          "{\"piece\": 9, \"crop\": [60, 0, 120, 40], \"source\": [80, 0, 140, 40]}]}, "
                          "\"region_valid\": \"%s/valid.png\", \"layers_report\": \"%s/report.json\", %s%s%s"
                          "\"window_plan\": \"%s/plan_in.json\", \"window_plan_rel\": \"plans/plan_in.json\", \"tool\": \"selftest\", "
                          "\"coverage_failure\": \"%s/coverage_failure.json\", \"seed_box\": [28, 4, 120.5, 36], \"seed_receipt\": null, "
                          "\"replaced\": []}",
                      dir, whole ? "[0, 0, 120, 40]" : "[8, 4, 100, 36]", whole ? "true" : "false",
                      turned ? ", \"turn\": {\"rot\": 180}" : "", dir, dir,
                      frozen ? "\"source_valid_tif\": \"" : "", frozen ? frozen : "", frozen ? "\", " : "", dir, dir) < 0;
    if (fclose(fp)) bad = 1;
    return bad;
}

typedef struct CptRun {
    Cp cp;
    int rc;
    Pv *fit;
    long long win[4], page[4];
    const char *rot;
} CptRun;

static void cpt_run(CptRun *t, const char *job)
{
    memset(t, 0, sizeof *t);
    t->cp.arena = Arena_new();
    t->cp.log = pv_list(t->cp.arena);
    CpJob j;
    CpSheet sh;
    CpCanvas cv;
    memset(&sh, 0, sizeof sh);
    memset(&cv, 0, sizeof cv);
    t->rc = cp_job(&t->cp, job, &j);
    if (!t->rc) t->rc = cp_canvas_load(&t->cp, j.grid, &cv);
    if (!t->rc) t->rc = cp_stage(&t->cp, &j, &sh, &cv, &t->fit, t->win, t->page, &t->rot);
    cp_sheet_close(&sh);
}

static int cpt_piece(const Pv *fit, const char *key, long long samples, double carried)
{
    const Pv *q = pv_get(pv_get(fit, "pieces"), key);
    return !q || pv_num(pv_get(q, "samples")) != (double)samples || pv_num(pv_get(q, "carried")) != carried;
}

static int cpt_stage(const char *dir)
{
    char job[1400], p[1400];
    int fails = 0;
    CptRun t;
    /* the plain placement: every sample matched at dx 10, dy 4, grown to the material and moved below piece 9 */
    if (cpt_scene(dir, 0) || cpt_job(dir, "job.json", 0, NULL, 0)) return 1;
    snprintf(job, sizeof job, "%s/job.json", dir);
    cpt_run(&t, job);
    if (t.rc || !t.fit) {
        fprintf(stderr, "  FAIL plain placement: %s%s\n", t.cp.error, t.cp.refusal ? t.cp.refusal : "");
        fails++;
    } else {
        const Pv *f = t.fit, *o = pv_get(f, "orient"), *rel = pv_get(f, "relation");
        int bad = pv_num(pv_get(f, "samples")) != 12 || pv_num(pv_get(f, "matched")) != 12 || pv_num(pv_get(f, "share")) != 1.0 ||
                  pv_num(pv_get(f, "dx")) != 10 || pv_num(pv_get(f, "dy")) != 4 || pv_num(pv_get(f, "side")) != 1.0 ||
                  pv_num(pv_get(f, "dist_vox_p50")) != 0.0 || !o || pv_num(o->items[0]) != 1.0 || pv_num(o->items[1]) != 1.0 ||
                  pv_num(pv_get(rel, "det")) != 1.0 || pv_num(pv_get(rel, "turn_deg")) != 0.0 ||
                  cpt_piece(f, "7", 6, 1.0) || cpt_piece(f, "9", 6, 1.0) || t.rot != NULL ||
                  pv_num(pv_get(f, "grown_up")) != 4 || pv_num(pv_get(f, "grown_down")) != 19 ||
                  t.win[0] != 0 || t.win[1] != 0 || t.win[2] != 149 || t.win[3] != 59 ||
                  t.page[0] != 0 || t.page[1] != 40 || t.page[2] != 149 || t.page[3] != 99 ||
                  pv_get(f, "flip")->kind != PV_NONE || pv_get(f, "rot180")->i != 0 || !pv_get(f, "window_plan");
        if (bad) {
            fprintf(stderr, "  FAIL plain placement: %s window [%lld %lld %lld %lld] page [%lld %lld %lld %lld]\n",
                    pv_text(t.cp.arena, f, 0), t.win[0], t.win[1], t.win[2], t.win[3], t.page[0], t.page[1], t.page[2], t.page[3]);
            fails++;
        }
    }
    Arena_dispose(&t.cp.arena);
    /* the mirrored close-up: pasted reflected left-right, its layers' side reversed, with the stage's log line */
    if (cpt_scene(dir, 1)) return fails + 1;
    cpt_run(&t, job);
    if (t.rc || !t.fit || !t.rot || strcmp(t.rot, "flip_lr") || pv_num(pv_get(t.fit, "side")) != -1.0 ||
        pv_num(pv_get(t.fit, "dx")) != 10 || !pv_get(t.fit, "flip") || pv_get(t.fit, "flip")->kind != PV_STR || t.cp.log->n != 1 ||
        strcmp(t.cp.log->items[0]->s, "cuTEST: the close-up's grid runs against the strip's (orientation [-1.0, 1.0]): "
                                      "reflected (flip_lr) -> [1.0, 1.0]")) {
        fprintf(stderr, "  FAIL mirrored placement: rc %d %s %s\n", t.rc, t.cp.error, t.fit ? pv_text(t.cp.arena, t.fit, 0) : "");
        fails++;
    }
    Arena_dispose(&t.cp.arena);
    /* the close-up without piece 7: offset and physical coverage both miss it; refused with the record written */
    if (cpt_scene(dir, 2)) return fails + 1;
    snprintf(p, sizeof p, "%s/coverage_failure.json", dir);
    remove(p);
    cpt_run(&t, job);
    const char *want = "the close-up does not carry piece(s) [7] that the box takes off the strip (share of their box papyrus "
                       "physically retained by the close-up: {7: 0.0}; at least 0.9 needed) -- nothing staged. The preview shows "
                       "the surviving surface; replacing the box would lose the missing material. Regenerate to use the current "
                       "surface input; the original remains available.";
    Arena_T ja = Arena_new();
    const JsonValue *cf = Json_parse_file(ja, p, NULL);
    if (t.rc != CP_REFUSED || !t.cp.refusal || strcmp(t.cp.refusal, want) || !cf ||
        strcmp(cp_string(cf, "kind") ? cp_string(cf, "kind") : "", "missing_source_material") ||
        Json_as_double(Json_object_get(Json_object_get(cf, "fit"), "share"), -1) != 0.5 ||
        Json_as_double(Json_array_get(Json_object_get(cf, "seed_box"), 2), -1) != 120.5) {
        fprintf(stderr, "  FAIL missing piece: rc %d [%s] %s\n", t.rc, t.cp.refusal ? t.cp.refusal : "", t.cp.error);
        fails++;
    }
    Arena_dispose(&ja);
    Arena_dispose(&t.cp.arena);
    /* whole lines: every sample matched physically on the whole canvas, through the PNG mask and the frozen TIFF */
    if (cpt_scene(dir, 0)) return fails + 1;
    snprintf(p, sizeof p, "%s/source_valid.tif", dir);
    TIFF *tf = TIFFOpen(p, "w");
    if (!tf) return fails + 1;
    uint8_t row[120];
    memset(row, 255, sizeof row);
    TIFFSetField(tf, TIFFTAG_IMAGEWIDTH, 120u);
    TIFFSetField(tf, TIFFTAG_IMAGELENGTH, 40u);
    TIFFSetField(tf, TIFFTAG_BITSPERSAMPLE, 8);
    TIFFSetField(tf, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(tf, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tf, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tf, TIFFTAG_ROWSPERSTRIP, 8u);
    TIFFSetField(tf, TIFFTAG_IMAGEDESCRIPTION, "{\"shape\": [40, 120], \"schema\": \"closeup-source-valid-window-v1\", "
                                               "\"rect\": [0, 0, 120, 40], \"line_shape\": [40, 120]}");
    int tb = 0;
    for (uint32_t y = 0; y < 40; y++) tb |= TIFFWriteScanline(tf, row, y, 0) < 0;
    TIFFClose(tf);
    if (tb) return fails + 1;
    /* the third pass turns piece 7's fragment 180 degrees: a whole line reads it through its turn (2026-10-28) */
    for (int frozen = 0; frozen < 3; frozen++) {
        if (cpt_job(dir, "job_whole.json", 1, frozen == 1 ? p : NULL, frozen == 2)) return fails + 1;
        snprintf(job, sizeof job, "%s/job_whole.json", dir);
        cpt_run(&t, job);
        if (t.rc || !t.fit || pv_num(pv_get(t.fit, "samples")) != 14 || pv_num(pv_get(t.fit, "matched")) != 14 ||
            pv_num(pv_get(t.fit, "share")) != 1.0 || pv_num(pv_get(t.fit, "side")) != 1.0 || cpt_piece(t.fit, "7", 8, 1.0) ||
            cpt_piece(t.fit, "9", 6, 1.0) || pv_get(t.fit, "whole_region")->i != 1 || t.win[2] != 149 || t.win[3] != 59 ||
            t.page[0] != 0 || t.page[1] != 0 || t.page[2] != 149 || t.page[3] != 59 || pv_num(pv_get(t.fit, "grown_down")) != 19) {
            fprintf(stderr, "  FAIL whole line (%s): rc %d %s %s\n", frozen == 1 ? "frozen mask" : frozen ? "turned piece" : "PNG mask", t.rc, t.cp.error,
                    t.fit ? pv_text(t.cp.arena, t.fit, 0) : "");
            fails++;
        }
        Arena_dispose(&t.cp.arena);
    }
    return fails;
}

/* the signal audit's numbers against numpy / closeup_splice on SPICYBOY (numpy 2.4, OpenBLAS 0.3.31; 2026-10-28):
 * inputs from one LCG in both languages, outputs as hex floats or Python reprs */
static unsigned cpt_lcg_state;

static double cpt_lcg(void)
{
    cpt_lcg_state = cpt_lcg_state * 1103515245u + 12345u;
    return (double)((cpt_lcg_state >> 8) % 10000u) / 37.0;
}

static void cpt_seq(double *x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = cpt_lcg(); }

static int cpt_hex(const char *what, double got, const char *want)
{
    double w = strtod(want, NULL);
    if (memcmp(&got, &w, sizeof got)) { fprintf(stderr, "  FAIL %s: %a, not %s\n", what, got, want); return 1; }
    return 0;
}

static int cpt_text(Arena_T a, const char *what, const Pv *v, const char *want)
{
    const char *got = pv_text(a, v, 0);
    if (strcmp(got, want)) { fprintf(stderr, "  FAIL %s:\n    %s\n  not\n    %s\n", what, got, want); return 1; }
    return 0;
}

static int cpt_audit_numbers(void)
{
    static const char *dots[5][2] = {{"0x1.cdbdc72715218p+15", "0x1.eecb9569479edp+15"}, {"0x1.2c3eb032dd080p+18", "0x1.ba6252b324d6ap+18"},
                                     {"0x1.cd72269d73c06p+18", "0x1.0de3638d8eadfp+19"}, {"0x1.7805bb8315e0ep+19", "0x1.206018dee6c16p+20"},
                                     {"0x1.8853549dd37e9p+19", "0x1.0544ffac39986p+20"}};
    static const char *ein[4] = {"0x1.0b6ad82b622c8p+16", "0x1.8d36771e1b4d4p+16", "0x1.261817002fdf2p+16", "0x1.8a56b4a3cf617p+15"};
    static const char *vars[3][3] = {{"0x1.138e1bab04dfap+13", "0x1.779c9e36e5bcfp+6", "0x1.5f9d28866cb9ep+6"},
                                     {"0x1.b12f5968d6d76p+12", "0x1.4d0270c5e9bb9p+6", "0x1.10ec356ba53fep+7"},
                                     {"0x1.6c249ae6897c3p+12", "0x1.31520c0131966p+6", "0x1.0c3a8fcd85027p+7"}};
    static const char *pcts[2][6] = {{"0x1.88692ae5b546ap+4", "0x1.f3759f2298375p+5", "0x1.f460dd67c8a61p+6", "0x1.5bd306eb3e453p+7",
                                      "0x1.ca4e2f0c743ccp+7", "0x1.ec9cc85f344e9p+7"},
                                     {"0x1.959f22983759fp+3", "0x1.feb3e45306eb4p+5", "0x1.0200000000000p+7", "0x1.86eb3e45306ebp+7",
                                      "0x1.007c8a60dd67dp+8", "0x1.0b306eb3e4530p+8"}};
    static const char *interp[9] = {"0x1.1b06eb3e45307p+5", "0x1.1b06eb3e45307p+5", "0x1.212983759f22ap+6", "0x1.b8f914c1bacf9p+7",
                                    "0x1.920e0f2a90b30p+3", "0x1.8c6eb3e45306fp+5", "0x1.5a6eb3e45306ep+6", "0x1.e8dd67c8a60ddp+5",
                                    "0x1.e8dd67c8a60ddp+5"};
    static const char *stretch[20] = {
        "0x1.9e1267e61f36cp+0", "0x1.7e452cf1ae072p+0", "0x1.aa0055980429dp+0", "0x1.c7f492ae53612p+0", "0x1.69dbed577d7ecp+0",
        "0x1.45195befbcc3bp+0", "0x1.a13309147d9d0p+0", "0x1.7d81d7f011afdp+0", "0x1.726b1b20d9907p-1", "0x1.6023257da2a2ep+0",
        "0x1.16a8ef0cbf809p+0", "0x1.635dfe0b3a9afp-1", "0x1.274ea7d55cfdfp-1", "0x1.968e12a7ed15cp-3", "0x1.3152f04a1cb8bp-2",
        "0x1.7bbfc3bcb15b3p-1", "0x1.ee7adec9da7a4p-1", "0x1.05f2e1e8ce87cp-1", "0x1.c256798f52163p-2", "0x1.91fe7674e50e3p-2"};
    static const size_t ndot[5] = {5, 16, 21, 37, 50}, nvar[3] = {7, 129, 1000}, npct[2] = {10, 1001};
    static const double qs[6] = {5, 25, 50, 75, 95, 99};
    static const double xq[9] = {-0.5, 0.0, 0.25, 3.0, 7.999, 12.5, 19.75, 20.0, 20.5};
    Arena_T a = Arena_new();
    double *x = ARENA_ALLOC(a, 1200 * sizeof *x), *y = ARENA_ALLOC(a, 1200 * sizeof *y), *z = ARENA_ALLOC(a, 1200 * sizeof *z);
    int f = 0;
    cpt_lcg_state = 12345u;
    {   /* Inclusive bounds and the immediately adjacent, truly outside doubles. */
        const double ts[2] = {CLOSEUP_AUDIT_SCALE_TOL, CLOSEUP_AUDIT_CONTRAST_TOL};
        for (int k = 0; k < 2; k++) {
            double lo = 1.0 - ts[k], hi = 1.0 + ts[k];
            if (cp_audit_ratio_outside(lo, ts[k]) || cp_audit_ratio_outside(hi, ts[k]) ||
                cp_audit_ratio_outside(1.0, ts[k]) || !cp_audit_ratio_outside(nextafter(lo, -INFINITY), ts[k]) ||
                !cp_audit_ratio_outside(nextafter(hi, INFINITY), ts[k])) {
                fprintf(stderr, "  FAIL inclusive audit tolerance %.17g\n", ts[k]); f++;
            }
        }
        if (cp_audit_ratio_outside(0.97, 0.03) || cp_audit_ratio_outside(1.03, 0.03)) f++;
    }
    {   /* Offsets between the old 0.1-layer samples must not bias a true scale across the 3% bound. */
        const double scales[6] = {0.969, 0.97, 0.971, 1.029, 1.03, 1.031};
        const double offsets[2] = {-0.073, 0.083};
        for (int k = 0; k < 21; k++) x[k] = exp(-pow(((double)k - 9.0) / 3.0, 2.0)) + 0.2 * sin((double)k);
        for (int si = 0; si < 6; si++)
            for (int ti = 0; ti < 2; ti++) {
                for (int k = 0; k < 21; k++) y[k] = np_interp_k(10.0 + (double)(k - 10) * scales[si] + offsets[ti], x, 21);
                Pv *fit = cp_depth_scale(a, x, y, 21);
                double got = pv_num(pv_get(fit, "scale"));
                if (fabs(got - scales[si]) > 2e-6 ||
                    cp_audit_ratio_outside(got, CLOSEUP_AUDIT_SCALE_TOL) !=
                    cp_audit_ratio_outside(scales[si], CLOSEUP_AUDIT_SCALE_TOL)) {
                    fprintf(stderr, "  FAIL depth refinement scale %.6f offset %.5f: %.6f\n", scales[si], offsets[ti], got);
                    f++;
                }
            }
    }
    for (int k = 0; k < 5; k++) {
        cpt_seq(x, ndot[k]);
        cpt_seq(y, ndot[k]);
        f += cpt_hex("np.dot", np_dot(x, y, ndot[k]), dots[k][0]) + cpt_hex("np.dot (self)", np_dot(x, x, ndot[k]), dots[k][1]);
    }
    cpt_seq(x, 12);
    cpt_seq(y, 12);
    for (int k = 0; k < 4; k++) f += cpt_hex("einsum", cp_ein3(x + 3 * k, y + 3 * k), ein[k]);
    for (int k = 0; k < 3; k++) {
        cpt_seq(x, nvar[k]);
        f += cpt_hex("var", np_var(x, nvar[k]), vars[k][0]) + cpt_hex("std", np_std(x, nvar[k]), vars[k][1]) +
             cpt_hex("mean", np_mean(x, nvar[k]), vars[k][2]);
    }
    for (int k = 0; k < 2; k++) {
        cpt_seq(x, npct[k]);
        qsort(x, npct[k], sizeof *x, cp_cmp_double);
        for (int q = 0; q < 6; q++) f += cpt_hex("percentile", np_percentile_sorted(x, npct[k], qs[q]), pcts[k][q]);
    }
    cpt_seq(x, 21);
    for (int q = 0; q < 9; q++) f += cpt_hex("interp", np_interp_k(xq[q], x, 21), interp[q]);
    size_t ns = np_arange(0.70, 1.4001, 0.01, y, 128), nt = np_arange(-3.0, 3.0001, 0.1, z, 128);
    if (ns != 71 || nt != 61) { fprintf(stderr, "  FAIL arange lengths %zu %zu\n", ns, nt); f++; }
    f += cpt_hex("arange", y[37], "0x1.11eb851eb8520p+0") + cpt_hex("arange", y[70], "0x1.6666666666669p+0") +
         cpt_hex("arange", z[13], "-0x1.b33333333332ep+0") + cpt_hex("arange", z[60], "0x1.800000000000cp+1");
    /* depth_scale: mb = interp(ma at 10 + (k - 10) 0.93 + 0.4) 1.1 + 3 + noise */
    cpt_seq(x, 21);
    cpt_seq(z, 21);
    for (int k = 0; k < 21; k++) y[k] = (np_interp_k((10.0 + (double)(k - 10) * 0.93) + 0.4, x, 21) * 1.1 + 3.0) + z[k] * 0.01;
    f += cpt_text(a, "depth_scale", cp_depth_scale(a, x, y, 21),
                  "{'scale': 0.93006, 'offset_layers': 0.40097, 'gain': 1.0974, 'rms': 0.0115, 'strip_profile': [181.3, 49.11, 76.86, "
                  "117.38, 134.54, 193.7, 93.24, 240.41, 6.14, 31.14, 149.86, 97.95, 33.35, 72.03, 223.24, 267.24, 148.68, 252.27, "
                  "116.97, 140.57, 141.76], 'closeup_profile': [62.37, 89.8, 132.46, 150.55, 205.22, 133.57, 216.7, 111.99, 26.39, "
                  "101.01, 146.7, 88.03, 52.98, 114.75, 254.43, 292.24, 169.19, 272.65, 157.36, 154.23, 158.64]}");
    /* spread_match (its corr is np.corrcoef's: OpenBLAS dsyrk order, equal here to the rounding) */
    cpt_seq(x, 300);
    cpt_seq(y, 300);
    cpt_seq(z, 300);
    for (int k = 0; k < 300; k++) y[k] = y[k] * 0.5 + z[k] * 0.5;
    f += cpt_text(a, "spread_match", cp_spread_match(a, x, y, 300),
                  "{'n': 300, 'contrast_std': 0.6976, 'contrast_iqr': 0.5801, 'offset_median': 7.78, 'corr': -0.0477, "
                  "'strip_p5_50_95': [17.823, 125.2027, 250.7081], 'closeup_p5_50_95': [47.623, 132.9865, 224.2655]}");
    /* stretches */
    cpt_seq(x, 30);
    cpt_seq(y, 30);
    for (int k = 0; k < 30; k++) { x[k] = (x[k] - 135.0) / 120.0; y[k] = (y[k] - 135.0) / 120.0; }
    for (int k = 0; k < 10; k++) {
        double s1, s2;
        cp_stretch(x + 3 * k, y + 3 * k, &s1, &s2);
        f += cpt_hex("stretch s1", s1, stretch[k]) + cpt_hex("stretch s2", s2, stretch[10 + k]);
    }
    /* the distortion reports, absolute and paired */
    long long *rr = ARENA_ALLOC(a, 400 * sizeof *rr), *cc = ARENA_ALLOC(a, 400 * sizeof *cc);
    for (int k = 0; k < 400; k++) rr[k] = ((long long)cpt_lcg() * 7) % 300;
    for (int k = 0; k < 400; k++) cc[k] = ((long long)cpt_lcg() * 5) % 600;
    cpt_seq(x, 400);
    cpt_seq(y, 400);
    for (int k = 0; k < 400; k++) { x[k] = 0.9 + x[k] / 1350.0; y[k] = 0.85 + y[k] / 1600.0; }
    double *ra = ARENA_ALLOC(a, 400 * sizeof *ra), *rb = ARENA_ALLOC(a, 400 * sizeof *rb);
    cpt_seq(ra, 400);
    cpt_seq(rb, 400);
    for (int k = 0; k < 400; k++) { ra[k] = 0.95 + ra[k] / 2000.0; rb[k] = 0.9 + rb[k] / 2000.0; }
    CpDist d, p;
    memset(&d, 0, sizeof d);
    memset(&p, 0, sizeof p);
    p.paired = 1;
    for (int k = 0; k < 400; k++)
        f += (cp_dist_add(&d, x[k], y[k], rr[k], cc[k], 0, 0) != 0) + (cp_dist_add(&p, x[k], y[k], rr[k], cc[k], ra[k], rb[k]) != 0);
    f += cpt_text(a, "Distortion.report", cp_dist_report(a, &d),
                  "{'samples': 400, 'bad': 147, 'invalid': 0, 'bad_share': 0.3675, 'measured': True, 'failed': True, "
                  "'failing_tiles': 2, 'worst_tiles': [{'row': 0, 'col': 256, 'samples': 132, 'bad': 54, 'share': 0.4090909090909091}, "
                  "{'row': 0, 'col': 0, 'samples': 176, 'bad': 53, 'share': 0.30113636363636365}], 'paired': False, 'limit': 1.1, "
                  "'relative_tolerance': 0.03, 'max_bad_share': 0.05, 'tile_px': 256, 'min_samples': 64}");
    f += cpt_text(a, "Distortion.report (paired)", cp_dist_report(a, &p),
                  "{'samples': 400, 'bad': 138, 'invalid': 0, 'bad_share': 0.345, 'measured': True, 'failed': True, "
                  "'failing_tiles': 2, 'worst_tiles': [{'row': 0, 'col': 256, 'samples': 132, 'bad': 49, 'share': 0.3712121212121212}, "
                  "{'row': 0, 'col': 0, 'samples': 176, 'bad': 51, 'share': 0.2897727272727273}], 'paired': True, 'limit': 1.1, "
                  "'relative_tolerance': 0.03, 'max_bad_share': 0.05, 'tile_px': 256, 'min_samples': 64}");
    free(d.tiles);
    free(p.tiles);
    /* numpy's mask over hx[:ny - G] and vy[:ny - G]: a box 3 samples across is refused, 1, 2 and 4+ are not */
    long long G = CLOSEUP_AUDIT_GAP;
    for (long long n = 1; n <= 6; n++) {
        int agree = np_head_len(n, n - G) == np_head_len(n > G ? n - G : 0, n - G);
        if (agree != (n != 3)) { fprintf(stderr, "  FAIL the mask shapes at %lld samples\n", n); f++; }
    }
    Arena_dispose(&a);
    return f;
}

/* cp_strip_restored (2026-11-04): restored = a depth-normalized block's cell outside its export's inward sheet mask;
 * appended 'cu:' windows, unnormalized blocks, cells off a block and columns past the last block are served as
 * rendered (0); a missing export mask is unknown (-1). */
static int cpt_strip_restored(const char *dir)
{
    char p[1400], m0[1400], l0[1400], l1[1400], l3[1400], rp[1400];
    int f = 0;
    uint8_t mask[4 * 10];
    memset(mask, 255, sizeof mask);
    mask[1 * 10 + 2] = 0;
    mask[3 * 10 + 9] = 0;
    snprintf(p, sizeof p, "%s/restored", dir);
    ves_mkdir(p);
    snprintf(m0, sizeof m0, "%s/restored/mask0.tif", dir);
    if (TiffIO_save(m0, mask, 1, 4, 10) != 0) return 1;
    snprintf(l0, sizeof l0, "%s/restored/led0.json", dir);
    snprintf(l1, sizeof l1, "%s/restored/led1.json", dir);
    snprintf(l3, sizeof l3, "%s/restored/led3.json", dir);
    snprintf(rp, sizeof rp, "%s/restored/report.json", dir);
    const char *led[3] = {l0, l1, l3}, *msk[3] = {"mask0.tif", "mask0.tif", "missing_mask.tif"};
    for (int k = 0; k < 3; k++) {
        FILE *fp = fopen(led[k], "wb");
        if (!fp) return 1;
        int bad = fprintf(fp, "{\"sheet_mask\": \"%s/restored/%s\", \"sheet_grid\": {\"shape_hw\": [4, 10]}}", dir, msk[k]) < 0;
        if (fclose(fp) || bad) return 1;
    }
    FILE *fp = fopen(rp, "wb");
    if (!fp) return 1;
    int bad = fprintf(fp, "{\"blocks\": [{\"k\": 0, \"col0\": 0, \"col1\": 10, \"ledger\": \"%s\", \"depth_normalization\": true}, "
                          "{\"k\": \"cu:x\", \"col0\": 20, \"col1\": 30, \"ledger\": \"%s\", \"depth_normalization\": true}, "
                          "{\"k\": 1, \"col0\": 10, \"col1\": 20, \"ledger\": \"%s\", \"depth_normalization\": false}, "
                          "{\"k\": 3, \"col0\": 30, \"col1\": 40, \"ledger\": \"%s\", \"depth_normalization\": true}]}",
                      l0, l0, l1, l3) < 0;
    if (fclose(fp) || bad) return 1;
    const long long v[9] = {1, 0, 3, 5, 1, 1, 1, 1, 2}, u[9] = {2, 2, 9, 2, 12, 25, 33, 45, -1};
    const signed char want[9] = {1, 0, 1, 0, 0, 0, -1, 0, 0};
    signed char got[9];
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    cp.log = pv_list(cp.arena);
    if (cp_strip_restored(&cp, rp, 9, v, u, got) != CP_OK) { fprintf(stderr, "  FAIL strip_restored: %s\n", cp.error); f++; }
    else
        for (int q = 0; q < 9; q++)
            if (got[q] != want[q]) { fprintf(stderr, "  FAIL strip_restored pair %d: %d, want %d\n", q, got[q], want[q]); f++; }
    Arena_dispose(&cp.arena);
    return f;
}

int CloseupPlace_selftest(void)
{
    char dir[1024];
    int fails = cpt_numbers();
    fails += cpt_audit_numbers();
    fails += cpt_search() + cpt_frames() + cpt_turns();
    if (ves_selftest_dir(dir, sizeof dir, "closeup_place")) return 1;
    fails += cpt_stage(dir);
    fails += cpt_strip_restored(dir);
    fails += cp_basefit_selftest(dir);
    fails += cp_ftfit_selftest(dir);
    fails += cp_labels_selftest(dir);
    fails += cp_records_selftest(dir);
    fails += cp_keep_prev_selftest(dir);
    fails += cp_chain_selftest(dir);
    fprintf(stderr, "[selftest] closeup place: Python numbers, exact search, frames, turns, plain / mirrored / missing-piece "
                    "/ whole-line stages: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    if (!fails) ves_selftest_clean(dir);
    return fails != 0;
}
