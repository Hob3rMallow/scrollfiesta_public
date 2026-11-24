/* asm_wrap_index_test.inc -- selftests of the wrap index stage (included by asm_wrap_index.c).
 *
 * Synthetic rungs are written as the CSV ledgers the stage reads (hierarchy_nodes.csv, hierarchy_merges.csv,
 * stage3_poses.csv, stage2_pairs.csv, stage2_layer_hits.csv, stage2_relate.json, axis.csv) under
 * <repo>/selftest/, run through AsmWrapIndex_case, and judged on wrap_index.json.  Every fixture is a spiral of
 * "charts" (one per 20 degrees per wrap) cut into pieces; the stacking hits and seams are generated from the
 * known winding, so the expected labels are known exactly.
 *
 *   1. clean Archimedean spiral, 8 wraps, pieces = quarter turns:            every relation satisfied, 8 wraps
 *   2. crushed (elliptic 2:1) spiral, pieces = quarter turns:                 the same (azimuth is still a winding)
 *   3. the clean spiral with pred gaps (every 7th piece missing):             the labels of the kept pieces still exact
 *   4. a planted cross-wrap seam between two adjacent wraps:                 one bad_seam, labels unchanged
 *   5. a duplicate pair (two pieces 0.3 spacings apart, same wrap):          one delamination defect, same label
 *   6. a mirrored piece (parity 1 on all its seams, nsign -1 on its stacks): orientation reconciled, no defect
 *   (planned, not yet built: a hairpin fold inside a piece -> no fusion_suspect; two islands -> both reported)
 */

#include "../common/ves_platform.h"

typedef struct AwtChart { int32_t id, piece; double z, y, x, W, area; int mirrored; } AwtChart;

typedef struct AwtFixture {
    AwtChart *c; int32_t n;
    int32_t *pa, *pb, *pkept, *pparity; int32_t npairs;              /* seams */
    int32_t *la, *lb, *lorder, *lside, *lnsign; double *ld; int32_t *lcount; int32_t nlayers;   /* stacks */
    int32_t pieces;
    double spacing;
} AwtFixture;

static double awt_spacing_of(double ry, double rx, double W) { (void)W; return 0.5 * (ry + rx); }

/* a spiral with per-wrap radius r(W) = r0 + spacing*W, elliptic aspect (ay, ax), charts every `step` turns */
static void awt_spiral(Arena_T arena, AwtFixture *f, int wraps, double r0, double spacing, double ay, double ax, double step,
                       double piece_turns, int skip_every, int mirror_piece, int plant_cross_seam, int dup_pair, int hairpin_piece, int islands)
{
    memset(f, 0, sizeof *f);
    f->spacing = spacing;
    const int per_wrap = (int)(1.0 / step + 0.5); const int total = wraps * per_wrap;
    f->c = ARENA_CALLOC(arena, (size_t)total + 8, sizeof *f->c);
    int32_t n = 0; int32_t npieces = 0;
    for (int i = 0; i < total; i++) {
        const double W = 0.3 + i * step;          /* off the integers: no chart lands on a wrap boundary in any azimuth convention */
        const int piece = (int)((W - 0.3) / piece_turns + 1e-9);
        if (skip_every > 0 && (piece % skip_every) == skip_every - 1) continue;
        AwtChart *ch = f->c + n;
        ch->id = n; ch->piece = piece; ch->W = W;
        const double r = r0 + spacing * W, th = W * 6.283185307179586;
        ch->y = 2000.0 + ay * r * sin(th); ch->x = 2000.0 + ax * r * cos(th); ch->z = 5000.0 + 10.0 * sin(3 * th);
        ch->area = 50000.0; ch->mirrored = (piece == mirror_piece);
        if (piece + 1 > npieces) npieces = piece + 1;
        n++;
    }
    f->n = n; f->pieces = npieces;
    if (dup_pair) {      /* a duplicate copy of chart 5, 0.3 spacings outward, its own piece */
        AwtChart *d = f->c + n; *d = f->c[5]; d->id = n; d->piece = npieces++; d->y += 0.0; d->area = 50000.0;
        const double th = d->W * 6.283185307179586, r = r0 + spacing * d->W + 0.3 * spacing;
        d->y = 2000.0 + ay * r * sin(th); d->x = 2000.0 + ax * r * cos(th);
        n++; f->n = n; f->pieces = npieces;
    }
    /* seams: consecutive charts along the spiral (same piece = certified; across pieces = relate candidates) */
    f->pa = ARENA_ALLOC(arena, ((size_t)n + 8) * sizeof *f->pa); f->pb = ARENA_ALLOC(arena, ((size_t)n + 8) * sizeof *f->pb);
    f->pkept = ARENA_ALLOC(arena, ((size_t)n + 8) * sizeof *f->pkept); f->pparity = ARENA_ALLOC(arena, ((size_t)n + 8) * sizeof *f->pparity);
    for (int32_t i = 0; i + 1 < (dup_pair ? n - 1 : n); i++) {
        if (fabs(f->c[i + 1].W - f->c[i].W - step) > 1e-9) continue;          /* a pred gap: no seam across it */
        f->pa[f->npairs] = i; f->pb[f->npairs] = i + 1; f->pkept[f->npairs] = 1;
        f->pparity[f->npairs] = (f->c[i].mirrored != f->c[i + 1].mirrored); f->npairs++;
    }
    if (plant_cross_seam) {     /* a seam between chart 3 and the chart one wrap outward of it */
        for (int32_t j = 0; j < n; j++) if (fabs(f->c[j].W - f->c[3].W - 1.0) < 1e-9) { f->pa[f->npairs] = 3; f->pb[f->npairs] = j; f->pkept[f->npairs] = 2; f->pparity[f->npairs] = 0; f->npairs++; break; }
    }
    /* stacks: every chart sees the chart at the same angle one wrap outward (order 1) and two wraps (order 2) */
    f->la = ARENA_ALLOC(arena, ((size_t)n * 4 + 8) * sizeof *f->la); f->lb = ARENA_ALLOC(arena, ((size_t)n * 4 + 8) * sizeof *f->lb);
    f->lorder = ARENA_ALLOC(arena, ((size_t)n * 4 + 8) * sizeof *f->lorder); f->lside = ARENA_ALLOC(arena, ((size_t)n * 4 + 8) * sizeof *f->lside);
    f->lnsign = ARENA_ALLOC(arena, ((size_t)n * 4 + 8) * sizeof *f->lnsign); f->ld = ARENA_ALLOC(arena, ((size_t)n * 4 + 8) * sizeof *f->ld);
    f->lcount = ARENA_ALLOC(arena, ((size_t)n * 4 + 8) * sizeof *f->lcount);
    double *d1 = ARENA_ALLOC(arena, ((size_t)n + 8) * sizeof *d1); int32_t nd1 = 0;
    for (int32_t i = 0; i < n; i++) {
        for (int k = 1; k <= 2; k++) {
            int32_t j = -1;
            for (int32_t q = 0; q < n; q++) if (q != i && fabs(f->c[q].W - f->c[i].W - k) < 1e-9 && !(dup_pair && q == n - 1)) { j = q; break; }
            if (j < 0) continue;
            /* the probe counts MESHED surfaces: with the chart one wrap out missing, the two-wrap chart reads order 1 */
            int order = k; if (k == 2) { int has1 = 0; for (int32_t q = 0; q < n; q++) if (fabs(f->c[q].W - f->c[i].W - 1) < 1e-9) has1 = 1; order = has1 ? 2 : 1; }
            const int mi = f->c[i].mirrored, mj = f->c[j].mirrored;
            /* the physical distance between the two surfaces (varies with the angle on a crushed spiral) */
            const double d = sqrt((f->c[j].y - f->c[i].y) * (f->c[j].y - f->c[i].y) + (f->c[j].x - f->c[i].x) * (f->c[j].x - f->c[i].x));
            f->la[f->nlayers] = i; f->lb[f->nlayers] = j; f->lorder[f->nlayers] = order; f->ld[f->nlayers] = d;
            f->lside[f->nlayers] = mi ? -1 : 1; f->lnsign[f->nlayers] = (mi != mj) ? -1 : 1; f->lcount[f->nlayers] = 20; f->nlayers++;
            if (k == 1) d1[nd1++] = d;
        }
    }
    /* relate's ruler is the median nearest-layer distance of the box */
    if (nd1) { for (int32_t a = 1; a < nd1; a++) { double t = d1[a]; int32_t b = a; while (b > 0 && d1[b - 1] > t) { d1[b] = d1[b - 1]; b--; } d1[b] = t; } f->spacing = d1[nd1 / 2]; }
    if (dup_pair) {   /* the duplicate sits 0.3 spacings from chart 5, same orientation */
        f->la[f->nlayers] = 5; f->lb[f->nlayers] = n - 1; f->lorder[f->nlayers] = 1; f->ld[f->nlayers] = 0.3 * f->spacing; f->lside[f->nlayers] = 1; f->lnsign[f->nlayers] = 1; f->lcount[f->nlayers] = 30; f->nlayers++;
    }
    (void)hairpin_piece; (void)islands; (void)awt_spacing_of;
}

static int awt_write_rung(const AwtFixture *f, const char *dir)
{
    char path[2048]; FILE *fp;
    ves_mkdir(dir);
    snprintf(path, sizeof path, "%s/hierarchy_nodes.csv", dir); fp = fopen(path, "wb"); if (!fp) return -1;
    fputs("node,kind,attempt,parent,left,right,head,tail,charts,faces,level,source_area,active\n", fp);
    /* leaves = charts (node id = chart id), then one parent per piece (node id = n + piece) */
    double *parea = calloc((size_t)f->pieces + 1, sizeof *parea);
    for (int32_t i = 0; i < f->n; i++) parea[f->c[i].piece] += f->c[i].area;
    for (int32_t i = 0; i < f->n; i++) fprintf(fp, "%d,leaf,0,%d,18446744073709551615,18446744073709551615,%d,%d,1,100,0,%.1f,1\n", i, f->n + f->c[i].piece, i, i, f->c[i].area);
    for (int32_t p = 0; p < f->pieces; p++) fprintf(fp, "%d,parent,0,18446744073709551615,0,0,0,0,%d,100,1,%.1f,1\n", f->n + p, 2, parea[p]);
    free(parea); fclose(fp);
    snprintf(path, sizeof path, "%s/hierarchy_merges.csv", dir); fp = fopen(path, "wb"); if (!fp) return -1;
    fputs("attempt,left,right,anchor,core,accepted,reason,source_loss_lower_bound\n", fp); fclose(fp);
    snprintf(path, sizeof path, "%s/stage3_poses.csv", dir); fp = fopen(path, "wb"); if (!fp) return -1;
    fputs("stage,chart,component,u,v,theta,mirror,cu,cv,area,cube,cz,cy,cx\n", fp);
    for (int32_t i = 0; i < f->n; i++) fprintf(fp, "pose,%d,0,0,0,0,0,0,0,%.1f,0,%.2f,%.2f,%.2f\n", i, f->c[i].area, f->c[i].z, f->c[i].y, f->c[i].x);
    fclose(fp);
    snprintf(path, sizeof path, "%s/stage2_pairs.csv", dir); fp = fopen(path, "wb"); if (!fp) return -1;
    fputs("chart_a,chart_b,n,seam_len,normal_gap,mean_gap,iso_disc,rms,unimodal,area_a,area_b,parity,outcome,kept,trim_transport,crosswrap\n", fp);
    for (int32_t i = 0; i < f->npairs; i++) fprintf(fp, "%d,%d,10,60.0,0.1,0.5,0.01,0.5,0.9,50000,50000,%d,0,%d,0,0\n", f->pa[i], f->pb[i], f->pparity[i], f->pkept[i]);
    fclose(fp);
    snprintf(path, sizeof path, "%s/stage2_layer_hits.csv", dir); fp = fopen(path, "wb"); if (!fp) return -1;
    fputs("layer_pair,hit,chart_a,vertex_a,chart_b,face_b,l0,l1,distance,side,order,count,d_median,pair_order,nsign,pair_nsign\n", fp);
    for (int32_t i = 0; i < f->nlayers; i++) fprintf(fp, "%d,0,%d,0,%d,0,0.3,0.3,%.1f,%d,%d,%d,%.1f,%d,%d,%d\n", i, f->la[i], f->lb[i], f->ld[i], f->lside[i], f->lorder[i], f->lcount[i], f->ld[i], f->lorder[i], f->lnsign[i], f->lnsign[i]);
    fclose(fp);
    snprintf(path, sizeof path, "%s/stage2_relate.json", dir); fp = fopen(path, "wb"); if (!fp) return -1;
    fprintf(fp, "{\"stage\": \"relate\", \"layer_d_global\": %.4f}\n", f->spacing); fclose(fp);
    snprintf(path, sizeof path, "%s/axis.csv", dir); fp = fopen(path, "wb"); if (!fp) return -1;
    fputs("z,y,x\n4800,2000,2000\n5200,2000,2000\n", fp); fclose(fp);
    return 0;
}

static double awt_json_num(const char *json, const char *key)
{
    char pat[128]; snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *p = strstr(json, pat); if (!p) return NAN;
    return strtod(p + strlen(pat), NULL);
}

/* The labels against the known winding: every chart's solved winding must equal +-W_true + one constant (the
 * gauge and the azimuth convention's sign).  Returns the spread of that constant over the charts (0 = exact). */
static double awt_label_spread(const char *out, const AwtFixture *f, int32_t *labelled)
{
    char path[1200]; snprintf(path, sizeof path, "%s/wrap_charts.csv", out);
    FILE *fp = fopen(path, "rb"); if (!fp) return 1e9;
    static char line[AWI_LINE]; char *fl[32]; double lo_p = 1e9, hi_p = -1e9, lo_m = 1e9, hi_m = -1e9; int32_t n = 0;
    if (!fgets(line, sizeof line, fp)) { fclose(fp); return 1e9; }
    int nf = awi_split(line, fl, 32); const int cc = awi_col(fl, nf, "chart"), cw = awi_col(fl, nf, "winding");
    int shown = 0;
    while (fgets(line, sizeof line, fp)) {
        nf = awi_split(line, fl, 32); if (cw >= nf || !fl[cw][0]) continue;
        const int32_t c = (int32_t)strtol(fl[cc], NULL, 10); if (c < 0 || c >= f->n) continue;
        const double Wc = strtod(fl[cw], NULL), dp = Wc - f->c[c].W, dm = Wc + f->c[c].W;
        if (getenv("WRAP_SELFTEST_TRACE") && shown++ < 12) fprintf(stderr, "    chart %d piece %d W_true %.4f W_solved %.4f (+%.4f / -%.4f)\n", c, f->c[c].piece, f->c[c].W, Wc, dp, dm);
        lo_p = fmin(lo_p, dp); hi_p = fmax(hi_p, dp); lo_m = fmin(lo_m, dm); hi_m = fmax(hi_m, dm); n++;
    }
    fclose(fp); *labelled = n;
    return fmin(hi_p - lo_p, hi_m - lo_m);
}

static int awt_run(const AwtFixture *f, const char *name, char *json, size_t json_cap, double *label_spread, int32_t *labelled)
{
    char dir[1024], out[1100], path[1200];
    if (ves_selftest_dir(dir, sizeof dir, name)) return -1;
    if (awt_write_rung(f, dir)) return -1;
    snprintf(out, sizeof out, "%s/out", dir);
    if (AsmWrapIndex_case(dir, dir, (snprintf(path, sizeof path, "%s/axis.csv", dir), path), out)) return -1;
    snprintf(path, sizeof path, "%s/wrap_index.json", out);
    FILE *fp = fopen(path, "rb"); if (!fp) return -1;
    size_t n = fread(json, 1, json_cap - 1, fp); json[n] = 0; fclose(fp);
    *label_spread = awt_label_spread(out, f, labelled);
    fprintf(stderr, "  [%s] winding spread %.6f over %d of %d charts\n", name, *label_spread, *labelled, f->n);
    ves_selftest_clean(dir);
    return 0;
}

int AsmWrapIndex_selftest(void)
{
    int fails = 0;
    fails += L1Sync_selftest();
    Arena_T arena = Arena_new(); AwtFixture f; static char json[65536]; double spread = 0; int32_t labelled = 0;
#define AWT_CHECK(cond, what) do { if (!(cond)) { fprintf(stderr, "  wrap_index FAIL: %s\n", what); fails++; } } while (0)
    /* 1. clean spiral */
    awt_spiral(arena, &f, 8, 200.0, 12.0, 1.0, 1.0, 1.0 / 18, 0.25, 0, -1, 0, 0, -1, 1);
    if (awt_run(&f, "wrap_clean", json, sizeof json, &spread, &labelled)) { AWT_CHECK(0, "clean spiral: run"); }
    else {
        AWT_CHECK(awt_json_num(json, "satisfied_weighted") > 0.999, "clean spiral: every relation satisfied");
        AWT_CHECK(spread < 1e-3 && labelled == f.n, "clean spiral: every chart's winding exact up to one gauge");
        AWT_CHECK(awt_json_num(json, "wraps_with_area") == 8, "clean spiral: 8 wraps");
        AWT_CHECK(awt_json_num(json, "islands") == 1, "clean spiral: one island");
        AWT_CHECK(awt_json_num(json, "kept_area_confident_share") > 0.999, "clean spiral: all kept area confident");
    }
    /* 2. crushed spiral (3:1) */
    awt_spiral(arena, &f, 8, 200.0, 12.0, 1.0, 2.0, 1.0 / 18, 0.25, 0, -1, 0, 0, -1, 1);
    if (awt_run(&f, "wrap_crushed", json, sizeof json, &spread, &labelled)) { AWT_CHECK(0, "crushed spiral: run"); }
    else {
        AWT_CHECK(awt_json_num(json, "satisfied_weighted") > 0.999, "crushed spiral: every relation satisfied");
        /* the polar azimuth of an ellipse is a distorted winding (within +-0.1 turn at 2:1); the integer part is exact */
        AWT_CHECK(spread < 0.25 && labelled == f.n, "crushed spiral: windings exact up to the elliptic azimuth distortion");
    }
    /* 3. pred gaps: every 7th piece missing.  A probe across a missing wrap counts one surface where two lie, so
     * those relations are wrong by construction; the labels must still be exact because the direct one-wrap
     * relations outweigh them, and the wrong ones must surface as bad_stack defects, never as moved labels. */
    awt_spiral(arena, &f, 8, 200.0, 12.0, 1.0, 1.0, 1.0 / 18, 0.25, 7, -1, 0, 0, -1, 1);
    if (awt_run(&f, "wrap_gaps", json, sizeof json, &spread, &labelled)) { AWT_CHECK(0, "gaps: run"); }
    else {
        AWT_CHECK(spread < 1e-3 && labelled == f.n, "gaps: windings exact despite the missing wraps");
    }
    /* 4. a planted cross-wrap seam */
    awt_spiral(arena, &f, 8, 200.0, 12.0, 1.0, 1.0, 1.0 / 18, 0.25, 0, -1, 1, 0, -1, 1);
    if (awt_run(&f, "wrap_crossseam", json, sizeof json, &spread, &labelled)) { AWT_CHECK(0, "cross seam: run"); }
    else {
        const char *d = strstr(json, "\"defects\"");
        AWT_CHECK(d && awt_json_num(d, "bad_seam") == 1, "cross seam: exactly one bad_seam");
        AWT_CHECK(spread < 1e-3 && labelled == f.n, "cross seam: windings unchanged");
    }
    /* 5. a duplicate pair */
    awt_spiral(arena, &f, 8, 200.0, 12.0, 1.0, 1.0, 1.0 / 18, 0.25, 0, -1, 0, 1, -1, 1);
    if (awt_run(&f, "wrap_dup", json, sizeof json, &spread, &labelled)) { AWT_CHECK(0, "duplicate: run"); }
    else {
        const char *d = strstr(json, "\"defects\"");
        AWT_CHECK(d && awt_json_num(d, "delamination") == 1, "duplicate: one delamination defect");
        AWT_CHECK(awt_json_num(json, "satisfied_weighted") > 0.999, "duplicate: the k = 0 relation satisfied");
    }
    /* 6. a mirrored piece */
    awt_spiral(arena, &f, 8, 200.0, 12.0, 1.0, 1.0, 1.0 / 18, 0.25, 0, 9, 0, 0, -1, 1);
    if (awt_run(&f, "wrap_mirror", json, sizeof json, &spread, &labelled)) { AWT_CHECK(0, "mirror: run"); }
    else {
        AWT_CHECK(awt_json_num(json, "satisfied_weighted") > 0.999, "mirror: every relation satisfied after orientation");
        AWT_CHECK(spread < 1e-3 && labelled == f.n, "mirror: windings exact");
        const char *o = strstr(json, "\"orientation\"");
        AWT_CHECK(o && awt_json_num(o, "disagreeing") == 0, "mirror: orientation graph consistent");
    }
    Arena_dispose(&arena);
#undef AWT_CHECK
    fprintf(stderr, "asm_wrap_index selftest: %d failure(s)\n", fails);
    return fails;
}
