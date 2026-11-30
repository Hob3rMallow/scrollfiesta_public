/*
 * sheet_cut_test.inc -- SheetCut_selftest (included by sheet_cut.c).
 *
 * Scenes (synthetic stacks of layers 6 vox apart, band 3 vox thick, CT bright on the papyrus and dark between):
 *   1 the labelling: a speck of gap inside a thick band is its own piece, or band when under SHEET_CUT_TINY_A voxels;
 *   2 the max flow on a chain: the bottleneck's value and the source side;
 *   3 a tilted stack, the trusted sheet seeded at both ends of the box: the cut stays on that sheet across a small and a
 *     large hole of its band (CT bright there: the papyrus is present), and through a contact with the next sheet;
 *   4 the same with a hole where the papyrus itself is missing (dark): the cut may step onto a neighbour inside the hole,
 *     and the layer band then holds no voxel of that neighbour once the islands are dropped;
 *   5 concentric cylinders, half of one seeded: the cut closes the other half round the cylinder, not across it;
 *   6 the result is the same with one thread and with all, and with the first level alone the surface is still within
 *     a block of the sheet.
 */

typedef struct SctScene {
    SheetCutVolume v;
    uint8_t **keep;
} SctScene;

static void sct_free(SctScene *s)
{
    const size_t nc = sc_ncubes(&s->v);
    size_t c = 0;
    for (c = 0; c < nc; c++) {
        if (s->v.band) free(s->v.band[c]);
        if (s->v.ct) free(s->v.ct[c]);
        if (s->v.seed_source) free(s->v.seed_source[c]);
        if (s->v.seed_sink) free(s->v.seed_sink[c]);
        if (s->keep) free(s->keep[c]);
    }
    free(s->v.band); free(s->v.ct); free(s->v.seed_source); free(s->v.seed_sink); free(s->keep);
    memset(s, 0, sizeof *s);
}

static int sct_alloc(SctScene *s, long nz, long ny, long nx)
{
    size_t nc = 0, c = 0;
    memset(s, 0, sizeof *s);
    s->v.n[0] = nz; s->v.n[1] = ny; s->v.n[2] = nx;
    s->v.box[0] = 256; s->v.box[1] = 256 + nz * SC_N; s->v.box[2] = 0; s->v.box[3] = ny * SC_N; s->v.box[4] = 128; s->v.box[5] = 128 + nx * SC_N;
    nc = sc_ncubes(&s->v);
    s->v.band = (uint8_t **)calloc(nc, sizeof(uint8_t *)); s->v.ct = (uint8_t **)calloc(nc, sizeof(uint8_t *));
    s->v.seed_source = (uint8_t **)calloc(nc, sizeof(uint8_t *)); s->v.seed_sink = (uint8_t **)calloc(nc, sizeof(uint8_t *));
    s->keep = (uint8_t **)calloc(nc, sizeof(uint8_t *));
    if (!s->v.band || !s->v.ct || !s->v.seed_source || !s->v.seed_sink || !s->keep) return -1;
    for (c = 0; c < nc; c++) {
        s->v.band[c] = (uint8_t *)calloc(SC_N3 / 8, 1); s->v.ct[c] = (uint8_t *)malloc(SC_N3);
        s->v.seed_source[c] = (uint8_t *)calloc(SC_N3 / 8, 1); s->v.seed_sink[c] = (uint8_t *)calloc(SC_N3 / 8, 1);
        s->keep[c] = (uint8_t *)calloc(SC_N3 / 8, 1);
        if (!s->v.band[c] || !s->v.ct[c] || !s->v.seed_source[c] || !s->v.seed_sink[c] || !s->keep[c]) return -1;
        memset(s->v.ct[c], 40, SC_N3);
    }
    return 0;
}

/* local coordinates (0-based in the box) -> cube and voxel */
static void sct_at(const SheetCutVolume *v, long z, long y, long x, size_t *c, size_t *i)
{
    const long cz = z / SC_N, cy = y / SC_N, cx = x / SC_N;
    *c = (size_t)((cz * v->n[1] + cy) * v->n[2] + cx);
    *i = ((size_t)(z - cz * SC_N) * SC_N + (size_t)(y - cy * SC_N)) * SC_N + (size_t)(x - cx * SC_N);
}

/* the stack of scenes 3 and 4: sheets y_k = 22 + 6 k + 0.06 x (k = 0..11); sheet 6 dips onto sheet 5 round (z 40, x 190) */
#define SCT_K0 5
static double sct_sheet_y(int k, long z, long x)
{
    double y = 22.0 + 6.0 * (double)k + 0.06 * (double)x;
    if (k == SCT_K0 + 1) y -= 3.4 * exp(-((double)((z - 40) * (z - 40)) + (double)((x - 190) * (x - 190))) / (2.0 * 9.0 * 9.0));
    return y;
}

static int sct_stack(SctScene *s, int dark_hole)
{
    long z = 0, y = 0, x = 0;
    int k = 0;
    if (sct_alloc(s, 1, 1, 2) != 0) return -1;
    for (z = 0; z < SC_N; z++) for (x = 0; x < 2 * SC_N; x++) {
        const int small_hole = (z - 70) * (z - 70) + (x - 120) * (x - 120) <= 64;
        const int large_hole = z >= 16 && z < 44 && x >= 64 && x < 92;
        const int missing = dark_hole && (z - 92) * (z - 92) + (x - 200) * (x - 200) <= 14 * 14;
        const double y0 = sct_sheet_y(SCT_K0, z, x);
        for (y = 0; y < SC_N; y++) {
            size_t c = 0, i = 0;
            int band = 0, bright = 0;
            sct_at(&s->v, z, y, x, &c, &i);
            for (k = 0; k < 12; k++) {
                const double d = fabs((double)y - sct_sheet_y(k, z, x));
                if (k == SCT_K0 && missing) continue;
                if (d <= 2.2) bright = 1;
                if (d <= 1.2 && !(k == SCT_K0 && (small_hole || large_hole))) band = 1;
            }
            if (band) sc_set1(s->v.band[c], i);
            if (bright) s->v.ct[c][i] = 150;
            if (x <= 40 || x >= 232) {       /* the trusted sheet at both ends: a slab of seeds each way, and the keep set */
                const double t = (double)y - y0;
                if (t >= 2.0 && t <= 12.0) sc_set1(s->v.seed_source[c], i);
                if (t <= -2.0 && t >= -12.0) sc_set1(s->v.seed_sink[c], i);
                if (fabs(t) <= 1.2) sc_set1(s->keep[c], i);
            }
        }
    }
    return 0;
}

/* the cut's crossings of column (z, x): their count and the one nearest y0 (the midpoint between the two voxels) */
static int sct_column(const SheetCutVolume *v, uint8_t *const *side, long z, long x, double y0, double *ynear)
{
    long y = 0;
    int n = 0, prev = SheetCut_side(v, side, v->box[0] + z, v->box[2], v->box[4] + x);
    double best = 1e30;
    for (y = 1; y < v->n[1] * SC_N; y++) {
        const int s = SheetCut_side(v, side, v->box[0] + z, v->box[2] + y, v->box[4] + x);
        if (s != prev) { const double m = (double)y - 0.5; n++; if (fabs(m - y0) < fabs(best - y0)) best = m; }
        prev = s;
    }
    *ynear = best;
    return n;
}

static int sct_test_label(void)
{
    SctScene s;
    ScLevel L;
    ScScratch sc;
    SheetCutOpts o;
    uint32_t n0 = 0, n8 = 0;
    long z = 0, y = 0, x = 0;
    int rc = 1;
    size_t c = 0, i = 0;
    SheetCutOpts_default(&o);
    memset(&L, 0, sizeof L);
    if (sct_alloc(&s, 1, 1, 1) != 0 || sc_scratch_init(&sc) != 0) { sct_free(&s); return 1; }
    for (z = 0; z < SC_N; z++) for (y = 58; y <= 70; y++) for (x = 0; x < SC_N; x++) { sct_at(&s.v, z, y, x, &c, &i); sc_set1(s.v.band[0], i); }
    sct_at(&s.v, 20, 66, 20, &c, &i);
    s.v.band[0][i >> 3] &= (uint8_t)~(1u << (i & 7u));          /* one voxel of gap inside the slab (blocks: y 64..79) */
    L.vol = &s.v; L.o = &o; L.b = 16; L.sb = 16; L.tiny = 0;
    n0 = sc_label(&L, 0, &sc);
    L.tiny = 8;
    n8 = sc_label(&L, 0, &sc);
    /* 8 x 8 blocks in (z, x) and 8 in y: the rows y 48..63 and 64..79 hold the slab and gap, every block one piece, the
     * speck one more unless absorbed; then it counts as band */
    if (n0 == 513 && n8 == 512 && sc.bl[i] == 1 && sc.lab[i] == sc.lab[i + 6 * SC_N]) rc = 0;
    else fprintf(stderr, "[sheet_cut] selftest: labelling: %u pieces with the speck, %u without (513, 512 wanted)\n", n0, n8);
    sc_scratch_free(&sc);
    sct_free(&s);
    return rc;
}

static int sct_test_flow(void)
{
    /* source piece 0 -5- 1 -3- 2 -4- 3 sink piece; also 1 -1- 3: the cut is {1-2, 1-3}, value 4, source side {0, 1}.
     * The three solvers; then 40 random graphs of 400 pieces with finite terminal capacities as well, where they must
     * agree on the value and on every piece's side. */
    const uint32_t first0[5] = { 0, 1, 4, 6, 8 }, to0[8] = { 1, 0, 2, 3, 1, 3, 2, 1 }, rev0[8] = { 1, 0, 4, 7, 2, 6, 5, 3 };
    const int32_t cap0[8] = { 5, 5, 3, 1, 3, 4, 4, 1 };
    int pass = 0, fails = 0;
    for (pass = 0; pass < 3; pass++) {
        uint32_t first[5], to[8], rev[8];
        int32_t cap[8];
        int64_t rs[4] = { SC_INF, 0, 0, 0 }, rt[4] = { 0, 0, 0, SC_INF }, flow = 0;
        uint8_t reach[4];
        ScGraph g;
        int phases = 0;
        memcpy(first, first0, sizeof first); memcpy(to, to0, sizeof to); memcpy(rev, rev0, sizeof rev); memcpy(cap, cap0, sizeof cap);
        g.n = 4; g.na = 8; g.first = first; g.to = to; g.rev = rev; g.cap = cap; g.rs = rs; g.rt = rt;
        if ((pass == 2 ? sc_maxflow_pr(&g, reach, &flow, &phases) : pass == 1 ? sc_maxflow_dinic(&g, reach, &flow, &phases) : sc_maxflow(&g, reach, &flow, &phases)) != 0 ||
            flow != 4 || !reach[0] || !reach[1] || reach[2] || reach[3]) {
            fprintf(stderr, "[sheet_cut] selftest: max flow (%s): %lld (4 wanted), source side %d%d%d%d (1100 wanted)\n", pass == 2 ? "push-relabel" : pass == 1 ? "Dinic" : "Boykov-Kolmogorov",
                    (long long)flow, reach[0], reach[1], reach[2], reach[3]);
            fails++;
        }
    }
    {   /* random graphs: 400 pieces, hard and finite terminal capacities, a few capacity scales */
        enum { NV = 400, NE = 1400 };
        uint32_t *ea = (uint32_t *)malloc(NE * sizeof *ea), *eb = (uint32_t *)malloc(NE * sizeof *eb), *first = (uint32_t *)malloc((NV + 1) * sizeof *first);
        uint32_t *to = (uint32_t *)malloc(2 * NE * sizeof *to), *rev = (uint32_t *)malloc(2 * NE * sizeof *rev), *curp = (uint32_t *)malloc(NV * sizeof *curp);
        int32_t *ec = (int32_t *)malloc(NE * sizeof *ec), *cap = (int32_t *)malloc(2 * NE * sizeof *cap), *capw = (int32_t *)malloc(2 * NE * sizeof *capw);
        int64_t *rs = (int64_t *)malloc(NV * sizeof *rs), *rt = (int64_t *)malloc(NV * sizeof *rt), *rsw = (int64_t *)malloc(NV * sizeof *rsw), *rtw = (int64_t *)malloc(NV * sizeof *rtw);
        uint8_t *ra = (uint8_t *)malloc(NV), *rb = (uint8_t *)malloc(NV);
        uint32_t seed = 12345u;
        int trial = 0, k = 0, which = 0;
        ScGraph g;
        if (!ea || !eb || !first || !to || !rev || !curp || !ec || !cap || !capw || !rs || !rt || !rsw || !rtw || !ra || !rb) fails++;
        else for (trial = 0; trial < 40; trial++) {
            const int scale = trial % 4 == 0 ? 3 : trial % 4 == 1 ? 40 : trial % 4 == 2 ? 2000 : 1;   /* 1: unit capacities, many ties */
            int64_t fa = 0, fx = 0;
            int pa = 0, differ = 0;
#define SCT_RND() (seed = seed * 1664525u + 1013904223u, (seed >> 8))
            memset(first, 0, (NV + 1) * sizeof *first);
            for (k = 0; k < NE; k++) {
                ea[k] = SCT_RND() % NV; eb[k] = SCT_RND() % NV;
                if (ea[k] == eb[k]) eb[k] = (ea[k] + 1) % NV;
                ec[k] = 1 + (int32_t)(SCT_RND() % (uint32_t)scale);
                first[ea[k] + 1]++; first[eb[k] + 1]++;
            }
            for (k = 0; k < NV; k++) first[k + 1] += first[k];
            for (k = 0; k < NV; k++) curp[k] = first[k];
            for (k = 0; k < NE; k++) {
                const uint32_t i = curp[ea[k]]++, j = curp[eb[k]]++;
                to[i] = eb[k]; to[j] = ea[k]; cap[i] = ec[k]; cap[j] = ec[k]; rev[i] = j; rev[j] = i;
            }
            for (k = 0; k < NV; k++) {
                const uint32_t r = SCT_RND() % 20;
                rs[k] = rt[k] = 0;
                if (r == 0) rs[k] = SC_INF; else if (r == 1) rt[k] = SC_INF; else if (r < 5) rs[k] = 1 + SCT_RND() % (uint32_t)(2 * scale); else if (r < 8) rt[k] = 1 + SCT_RND() % (uint32_t)(2 * scale);
                if (r == 8) { rs[k] = 1 + SCT_RND() % (uint32_t)scale; rt[k] = 1 + SCT_RND() % (uint32_t)scale; }
            }
#undef SCT_RND
            g.n = NV; g.na = 2 * NE; g.first = first; g.to = to; g.rev = rev; g.cap = capw; g.rs = rsw; g.rt = rtw;
            memcpy(capw, cap, 2 * NE * sizeof *cap); memcpy(rsw, rs, NV * sizeof *rs); memcpy(rtw, rt, NV * sizeof *rt);
            if (sc_maxflow(&g, ra, &fa, &pa) != 0) fails++;
            for (which = 0; which < 2; which++) {
                memcpy(capw, cap, 2 * NE * sizeof *cap); memcpy(rsw, rs, NV * sizeof *rs); memcpy(rtw, rt, NV * sizeof *rt);
                if ((which ? sc_maxflow_pr(&g, rb, &fx, &pa) : sc_maxflow_dinic(&g, rb, &fx, &pa)) != 0) fails++;
                differ = 0;
                for (k = 0; k < NV; k++) differ += ra[k] != rb[k];
                if (fa != fx || differ) {
                    fprintf(stderr, "[sheet_cut] selftest: max flow on random graph %d: Boykov-Kolmogorov %lld, %s %lld, %d pieces on different sides\n",
                            trial, (long long)fa, which ? "push-relabel" : "Dinic", (long long)fx, differ);
                    fails++;
                }
            }
        }
        free(ea); free(eb); free(first); free(to); free(rev); free(curp); free(ec); free(cap); free(capw); free(rs); free(rt); free(rsw); free(rtw); free(ra); free(rb);
    }
    return fails ? 1 : 0;
}

static int sct_test_stack(int dark_hole)
{
    SctScene s;
    SheetCutOpts o;
    SheetCutStats st;
    uint8_t **side = NULL, **lb = NULL, **lb_all = NULL, **lbb = NULL;
    size_t nlb = 0, nall = 0, dropped = 0, off_band = 0, off_all = 0, c = 0, i = 0, nbridge = 0, hole_cover = 0;
    long z = 0, x = 0, bad = 0, multi = 0, cols = 0;
    double worst = 0.0;
    int rc = 1;
    SheetCutOpts_default(&o);
    o.ct_bright = 130; o.ct_dark = 60;
    if (sct_stack(&s, dark_hole) != 0) { sct_free(&s); return 1; }
    if (SheetCut_run(&s.v, &o, &side, &st) != 0) { fprintf(stderr, "[sheet_cut] selftest: stack: the cut failed\n"); sct_free(&s); return 1; }
    for (z = 8; z < 120; z++) for (x = 8; x < 244; x++) {
        const double y0 = sct_sheet_y(SCT_K0, z, x);
        const int in_hole = ((z - 70) * (z - 70) + (x - 120) * (x - 120) <= 100) || (z >= 14 && z < 46 && x >= 62 && x < 94);
        const int at_contact = (z - 40) * (z - 40) + (x - 190) * (x - 190) <= 20 * 20;
        double yn = 0.0;
        const int n = sct_column(&s.v, side, z, x, y0, &yn);
        cols++;
        if (n != 1) multi++;
        if (fabs(yn - y0) > (in_hole || at_contact ? 3.0 : 2.0)) bad++;
        if (fabs(yn - y0) > worst) worst = fabs(yn - y0);
    }
    if (SheetCut_layer_band(&s.v, side, &o, NULL, &lb_all, NULL, &nall, NULL, NULL) != 0 ||
        SheetCut_layer_band(&s.v, side, &o, s.keep, &lb, &lbb, &nlb, &nbridge, &dropped) != 0) {
        fprintf(stderr, "[sheet_cut] selftest: stack: the layer band failed\n"); goto out;
    }
    for (c = 0; c < sc_ncubes(&s.v); c++) for (i = 0; i < SC_N3; i++) {     /* band voxels handed out that are not the sheet's */
        const long zz = (long)(i / SC_N2), yy = (long)((i / SC_N) % SC_N), xx = (long)(i % SC_N) + (long)c * SC_N;
        const int at_contact = (zz - 40) * (zz - 40) + (xx - 190) * (xx - 190) <= 20 * 20;   /* the two bands are one there */
        const int off_sheet = fabs((double)yy - sct_sheet_y(SCT_K0, zz, xx)) > (at_contact ? 5.0 : 3.6);
        if (zz < 8 || zz >= 120 || xx < 8 || xx >= 244) continue;
        if (lb[c] && sc_bit(lb[c], i) && off_sheet) off_band++;
        if (lbb && lbb[c] && sc_bit(lbb[c], i) && zz >= 18 && zz < 42 && xx >= 66 && xx < 90 && !off_sheet) hole_cover++;
        if (lb_all[c] && sc_bit(lb_all[c], i) && off_sheet) off_all++;
    }
    /* where the papyrus is missing the cut may step onto a neighbour, locally (the hole is 615 columns): those columns are off
     * the sheet, and what matters is that the layer band then holds none of the neighbour's voxels */
    /* the large band hole (24 x 24 columns well inside it) is covered by bridge voxels, at least one per column */
    if (multi == 0 && (dark_hole ? bad > 0 && bad < 4000 : bad == 0) && off_band == 0 && nlb > 20000 && hole_cover >= 24 * 24 && nbridge >= hole_cover &&
        (dark_hole ? off_all > 0 && dropped > 0 : dropped == 0 && off_all == 0)) rc = 0;
    if (rc) {       /* where the surface left the sheet: its offset along three rows */
        const long rows[3] = { 24, 64, 92 };
        int r = 0;
        for (r = 0; r < 3; r++) {
            fprintf(stderr, "[sheet_cut] selftest:   row z %ld, offset every 8 columns:", rows[r]);
            for (x = 8; x < 244; x += 8) { double yn = 0.0; const double y0 = sct_sheet_y(SCT_K0, rows[r], x); (void)sct_column(&s.v, side, rows[r], x, y0, &yn); fprintf(stderr, " %+.0f", yn - y0); }
            fprintf(stderr, "\n");
        }
    }
    fprintf(stderr, "[sheet_cut] selftest: stack%s: %ld columns, %ld with more than one crossing, %ld off the sheet (worst %.1f vox); layer %zu "
                    "voxels (%zu through band holes, %zu of them in the large hole), %zu not the sheet's (%zu before the islands were dropped: %zu voxels)%s\n",
            dark_hole ? " with missing papyrus" : "", cols, multi, bad, worst, nlb, nbridge, hole_cover, off_band, off_all, dropped, rc ? "  FAILED" : "");
out:
    SheetCut_free(&s.v, side); SheetCut_free(&s.v, lb); SheetCut_free(&s.v, lb_all); SheetCut_free(&s.v, lbb);
    sct_free(&s);
    return rc;
}

static int sct_test_cylinder(void)
{
    SctScene s;
    SheetCutOpts o;
    SheetCutStats st;
    uint8_t **side = NULL;
    long z = 0, y = 0, x = 0, bad = 0, checked = 0;
    int k = 0, a = 0, rc = 1;
    SheetCutOpts_default(&o);
    o.ct_bright = 130; o.ct_dark = 60;
    if (sct_alloc(&s, 1, 1, 1) != 0) { sct_free(&s); return 1; }
    for (z = 0; z < SC_N; z++) for (y = 0; y < SC_N; y++) for (x = 0; x < SC_N; x++) {
        const double r = sqrt((double)((y - 64) * (y - 64) + (x - 64) * (x - 64))), th = atan2((double)(y - 64), (double)(x - 64));
        size_t c = 0, i = 0;
        sct_at(&s.v, z, y, x, &c, &i);
        for (k = 0; k < 8; k++) {
            const double d = fabs(r - (12.0 + 6.0 * (double)k));
            if (d <= 1.2) sc_set1(s.v.band[c], i);
            if (d <= 2.2) s.v.ct[c][i] = 150;
        }
        if (fabs(th) <= 1.3) {                                   /* the half towards +x of the cylinder r = 36 is trusted */
            if (r >= 38.0 && r <= 46.0) sc_set1(s.v.seed_source[c], i);
            if (r <= 34.0 && r >= 26.0) sc_set1(s.v.seed_sink[c], i);
        }
    }
    if (SheetCut_run(&s.v, &o, &side, &st) != 0) { fprintf(stderr, "[sheet_cut] selftest: cylinder: the cut failed\n"); sct_free(&s); return 1; }
    for (z = 4; z < 124; z++) for (a = 0; a < 360; a += 2) {
        const double th = (double)a * 3.14159265358979323846 / 180.0;
        const int out = SheetCut_side(&s.v, side, s.v.box[0] + z, s.v.box[2] + lround(64.0 + 39.0 * sin(th)), s.v.box[4] + lround(64.0 + 39.0 * cos(th)));
        const int in = SheetCut_side(&s.v, side, s.v.box[0] + z, s.v.box[2] + lround(64.0 + 33.0 * sin(th)), s.v.box[4] + lround(64.0 + 33.0 * cos(th)));
        checked++;
        if (out != 1 || in != 0) bad++;
    }
    if (bad == 0) rc = 0;
    fprintf(stderr, "[sheet_cut] selftest: cylinder: %ld rays, %ld where the cut is not on the seeded cylinder%s\n", checked, bad, rc ? "  FAILED" : "");
    SheetCut_free(&s.v, side);
    sct_free(&s);
    return rc;
}

static int sct_test_threads(void)
{
    SctScene s;
    SheetCutOpts o;
    SheetCutStats st;
    uint8_t **a = NULL, **b = NULL, **cA = NULL;
    size_t c = 0;
    long z = 0, x = 0, astray = 0;
    int same = 1, rc = 1, maxt = 1;
    SheetCutOpts_default(&o);
    o.ct_bright = 130; o.ct_dark = 60;
    if (sct_stack(&s, 0) != 0) { sct_free(&s); return 1; }
#ifdef _OPENMP
    maxt = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    if (SheetCut_run(&s.v, &o, &a, &st) != 0) goto out;
#ifdef _OPENMP
    omp_set_num_threads(maxt);
#endif
    if (SheetCut_run(&s.v, &o, &b, &st) != 0) goto out;
    for (c = 0; c < sc_ncubes(&s.v); c++) if (memcmp(a[c], b[c], SC_N3 / 8) != 0) same = 0;
    o.nlevels = 1;
    if (SheetCut_run(&s.v, &o, &cA, &st) != 0) goto out;
    for (z = 8; z < 120; z++) for (x = 8; x < 244; x++) {
        double yn = 0.0;
        const double y0 = sct_sheet_y(SCT_K0, z, x);
        (void)sct_column(&s.v, cA, z, x, y0, &yn);
        if (fabs(yn - y0) > (double)o.block[0] + 1.0) astray++;
    }
    if (same && astray == 0) rc = 0;
    fprintf(stderr, "[sheet_cut] selftest: one thread and %d give %s sides; the first level alone: %ld columns more than a block off the sheet%s\n",
            maxt, same ? "the same" : "DIFFERENT", astray, rc ? "  FAILED" : "");
out:
    SheetCut_free(&s.v, a); SheetCut_free(&s.v, b); SheetCut_free(&s.v, cA);
    sct_free(&s);
    return rc;
}

int SheetCut_selftest(void)
{
    int fails = 0;
    fails += sct_test_label();
    fails += sct_test_flow();
    fails += sct_test_stack(0);
    fails += sct_test_stack(1);
    fails += sct_test_cylinder();
    fails += sct_test_threads();
    if (fails) { fprintf(stderr, "[sheet_cut] selftest: %d FAILED\n", fails); return 1; }
    fprintf(stderr, "[sheet_cut] selftest ok (labelling, max flow, a stack with band holes and a contact, missing papyrus and dropped islands, "
                    "a cylinder closed round, thread independence)\n");
    return 0;
}
