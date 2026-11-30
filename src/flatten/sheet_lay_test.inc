/* sheet_lay_test.inc -- SheetLay_selftest (included by sheet_lay.c)
 *
 * The scene: a corrugated sheet x = 128 + 30 sin(y / 40) through a 256^3 box (it can be laid flat: u = the arc length
 * along y, v = z).  Its canvas raster knows every cell but a notch that is open at the sheet's lower edge, like a bay. */

#define LT_STEP 0.02

typedef struct LtScene {
    uint8_t **side;
    CutSurface cs;
    CloseupRidgegrowGrid g;
    double *arc;           /* the arc length at y = k LT_STEP */
    size_t na;
    double shift;          /* the canvas misfit: the cells beyond the notch sit up to this many px too far along u (none
                            * above the notch's inner end, all of it from v 50 down to the opening) */
    int through;           /* the notch runs through the sheet's whole height, and the far piece sits `shift` px too far all over */
} LtScene;

static double lt_h(double y) { return 128.0 + 30.0 * sin(y / 40.0); }

static double lt_y_of(const LtScene *s, double u)
{
    size_t lo = 0, hi = s->na - 1;
    if (u <= 0.0) return 0.0;
    if (u >= s->arc[hi]) return (double)hi * LT_STEP;
    while (hi - lo > 1) {
        const size_t mid = (lo + hi) / 2;
        if (s->arc[mid] <= u) lo = mid; else hi = mid;
    }
    return ((double)lo + (u - s->arc[lo]) / (s->arc[hi] - s->arc[lo])) * LT_STEP;
}

/* the y a canvas u stands for: beyond the notch the canvas is `shift` px off */
static double lt_shift(const LtScene *s, double v)
{
    const double f = (150.0 - v) / 100.0;
    if (s->through) return s->shift;
    return s->shift * (f < 0.0 ? 0.0 : f > 1.0 ? 1.0 : f);
}

static double lt_y_canvas(const LtScene *s, double u, double v, double u_far)
{
    const double sh = lt_shift(s, v);
    return u < u_far + sh ? lt_y_of(s, u) : lt_y_of(s, u - sh);
}

static void lt_free(LtScene *s)
{
    size_t c = 0;
    CutSurface_free(&s->cs);
    CloseupRidgegrowGrid_free(&s->g);
    for (c = 0; s->side && c < 8; c++) free(s->side[c]);
    free(s->side); free(s->arc);
    memset(s, 0, sizeof *s);
}

static int lt_scene5(LtScene *s, double shift, int tooth, double y_near, double y_far, int gap, int through, double slab, double slab_end);
static int lt_scene4(LtScene *s, double shift, int tooth, double y_near, double y_far, int gap, int through)
{
    return lt_scene5(s, shift, tooth, y_near, y_far, gap, through, 0.0, 0.0);
}
static int lt_scene3(LtScene *s, double shift, int tooth, double y_near, double y_far, int gap) { return lt_scene4(s, shift, tooth, y_near, y_far, gap, 0); }
static int lt_scene2(LtScene *s, double shift, int tooth) { return lt_scene3(s, shift, tooth, 90.0, 170.0, 0); }
static int lt_scene(LtScene *s, double shift) { return lt_scene2(s, shift, 0); }

/* The notch runs from y_near to y_far (90 .. 170 in the scenes above).
 * tooth: a strip of the sheet 16 px wide stands in the middle of the notch down to v = 12, two rows short of the notch's
 * opening, and the notch runs round its tip: two bays either side of a lobe.
 * gap: the cut has no surface in the cubes z < 128, y >= 128 (their side bits are left out): a notch that reaches past
 * y = 128 has no papyrus along its far shore up to z = 128, and its free surface meets that shore only above it.
 * through: the notch runs through the sheet's whole height (two pieces of sheet with free papyrus between them), and the
 * far piece sits `shift` px too far along u all over: the canvas holds the two pieces that much too far apart */
/* slab > 0: the cut is the border of a slab that thick under the sheet which ends at y = slab_end, not of all that lies
 * under the sheet: its surface goes on over the slab to its end, folds round it and runs back under the sheet (as
 * sheet_cut's surface does round its seeded slab).  slab_end < 0: the slab is closed on all sides -- it lies in z 24 .. 232
 * and y 24 .. -slab_end -- so the cut is a lens: the sheet and the papyrus that goes on from it on top, walls all round,
 * and a closing below that hangs on the sheet's whole outline */
static int lt_scene5(LtScene *s, double shift, int tooth, double y_near, double y_far, int gap, int through, double slab, double slab_end)
{
    const long box[6] = { 0, 256, 0, 256, 0, 256 };
    size_t c = 0, k = 0;
    double u_near = 0.0, u_far = 0.0;
    memset(s, 0, sizeof *s);
    s->shift = shift; s->through = through;
    s->side = (uint8_t **)calloc(8, sizeof *s->side);
    s->na = (size_t)(256.0 / LT_STEP) + 1;
    s->arc = (double *)malloc(s->na * sizeof *s->arc);
    if (!s->side || !s->arc) return -1;
    s->arc[0] = 0.0;
    for (k = 1; k < s->na; k++) {
        const double y = ((double)k - 0.5) * LT_STEP, d = 0.75 * cos(y / 40.0);
        s->arc[k] = s->arc[k - 1] + sqrt(1.0 + d * d) * LT_STEP;
    }
    for (c = 0; c < 8; c++) {
        const long cz = (long)c / 4, cy = ((long)c / 2) % 2, cx = (long)c % 2;
        long z = 0, y = 0, x = 0;
        s->side[c] = (uint8_t *)calloc((size_t)128 * 128 * 128 / 8, 1);
        if (!s->side[c]) return -1;
        for (z = 0; z < 128; z++) for (y = 0; y < 128; y++) for (x = 0; x < 128; x++)
            if ((double)(cx * 128 + x) < lt_h((double)(cy * 128 + y)) &&
                (slab <= 0.0 || ((double)(cx * 128 + x) >= lt_h((double)(cy * 128 + y)) - slab &&
                                 (slab_end >= 0.0 ? (double)(cy * 128 + y) < slab_end
                                                  : (double)(cy * 128 + y) >= 24.0 && (double)(cy * 128 + y) < -slab_end && cz * 128 + z >= 24 && cz * 128 + z < 232)))) {
                const size_t i = ((size_t)z * 128 + (size_t)y) * 128 + (size_t)x;
                s->side[c][i >> 3] |= (uint8_t)(1u << (i & 7u));
            }
        (void)cz;
    }
    if (gap) { free(s->side[2]); free(s->side[3]); s->side[2] = s->side[3] = NULL; }      /* z < 128, y >= 128: cubes without a cut */
    if (CutSurface_build(box, NULL, s->side, NULL, SHEET_LAY_BLOCK, &s->cs, NULL) != 0) return -1;
    u_near = s->arc[(size_t)(y_near / LT_STEP)]; u_far = s->arc[(size_t)(y_far / LT_STEP)];
    s->g.cell = 2.0; s->g.u0 = 0.0; s->g.v0 = 0.0;
    s->g.W = (size_t)ceil((s->arc[s->na - 1] + shift) / 2.0) + 2; s->g.H = 130;
    s->g.state = (uint8_t *)calloc(s->g.W * s->g.H, 1); s->g.target = (uint8_t *)calloc(s->g.W * s->g.H, 1);
    s->g.pos = (float *)calloc(s->g.W * s->g.H * 3, sizeof *s->g.pos); s->g.ring = (int32_t *)malloc(s->g.W * s->g.H * sizeof *s->g.ring);
    if (!s->g.state || !s->g.target || !s->g.pos || !s->g.ring) return -1;
    for (k = 0; k < s->g.W * s->g.H; k++) {
        const double u = ((double)(k % s->g.W) + 0.5) * 2.0, v = ((double)(k / s->g.W) + 0.5) * 2.0;
        const double y = lt_y_canvas(s, u, v, u_far);
        const int notch = u > u_near && u < u_far + lt_shift(s, v) && (v < 150.0 || through);
        const int on_tooth = tooth && fabs(u - 0.5 * (u_near + u_far)) < 8.0 && v >= 12.0;
        s->g.ring[k] = -1;
        if (through && notch && v >= 8.0 && v <= 248.0) { s->g.target[k] = 1; continue; }      /* the whole gap between the pieces */
        if (y < 8.0 || y > 248.0 || v < 8.0 || v > 248.0 || u > s->arc[s->na - 1] + shift - 1.0) continue;
        if (notch && !on_tooth) { s->g.target[k] = 1; continue; }
        s->g.state[k] = 1;
        s->g.pos[3 * k] = (float)v; s->g.pos[3 * k + 1] = (float)y; s->g.pos[3 * k + 2] = (float)lt_h(y);
    }
    return 0;
}

static int lt_dcmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

/* a smooth bump of the sheet's chart, centred in the notch */
static double lt_bump(double amp, double z, double y)
{
    return amp * exp(-((z - 75.0) * (z - 75.0) + (y - 130.0) * (y - 130.0)) / (2.0 * 12.0 * 12.0));
}

/* The measured geometry of the continuity tests: the sheet x = lt_h(y) + lt_bump(amp) as a grid of 2-vox squares, without
 * the squares whose centre lies in `hole` (z0, z1, y0, y1; NULL: none), and a second surface `second` voxels along +x over
 * the squares whose centre lies in `patch` (NULL: none).  0 or -1 */
static int lt_geometry(double amp, const double *hole, double second, const double *patch, SheetLayGeometry *geom, float **gv, int32_t **gf)
{
    const size_t m = 129, nv = 2 * m * m;
    size_t i = 0, j = 0, nf = 0;
    float *v = (float *)malloc(nv * 3 * sizeof *v);
    int32_t *f = (int32_t *)malloc((m - 1) * (m - 1) * 4 * 3 * sizeof *f);
    if (!v || !f) { free(v); free(f); return -1; }
    for (j = 0; j < m; j++) for (i = 0; i < m; i++) {
        const double z = 2.0 * (double)j, y = 2.0 * (double)i;
        float *a = &v[3 * (j * m + i)], *b = &v[3 * (m * m + j * m + i)];
        a[0] = b[0] = (float)z; a[1] = b[1] = (float)y;
        a[2] = (float)(lt_h(y) + lt_bump(amp, z, y)); b[2] = (float)(lt_h(y) + second);
    }
    for (j = 0; j + 1 < m; j++) for (i = 0; i + 1 < m; i++) {
        const double zc = 2.0 * (double)j + 1.0, yc = 2.0 * (double)i + 1.0;
        int sf = 0;
        for (sf = 0; sf < 2; sf++) {
            const size_t o0 = sf ? m * m : 0;
            const double *box = sf ? patch : hole;
            const int inside = box != NULL && zc > box[0] && zc < box[1] && yc > box[2] && yc < box[3];
            if (sf == 0 && inside) continue;          /* the sheet's chart has a hole there */
            if (sf == 1 && !inside) continue;         /* the second surface lies in its patch only */
            f[3 * nf] = (int32_t)(o0 + j * m + i); f[3 * nf + 1] = (int32_t)(o0 + j * m + i + 1); f[3 * nf + 2] = (int32_t)(o0 + (j + 1) * m + i); nf++;
            f[3 * nf] = (int32_t)(o0 + j * m + i + 1); f[3 * nf + 1] = (int32_t)(o0 + (j + 1) * m + i + 1); f[3 * nf + 2] = (int32_t)(o0 + (j + 1) * m + i); nf++;
        }
    }
    geom->verts = v; geom->nv = nv; geom->faces = f; geom->nf = nf;
    *gv = v; *gf = f;
    return 0;
}

/* which triangles of the cut may lay a cell, and which wins it (lay_triangle_score) */
static int lt_score_test(void)
{
    SheetLayOpts o;
    float s = -1.0f, s2 = -1.0f;
    int bad = 0;
    SheetLayOpts_default(&o);
    o.thin = 0.05; o.fat = 8.0; o.turned = 0;
    bad += lay_triangle_score(2.0, 2.0, 0, &o, &s) != 0 || fabs((double)s) > 1e-6;                 /* laid at its own size: the best score */
    bad += lay_triangle_score(4.0, 2.0, 0, &o, &s) != 0 || fabs((double)s - log(2.0)) > 1e-5;      /* twice its size */
    bad += lay_triangle_score(1.0, 2.0, 0, &o, &s2) != 0 || fabs((double)s2 - (double)s) > 1e-5;   /* half its size: as far off */
    bad += lay_triangle_score(0.09, 2.0, 0, &o, &s) != 1;                                          /* under 5% of its size */
    bad += lay_triangle_score(0.0, 2.0, 0, &o, &s) != 1;                                           /* collapsed on the canvas */
    bad += lay_triangle_score(17.0, 2.0, 0, &o, &s) != 2;                                          /* over 8 times its size */
    bad += lay_triangle_score(2.0, 0.0, 0, &o, &s) != 2;                                           /* no area of its own */
    bad += lay_triangle_score(2.0, 2.0, 1, &o, &s) != 3;                                           /* turned over: lays nothing */
    o.turned = 1;
    bad += lay_triangle_score(2.0, 2.0, 1, &o, &s) != 0 || s < 100.0f;                             /* ... or only where no other reaches */
    fprintf(stderr, "[sheet_lay] selftest: which triangle lays a cell: %d wrong of 9: %s\n", bad, bad ? "FAILED" : "ok");
    return bad;
}

int SheetLay_selftest(void)
{
    SheetLayOpts o;
    int bad = lt_score_test(), pass = 0;
    SheetLayOpts_default(&o);
    for (pass = 0; pass < 4; pass++) {
        /* 0: the canvas fits, positions from the cut; 1: positions from the measured geometry; 2: the canvas 16 px off;
         * 3: as 0 with the conformal free border instead of the pinned way (the rule that is off by default) */
        LtScene s;
        SheetLayStats st;
        SheetLayGeometry geom;
        float *gv = NULL;
        int32_t *gf = NULL;
        double *err = NULL, mean = 0.0, p95 = 0.0, worst = 0.0, off = 0.0, u_far = 0.0;
        size_t k = 0, n = 0, steps = 0;
        int rc = 0, fail = 0;
        memset(&geom, 0, sizeof geom);
        if (lt_scene(&s, pass == 2 ? 16.0 : 0.0) != 0) { lt_free(&s); fprintf(stderr, "[sheet_lay] selftest: no memory\n"); return bad + 1; }
        u_far = s.arc[(size_t)(170.0 / LT_STEP)];
        if (pass == 1) {
            const size_t m = 129;
            size_t i = 0, j = 0;
            gv = (float *)malloc(m * m * 3 * sizeof *gv); gf = (int32_t *)malloc((m - 1) * (m - 1) * 6 * sizeof *gf);
            if (!gv || !gf) { free(gv); free(gf); lt_free(&s); return bad + 1; }
            for (j = 0; j < m; j++) for (i = 0; i < m; i++) {
                gv[3 * (j * m + i)] = (float)(2.0 * (double)j); gv[3 * (j * m + i) + 1] = (float)(2.0 * (double)i);
                gv[3 * (j * m + i) + 2] = (float)lt_h(2.0 * (double)i);
            }
            for (j = 0; j + 1 < m; j++) for (i = 0; i + 1 < m; i++) {
                int32_t *F = &gf[6 * (j * (m - 1) + i)];
                F[0] = (int32_t)(j * m + i); F[1] = (int32_t)(j * m + i + 1); F[2] = (int32_t)((j + 1) * m + i);
                F[3] = (int32_t)(j * m + i + 1); F[4] = (int32_t)((j + 1) * m + i + 1); F[5] = (int32_t)((j + 1) * m + i);
            }
            geom.verts = gv; geom.nv = m * m; geom.faces = gf; geom.nf = (m - 1) * (m - 1) * 2;
        }
        o.mouth_cells = pass == 3 ? 0 : SHEET_LAY_MOUTH_CELLS; o.conformal = pass == 3;
        rc = SheetLay_run(&s.cs, &s.g, pass == 1 ? &geom : NULL, &o, &st);
        err = (double *)malloc((s.g.W * s.g.H ? s.g.W * s.g.H : 1) * sizeof *err);
        if (!err) { free(gv); free(gf); lt_free(&s); return bad + 1; }
        for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
            const double u = ((double)(k % s.g.W) + 0.5) * 2.0, v = ((double)(k / s.g.W) + 0.5) * 2.0;
            const float *P = &s.g.pos[3 * k];
            double y = 0.0, d = 0.0;
            if (!s.g.target[k] || s.g.state[k] == 0) continue;
            if (pass == 2) {          /* no exact place: the cell must lie on the sheet, and step evenly from its neighbours */
                d = fabs((double)P[2] - lt_h(P[1]));
                if (k % s.g.W + 1 < s.g.W && s.g.state[k + 1]) {
                    const double e = sqrt(((double)P[0] - P[3]) * ((double)P[0] - P[3]) + ((double)P[1] - P[4]) * ((double)P[1] - P[4]) +
                                          ((double)P[2] - P[5]) * ((double)P[2] - P[5]));
                    steps += e < 0.5 || e > 4.0;
                    if ((e < 0.5 || e > 4.0) && getenv("SHEET_LAY_SELFTEST_BANDS"))
                        fprintf(stderr, "[sheet_lay] selftest:   uneven step at (%.0f, %.0f): %.2f vox to a cell of state %d (this one %d)\n", u, v, e,
                                (int)s.g.state[k + 1], (int)s.g.state[k]);
                }
            } else {
                y = lt_y_canvas(&s, u, v, u_far);
                d = sqrt(((double)P[0] - v) * ((double)P[0] - v) + ((double)P[1] - y) * ((double)P[1] - y) + ((double)P[2] - lt_h(y)) * ((double)P[2] - lt_h(y)));
                off += fabs((double)P[2] - lt_h(P[1]));
            }
            err[n++] = d; mean += d;
        }
        if (pass == 0 && rc == 0 && getenv("SHEET_LAY_SELFTEST_BANDS")) {    /* where the cells lie off: by distance from the opening */
            int band = 0;
            for (band = 0; band < 6; band++) {
                double sz = 0.0, sy = 0.0, az = 0.0, ay = 0.0;
                size_t cnt = 0;
                for (k = 0; k < s.g.W * s.g.H; k++) {
                    const double u = ((double)(k % s.g.W) + 0.5) * 2.0, v = ((double)(k / s.g.W) + 0.5) * 2.0;
                    const float *P = &s.g.pos[3 * k];
                    double y = 0.0;
                    if (!s.g.target[k] || s.g.state[k] == 0 || v < 8.0 + 24.0 * band || v >= 8.0 + 24.0 * (band + 1)) continue;
                    y = lt_y_canvas(&s, u, v, u_far);
                    sz += (double)P[0] - v; sy += (double)P[1] - y; az += fabs((double)P[0] - v); ay += fabs((double)P[1] - y); cnt++;
                }
                if (cnt) fprintf(stderr, "[sheet_lay] selftest:   v %3.0f..%3.0f: %zu cells, along z mean %+.2f |.| %.2f, along y mean %+.2f |.| %.2f\n",
                                 8.0 + 24.0 * band, 8.0 + 24.0 * (band + 1), cnt, sz / (double)cnt, az / (double)cnt, sy / (double)cnt, ay / (double)cnt);
            }
        }
        if (n) { qsort(err, n, sizeof *err, lt_dcmp); mean /= (double)n; p95 = err[(size_t)(0.95 * (double)(n - 1))]; worst = err[n - 1]; off /= (double)n; }
        fail = rc != 0 || st.laid == 0 || st.left * 100 > st.target || st.laid_flipped != 0 || st.mouths_closed != (pass == 3 ? 0u : 1u) ||
               ((pass == 0 || pass == 3) && (p95 > 1.0 || worst > 2.0)) || (pass == 1 && (p95 > 0.5 || worst > 2.0 || off > 0.25 || st.laid_membrane != 0)) ||
               (pass == 2 && (p95 > 1.2 || steps != 0 || st.stretch_low > 0.0 || st.stretch_high > 0.0));
        fprintf(stderr, "[sheet_lay] selftest: %s: %zu target cells, %zu laid (%zu left, %zu from turned triangles), %zu patches pinned, "
                        "%zu on the opening's line, %zu solved; %s mean %.2f p95 %.2f max %.2f vox%s; steps p01 %.2f p50 %.2f p99 %.2f of a "
                        "cell (%zu uneven): %s\n",
                pass == 0 ? "the canvas fits" : pass == 1 ? "positions from measured geometry" : pass == 2 ? "the canvas 16 px off across the notch" :
                "the conformal free border",
                st.target, st.laid, st.left, st.laid_flipped, st.pinned, st.mouth_vertices, st.solved,
                pass == 2 ? "off the sheet" : "from the true place", mean, p95, worst, "",
                st.stretch_p01, st.stretch_p50, st.stretch_p99, steps, fail ? "FAILED" : "ok");
        if (pass == 1) fprintf(stderr, "[sheet_lay] selftest:   off the sheet along the normal: mean %.3f vox; %zu by the normal, %zu beside it, "
                                       "%zu membrane\n", off, st.by_ray, st.by_near, st.laid_membrane);
        bad += fail;
        free(err); free(gv); free(gf);
        lt_free(&s);
    }
    {   /* the leftovers again, from their own rim (closeup_ridgegrow's second pass): the notch is laid, its cells become pins
         * and a block in its middle is emptied; a second run lays that block alone, each cell where it was */
        LtScene s;
        SheetLayStats st, st2;
        float *was = NULL;
        uint8_t *hole = NULL;
        size_t k = 0, n = 0, i0 = SIZE_MAX, i1 = 0, j0 = SIZE_MAX, j1 = 0, moved = 0, empty = 0;
        double worst = 0.0;
        int rc = 0, fail = 0;
        memset(&st2, 0, sizeof st2);
        if (lt_scene(&s, 0.0) != 0) { lt_free(&s); return bad + 1; }
        o.mouth_cells = SHEET_LAY_MOUTH_CELLS; o.conformal = 0;
        rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st);
        was = (float *)malloc((s.g.W * s.g.H ? s.g.W * s.g.H : 1) * 3 * sizeof *was); hole = (uint8_t *)calloc(s.g.W * s.g.H ? s.g.W * s.g.H : 1, 1);
        if (!was || !hole) { free(was); free(hole); lt_free(&s); return bad + 1; }
        memcpy(was, s.g.pos, s.g.W * s.g.H * 3 * sizeof *was);
        for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
            const size_t i = k % s.g.W, j = k / s.g.W;
            if (!s.g.target[k] || s.g.state[k] != 2) continue;
            if (i < i0) i0 = i;
            if (i > i1) i1 = i;
            if (j < j0) j0 = j;
            if (j > j1) j1 = j;
        }
        for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
            const size_t i = k % s.g.W, j = k / s.g.W;
            if (!s.g.target[k] || s.g.state[k] != 2) continue;
            if (3 * i >= 2 * i0 + i1 && 3 * i <= i0 + 2 * i1 && 3 * j >= 2 * j0 + j1 && 3 * j <= j0 + 2 * j1) { s.g.state[k] = 0; hole[k] = 1; n++; }
            else s.g.state[k] = 1;               /* a pin for the second run */
        }
        if (rc == 0) rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st2);
        for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
            const float *P = &s.g.pos[3 * k], *Q = &was[3 * k];
            double d = 0.0;
            if (!hole[k]) continue;
            if (s.g.state[k] == 0) { empty++; continue; }
            d = sqrt(((double)P[0] - Q[0]) * ((double)P[0] - Q[0]) + ((double)P[1] - Q[1]) * ((double)P[1] - Q[1]) + ((double)P[2] - Q[2]) * ((double)P[2] - Q[2]));
            if (d > worst) worst = d;
            moved += d > 0.75;
        }
        fail = rc != 0 || n == 0 || st2.target != n || st2.laid != n || empty != 0 || moved != 0 || st2.laid_flipped != 0;
        fprintf(stderr, "[sheet_lay] selftest: a hole in the laid notch again, from its own rim: %zu cells, %zu laid by the second run (%zu left); from "
                        "where the first run put them at most %.2f vox (%zu over 0.75): %s\n", n, st2.laid, empty, worst, moved, fail ? "FAILED" : "ok");
        bad += fail;
        free(was); free(hole);
        lt_free(&s);
    }
    {   /* a membrane onto the cut (SheetLay_snap): the laid notch lifted off the sheet by a smooth bump of 3 voxels and
         * called a membrane comes back onto the sheet, every cell no farther from its place than it was lifted, none left */
        LtScene s;
        SheetLayStats st;
        SheetLaySnapStats sn;
        uint8_t *mask = NULL;
        float *was = NULL;
        size_t k = 0, n = 0, i0 = SIZE_MAX, i1 = 0, j0 = SIZE_MAX, j1 = 0, off_bad = 0, far_bad = 0, state_bad = 0;
        double off_max = 0.0, far_max = 0.0;
        int rc = 0, fail = 0;
        memset(&sn, 0, sizeof sn);
        if (lt_scene(&s, 0.0) != 0) { lt_free(&s); return bad + 1; }
        o.mouth_cells = SHEET_LAY_MOUTH_CELLS; o.conformal = 0;
        rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st);
        mask = (uint8_t *)calloc(s.g.W * s.g.H ? s.g.W * s.g.H : 1, 1); was = (float *)malloc((s.g.W * s.g.H ? s.g.W * s.g.H : 1) * 3 * sizeof *was);
        if (!mask || !was) { free(mask); free(was); lt_free(&s); return bad + 1; }
        memcpy(was, s.g.pos, s.g.W * s.g.H * 3 * sizeof *was);
        for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
            const size_t i = k % s.g.W, j = k / s.g.W;
            if (!s.g.target[k] || s.g.state[k] != 2) continue;
            if (i < i0) i0 = i;
            if (i > i1) i1 = i;
            if (j < j0) j0 = j;
            if (j > j1) j1 = j;
        }
        for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
            const size_t i = k % s.g.W, j = k / s.g.W;
            double a = 0.0, b = 0.0, bump = 0.0;
            if (!s.g.target[k] || s.g.state[k] != 2) continue;
            a = ((double)(i - i0) + 0.5) / (double)(i1 - i0 + 1); b = ((double)(j - j0) + 0.5) / (double)(j1 - j0 + 1);
            bump = 3.0 * sin(3.14159265358979 * a) * sin(3.14159265358979 * a) * sin(3.14159265358979 * b) * sin(3.14159265358979 * b);
            s.g.pos[3 * k + 2] += (float)bump;
            s.g.state[k] = 4; mask[k] = 1; n++;
        }
        if (rc == 0) rc = SheetLay_snap(&s.cs, &s.g, NULL, mask, &o, &sn);
        for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
            const float *P = &s.g.pos[3 * k], *Q = &was[3 * k];
            double off = 0.0, away = 0.0;
            if (!mask[k]) continue;
            off = fabs((double)P[2] - lt_h(P[1]));
            away = sqrt(((double)P[0] - Q[0]) * ((double)P[0] - Q[0]) + ((double)P[1] - Q[1]) * ((double)P[1] - Q[1]) + ((double)P[2] - Q[2]) * ((double)P[2] - Q[2]));
            if (off > off_max) off_max = off;
            if (away > far_max) far_max = away;
            off_bad += off > 0.8; far_bad += away > 3.2; state_bad += s.g.state[k] != 2;
        }
        fail = rc != 0 || n == 0 || sn.cells != n || sn.measured != n || sn.no_cut != 0 || sn.no_normal != 0 || off_bad != 0 || far_bad != 0 || state_bad != 0 ||
               !(sn.move_max > 2.0 && sn.move_max < 4.0);
        fprintf(stderr, "[sheet_lay] selftest: a membrane onto the cut: %zu cells lifted up to 3 vox; %zu back on the sheet (%zu with no cut near, %zu with "
                        "no normal); off the sheet at most %.2f vox, from their places at most %.2f; they moved p50 %.2f max %.2f vox: %s\n", n, sn.measured,
                sn.no_cut, sn.no_normal, off_max, far_max, sn.move_p50, sn.move_max, fail ? "FAILED" : "ok");
        bad += fail;
        free(mask); free(was);
        lt_free(&s);
    }
    {   /* two bays either side of a lobe whose tip the target runs round (a target that takes bays in does: 2026-11-11,
         * PHerc0358 bc1467).  The target's border is one run of cells from the first bay's far shore to the second's; with
         * the shore rule it is two openings, each closed along its own line to the lobe's tip, and the cells lie where they
         * belong; without it (pass 1) one opening, closed along one line past the tip */
        int rule = 0;
        for (rule = 0; rule < 2; rule++) {
            LtScene s;
            SheetLayStats st;
            double *err = NULL, p95 = 0.0, worst = 0.0, u_far = 0.0, wu = 0.0, wv = 0.0;
            size_t k = 0, n = 0, over2 = 0;
            int rc = 0, fail = 0;
            if (lt_scene2(&s, 0.0, 1) != 0) { lt_free(&s); return bad + 1; }
            u_far = s.arc[(size_t)(170.0 / LT_STEP)];
            SheetLayOpts_default(&o);
            o.mouth_cells = 8; o.conformal = 0; o.mouth_shore = rule == 0 ? SHEET_LAY_MOUTH_SHORE_CELLS : 0;
            rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st);
            err = (double *)malloc((s.g.W * s.g.H ? s.g.W * s.g.H : 1) * sizeof *err);
            if (!err) { lt_free(&s); return bad + 1; }
            for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
                const double u = ((double)(k % s.g.W) + 0.5) * 2.0, v = ((double)(k / s.g.W) + 0.5) * 2.0;
                const float *P = &s.g.pos[3 * k];
                const double y = lt_y_canvas(&s, u, v, u_far);
                if (!s.g.target[k] || s.g.state[k] == 0) continue;
                err[n] = sqrt(((double)P[0] - v) * ((double)P[0] - v) + ((double)P[1] - y) * ((double)P[1] - y) + ((double)P[2] - lt_h(y)) * ((double)P[2] - lt_h(y)));
                over2 += err[n] > 2.0;
                if (err[n] > worst) { worst = err[n]; wu = u; wv = v; }
                n++;
            }
            if (n) { qsort(err, n, sizeof *err, lt_dcmp); p95 = err[(size_t)(0.95 * (double)(n - 1))]; worst = err[n - 1]; }
            fail = rule == 0 ? rc != 0 || st.mouths != 2 || st.mouths_closed != 2 || st.mouths_refused != 0 || st.left * 100 > st.target * 4 || p95 > 1.0 || over2 * 100 > n
                             : rc != 0 || st.mouths != 1;
            fprintf(stderr, "[sheet_lay] selftest: two bays either side of a lobe's tip, %s: %zu opening(s), %zu closed; %zu target cells, %zu laid "
                            "(%zu left); from the true place p95 %.2f max %.2f vox (at %.0f, %.0f), %zu cells over 2: %s\n", rule == 0 ? "the opening ends at the sheet" : "the shore rule off",
                    st.mouths, st.mouths_closed, st.target, st.laid, st.left, p95, worst, wu, wv, over2, fail ? "FAILED" : "ok");
            bad += fail;
            free(err);
            lt_free(&s);
        }
        SheetLayOpts_default(&o);
    }
    {   /* a way over the surface far from the length of its canvas line is not pinned to it: the scene whose canvas is 16
         * px off across the notch, with the way's bound set inside the notch's own ratio */
        LtScene s;
        SheetLayStats st;
        int rc = 0, fail = 0;
        if (lt_scene(&s, 16.0) != 0) { lt_free(&s); return bad + 1; }
        SheetLayOpts_default(&o);
        o.mouth_way_max = 1.1;           /* the notch's way is 0.86 x its line: under 1 / 1.1 */
        rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st);
        fail = rc != 0 || st.mouths != 1 || st.mouths_closed != 0 || st.mouths_refused != 1;
        fprintf(stderr, "[sheet_lay] selftest: an opening whose way is out of bound of its line: %zu opening(s), %zu closed, %zu left open for its "
                        "way: %s\n", st.mouths, st.mouths_closed, st.mouths_refused, fail ? "FAILED" : "ok");
        bad += fail;
        lt_free(&s);
        SheetLayOpts_default(&o);
    }
    {   /* an opening's ends hang on the sheet's rim: with a rim radius too short to reach it (an end cell lies three cells
         * off the sheet) the opening is left open and counted; with none the known cells nearest its ends are taken, as
         * before the rim rule, and the notch is laid as well */
        int rule = 0;
        for (rule = 0; rule < 2; rule++) {
            LtScene s;
            SheetLayStats st;
            int rc = 0, fail = 0;
            if (lt_scene(&s, 0.0) != 0) { lt_free(&s); return bad + 1; }
            SheetLayOpts_default(&o);
            o.mouth_rim_px = rule == 0 ? 1.0 : 0.0;
            o.mouth_rim_reach = 0.0;                 /* by radius: each rim within mouth_rim_px of its own end */
            rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st);
            fail = rule == 0 ? rc != 0 || st.mouths != 1 || st.mouths_closed != 0 || st.mouths_no_rim != 1
                             : rc != 0 || st.mouths != 1 || st.mouths_closed != 1 || st.mouths_no_rim != 0 || st.left != 0;
            fprintf(stderr, "[sheet_lay] selftest: the rim an opening hangs on, %s: %zu opening(s), %zu closed, %zu with no rim in reach, %zu "
                            "cells left: %s\n", rule == 0 ? "a radius of 1 px" : "no radius (the nearest known cells)", st.mouths, st.mouths_closed,
                    st.mouths_no_rim, st.left, fail ? "FAILED" : "ok");
            bad += fail;
            lt_free(&s);
        }
        SheetLayOpts_default(&o);
    }
    {   /* a bay whose free papyrus does not come up to one tip of its mouth (2026-11-11, PHerc0358 546d8c: a bay with its
         * mouth on the run box's face; the papyrus met the far lobe 300 px in from its tip, outside a radius of 256 px).
         * The notch runs from y 20 to 132 and the cut has no surface for y >= 128 below z 128: along the far shore the
         * papyrus begins 120 px above the mouth.  With the reach that grows with the opening the way runs from the near
         * tip to where the papyrus meets the far shore, and the cells on the sheet's side of that line are laid where they
         * belong; by radius (each rim within 32 px of its own end, the rule that is on) the opening stays open and is
         * counted */
        int rule = 0;
        for (rule = 0; rule < 2; rule++) {
            LtScene s;
            SheetLayStats st;
            double *err = NULL, p95 = 0.0, worst = 0.0, u_far = 0.0;
            size_t k = 0, n = 0;
            int rc = 0, fail = 0;
            if (lt_scene3(&s, 0.0, 0, 20.0, 132.0, 1) != 0) { lt_free(&s); return bad + 1; }
            u_far = s.arc[(size_t)(132.0 / LT_STEP)];
            SheetLayOpts_default(&o);
            o.mouth_rim_px = 32.0; o.mouth_rim_reach = rule == 0 ? 1.25 : 0.0;
            rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st);
            err = (double *)malloc((s.g.W * s.g.H ? s.g.W * s.g.H : 1) * sizeof *err);
            if (!err) { lt_free(&s); return bad + 1; }
            for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
                const double u = ((double)(k % s.g.W) + 0.5) * 2.0, v = ((double)(k / s.g.W) + 0.5) * 2.0;
                const float *P = &s.g.pos[3 * k];
                const double y = lt_y_canvas(&s, u, v, u_far);
                if (!s.g.target[k] || s.g.state[k] == 0) continue;
                err[n] = sqrt(((double)P[0] - v) * ((double)P[0] - v) + ((double)P[1] - y) * ((double)P[1] - y) + ((double)P[2] - lt_h(y)) * ((double)P[2] - lt_h(y)));
                n++;
            }
            if (n) { qsort(err, n, sizeof *err, lt_dcmp); p95 = err[(size_t)(0.95 * (double)(n - 1))]; worst = err[n - 1]; }
            /* the line from the near tip to the far shore at z 128 leaves the cells beyond it (under half the notch).  The
             * cells lie up to 6 voxels from their true places (p95 4.7): the way is the shortest path over the patches' graph,
             * not a geodesic, and a way that runs diagonally to the patches' grid bows away from the straight line it is
             * pinned to (2026-11-11; a geodesic distance is the remedy, not yet in) */
            fail = rule == 0 ? rc != 0 || st.mouths != 1 || st.mouths_closed != 1 || st.mouths_no_rim != 0 || st.laid * 100 < st.target * 40 || p95 > 6.0
                             : rc != 0 || st.mouths != 1 || st.mouths_closed != 0 || st.mouths_no_rim != 1;
            fprintf(stderr, "[sheet_lay] selftest: a bay whose papyrus meets one shore away from the mouth's tip, %s: %zu opening(s), %zu closed, %zu "
                            "with no rim in reach; %zu target cells, %zu laid (%zu left); from the true place p95 %.2f max %.2f vox: %s\n",
                    rule == 0 ? "the reach 1.25 x the opening" : "by radius, each rim within 32 px", st.mouths, st.mouths_closed, st.mouths_no_rim, st.target,
                    st.laid, st.left, p95, worst, fail ? "FAILED" : "ok");
            bad += fail;
            free(err);
            lt_free(&s);
        }
        SheetLayOpts_default(&o);
    }
    {   /* a flap along a bay's two shores (2026-11-11, PHerc0358 bc1467's upper-right notch: its papyrus lies along the
         * shores, the opening's line far out over empty canvas, and the lay fanned the papyrus out to it).  The notch runs
         * from y 100 to the canvas's right edge and from its inner end at v 150 down to the lower edge; the cut has no
         * surface for y >= 128 below z 128, so the free papyrus is an L: a strip 28 px wide down the near shore and one
         * 22 px deep along the inner end.  The opening runs round the canvas's corner, its line from the near shore's
         * foot to the inner end's far tip, 65 px out from the L's inner corner.  With mouth_depth the line follows the
         * papyrus and the L is laid where it lies; without, the L is fanned out to the straight line */
        int rule = 0;
        double p95_on = 0.0, p95_off = 0.0;
        for (rule = 0; rule < 2; rule++) {
            LtScene s;
            SheetLayStats st;
            double *err = NULL, p95 = 0.0, worst = 0.0, u_far = 0.0;
            size_t k = 0, n = 0;
            int rc = 0, fail = 0;
            if (lt_scene3(&s, 0.0, 0, 100.0, 250.0, 1) != 0) { lt_free(&s); return bad + 1; }
            u_far = s.arc[(size_t)(250.0 / LT_STEP)];
            SheetLayOpts_default(&o);
            o.mouth_depth = rule == 0;
            rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st);
            err = (double *)malloc((s.g.W * s.g.H ? s.g.W * s.g.H : 1) * sizeof *err);
            if (!err) { lt_free(&s); return bad + 1; }
            for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
                const double u = ((double)(k % s.g.W) + 0.5) * 2.0, v = ((double)(k / s.g.W) + 0.5) * 2.0;
                const float *P = &s.g.pos[3 * k];
                const double y = lt_y_canvas(&s, u, v, u_far);
                if (!s.g.target[k] || s.g.state[k] == 0) continue;
                err[n] = sqrt(((double)P[0] - v) * ((double)P[0] - v) + ((double)P[1] - y) * ((double)P[1] - y) + ((double)P[2] - lt_h(y)) * ((double)P[2] - lt_h(y)));
                n++;
            }
            if (n) { qsort(err, n, sizeof *err, lt_dcmp); p95 = err[(size_t)(0.95 * (double)(n - 1))]; worst = err[n - 1]; }
            if (rule == 0) p95_on = p95; else p95_off = p95;
            /* the L holds about 1,650 cells (28 x 142 px and 120 x 22 px); on the papyrus's line it is laid within 3.1 vox
             * of its place at p95 (max 4.7), on the straight line it is fanned over 3,302 cells, 56 vox off at p95 */
            fail = rule == 0 ? rc != 0 || st.mouths_closed < 1 || st.mouth_moved == 0 || n == 0 || p95 > 5.0 || st.laid < 1300 || st.laid > 2100
                             : rc != 0 || st.mouths_closed < 1 || st.mouth_moved != 0 || n == 0;
            fprintf(stderr, "[sheet_lay] selftest: a flap along a bay's two shores, %s: %zu opening(s), %zu closed, %zu points of the way pinned nearer "
                            "the sheet (up to %.0f px in); %zu target cells, %zu laid (%zu left); from the true place p95 %.2f max %.2f vox: %s\n",
                    rule == 0 ? "the line follows the papyrus" : "the straight line", st.mouths, st.mouths_closed, st.mouth_moved, st.mouth_moved_px,
                    st.target, st.laid, st.left, p95, worst, fail ? "FAILED" : "ok");
            bad += fail;
            free(err);
            lt_free(&s);
        }
        {   /* the L laid where it lies: within a third of the fan's error */
            const int fail = !(p95_on * 3.0 < p95_off);
            fprintf(stderr, "[sheet_lay] selftest: a flap along a bay's two shores: p95 %.2f vox with the line on the papyrus, %.2f on the straight line: %s\n",
                    p95_on, p95_off, fail ? "FAILED" : "ok");
            bad += fail;
        }
        SheetLayOpts_default(&o);
    }
    {   /* the guided lay (o.guided): two neighbours of the cut's mesh lie as far apart on the canvas as in the scroll, along the
         * sheet's directions carried over the mesh from its rim, and no opening's line is pinned.
         * 0: the canvas fits: the notch is laid where it lies.
         * 1: the canvas 16 px off across the notch: the misfit is spread evenly, every cell on the sheet at an even step.
         * 2: a flap along a bay's two shores (the scene of the test above): laid where it lies, the bay beyond it empty.
         * 3: a bay whose papyrus meets one shore away from the mouth's tip (the scene of the reach's test): the papyrus is
         *    laid where it lies with no reach and no line */
        int scene = 0;
        for (scene = 0; scene < 4; scene++) {
            LtScene s;
            SheetLayStats st;
            double *err = NULL, p95 = 0.0, worst = 0.0, u_far = 0.0;
            size_t k = 0, n = 0, steps = 0;
            int rc = 0, fail = 0;
            rc = scene == 0 ? lt_scene(&s, 0.0) : scene == 1 ? lt_scene(&s, 16.0) : scene == 2 ? lt_scene3(&s, 0.0, 0, 100.0, 250.0, 1) :
                 lt_scene3(&s, 0.0, 0, 20.0, 132.0, 1);
            if (rc != 0) { lt_free(&s); return bad + 1; }
            u_far = s.arc[(size_t)((scene < 2 ? 170.0 : scene == 2 ? 250.0 : 132.0) / LT_STEP)];
            SheetLayOpts_default(&o);
            o.guided = 1;
            rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st);
            err = (double *)malloc((s.g.W * s.g.H ? s.g.W * s.g.H : 1) * sizeof *err);
            if (!err) { lt_free(&s); return bad + 1; }
            for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
                const double u = ((double)(k % s.g.W) + 0.5) * 2.0, v = ((double)(k / s.g.W) + 0.5) * 2.0;
                const float *P = &s.g.pos[3 * k];
                if (!s.g.target[k] || s.g.state[k] == 0) continue;
                if (scene == 1) {         /* no exact place: on the sheet, at an even step from its neighbour */
                    err[n] = fabs((double)P[2] - lt_h(P[1]));
                    if (k % s.g.W + 1 < s.g.W && s.g.state[k + 1]) {
                        const double e = sqrt(((double)P[0] - P[3]) * ((double)P[0] - P[3]) + ((double)P[1] - P[4]) * ((double)P[1] - P[4]) +
                                              ((double)P[2] - P[5]) * ((double)P[2] - P[5]));
                        steps += e < 0.5 || e > 4.0;
                    }
                } else {
                    const double y = lt_y_canvas(&s, u, v, u_far);
                    err[n] = sqrt(((double)P[0] - v) * ((double)P[0] - v) + ((double)P[1] - y) * ((double)P[1] - y) + ((double)P[2] - lt_h(y)) * ((double)P[2] - lt_h(y)));
                }
                n++;
            }
            if (rc == 0 && scene != 1 && getenv("SHEET_LAY_SELFTEST_BANDS")) {    /* where the cells lie off: by canvas block of 32 px */
                size_t bj = 0, bi = 0;
                for (bj = 0; bj * 16 < s.g.H; bj++) for (bi = 0; bi * 16 < s.g.W; bi++) {
                    double sz = 0.0, sy = 0.0;
                    size_t cnt = 0, j = 0, i = 0;
                    for (j = bj * 16; j < bj * 16 + 16 && j < s.g.H; j++) for (i = bi * 16; i < bi * 16 + 16 && i < s.g.W; i++) {
                        const size_t c = j * s.g.W + i;
                        const float *P = &s.g.pos[3 * c];
                        if (!s.g.target[c] || s.g.state[c] == 0) continue;
                        sz += (double)P[0] - ((double)j + 0.5) * 2.0;
                        sy += (double)P[1] - lt_y_canvas(&s, ((double)i + 0.5) * 2.0, ((double)j + 0.5) * 2.0, u_far);
                        cnt++;
                    }
                    if (cnt) fprintf(stderr, "[sheet_lay] selftest:   scene %d, u %3zu.. v %3zu..: %3zu cells, off along z %+6.2f, along y %+6.2f vox\n", scene,
                                     bi * 32, bj * 32, cnt, sz / (double)cnt, sy / (double)cnt);
                }
            }
            if (n) { qsort(err, n, sizeof *err, lt_dcmp); p95 = err[(size_t)(0.95 * (double)(n - 1))]; worst = err[n - 1]; }
            /* measured 2026-11-11: p95 0.39 / 0.45 (off the sheet) / 0.40 / 0.49 vox, max 0.40 / 0.56 / 0.50 / 0.56; the flap's L
             * (about 1,650 cells) laid as 1,819 cells, the bay of scene 3 as 4,226 of its 4,473 (the rest has no surface).  The
             * same flap on an opening's line that follows the papyrus (mouth_depth): p95 3.1, max 4.7; on the straight line 56 */
            fail = rc != 0 || n == 0 || st.mouths_closed != 0 || st.guide_rim == 0 || st.guide_free == 0 || st.laid_flipped != 0 ||
                   (scene == 0 && (p95 > 1.0 || worst > 2.0 || st.left * 100 > st.target)) ||
                   (scene == 1 && (p95 > 1.2 || steps != 0 || st.stretch_low > 0.0 || st.stretch_high > 0.0 || st.left * 100 > st.target)) ||
                   (scene == 2 && (p95 > 1.0 || worst > 2.0 || st.laid < 1500 || st.laid > 2100)) ||
                   (scene == 3 && (p95 > 1.0 || worst > 2.0 || st.laid * 100 < st.target * 90));
            fprintf(stderr, "[sheet_lay] selftest: the guided lay, %s: %zu target cells, %zu laid (%zu left, %zu from turned triangles); directions "
                            "from %zu rim patches (%zu refused) to %zu free ones (%zu off the target left out), turned %.2f deg (max %.2f) between "
                            "the shores, %zu triangles torn; %s p95 %.2f max %.2f vox, %zu uneven steps; steps p01 %.2f p50 %.2f p99 %.2f of a cell: %s\n",
                    scene == 0 ? "the canvas fits" : scene == 1 ? "the canvas 16 px off across the notch" : scene == 2 ? "a flap along a bay's two shores" :
                    "a bay whose papyrus meets one shore away from the mouth's tip", st.target, st.laid, st.left, st.laid_flipped, st.guide_rim,
                    st.guide_rim_refused, st.guide_free, st.guide_dropped, st.guide_turn_mean, st.guide_turn_max, st.guide_torn,
                    scene == 1 ? "off the sheet" : "from the true place", p95, worst, steps, st.stretch_p01, st.stretch_p50, st.stretch_p99,
                    fail ? "FAILED" : "ok");
            bad += fail;
            free(err);
            lt_free(&s);
        }
        SheetLayOpts_default(&o);
    }
    {   /* the guided lay tears where the canvas cannot hold the papyrus (2026-11-11, PHerc0358 546d8c: where two turns of the
         * sheet lie against each other the cut's free surface bridges between them, 5,000 px apart on the canvas).  The
         * notch runs through the sheet's whole height, and the canvas holds the far piece 300 px too far along u: the free
         * papyrus between the two pieces is 95 px wide, the canvas between them 395.  With the tear the papyrus parts down
         * its middle: the near half is laid where it lies, the far half 300 px on with its own piece, each at its own size,
         * and the 300 px between stay empty; without it the papyrus is stretched over the whole gap */
        int rule = 0;
        size_t good_on = 0, good_off = 0;
        for (rule = 0; rule < 2; rule++) {
            LtScene s;
            SheetLayStats st;
            size_t k = 0, n = 0, near_ok = 0, far_ok = 0;
            double u_far = 0.0;
            int rc = 0, fail = 0;
            if (lt_scene4(&s, 300.0, 0, 90.0, 170.0, 0, 1) != 0) { lt_free(&s); return bad + 1; }
            u_far = s.arc[(size_t)(170.0 / LT_STEP)];
            SheetLayOpts_default(&o);
            o.guided = 1; o.guide_tear = rule == 0 ? SHEET_LAY_GUIDE_TEAR : 0.0;
            rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st);
            for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
                const double u = ((double)(k % s.g.W) + 0.5) * 2.0, v = ((double)(k / s.g.W) + 0.5) * 2.0;
                const float *P = &s.g.pos[3 * k];
                double y = 0.0, d = 0.0;
                if (!s.g.target[k] || s.g.state[k] == 0) continue;
                n++;
                y = lt_y_of(&s, u);                     /* by the near piece's canvas */
                d = sqrt(((double)P[0] - v) * ((double)P[0] - v) + ((double)P[1] - y) * ((double)P[1] - y) + ((double)P[2] - lt_h(y)) * ((double)P[2] - lt_h(y)));
                near_ok += u < u_far && d <= 2.0;
                y = lt_y_of(&s, u - 300.0);             /* by the far piece's */
                d = sqrt(((double)P[0] - v) * ((double)P[0] - v) + ((double)P[1] - y) * ((double)P[1] - y) + ((double)P[2] - lt_h(y)) * ((double)P[2] - lt_h(y)));
                far_ok += u >= u_far && d <= 2.0;
            }
            if (rule == 0) good_on = near_ok + far_ok; else good_off = near_ok + far_ok;
            /* the papyrus between the pieces holds about 5,600 cells (95 x 240 px), half of them nearer either piece */
            fail = rule == 0 ? rc != 0 || st.guide_cut == 0 || near_ok < 2200 || far_ok < 2200 || n > 6600 : rc != 0 || st.guide_torn != 0;
            fprintf(stderr, "[sheet_lay] selftest: the guided lay, two pieces of sheet 300 px too far apart, %s: %zu target cells, %zu laid, %zu of them "
                            "within 2 vox of their place by the near piece and %zu by the far piece; %zu triangles torn, %zu left out; steps p01 %.2f "
                            "p50 %.2f p99 %.2f of a cell: %s\n", rule == 0 ? "with the tear" : "without", st.target, n, near_ok, far_ok, st.guide_torn,
                    st.guide_cut, st.stretch_p01, st.stretch_p50, st.stretch_p99, fail ? "FAILED" : "ok");
            bad += fail;
            lt_free(&s);
        }
        {
            const int fail = !(good_on > 4 * good_off);
            fprintf(stderr, "[sheet_lay] selftest: the guided lay, two pieces 300 px too far apart: %zu cells at their own place with the tear, %zu "
                            "without: %s\n", good_on, good_off, fail ? "FAILED" : "ok");
            bad += fail;
        }
        SheetLayOpts_default(&o);
    }
    {   /* the guided lay does not unfold the cut's closing (2026-11-12, PHerc0358 546d8c: a tenth of the cells laid next to
         * the sheet faced against it).  One piece of sheet (y under 90), its papyrus going on over a slab 40 voxels thick
         * that ends at y 200: there the cut folds round the slab's end and runs back under the papyrus and under the sheet.
         * With the rule the papyrus is laid to the slab's end and the fold's wall after it, and nothing of what runs back;
         * without it the surface that runs back is laid on beyond the wall as if the papyrus went on */
        int rule = 0;
        size_t laid_on = 0, laid_off = 0;
        for (rule = 0; rule < 2; rule++) {
            LtScene s;
            SheetLayStats st;
            size_t k = 0, n = 0, good = 0, beyond = 0;
            double u_end = 0.0;
            int rc = 0, fail = 0;
            if (lt_scene5(&s, 330.0, 0, 90.0, 250.0, 0, 1, 40.0, 200.0) != 0) { lt_free(&s); return bad + 1; }
            u_end = s.arc[(size_t)(200.0 / LT_STEP)];
            SheetLayOpts_default(&o);
            o.guided = 1; o.guide_behind = rule == 0; o.guide_under = 0;      /* the other rule is tested below */
            rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st);
            for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
                const double u = ((double)(k % s.g.W) + 0.5) * 2.0, v = ((double)(k / s.g.W) + 0.5) * 2.0;
                const float *P = &s.g.pos[3 * k];
                double y = 0.0, d = 0.0;
                if (!s.g.target[k] || s.g.state[k] == 0) continue;
                n++;
                if (u > u_end + 48.0) { beyond++; continue; }         /* past the slab's end and its wall (40 voxels) */
                if (u > u_end - 4.0) continue;
                y = lt_y_of(&s, u);
                d = sqrt(((double)P[0] - v) * ((double)P[0] - v) + ((double)P[1] - y) * ((double)P[1] - y) + ((double)P[2] - lt_h(y)) * ((double)P[2] - lt_h(y)));
                good += d <= 2.0;
            }
            if (rule == 0) laid_on = beyond; else laid_off = beyond;
            /* the papyrus from the sheet's edge to the slab's end is about 125 px wide and 240 px tall: 7,500 cells */
            fail = rule == 0 ? rc != 0 || st.guide_behind == 0 || good < 6000 || beyond > 300 : rc != 0 || st.guide_behind != 0 || good < 6000 || beyond < 3000;
            fprintf(stderr, "[sheet_lay] selftest: the guided lay, the cut folds round a slab's end and runs back, %s: %zu target cells, %zu laid, "
                            "%zu of them the papyrus at its own place, %zu past the fold; %zu patches stacked on what is laid out: %s\n",
                    rule == 0 ? "with the rule" : "without", st.target, n, good, beyond, st.guide_behind, fail ? "FAILED" : "ok");
            bad += fail;
            lt_free(&s);
        }
        {
            const int fail = !(laid_off > 10 * laid_on + 1000);
            fprintf(stderr, "[sheet_lay] selftest: the guided lay, the cut's closing: %zu cells laid past the fold with the rule, %zu without: %s\n",
                    laid_on, laid_off, fail ? "FAILED" : "ok");
            bad += fail;
        }
        SheetLayOpts_default(&o);
    }
    {   /* the guided lay leaves out the cut's closing (2026-11-12): the cut is a lens -- a slab 40 voxels thick, closed on
         * all sides; the sheet lies on part of its top (y under 90), the papyrus goes on to the slab's end at y 200, and
         * the walls and the closing below hang on the sheet's whole outline.  The harmonic lay puts all of that under the
         * sheet, turned over; so with the rule nothing is laid (the papyrus between the sheet's edge and the fold is given
         * up with the closing: the lay cannot tell the two apart, and sheet_cut's surface folds at the sheet's border).
         * Without it the papyrus is laid and the wall and the closing after it, as if the papyrus went on */
        int rule = 0;
        for (rule = 0; rule < 2; rule++) {
            LtScene s;
            SheetLayStats st;
            size_t k = 0, n = 0;
            int rc = 0, fail = 0;
            if (lt_scene5(&s, 330.0, 0, 90.0, 250.0, 0, 1, 40.0, -200.0) != 0) { lt_free(&s); return bad + 1; }
            SheetLayOpts_default(&o);
            o.guided = 1; o.guide_under = rule == 0;
            rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st);
            for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) n += s.g.target[k] && s.g.state[k] != 0;
            fail = rule == 0 ? rc != 0 || st.guide_under == 0 || n > 300 : rc != 0 || st.guide_under != 0 || n < 8000;
            fprintf(stderr, "[sheet_lay] selftest: the guided lay, the cut is a lens under the sheet, %s: %zu target cells, %zu laid; %zu patches "
                            "the harmonic lay puts under the sheet turned over: %s\n", rule == 0 ? "with the rule" : "without", st.target, n,
                    st.guide_under, fail ? "FAILED" : "ok");
            bad += fail;
            lt_free(&s);
        }
        SheetLayOpts_default(&o);
    }
    {   /* the guided lay solves only the papyrus near the target: the notch is laid, its cells become pins and a block in its
         * middle is emptied; a second run lays that block alone, each cell where it was, and solves the patches whose first
         * place lies within SHEET_LAY_GUIDE_MARGIN_PX of the block -- not the cut's free surface round the rest of the sheet */
        LtScene s;
        SheetLayStats st, st2;
        float *was = NULL;
        uint8_t *hole = NULL;
        size_t k = 0, n = 0, i0 = SIZE_MAX, i1 = 0, j0 = SIZE_MAX, j1 = 0, moved = 0, empty = 0;
        double worst = 0.0;
        int rc = 0, fail = 0;
        memset(&st2, 0, sizeof st2);
        if (lt_scene(&s, 0.0) != 0) { lt_free(&s); return bad + 1; }
        SheetLayOpts_default(&o);
        o.guided = 1;
        rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st);
        was = (float *)malloc((s.g.W * s.g.H ? s.g.W * s.g.H : 1) * 3 * sizeof *was); hole = (uint8_t *)calloc(s.g.W * s.g.H ? s.g.W * s.g.H : 1, 1);
        if (!was || !hole) { free(was); free(hole); lt_free(&s); return bad + 1; }
        memcpy(was, s.g.pos, s.g.W * s.g.H * 3 * sizeof *was);
        for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
            const size_t i = k % s.g.W, j = k / s.g.W;
            if (!s.g.target[k] || s.g.state[k] != 2) continue;
            if (i < i0) i0 = i;
            if (i > i1) i1 = i;
            if (j < j0) j0 = j;
            if (j > j1) j1 = j;
        }
        for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
            const size_t i = k % s.g.W, j = k / s.g.W;
            if (!s.g.target[k] || s.g.state[k] != 2) continue;
            if (3 * i >= 2 * i0 + i1 && 3 * i <= i0 + 2 * i1 && 3 * j >= 2 * j0 + j1 && 3 * j <= j0 + 2 * j1) { s.g.state[k] = 0; hole[k] = 1; n++; }
            else s.g.state[k] = 1;               /* a pin for the second run */
        }
        if (rc == 0) rc = SheetLay_run(&s.cs, &s.g, NULL, &o, &st2);
        for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
            const float *P = &s.g.pos[3 * k], *Q = &was[3 * k];
            double d = 0.0;
            if (!hole[k]) continue;
            if (s.g.state[k] == 0) { empty++; continue; }
            d = sqrt(((double)P[0] - Q[0]) * ((double)P[0] - Q[0]) + ((double)P[1] - Q[1]) * ((double)P[1] - Q[1]) + ((double)P[2] - Q[2]) * ((double)P[2] - Q[2]));
            if (d > worst) worst = d;
            moved += d > 0.75;
        }
        fail = rc != 0 || n == 0 || st2.target != n || st2.laid != n || empty != 0 || moved != 0 || st2.laid_flipped != 0 || st2.guide_dropped == 0 ||
               st2.solved * 2 > st.solved;
        fprintf(stderr, "[sheet_lay] selftest: the guided lay, a block of the notch again: %zu cells, %zu laid, %zu empty, %zu moved (the farthest %.2f "
                        "vox); %zu patches solved of the %zu the whole notch took, %zu off the target left out: %s\n", n, st2.laid, empty, moved, worst,
                st2.solved, st.solved, st2.guide_dropped, fail ? "FAILED" : "ok");
        bad += fail;
        free(was); free(hole);
        lt_free(&s);
        SheetLayOpts_default(&o);
    }
    {   /* the measured face by continuity (2026-11-18).  (a) the sheet's chart has a hole in the middle of the notch (z 40..110,
         * y 110..150) and the next surface lies 3.8 vox beyond the sheet over it (x + 3.8: 3.1 to 3.2 vox along the normal,
         * inside the old reach): the nearest-face rule lays the hole on that surface; by continuity the hole is a membrane at
         * the sheet's own offset, on the sheet.  (b) the sheet's chart has a smooth bump of 3 vox in the notch: continuity
         * follows it, every cell on measured geometry */
        int scene = 0;
        for (scene = 0; scene < 3; scene++) {      /* 0: (a) by continuity; 1: (a) the nearest face; 2: (b) by continuity */
            const double hole[4] = { 40.0, 110.0, 110.0, 150.0 }, patch[4] = { 30.0, 120.0, 100.0, 160.0 };
            LtScene s;
            SheetLayStats st;
            SheetLayGeometry geom;
            float *gv = NULL;
            int32_t *gf = NULL;
            double *in_err = NULL, *out_err = NULL, in_p50 = 0.0, in_max = 0.0, out_p95 = 0.0, out_max = 0.0;
            size_t k = 0, nin = 0, nout = 0, in_memb = 0;
            int rc = 0, fail = 0;
            memset(&geom, 0, sizeof geom); memset(&st, 0, sizeof st);
            if (lt_scene(&s, 0.0) != 0) { lt_free(&s); return bad + 1; }
            rc = scene < 2 ? lt_geometry(0.0, hole, 3.8, patch, &geom, &gv, &gf) : lt_geometry(3.0, NULL, 0.0, NULL, &geom, &gv, &gf);
            in_err = (double *)malloc((s.g.W * s.g.H ? s.g.W * s.g.H : 1) * sizeof *in_err);
            out_err = (double *)malloc((s.g.W * s.g.H ? s.g.W * s.g.H : 1) * sizeof *out_err);
            if (rc != 0 || !in_err || !out_err) { free(gv); free(gf); free(in_err); free(out_err); lt_free(&s); return bad + 1; }
            SheetLayOpts_default(&o);
            o.continuity = scene != 1;
            rc = SheetLay_run(&s.cs, &s.g, &geom, &o, &st);
            for (k = 0; rc == 0 && k < s.g.W * s.g.H; k++) {
                const float *P = &s.g.pos[3 * k];
                const double dx = fabs((double)P[2] - lt_h((double)P[1]) - (scene == 2 ? lt_bump(3.0, (double)P[0], (double)P[1]) : 0.0));
                const int in = scene < 2 && P[0] > hole[0] + 4.0 && P[0] < hole[1] - 4.0 && P[1] > hole[2] + 4.0 && P[1] < hole[3] - 4.0;
                if (!s.g.target[k] || s.g.state[k] == 0) continue;
                if (in) { in_err[nin++] = dx; in_memb += s.g.state[k] == 4; }
                else out_err[nout++] = dx;
            }
            if (nin) { qsort(in_err, nin, sizeof *in_err, lt_dcmp); in_p50 = in_err[nin / 2]; in_max = in_err[nin - 1]; }
            if (nout) { qsort(out_err, nout, sizeof *out_err, lt_dcmp); out_p95 = out_err[(size_t)(0.95 * (double)(nout - 1))]; out_max = out_err[nout - 1]; }
            fail = rc != 0 || nout == 0 ||
                   (scene == 0 && (st.cont != 1 || nin == 0 || in_max > 1.2 || in_memb * 10 < nin * 9 || out_p95 > 0.6 || st.cont_refused < nin)) ||
                   (scene == 1 && (st.cont != 0 || nin == 0 || in_p50 < 3.0)) ||
                   (scene == 2 && (st.cont != 1 || out_p95 > 0.6 || st.laid_membrane * 100 > st.laid || st.cont_refused * 100 > st.laid));
            fprintf(stderr, "[sheet_lay] selftest: the measured face %s, %s: %zu laid (%zu membrane); %zu cells deep in the chart's hole: off "
                            "the sheet p50 %.2f max %.2f vox, %zu of them membrane; elsewhere p95 %.2f max %.2f vox; by continuity %zu beside the "
                            "sheet, %zu by a neighbour, %zu from the field, %zu refused: %s\n", scene == 1 ? "nearest the cut" : "by continuity",
                    scene < 2 ? "a hole in the sheet's chart, the next surface 3.8 vox beyond" : "a bump of 3 vox in the sheet's chart",
                    st.laid, st.laid_membrane, nin, in_p50, in_max, in_memb, out_p95, out_max, st.cont_rim, st.cont_linked, st.cont_field,
                    st.cont_refused, fail ? "FAILED" : "ok");
            bad += fail;
            free(gv); free(gf); free(in_err); free(out_err);
            lt_free(&s);
        }
        SheetLayOpts_default(&o);
    }
    {   /* the laid cells seated on the CT (SheetLay_seat, 2026-11-18).  Two cubes of CT along x: a papyrus band y 18..27 (its
         * inward face at y 27.5, inward = +y), dark round it.  A canvas of 2-vox cells, columns along +x and rows along +z
         * (dP/di x dP/dj = +y: inward 1): its first 30 columns accepted (state 1) at y 26.0 -- 1.5 vox outward of the face
         * --, the rest laid (state 2), falling from y 26.0 at the rim to y 23.5 over 16 vox (continuous, as the lay leaves
         * it) and standing there in terraces of +-0.75 vox 32 vox wide (a laid patch's chart pieces).  The accepted cells do
         * not move; 40 vox and more from them the laid cells end where the accepted ones stand from the face (y 26.0); the
         * seat makes no step of its own; mirrored (inward -1, columns along -x) the same */
        enum { SC = 128, SW = 100, SH = 52, ACC = 30 };
        char root[256], dir[300], path[512];
        uint8_t *vol = (uint8_t *)malloc((size_t)SC * SC * SC);
        int mir = 0, z = 0, y = 0, x = 0, cube = 0;
        ves_selftest_dir(root, sizeof root, "sheet_lay_seat");
        snprintf(dir, sizeof dir, "%s/raw", root);
        if (!vol) return bad + 1;
        for (z = 0; z < SC; z++)
            for (y = 0; y < SC; y++)
                for (x = 0; x < SC; x++) vol[((size_t)z * SC + (size_t)y) * SC + (size_t)x] = (uint8_t)(y >= 18 && y <= 27 ? 200 : 20);
        for (cube = 0; cube < 2; cube++) {
            snprintf(path, sizeof path, "%s/z00000_y00000_x%05d.tif", dir, cube * SC);
            ves_ensure_parent_dir(path);
            if (TiffIO_save(path, vol, SC, SC, SC) != 0) { free(vol); return bad + 1; }
        }
        free(vol);
        for (mir = 0; mir < 3; mir++) {   /* 0, 1: before the rules (mirrored the second time); 2: late, with a membrane block */
            const int late = mir == 2;
            Arena_T arena = Arena_new();
            CubeTable ct;
            CloseupRidgegrowGrid sg;
            SheetLaySeatStats ss;
            double memb_move = 0.0;
            float corners[6] = { 4.0f, 2.0f, 4.0f, 116.0f, 60.0f, 212.0f };
            float *before = (float *)malloc((size_t)SW * SH * sizeof(float));
            double far_err = 0.0, frozen_move = 0.0, worse = 0.0;
            size_t nfar = 0, i = 0, j = 0;
            int fail = 0, rc = 0;
            memset(&sg, 0, sizeof sg);
            sg.W = SW; sg.H = SH; sg.cell = 2.0;
            sg.state = (uint8_t *)calloc((size_t)SW * SH, 1); sg.target = (uint8_t *)calloc((size_t)SW * SH, 1);
            sg.pos = (float *)calloc((size_t)SW * SH * 3, sizeof(float));
            if (!before || !sg.state || !sg.target || !sg.pos || cubetable_init(&ct, arena, dir, SC, corners, 2, 30.0) != 0) {
                free(before); free(sg.state); free(sg.target); free(sg.pos); Arena_dispose(&arena); return bad + 1;
            }
            cubetable_prewarm_all(&ct);
            for (j = 0; j < SH; j++)
                for (i = 0; i < SW; i++) {
                    const size_t k = j * SW + i;
                    const int acc = i < ACC;
                    const double d = acc ? 0.0 : 2.0 * (double)(i - ACC) / 16.0, t = d < 1.0 ? d : 1.0;
                    const double terr = 2.0 * (double)(i - ACC) >= 24.0 ? (((j / 16) + ((i - ACC) / 16)) & 1 ? 0.75 : -0.75) * (t >= 1.0) : 0.0;
                    sg.state[k] = (uint8_t)(acc ? 1 : (late && i >= 60 && i < 70 && j >= 20 && j < 32) ? 4 : 2);
                    sg.target[k] = (uint8_t)!acc;
                    sg.pos[3 * k] = (float)(8 + 2 * j);
                    sg.pos[3 * k + 1] = (float)(26.0 - 2.5 * t * t * (3.0 - 2.0 * t) + terr);
                    sg.pos[3 * k + 2] = (float)(mir == 1 ? 206 - 2 * (int)i : 8 + 2 * (int)i);
                    before[k] = sg.pos[3 * k + 1];
                }
            rc = SheetLay_seat(&ct, &sg, mir == 1 ? -1 : 1, 2, SHEET_LAY_SEAT_RAMP_VOX, late, &ss);
            for (j = 0; j < SH; j++)
                for (i = 0; i < SW; i++) {
                    const size_t k = j * SW + i;
                    const double yv = (double)sg.pos[3 * k + 1];
                    if (i < ACC) { if (fabs(yv - (double)before[k]) > frozen_move) frozen_move = fabs(yv - (double)before[k]); continue; }
                    if (sg.state[k] == 4) { if (fabs(yv - (double)before[k]) > memb_move) memb_move = fabs(yv - (double)before[k]); continue; }
                    if (late && i >= 52 && i < 78 && j >= 12 && j < 40) continue;   /* the membrane's own ramp: not the far field */
                    if (j >= 8 && j + 8 < SH && i + 6 < SW && 2.0 * (double)(i - ACC) >= 40.0) { far_err += fabs(yv - 26.0); nfar++; }
                    if (j >= 8 && j + 8 < SH && i > 0) {
                        const double dout = fabs(yv - (double)sg.pos[3 * (k - 1) + 1]), din = fabs((double)before[k] - (double)before[k - 1]);
                        if (dout - din > worse) worse = dout - din;
                    }
                }
            fail = rc != 0 || frozen_move != 0.0 || memb_move != 0.0 || ss.frozen == 0 || ss.moved == 0 || fabs(ss.inset - 1.5) > 0.35 ||
                   nfar < 150 || far_err / (double)(nfar ? nfar : 1) > 0.5 || worse > 0.5;
            fprintf(stderr, "[sheet_lay] selftest: the laid cells seated on the CT%s%s: %zu accepted cells held (moved at most %.4f vox), %zu "
                            "laid cells seated; the accepted sheet stands %+.2f vox from its face; 40 vox and more from it the laid cells "
                            "end |y - 26.0| %.3f vox in the mean (%zu cells; laid at 23.5 in terraces of +-0.75); the seat steepens a step "
                            "by at most %.3f vox: %s\n", mir == 1 ? " (columns mirrored, inward -1)" : "",
                    late ? " (late: after the closing, a membrane block held)" : "", ss.frozen, frozen_move, ss.moved, ss.inset,
                    nfar ? far_err / (double)nfar : -1.0, nfar, worse, fail ? "FAILED" : "ok");
            bad += fail;
            free(before); free(sg.state); free(sg.target); free(sg.pos);
            Arena_dispose(&arena);
        }
        if (bad == 0) ves_selftest_clean(root);
    }
    return bad;
}
