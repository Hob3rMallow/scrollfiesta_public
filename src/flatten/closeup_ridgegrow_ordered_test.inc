/* closeup_ridgegrow_ordered_test.inc -- the ordered growth's selftest (2026-11-09).  Included by closeup_ridgegrow.c
 * after the ring selftest's U-bend helpers (crt_point, crt_paint, crt_band, CRT_*).
 *
 * Scenes in a CROT_N^3 voxel box: sheets z = f(x) (any y), painted as bands of +-1 vox, the canvas u = x - CROT_X0,
 * v = y - CROT_Y0 (cells of 2).  Known cells sit on flat stretches of the main sheet; a grown cell is ON the sheet when
 * its z lies within the stated bound of f at its own x.
 *   1  two wraps in contact (one ridge) that part at x = 70, the known strip INSIDE the contact: the growth stops at the
 *      parting, on neither branch (it cannot know which is its own);
 *   2  the same seen from the clean side: the other wrap comes close gradually and merges; the growth runs through;
 *   3  known strips on both sides: the parting closes between them, everything on the main sheet;
 *   4  a 1.5-vox jog of the whole stack across a plane (an inference-window seam): the growth crosses it;
 *   5  five sheets 4.5 vox apart, gently waved, a quarter of the band's voxels missing: it stays on its own sheet;
 *   6  the ring selftest's U-bend with a concentric sheet 4.5 vox outside: round the bend on its own sheet. */

#define CROT_N 176
#define CROT_X0 12.0
#define CROT_Y0 12.0
#define CROT_PAD 8          /* empty cells round the canvas (cells within rho + 1 of the grid edge never grow) */

typedef struct CrotBand { uint8_t *v; } CrotBand;
typedef double (*CrotSheet)(double x, int which);   /* the height of sheet `which` at x */

static int crot_band(void *ctx, long z, long y, long x)
{
    const CrotBand *b = (const CrotBand *)ctx;
    if (z < 0 || y < 0 || x < 0 || z >= CROT_N || y >= CROT_N || x >= CROT_N) return 0;
    return b->v[((size_t)z * CROT_N + (size_t)y) * CROT_N + (size_t)x] != 0;
}

/* paint sheet `which` of f over x in [x0, x1], every y: the voxels within 1.2 of its height; `holes` in 256 of them
 * left out (a fixed hash of the voxel: the scene is the same every run) */
static void crot_paint(uint8_t *v, CrotSheet f, int which, int x0, int x1, unsigned holes)
{
    int x = 0, y = 0, dz = 0;
    for (x = x0; x <= x1; x++) {
        const double zc = f((double)x, which);
        for (dz = -2; dz <= 2; dz++) {
            const long zz = lround(zc) + dz;
            if (fabs((double)zz - zc) > 1.2 || zz < 0 || zz >= CROT_N) continue;
            for (y = 0; y < CROT_N; y++) {
                const uint32_t hsh = ((uint32_t)zz * 73856093u) ^ ((uint32_t)y * 19349663u) ^ ((uint32_t)x * 83492791u);
                if (holes && ((hsh >> 7) & 255u) < holes) continue;
                v[((size_t)zz * CROT_N + (size_t)y) * CROT_N + (size_t)x] = 255;
            }
        }
    }
}

/* the canvas grid over x in [CROT_X0, CROT_X0 + 2 nu), y in [CROT_Y0, CROT_Y0 + 2 nv): cells with x in [ka0, ka1) or
 * [kb0, kb1) known on sheet 0 of f (flat there: the canvas is its arc), every other cell a target; 0, -1 */
static int crot_grid(CloseupRidgegrowGrid *g, size_t nu, size_t nv, CrotSheet f, double ka0, double ka1, double kb0, double kb1)
{
    size_t i = 0, j = 0, n = 0;
    memset(g, 0, sizeof *g);
    g->W = nu + 2 * CROT_PAD; g->H = nv + 2 * CROT_PAD; g->cell = 2.0;
    g->u0 = -2.0 * CROT_PAD; g->v0 = -2.0 * CROT_PAD;
    n = g->W * g->H;
    g->state = (uint8_t *)calloc(n, 1); g->target = (uint8_t *)calloc(n, 1);
    g->pos = (float *)calloc(n * 3, sizeof *g->pos); g->ring = (int32_t *)malloc(n * sizeof *g->ring);
    if (!g->state || !g->target || !g->pos || !g->ring) { CloseupRidgegrowGrid_free(g); return -1; }
    for (i = 0; i < n; i++) g->ring[i] = -1;
    for (j = CROT_PAD; j < CROT_PAD + nv; j++)
        for (i = CROT_PAD; i < CROT_PAD + nu; i++) {
            const size_t k = j * g->W + i;
            const double x = CROT_X0 + g->u0 + ((double)i + 0.5) * g->cell, y = CROT_Y0 + g->v0 + ((double)j + 0.5) * g->cell;
            if ((x >= ka0 && x < ka1) || (x >= kb0 && x < kb1)) {
                g->state[k] = 1;
                g->pos[3 * k] = (float)f(x, 0); g->pos[3 * k + 1] = (float)y; g->pos[3 * k + 2] = (float)x;
            } else g->target[k] = 1;
        }
    return 0;
}

static double crot_part(double x, int which)       /* scenes 1-3: sheet 1 lies on sheet 0 up to x = 70, then leaves at 14 degrees */
{
    if (which == 0 || x < 70.0) return 60.0;
    return 60.0 + (x - 70.0) * 0.2493;
}

static double crot_jog(double x, int which)        /* scene 4: both sheets step 1.5 vox at x = 80 */
{
    return 60.0 + 9.0 * which + (x >= 80.0 ? 1.5 : 0.0);
}

static double crot_stack(double x, int which)      /* scene 5: sheets 4.5 vox apart (0 the middle one), waved 6 vox over 250 */
{
    static const double off[5] = { 0.0, -9.0, -4.5, 4.5, 9.0 };
    return 62.0 + off[which] + 6.0 * sin(x / 40.0);
}

/* the grown cells of g against sheet 0 of f: *on within `tol` of it at their own x, *beyond with x > xlim; returns the grown count */
static size_t crot_count(const CloseupRidgegrowGrid *g, CrotSheet f, double tol, double xlim, size_t *on, size_t *beyond)
{
    size_t k = 0, ng = 0;
    *on = 0; *beyond = 0;
    for (k = 0; k < g->W * g->H; k++) {
        if (g->state[k] != 2) continue;
        ng++;
        *on += fabs((double)g->pos[3 * k] - f((double)g->pos[3 * k + 2], 0)) <= tol;
        *beyond += (double)g->pos[3 * k + 2] > xlim;
    }
    return ng;
}

static int cro_selftest(void)
{
    const size_t nu = 70, nv = 60, vol = (size_t)CROT_N * CROT_N * CROT_N;
    CloseupRidgegrowOpts o;
    CloseupRidgegrowGrid g;
    CloseupRidgegrowStats st;
    CrotBand band;
    size_t ng = 0, on = 0, beyond = 0, ntarget = 0, k = 0;
    int fails = 0, scene = 0;
    CloseupRidgegrowOpts_default(&o);
    o.method = 1;
    memset(&g, 0, sizeof g);
    band.v = (uint8_t *)malloc(vol);
    if (!band.v) { fprintf(stderr, "[closeup_ridgegrow] ordered selftest: memory\n"); return 1; }
    for (scene = 1; scene <= 5 && !fails; scene++) {
        CrotSheet f = scene <= 3 ? crot_part : scene == 4 ? crot_jog : crot_stack;
        /* the known strips: x in [20, 40) (inside the contact), and / or [130, 150) (the clean side) */
        const double ka0 = scene == 2 ? 130.0 : 20.0, ka1 = scene == 2 ? 150.0 : 40.0;
        const double kb0 = scene == 3 ? 130.0 : 0.0, kb1 = scene == 3 ? 150.0 : 0.0;
        int w = 0;
        memset(band.v, 0, vol);
        for (w = 0; w < (scene <= 4 ? 2 : 5); w++) crot_paint(band.v, f, w, 4, CROT_N - 5, scene == 5 ? 64u : 0u);
        if (crot_grid(&g, nu, nv, f, ka0, ka1, kb0, kb1) != 0) { fails++; break; }
        ntarget = 0;
        for (k = 0; k < g.W * g.H; k++) ntarget += g.target[k] != 0;
        if (CloseupRidgegrow_run(&g, crot_band, &band, &o, &st) != 0) { fails++; CloseupRidgegrowGrid_free(&g); break; }
        ng = crot_count(&g, f, scene == 5 ? 1.5 : 2.0, 100.0, &on, &beyond);
        if (scene == 1) {
            /* from inside the contact: it fills the contact (x < 70: 15 columns right of the strip, 10 left) and stops at
             * the parting -- nothing past x = 100, where the wraps are 7 vox apart, and nothing off the main sheet's 2 vox */
            if (ng < 20 * nv || beyond != 0 || on != ng || st.appeared == 0) {
                fprintf(stderr, "[closeup_ridgegrow] ordered selftest 1 (a parting seen from the contact): %zu grown, %zu within 2 vox of "
                                "the main sheet, %zu past x = 100, %zu cells waiting on an appeared sheet\n", ng, on, beyond, st.appeared);
                fails++;
            }
        } else if (scene == 2 || scene == 3) {
            /* from the clean side (2) or from both (3): through the parting, all on the main sheet */
            if ((double)ng < 0.93 * (double)ntarget || on != ng) {
                fprintf(stderr, "[closeup_ridgegrow] ordered selftest %d (a parting %s): %zu of %zu grown, %zu within 2 vox of the main "
                                "sheet; waiting: %zu appeared, %zu ambiguous, %zu fused, %zu no band, %zu steps\n", scene,
                        scene == 2 ? "seen from the clean side" : "between two known strips", ng, ntarget, on, st.appeared, st.ambiguous,
                        st.fused, st.noband, st.metric);
                fails++;
            }
        } else if (scene == 4) {
            if ((double)ng < 0.95 * (double)ntarget || on != ng) {
                fprintf(stderr, "[closeup_ridgegrow] ordered selftest 4 (a 1.5-vox jog of the stack): %zu of %zu grown, %zu within 2 vox of "
                                "the sheet; waiting: %zu appeared, %zu ambiguous, %zu no band, %zu steps\n", ng, ntarget, on, st.appeared,
                        st.ambiguous, st.noband, st.metric);
                fails++;
            }
        } else if ((double)ng < 0.90 * (double)ntarget || on != ng) {
            fprintf(stderr, "[closeup_ridgegrow] ordered selftest 5 (five sheets 4.5 vox apart, a quarter of the band missing): %zu of %zu "
                            "grown, %zu within 1.5 vox of its own sheet; waiting: %zu appeared, %zu ambiguous, %zu fused, %zu no band, "
                            "%zu steps\n", ng, ntarget, on, st.appeared, st.ambiguous, st.fused, st.noband, st.metric);
            fails++;
        }
        CloseupRidgegrowGrid_free(&g);
    }
    free(band.v);
    if (!fails) {   /* scene 6: the U-bend (radius CRT_R) with the concentric sheet 4.5 vox outside, the known leg its first CRT_L of arc */
        const double pi = 3.14159265358979323846, smax = 2.0 * CRT_L + CRT_R * pi;
        const size_t nuu = (size_t)(smax / 2.0), nvv = 20;
        CrtBand ub;
        size_t i = 0, j = 0, n = 0, on_true = 0, on_off = 0;
        ub.v = (uint8_t *)calloc((size_t)CRT_N * CRT_N * CRT_N, 1);
        memset(&g, 0, sizeof g);
        g.W = nuu + 2 * CROT_PAD; g.H = nvv + 2 * CROT_PAD; g.cell = 2.0; g.u0 = -2.0 * CROT_PAD; g.v0 = 40.0 - 2.0 * CROT_PAD;
        n = g.W * g.H;
        g.state = (uint8_t *)calloc(n, 1); g.target = (uint8_t *)calloc(n, 1);
        g.pos = (float *)calloc(n * 3, sizeof *g.pos); g.ring = (int32_t *)malloc(n * sizeof *g.ring);
        if (!ub.v || !g.state || !g.target || !g.pos || !g.ring) { free(ub.v); CloseupRidgegrowGrid_free(&g); return 1; }
        crt_paint(ub.v, 0.0, smax, 20, 100);
        crt_paint(ub.v, 4.5, smax, 20, 100);
        ntarget = 0;
        for (j = CROT_PAD; j < CROT_PAD + nvv; j++)
            for (i = CROT_PAD; i < CROT_PAD + nuu; i++) {
                const size_t c = j * g.W + i;
                const double s = g.u0 + ((double)i + 0.5) * g.cell, y = g.v0 + ((double)j + 0.5) * g.cell;
                g.ring[c] = -1;
                if (s <= CRT_L) {
                    double z = 0.0, x = 0.0;
                    crt_point(s, 0.0, &z, &x);
                    g.state[c] = 1; g.pos[3 * c] = (float)z; g.pos[3 * c + 1] = (float)y; g.pos[3 * c + 2] = (float)x;
                } else { g.target[c] = 1; ntarget++; }
            }
        if (CloseupRidgegrow_run(&g, crt_band, &ub, &o, &st) != 0) fails++;
        ng = 0;
        for (k = 0; k < n && !fails; k++) {
            double best0 = 1e9, best1 = 1e9, s = 0.0;
            if (g.state[k] != 2) continue;
            ng++;
            for (s = -CRT_PAINT; s <= smax + CRT_PAINT; s += 0.05) {
                double z = 0.0, x = 0.0, d = 0.0;
                crt_point(s, 0.0, &z, &x);
                d = sqrt((g.pos[3 * k] - z) * (g.pos[3 * k] - z) + (g.pos[3 * k + 2] - x) * (g.pos[3 * k + 2] - x));
                if (d < best0) best0 = d;
                crt_point(s, 4.5, &z, &x);
                d = sqrt((g.pos[3 * k] - z) * (g.pos[3 * k] - z) + (g.pos[3 * k + 2] - x) * (g.pos[3 * k + 2] - x));
                if (d < best1) best1 = d;
            }
            on_true += best0 <= 1.0; on_off += best1 <= 1.5;
        }
        if (!fails && ((double)ng < 0.85 * (double)ntarget || on_true != ng || on_off != 0)) {
            fprintf(stderr, "[closeup_ridgegrow] ordered selftest 6 (the U-bend and its concentric sheet): %zu of %zu grown, %zu on the "
                            "sheet, %zu on the concentric one; waiting: %zu appeared, %zu ambiguous, %zu fused, %zu no band, %zu steps, "
                            "%zu short advance\n", ng, ntarget, on_true, on_off, st.appeared, st.ambiguous, st.fused, st.noband, st.metric,
                    st.advance);
            fails++;
        }
        free(ub.v);
        CloseupRidgegrowGrid_free(&g);
    }
    if (!fails) {   /* scene 7: the "near" target -- a known frame (cells 20..59 square, a hole 32..47 inside it): every empty cell
                     * within 6 cells of the frame is a target, inside the hole and outside alike, and none beyond */
        const size_t Wn = 80, Hn = 80, nn = Wn * Hn;
        uint8_t *cov = (uint8_t *)calloc(nn, 1);
        size_t i = 0, j = 0, in_hole = 0, outside = 0, past = 0, on_cov = 0, got = 0;
        memset(&g, 0, sizeof g);
        g.W = Wn; g.H = Hn; g.cell = 2.0;
        g.state = (uint8_t *)calloc(nn, 1); g.target = (uint8_t *)calloc(nn, 1);
        g.pos = (float *)calloc(nn * 3, sizeof *g.pos); g.ring = (int32_t *)malloc(nn * sizeof *g.ring);
        if (!cov || !g.state || !g.target || !g.pos || !g.ring) { free(cov); CloseupRidgegrowGrid_free(&g); return 1; }
        for (j = 20; j < 60; j++)
            for (i = 20; i < 60; i++)
                if (i < 32 || i >= 48 || j < 32 || j >= 48) { cov[j * Wn + i] = 1; g.state[j * Wn + i] = 1; }
        got = CloseupRidgegrow_target_near(&g, cov, 0, 12.0);
        for (j = 0; j < Hn; j++)
            for (i = 0; i < Wn; i++) {
                const size_t c = j * Wn + i;
                const int hole = i >= 32 && i < 48 && j >= 32 && j < 48, out = i < 20 || i >= 60 || j < 20 || j >= 60;
                const long dx = i < 20 ? 20 - (long)i : i >= 60 ? (long)i - 59 : 0, dy = j < 20 ? 20 - (long)j : j >= 60 ? (long)j - 59 : 0;
                if (!g.target[c]) continue;
                on_cov += cov[c] != 0;
                if (cov[c]) continue;
                in_hole += hole; outside += out;
                past += out && (dx > 7 || dy > 7);
            }
        if (got == (size_t)-1 || in_hole < 150 || outside < 800 || past != 0 || got != in_hole + outside) {
            fprintf(stderr, "[closeup_ridgegrow] ordered selftest 7 (the near target): %zu target cells off the coverage, %zu in the hole, "
                            "%zu outside, %zu beyond the bound\n", got, in_hole, outside, past);
            fails++;
        }
        (void)on_cov;
        free(cov);
        CloseupRidgegrowGrid_free(&g);
    }
    if (!fails) {   /* scene 8: the stretched-face guard -- two data triangles on z = 60: one 12 x 12 on the canvas and in 3-D, one
                     * 40 x 40 on the canvas over a 2 x 2 patch of 3-D (a membrane over a seam).  Unguarded both give known
                     * cells; with a guard of 4 only the first does */
        const float tv[18] = { 60, 10, 10,  60, 10, 22,  60, 22, 10,     60, 50, 50,  60, 50, 52,  60, 52, 50 };
        const double tu[12] = { 10, 10,  22, 10,  10, 22,     50, 50,  90, 50,  50, 90 };
        const int32_t tf[6] = { 0, 1, 2,  3, 4, 5 };
        const uint8_t td[6] = { 1, 1, 1, 1, 1, 1 };
        size_t known[2] = { 0, 0 }, mem[2] = { 0, 0 };
        int pass = 0;
        for (pass = 0; pass < 2 && !fails; pass++) {
            if (CloseupRidgegrow_raster_guarded(tv, tu, 6, tf, 2, td, 2.0, 0.0, pass ? 4.0 : 0.0, &g) != 0) { fails++; break; }
            for (k = 0; k < g.W * g.H; k++) {
                const double cu = g.u0 + ((double)(k % g.W) + 0.5) * g.cell;
                if (g.state[k] != 1) continue;
                known[pass]++;
                mem[pass] += cu > 40.0;
            }
            CloseupRidgegrowGrid_free(&g);
        }
        if (!fails && (known[0] < 100 || mem[0] < 100 || mem[1] != 0 || known[1] != known[0] - mem[0])) {
            fprintf(stderr, "[closeup_ridgegrow] ordered selftest 8 (the stretched-face guard): unguarded %zu known cells (%zu on the "
                            "membrane), guarded %zu (%zu on the membrane)\n", known[0], mem[0], known[1], mem[1]);
            fails++;
        }
    }
    if (!fails) {   /* scene 9: the interior target -- a known square (cells 20..99) with a hole (40..55 square), a crack 2 cells
                     * wide from the hole out to the left rim (rows 46..47, columns 20..39) and a bay 24 cells wide open to the
                     * top (columns 64..87, rows 20..59).  Sealed by 4 cells: the hole and the crack are the target, the bay
                     * and the outside are not */
        const size_t Wn = 120, Hn = 120, nn = Wn * Hn;
        size_t i = 0, j = 0, hole = 0, crack = 0, bay = 0, outside = 0, got = 0;
        memset(&g, 0, sizeof g);
        g.W = Wn; g.H = Hn; g.cell = 2.0;
        g.state = (uint8_t *)calloc(nn, 1); g.target = (uint8_t *)calloc(nn, 1);
        g.pos = (float *)calloc(nn * 3, sizeof *g.pos); g.ring = (int32_t *)malloc(nn * sizeof *g.ring);
        if (!g.state || !g.target || !g.pos || !g.ring) { CloseupRidgegrowGrid_free(&g); return 1; }
        for (j = 20; j < 100; j++)
            for (i = 20; i < 100; i++) {
                const int in_hole = i >= 40 && i < 56 && j >= 40 && j < 56, in_crack = j >= 46 && j < 48 && i < 40;
                const int in_bay = i >= 64 && i < 88 && j < 60;
                if (!in_hole && !in_crack && !in_bay) g.state[j * Wn + i] = 1;
            }
        got = CloseupRidgegrow_target_interior(&g, NULL, 4);
        for (j = 0; j < Hn; j++)
            for (i = 0; i < Wn; i++) {
                if (!g.target[j * Wn + i]) continue;
                if (i >= 40 && i < 56 && j >= 40 && j < 56) hole++;
                else if (j >= 46 && j < 48 && i >= 20 && i < 40) crack++;
                else if (i >= 64 && i < 88 && j >= 20 && j < 60) bay++;
                else outside++;
            }
        if (got == (size_t)-1 || hole != 256 || crack < 36 || crack > 40 || bay > 24 * 4 || outside != 0) {   /* the crack's mouth: its last cell or two lie on the closed hull's own edge */
            fprintf(stderr, "[closeup_ridgegrow] ordered selftest 9 (the interior target): %zu target cells: %zu of the hole's 256, %zu of "
                            "the crack's 40, %zu in the bay (its sealed mouth: at most 96), %zu outside\n", got, hole, crack, bay, outside);
            fails++;
        }
        if (!fails) {   /* a footprint across the bay's mouth (rows 20..23): the bay is then a hole of the footprint, a target whole */
            uint8_t *fp = (uint8_t *)calloc(nn, 1);
            size_t inbay = 0;
            if (!fp) { CloseupRidgegrowGrid_free(&g); return 1; }
            for (j = 20; j < 24; j++) for (i = 64; i < 88; i++) fp[j * Wn + i] = 1;
            got = CloseupRidgegrow_target_interior(&g, fp, 4);
            for (j = 20; j < 60; j++) for (i = 64; i < 88; i++) inbay += g.target[j * Wn + i] != 0;
            if (got == (size_t)-1 || inbay != 24 * 40) {
                fprintf(stderr, "[closeup_ridgegrow] ordered selftest 9 (the interior target with a footprint): %zu of the bay's 960 cells\n", inbay);
                fails++;
            }
            free(fp);
        }
        CloseupRidgegrowGrid_free(&g);
    }
    if (!fails) {   /* scene 9b: the distance transform behind the seal, against brute force on a scattered raster (and on an
                     * empty one: every cell far) */
        const size_t Wn = 37, Hn = 29, nn = Wn * Hn;
        uint8_t *mk = (uint8_t *)calloc(nn, 1);
        int32_t *d2 = (int32_t *)malloc(nn * sizeof *d2);
        size_t e = 0, e2 = 0, wrong = 0, nfar = 0;
        uint32_t seed = 12345u;
        if (!mk || !d2) { free(mk); free(d2); return 1; }
        if (cr_edt2(mk, Wn, Hn, d2) != 0) wrong++;
        for (e = 0; e < nn; e++) nfar += d2[e] == CR_EDT_FAR;
        for (e = 0; e < nn; e++) { seed = seed * 1664525u + 1013904223u; mk[e] = (uint8_t)((seed >> 24) < 9u); }
        if (cr_edt2(mk, Wn, Hn, d2) != 0) wrong++;
        for (e = 0; e < nn; e++) {
            const long i = (long)(e % Wn), j = (long)(e / Wn);
            long best = LONG_MAX;
            for (e2 = 0; e2 < nn; e2++) {
                const long di = (long)(e2 % Wn) - i, dj = (long)(e2 / Wn) - j;
                if (mk[e2] && di * di + dj * dj < best) best = di * di + dj * dj;
            }
            wrong += (long)d2[e] != best;
        }
        free(mk); free(d2);
        if (wrong || nfar != nn) {
            fprintf(stderr, "[closeup_ridgegrow] ordered selftest 9b (the seal's distance transform): %zu cells differ from brute force; an "
                            "empty raster has %zu of %zu cells far\n", wrong, nfar, nn);
            fails++;
        }
    }
    if (!fails) {   /* scene 9c: a seal wider than the raster's margin -- a known square (cells 20..219 of a 240 x 240 raster: a
                     * margin of 20) with a bay 60 cells wide and 120 deep open to the top (columns 80..139, rows 20..139) and a
                     * hole (150..189 square).  Sealed by 40 cells (a disc): the hole is a target whole; so is the bay from 14
                     * rows below its mouth on (the disc resting on the mouth's two corners dips 40 - sqrt(40^2 - 30^2) = 13.5
                     * cells in), and the middle of its mouth row is not; nothing outside the square is.  The closing before
                     * 2026-11-11 ran inside the raster and lost the bay's first 20 rows whole.  Sealed by 0: the hole alone */
        const size_t Wn = 240, Hn = 240, nn = Wn * Hn;
        size_t i = 0, j = 0, hole = 0, deep = 0, mouth = 0, outside = 0, got = 0, hole0 = 0, other0 = 0;
        memset(&g, 0, sizeof g);
        g.W = Wn; g.H = Hn; g.cell = 2.0;
        g.state = (uint8_t *)calloc(nn, 1); g.target = (uint8_t *)calloc(nn, 1);
        g.pos = (float *)calloc(nn * 3, sizeof *g.pos); g.ring = (int32_t *)malloc(nn * sizeof *g.ring);
        if (!g.state || !g.target || !g.pos || !g.ring) { CloseupRidgegrowGrid_free(&g); return 1; }
        for (j = 20; j < 220; j++)
            for (i = 20; i < 220; i++) {
                const int in_hole = i >= 150 && i < 190 && j >= 150 && j < 190, in_bay = i >= 80 && i < 140 && j < 140;
                if (!in_hole && !in_bay) g.state[j * Wn + i] = 1;
            }
        got = CloseupRidgegrow_target_interior(&g, NULL, 40);
        for (j = 0; j < Hn; j++)
            for (i = 0; i < Wn; i++) {
                if (!g.target[j * Wn + i]) continue;
                if (i >= 150 && i < 190 && j >= 150 && j < 190) hole++;
                else if (i >= 80 && i < 140 && j >= 34 && j < 140) deep++;
                else if (i >= 80 && i < 140 && j >= 20 && j < 34) mouth++;
                else outside++;
            }
        if (got == (size_t)-1 || hole != 1600 || deep != 60 * 106 || g.target[20 * Wn + 110] || mouth >= 60 * 14 || outside != 0) {
            fprintf(stderr, "[closeup_ridgegrow] ordered selftest 9c (a seal wider than the raster's margin): %zu target cells: %zu of the "
                            "hole's 1600, %zu of the bay's 6360 from row 34 on, %zu of its first 840 (the mouth row's middle %s), %zu "
                            "outside\n", got, hole, deep, mouth, g.target[20 * Wn + 110] ? "a target" : "not", outside);
            fails++;
        }
        got = CloseupRidgegrow_target_interior(&g, NULL, 0);
        for (j = 0; j < Hn; j++)
            for (i = 0; i < Wn; i++) {
                if (!g.target[j * Wn + i]) continue;
                if (i >= 150 && i < 190 && j >= 150 && j < 190) hole0++; else other0++;
            }
        if (!fails && (got != 1600 || hole0 != 1600 || other0 != 0 || CloseupRidgegrow_target_interior(&g, NULL, -1) != (size_t)-1)) {
            fprintf(stderr, "[closeup_ridgegrow] ordered selftest 9c (no seal): %zu target cells, %zu in the hole, %zu elsewhere; or a "
                            "negative seal was taken\n", got, hole0, other0);
            fails++;
        }
        CloseupRidgegrowGrid_free(&g);
    }
    if (!fails) {   /* scene 9d: what the surface faces itself across.  Pass 0, scene 9c's square, bay (60 wide, 120 deep) and
                     * hole, no seal: with shores up to 80 cells apart facing each other the bay is a target whole, from its
                     * mouth row on, and nothing above the mouth or outside the square is; up to 50 apart, only the bay's two
                     * inner corners are (a line from a wall to the floor), not the middle of its mouth; the enclosed hole
                     * always.  Pass 1, a chamber 120 x 120 (cells 60..179) open to the top through a neck 20 wide (columns
                     * 110..129, rows 20..59): facing 30 takes the neck, and the chamber it then encloses whole; facing 0
                     * nothing (the chamber is open to the outside) */
        const size_t Wn = 240, Hn = 240, nn = Wn * Hn;
        int pass = 0;
        for (pass = 0; pass < 2 && !fails; pass++) {
            size_t i = 0, j = 0, bay = 0, hole = 0, outside = 0, got = 0, got2 = 0, bay2 = 0;
            memset(&g, 0, sizeof g);
            g.W = Wn; g.H = Hn; g.cell = 2.0;
            g.state = (uint8_t *)calloc(nn, 1); g.target = (uint8_t *)calloc(nn, 1);
            g.pos = (float *)calloc(nn * 3, sizeof *g.pos); g.ring = (int32_t *)malloc(nn * sizeof *g.ring);
            if (!g.state || !g.target || !g.pos || !g.ring) { CloseupRidgegrowGrid_free(&g); return 1; }
            for (j = 20; j < 220; j++)
                for (i = 20; i < 220; i++) {
                    const int empty = pass == 0 ? (i >= 150 && i < 190 && j >= 150 && j < 190) || (i >= 80 && i < 140 && j < 140)
                                                : (i >= 60 && i < 180 && j >= 60 && j < 180) || (i >= 110 && i < 130 && j < 60);
                    if (!empty) g.state[j * Wn + i] = 1;
                }
            got = CloseupRidgegrow_target_interior_facing(&g, NULL, 0, pass == 0 ? 80 : 30);
            for (j = 0; j < Hn; j++)
                for (i = 0; i < Wn; i++) {
                    if (!g.target[j * Wn + i]) continue;
                    if (pass == 0 && i >= 150 && i < 190 && j >= 150 && j < 190) hole++;
                    else if (pass == 0 && i >= 80 && i < 140 && j >= 20 && j < 140) bay++;
                    else if (pass == 1 && ((i >= 60 && i < 180 && j >= 60 && j < 180) || (i >= 110 && i < 130 && j >= 20 && j < 60))) bay++;
                    else outside++;
                }
            got2 = CloseupRidgegrow_target_interior_facing(&g, NULL, 0, pass == 0 ? 50 : 0);
            for (j = 20; j < 140 && pass == 0; j++) for (i = 80; i < 140; i++) bay2 += g.target[j * Wn + i] != 0;
            if (pass == 0 && (got == (size_t)-1 || bay != 60 * 120 || hole != 1600 || outside != 0 || got2 == (size_t)-1 || bay2 <= 500 || bay2 >= 3600 ||
                              g.target[20 * Wn + 110] || !g.target[139 * Wn + 80] || !g.target[139 * Wn + 139] || got2 != bay2 + 1600)) {
                fprintf(stderr, "[closeup_ridgegrow] ordered selftest 9d (facing shores): within 80 cells %zu of the bay's 7200, %zu of the hole's "
                                "1600, %zu outside; within 50 cells %zu bay cells (its two inner corners: 500..3600), %zu target cells in all\n",
                        bay, hole, outside, bay2, got2);
                fails++;
            }
            if (pass == 1 && (got != 120 * 120 + 20 * 40 || bay != got || outside != 0 || got2 != 0 ||
                              CloseupRidgegrow_target_interior_facing(&g, NULL, 0, -1) != (size_t)-1)) {
                fprintf(stderr, "[closeup_ridgegrow] ordered selftest 9d (a chamber behind a neck): %zu target cells, %zu in the chamber and "
                                "its neck (15200), %zu outside; with no facing %zu (0)\n", got, bay, outside, got2);
                fails++;
            }
            CloseupRidgegrowGrid_free(&g);
        }
    }
    if (!fails) {   /* scene 10: the closing -- known strips at z = 60 (columns 4..27) and z = 68 (columns 30..55), rows 4..35, a
                     * crack of 2 cells between them (a step of 8 vox) and a hole of 4 x 4 cells in the lower strip.  Pass 0,
                     * no relaxation: every target cell is membrane, the hole continues its plane exactly, the crack lies
                     * between the levels, its pairs are 1.67 cells long (1.78 at its two open ends, whose cells a no-flux end
                     * draws inward along the crack).  Pass 1, relaxed to a slope of 0.6: the ramp widens by two columns a
                     * side (3 solves, 4 x 32 known cells released), no step between neighbours is over 0.6 x the cell, the
                     * strips beyond are untouched, and the patch leaves no face out.  Both: the known cells next to the
                     * membrane are its rim (state 5, where they were, marked for the caller) */
        const size_t Wn = 60, Hn = 40, nn = Wn * Hn;
        int pass = 0;
        for (pass = 0; pass < 2 && !fails; pass++) {
            CloseupRidgegrowCloseStats cs;
            uint8_t *rel = (uint8_t *)calloc(nn, 1);
            size_t i = 0, j = 0, bad_hole = 0, bad_crack = 0, not_closed = 0, moved = 0, nrel = 0, long_pairs = 0, quads = 0, pnv = 0, pnf = 0;
            size_t rim = 0, bad_rim = 0;
            float *pv = NULL;
            double *puv = NULL;
            int32_t *pf = NULL;
            memset(&g, 0, sizeof g); memset(&cs, 0, sizeof cs);
            g.W = Wn; g.H = Hn; g.cell = 2.0;
            g.state = (uint8_t *)calloc(nn, 1); g.target = (uint8_t *)calloc(nn, 1);
            g.pos = (float *)calloc(nn * 3, sizeof *g.pos); g.ring = (int32_t *)malloc(nn * sizeof *g.ring);
            if (!rel || !g.state || !g.target || !g.pos || !g.ring) { free(rel); CloseupRidgegrowGrid_free(&g); return 1; }
            for (j = 4; j < 36; j++)
                for (i = 4; i < 56; i++) {
                    const size_t q = j * Wn + i;
                    const int crack = i == 28 || i == 29, hole = i >= 10 && i < 14 && j >= 10 && j < 14;
                    if (crack || hole) { g.target[q] = 1; continue; }
                    g.state[q] = 1;
                    g.pos[3 * q] = i < 28 ? 60.0f : 68.0f;
                    g.pos[3 * q + 1] = (float)(((double)j + 0.5) * 2.0); g.pos[3 * q + 2] = (float)(((double)i + 0.5) * 2.0);
                }
            if (CloseupRidgegrow_close(&g, pass ? 0.6 : 0.0, 12, rel, &cs) != 0) { fails++; free(rel); CloseupRidgegrowGrid_free(&g); break; }
            for (j = 4; j < 36; j++)
                for (i = 4; i < 56; i++) {
                    const size_t q = j * Wn + i;
                    const float *p = &g.pos[3 * q];
                    nrel += rel[q];
                    if (i >= 10 && i < 14 && j >= 10 && j < 14) {
                        not_closed += g.state[q] != 4;
                        bad_hole += fabs((double)p[0] - 60.0) > 1e-3 || fabs((double)p[1] - ((double)j + 0.5) * 2.0) > 1e-3 ||
                                    fabs((double)p[2] - ((double)i + 0.5) * 2.0) > 1e-3;
                    } else if (i == 28 || i == 29) {
                        not_closed += g.state[q] != 4;
                        bad_crack += !(p[0] > 60.5f && p[0] < 67.5f);
                    } else if (g.state[q] == 4) {      /* a known cell released into the membrane: only beside the crack */
                        moved += i < 26 || i >= 32;
                    } else {                           /* a known cell that stayed: where it was, the rim marked */
                        const size_t nb8[8] = { q - 1, q + 1, q - Wn, q + Wn, q - Wn - 1, q - Wn + 1, q + Wn - 1, q + Wn + 1 };
                        int c8 = 0, beside = 0;
                        for (c8 = 0; c8 < 8; c8++) beside |= g.state[nb8[c8]] == 4;
                        moved += fabs((double)p[0] - (i < 28 ? 60.0 : 68.0)) > 1e-6 || (g.state[q] != 1 && g.state[q] != 5);
                        rim += g.state[q] == 5;
                        bad_rim += (g.state[q] == 5) != beside || (rel[q] != 0) != beside;
                    }
                    if (i + 1 < 56 && g.state[q] && g.state[q + 1] && (g.state[q] == 4 || g.state[q + 1] == 4)) {
                        const double dz = (double)p[0] - g.pos[3 * (q + 1)];
                        long_pairs += fabs(dz) > 0.6 * 2.0 + 1e-4;
                    }
                }
            for (j = 0; j + 1 < Hn; j++)
                for (i = 0; i + 1 < Wn; i++) {
                    const size_t a = j * Wn + i;
                    const uint8_t *s4 = g.state;
                    if (!s4[a] || !s4[a + 1] || !s4[a + Wn] || !s4[a + Wn + 1]) continue;
                    quads += s4[a] >= 2 || s4[a + 1] >= 2 || s4[a + Wn] >= 2 || s4[a + Wn + 1] >= 2;
                }
            if (CloseupRidgegrow_patch(&g, &pv, &puv, &pnv, &pf, &pnf) != 0) { fails++; free(rel); CloseupRidgegrowGrid_free(&g); break; }
            free(pv); free(puv); free(pf);
            if (not_closed || bad_hole || bad_crack || moved || bad_rim || rim != cs.rim || rim == 0 || cs.components_unsolved || pnf != 2 * quads ||
                (pass == 0 && (cs.closed != 2 * 32 + 16 || cs.rounds != 1 || nrel != rim || !(cs.stretch_max > 1.6 && cs.stretch_max < 1.85))) ||
                (pass == 1 && (cs.rounds != 3 || cs.released_known != 4 * 32 || nrel != 4 * 32 + rim || cs.released_grown != 0 || cs.steep != 0 ||
                               cs.steep_first == 0 || long_pairs != 0 || cs.closed != 6 * 32 + 16 || !(cs.stretch_max < 1.7))))   /* the longest pairs are the open ends', drawn inward along the crack */ {
                fprintf(stderr, "[closeup_ridgegrow] ordered selftest 10 (the closing), pass %d: %zu closed in %d solves (%zu not closed), "
                                "hole off its plane %zu, crack cells outside the levels %zu, cells beyond moved %zu, rim %zu (%zu counted, %zu "
                                "wrong), released %zu known (%zu marked) + %zu grown, pairs over the bound first %zu, last %zu (%zu counted), longest %.3f, unsolved "
                                "%zu, patch faces %zu for %zu blocks\n", pass, cs.closed, cs.rounds, not_closed, bad_hole, bad_crack, moved,
                        cs.rim, rim, bad_rim, cs.released_known, nrel, cs.released_grown, cs.steep_first, cs.steep, long_pairs, cs.stretch_max,
                        cs.components_unsolved, pnf, quads);
                fails++;
            }
            free(rel);
            CloseupRidgegrowGrid_free(&g);
        }
    }
    if (fails) { fprintf(stderr, "[closeup_ridgegrow] ordered selftest: FAILED\n"); return 1; }
    fprintf(stderr, "[closeup_ridgegrow] ordered selftest: ok (from inside a contact of two wraps the growth stops where they part, on "
                    "neither branch; from the clean side and between two known strips it runs through on its own sheet; it crosses a "
                    "1.5-vox jog of the stack; among five sheets 4.5 vox apart with a quarter of the band missing it stays on its own; "
                    "round a U-bend it never takes the concentric sheet; the near target takes every empty cell within its bound of the surface, in "
                    "holes and outside; a face stretched over a seam gives no known cells under the guard; the interior target is the holes and "
                    "cracks a surface encloses, not its bays; its seal is a disc, exact past the raster's margin; shores that face each "
                    "other take their bay in up to the line across its mouth, with what that encloses; the closing spans every target cell, a hole on its plane, and "
                    "relaxed a step is a ramp within its slope)\n");
    return 0;
}
