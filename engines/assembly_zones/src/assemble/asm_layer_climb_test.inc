/* asm_layer_climb_test.inc -- (2026-12-25, vesuvius-c-a0) the unit tests of asm_layer_climb.inc. */

static int apg_test_zarr(const char *root, const uint8_t *vol);   /* asm_repair_layer_fill.inc's selftest volume */

/* papyrus in layers 10 vox apart that rise and fall by 5 vox along y: the layer through (z, y) */
static double ala_climb_test_wave(double y) { return 5*sin(2*ALA_PI*(y-64)/110); }

/* a patch y0 .. y1 by x0 .. x1 in steps of 3 vox, on layer `from` at y0 and on layer `to` at y1; flip winds its faces the other way */
static void ala_climb_test_patch(Arena_T arena, AsmChart *c, double from, double to, double y0, double y1, double x0, double x1, int flip)
{
    size_t ny = (size_t)((y1-y0)/3)+1, nx = (size_t)((x1-x0)/3)+1, at = 0; float *uv = ARENA_CALLOC(arena, 2*ny*nx, sizeof *uv);
    memset(c, 0, sizeof *c); c->parent = -1; c->uv = uv; c->nv = ny*nx; c->nf = 2*(ny-1)*(nx-1); c->area3d = (y1-y0)*(x1-x0);
    c->xyz = ARENA_ALLOC(arena, 3*c->nv*sizeof *c->xyz); c->faces = ARENA_ALLOC(arena, 3*c->nf*sizeof *c->faces);
    for (size_t j = 0; j < ny; j++) for (size_t i = 0; i < nx; i++) {
        double y = y0+(double)j*3, x = x0+(double)i*3; float *p = c->xyz+3*(j*nx+i);
        p[0] = (float)(from+(to-from)*(y-y0)/(y1-y0)+ala_climb_test_wave(y)); p[1] = (float)y; p[2] = (float)x;
    }
    for (size_t j = 0; j+1 < ny; j++) for (size_t i = 0; i+1 < nx; i++) {
        int32_t a = (int32_t)(j*nx+i), b = a+1, d = a+(int32_t)nx, e = d+1; const int32_t q[6] = {a, b, e, a, e, d};
        for (int k = 0; k < 6; k++) c->faces[at+(size_t)(flip ? 5-k : k)] = q[k];
        at += 6;
    }
}

static int ala_selftest_climb(void)
{
    Arena_T arena = Arena_new(); int fails = 0, saved_rejoin = ala_child_rejoin; char dir[1024], root[1100]; double got[2][6][5]; memset(got, 0, sizeof got);
    /* the formula on the first two joins of the published table (relations 0 and 1 of the PHerc0139 west box) */
    if (fabs(ala_climb_odds(-7.5696, 2.070, 1.732, .0198)-7.5032) > 2e-3 || fabs(ala_climb_odds(-6.1822, 2.575, -1.753, .07)-6.3337) > 2e-3) fails |= 1;
    if (ala_climb_odds(-5, NAN, NAN, NAN) != ala_climb_odds(-5, 2.5767, 1.5655, .0352) || ala_climb_odds(-50, 20, 30, 40) != ala_climb_odds(-9.2, 9, 9, 5)) fails |= 1;
    for (int k = 0; k < 90; k++) if (ala_climb_odds(-5, .1*(k+1), 1, .1) >= ala_climb_odds(-5, .1*k, 1, .1) || ala_climb_odds(-5, 2, .1*(k+1), .1) >= ala_climb_odds(-5, 2, .1*k, .1)) fails |= 1;   /* never surer for climbing more */
    AlaClimbNode two[4] = {{7, 1}, {0, 2}, {7, 1}, {0, 2}}, one[2] = {{3, 1}, {3, 1}};
    if (fabs(ala_climb_levels(two, 4)-7) > 1e-12 || fabs(ala_climb_levels(one, 2)) > 1e-12) fails |= 2;
    /* A; B goes on in its sheet; C in the next one, D the same wound the other way; E leaves the sheet inside; F is too small to measure */
    AlaRegroupTest t; ala_regroup_make(arena, &t, 6, 6, 0); uint8_t mask[6] = {1, 1, 1, 1, 1, 1}, *vol = malloc((size_t)128*128*128); AlaClimbTotal st[2];
    ala_climb_test_patch(arena, t.ch, 60, 60, 26, 62, 20, 104, 0); ala_climb_test_patch(arena, t.ch+1, 60, 60, 64, 100, 20, 104, 0); ala_climb_test_patch(arena, t.ch+2, 70, 70, 64, 100, 20, 104, 0);
    ala_climb_test_patch(arena, t.ch+3, 70, 70, 64, 100, 20, 104, 1); ala_climb_test_patch(arena, t.ch+4, 60, 70, 64, 100, 20, 104, 0); ala_climb_test_patch(arena, t.ch+5, 60, 60, 64, 67, 20, 23, 0);
    for (int c = 0; c < 6; c++) t.ch[c].id = c;
    for (int k = 0; k < 5; k++) ala_regroup_join(t.rel+k, 0, k+1, 0, 30, 84);
    ala_regroup_join(t.rel+5, 1, 2, 0, 30, 84); t.rel[5].continuity = ASM_CONT_CUT;      /* a patch's own cut is not asked */
    if (!vol || ves_selftest_dir(dir, sizeof dir, "layer_climb")) { free(vol); Arena_dispose(&arena); fprintf(stderr, "  layer assembly the climb (CLIMB): no scratch: FAIL\n"); return 1; }
    for (int z = 0; z < 128; z++) for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++) vol[((size_t)z*128+(size_t)y)*128+(size_t)x] = (uint8_t)lrint(110+90*cos(2*ALA_PI*(z-ala_climb_test_wave(y))/10));
    snprintf(root, sizeof root, "%s/ct.zarr", dir); ala_child_rejoin = 0; AlaStepWork none; memset(&none, 0, sizeof none); (void)none;
    if (apg_test_zarr(root, vol)) fails |= 4;
    free(vol);
    for (int k = 0; k < 2 && !(fails & 4); k++) {                                     /* one thread, four threads */
        if (ala_climb_measure(&t.run, mask, root, k ? 4 : 1, dir, st+k)) { fails |= 4; break; }
        for (int r = 0; r < 6; r++) got[k][r][0] = (double)ala_given.odds[r];
        char path[1200], line[512]; snprintf(path, sizeof path, "%s/layer_climb.csv", dir); FILE *fp = fopen(path, "rb"); int rows = 0; if (!fp) { fails |= 4; break; }
        while (fgets(line, sizeof line, fp)) {
            int r = 0, a = 0, b = 0, c = 0; double v[2] = {NAN, NAN}; int n = sscanf(line, "%d,%d,%d,%d,%lf,%lf", &r, &a, &b, &c, v, v+1);
            if (n >= 4 && r < 6) { rows++; got[k][r][1] = v[0]; got[k][r][2] = v[1]; if (c != 1) fails |= 8; }
        }
        fclose(fp); if (rows != 5) fails |= 8;
        if (ala_given_read(path, &t.run) || ala_given.known != 5) fails |= 8;          /* the table it writes serves as VESUVIUS_LAYER_ODDS */
        for (int r = 0; r < 5; r++) if (fabs((double)ala_given.odds[r]-got[k][r][0]) > 1e-3) fails |= 8;
        if (isfinite(got[k][5][0]) || isfinite(ala_given.odds[5])) fails |= 8;
    }
    ala_given_drop();
    if (!(fails & 4)) {
        double (*g)[5] = got[0]; if (memcmp(got[0], got[1], sizeof got[0])) { for (int r = 0; r < 6; r++) if (got[0][r][0] != got[1][r][0] && isfinite(got[0][r][0])) fails |= 16; }
        if (!(g[0][1] >= 0 && g[0][1] < 1.2) || !(fabs(g[0][2]) < .6)) fails |= 32;               /* the same sheet: level */
        if (!(g[1][1] > 8.4 && g[1][1] < 10.4) || !(fabs(g[1][2]) > 8.4 && fabs(g[1][2]) < 10.4)) fails |= 32;   /* the next one: a layer higher */
        if (fabs(g[2][1]-g[1][1]) > 1e-3 || fabs(g[2][2]-g[1][2]) > 1e-3) fails |= 32;            /* whichever way its faces are wound */
        if (!(g[3][1] > 4 && g[3][1] < g[1][1]) || !(fabs(g[3][2]) > 5 && fabs(g[3][2]) < fabs(g[1][2]))) fails |= 32;   /* leaving the sheet inside */
        if (st[0].joins != 5 || st[0].charts != 6 || st[0].cubes != 1 || !(g[0][0] > g[3][0]+1.5) || !(g[3][0] > g[1][0])) fails |= 64;
    }
    ala_child_rejoin = saved_rejoin; if (!fails) ves_selftest_clean(dir);
    fprintf(stderr, "  layer assembly does the papyrus run on across a join (CLIMB), off by default: on in its sheet %.2f vox (odds %.1f), in the next %.2f (%.1f), leaving it inside %.2f (%.1f), sheets 10 vox apart; %zu nodes, "
            "%zu of %zu joins measured, the same with 1 and 4 threads: %s (%d)\n", got[0][0][1], got[0][0][0], got[0][1][1], got[0][1][0], got[0][3][1], got[0][3][0], st[0].nodes, st[0].measured, st[0].joins, fails ? "FAIL" : "ok", fails);
    Arena_dispose(&arena); return fails != 0;
}
