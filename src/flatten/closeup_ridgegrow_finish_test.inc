/* Completion and target-composition regressions, independent of F0 or real data. */
static int cr_finish_check(int ok, const char *name)
{
    if (!ok) fprintf(stderr, "[closeup_ridgegrow] finish selftest FAILED: %s\n", name);
    return ok ? 0 : 1;
}

static int cr_finish_grid(CloseupRidgegrowGrid *g, size_t w, size_t h)
{
    const size_t n = w * h;
    memset(g, 0, sizeof *g);
    g->W = w; g->H = h; g->cell = 2.0;
    g->state = (uint8_t *)calloc(n, 1); g->target = (uint8_t *)calloc(n, 1);
    g->pos = (float *)calloc(3*n, sizeof(float)); g->ring = (int32_t *)calloc(n, sizeof(int32_t));
    if (!g->state || !g->target || !g->pos || !g->ring) { CloseupRidgegrowGrid_free(g); return -1; }
    return 0;
}

static int cr_finish_selftest(void)
{
    CloseupRidgegrowGrid g = {0};
    CloseupRidgegrowCloseStats s = {0};
    int fails = 0;
    fails += cr_finish_check(CloseupRidgegrow_close(NULL, 0.0, 0, NULL, &s) == -1, "null grid");
    g.cell = 2.0;
    fails += cr_finish_check(CloseupRidgegrow_close(&g, 0.0, 0, NULL, &s) == 0 && s.complete, "empty grid");
    fails += cr_finish_check(CloseupRidgegrow_close(&g, NAN, 0, NULL, &s) == -1, "nonfinite slope");
    fails += cr_finish_check(CloseupRidgegrow_close(&g, 0.0, -1, NULL, &s) == -1, "negative work budget");
    for (int pass = 0; pass < 2; pass++) {
        uint8_t released[50*28] = {0};
        int rc = 0;
        size_t wrong = 0;
        if (cr_finish_grid(&g, 50, 28)) return fails + 1;
        for (size_t j = 4; j < 24; j++) for (size_t i = 4; i < 46; i++) {
            const size_t k = j*g.W+i;
            if (i == 16 || i == 17) { g.target[k] = 1; continue; }
            if (i >= 32 && i < 38) continue;
            g.state[k] = 1;
            g.pos[3*k] = i < 16 ? 60.0f : i < 38 ? 68.0f : i < 42 ? 100.0f : 120.0f;
            g.pos[3*k+1] = (float)(2*j+1); g.pos[3*k+2] = (float)(2*i+1);
        }
        rc = CloseupRidgegrow_close(&g, 0.6, pass ? 0 : 1, released, &s);
        fails += cr_finish_check(pass ? rc == 0 && s.complete && !s.work_limit_reached && s.steep == 0 && s.rounds > 1 :
                                      rc == 1 && !s.complete && s.work_limit_reached && s.steep > 0,
                                 pass ? "measured convergence" : "work limit is unfinished");
        for (size_t j = 4; j < 24; j++) for (size_t i = 38; i < 46; i++) {
            const size_t k = j*g.W+i;
            wrong += g.state[k] != 1 || released[k] || g.target[k] ||
                     fabs(g.pos[3*k] - (i < 42 ? 100.0 : 120.0)) > 1e-6 ||
                     fabs(g.pos[3*k+1] - (double)(2*j+1)) > 1e-6 || fabs(g.pos[3*k+2] - (double)(2*i+1)) > 1e-6;
        }
        fails += cr_finish_check(wrong == 0, "unrelated stepped sheet stays exact");
        CloseupRidgegrowGrid_free(&g);
    }
    if (cr_finish_grid(&g, 9, 9)) return fails + 1;
    g.target[40] = 1;
    fails += cr_finish_check(CloseupRidgegrow_close(&g, 0.0, 0, NULL, &s) == 1 && !s.complete &&
                            s.remaining == 1 && s.components_unsolved == 1 && !g.state[40], "unanchored target is unfinished");
    g.state[10] = 1; g.pos[30] = NAN;
    fails += cr_finish_check(CloseupRidgegrow_close(&g, 1.0, 0, NULL, &s) == -1 && g.state[10] == 1 &&
                            isnan(g.pos[30]) && g.target[40] == 1, "invalid input remains unchanged");
    CloseupRidgegrowGrid_free(&g);
    if (cr_finish_grid(&g, 40, 40)) return fails + 1;
    for (size_t j = 6; j < 34; j++) for (size_t i = 6; i < 34; i++) {
        const size_t k = j*g.W+i;
        const int hole = i >= 10 && i < 15 && j >= 20 && j < 25;
        const int bay = i >= 22 && i < 30 && j < 22;
        g.state[k] = (uint8_t)(!hole && !bay);
        g.target[k] = (uint8_t)bay;
    }
    {
        const size_t expected = 8*16+25;
        size_t bad = 0;
        fails += cr_finish_check(CloseupRidgegrow_target_add_interior(&g, NULL, 0) == expected,
                                 "bay and enclosed hole form one target");
        fails += cr_finish_check(CloseupRidgegrow_target_add_interior(&g, NULL, 0) == expected,
                                 "target union is idempotent");
        for (size_t j = 0; j < g.H; j++) for (size_t i = 0; i < g.W; i++) {
            const int expected_cell = (i >= 10 && i < 15 && j >= 20 && j < 25) || (i >= 22 && i < 30 && j >= 6 && j < 22);
            bad += (g.target[j*g.W+i] != 0) != expected_cell;
        }
        fails += cr_finish_check(!bad, "union excludes exterior and known cells");
        fails += cr_finish_check(CloseupRidgegrow_target_add_interior(&g, NULL, -1) == SIZE_MAX,
                                 "invalid union rejected");
    }
    CloseupRidgegrowGrid_free(&g);
    fprintf(stderr, "[closeup_ridgegrow] finish selftest: %s\n", fails ? "FAILED" : "ok");
    return fails;
}
