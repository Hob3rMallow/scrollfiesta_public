/* asm_grow_lanes_test.inc -- (2026-12-26) the two lanes of the growth phase against what they promise */

typedef struct AglTest { double avail; } AglTest;                    /* what the guard is told; fixed while a test runs */
static double agl_test_avail(void *ctx) { return ((const AglTest *)ctx)->avail; }

/* n pieces on nt threads, a small one held for `hold` ms and a large one for 40 times that; what was wrong is counted: every place once, each lane in its order, neither lane past its room, the counters back at nothing */
static int agl_test_run(const double *grid, const double *area, const size_t *seq, size_t n, double budget, double reserve, AglTest *ctx, int nt, int hold, int lost, AglLanes *out)
{
    AlfBudget b; alf_budget_init(&b, budget); b.reserve = reserve; if (ctx) { b.avail = agl_test_avail; b.avail_ctx = ctx; }
    ApgInner pool; memset(&pool, 0, sizeof pool); pool.threads = nt; pool.waiting = (long)n; AglLanes q; agl_begin(&q, "1", &b, seq, grid, area, n, nt);
    long *place = malloc((n+1)*sizeof *place), *log = malloc((n+1)*sizeof *log), at = 0, i = 0; int fails = !q.on || !place || !log, failed = lost; double most[2] = {0, 0};
    if (!place || !log) { free(place); free(log); alf_budget_dispose(&b); return 1; }
    for (size_t k = 0; k <= n; k++) place[k] = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
    for (i = 0; i < (long)n; i++) {
        double need = -1; long p = agl_take(&q, &pool, &failed, &need);
#pragma omp critical(agl_test)
        {
            fails += p < 0 || p >= (long)n || (lost ? need != 0 : !(need == alf_grow_need(grid[seq[p < 0 ? 0 : p]], area[seq[p < 0 ? 0 : p]])));
            if (p >= 0 && p < (long)n) place[p]++;
            log[at++] = p;
        }
        ves_mutex_lock(&b.lock);
        for (int l = 0; l < 2; l++) if (q.run[l] > 1) most[l] = fmax(most[l], q.used[l]);
        ves_mutex_unlock(&b.lock);
        if (hold) ves_sleep_ms(p < q.big ? 40*hold : hold);
        agl_leave(&q, p, need);
    }
    for (size_t k = 0; k < n; k++) fails += place[k] != 1;
    if (nt == 1) { long last[2] = {-1, -1}; for (size_t k = 0; k < n; k++) { int l = log[k] >= q.big; fails += log[k] <= last[l]; last[l] = log[k]; } }
    fails += !(most[0] <= budget) || !(most[1] <= budget) || q.run[0] || q.run[1] || q.used[0] > 0 || q.used[1] > 0 || b.running || b.used > 0 || pool.parked || b.admitted != n || q.trimming;
    free(place); free(log); alf_budget_dispose(&b); *out = q; return fails;
}

static int agl_selftest(void)
{
    enum { NB = 12, NS = 400, N = NB+NS }; double grid[N], area[N]; size_t seq[N]; int fails[6] = {0, 0, 0, 0, 0, 0}; const double unit = 1e6; AglLanes q; size_t beside = 0; double held = 0;
    for (size_t k = 0; k < N; k++) { grid[k] = k < NB ? 40*unit : (k%50 == 7 ? .4*unit : .01*unit); area[k] = 0; seq[k] = k < NB ? NB-1-k : k; }     /* the lanes follow the dispatch, not the slots */
    double large = alf_grow_need(40*unit, 0);
    /* 1. room for two large pieces, 8 threads: the small ones run beside them */
    fails[0] = agl_test_run(grid, area, seq, N, 2.5*large, 0, NULL, 8, 1, 0, &q); fails[0] += q.big != NB; beside = q.beside;
#ifdef _OPENMP
    fails[0] += beside < 24;        /* six turns of two large pieces, 40 ms each, and six threads free meanwhile */
#endif
    /* 2. one thread; no large piece fits the budget: each runs when no other large one does */
    fails[1] = agl_test_run(grid, area, seq, N, .5*large, 0, NULL, 1, 0, 0, &q) + agl_test_run(grid, area, seq, N, .5*large, 0, NULL, 8, 0, 0, &q);
    /* 3. the measured memory leaves room for nothing: one piece at a time, no thread left waiting for good */
    { AglTest c = {1}; fails[2] = agl_test_run(grid, area, seq, 24, 2.5*large, 10, &c, 4, 0, 0, &q); }
    /* 4. a phase that failed hands out the rest at once, at no need */
    fails[3] = agl_test_run(grid, area, seq, N, 2.5*large, 0, NULL, 8, 0, 1, &q);
    /* 5. off unless asked for; a team of equal pieces is all large; none at all */
    { AlfBudget b; alf_budget_init(&b, 1); const char *off[] = {NULL, "", "0", "2", "11", "on"}; for (int k = 0; k < 6; k++) { agl_begin(&q, off[k], &b, seq, grid, area, N, 8); fails[4] += q.on; }
      double same[8]; size_t in[8]; for (size_t k = 0; k < 8; k++) { same[k] = 5; in[k] = k; } agl_begin(&q, "1", &b, in, same, same, 8, 8); fails[4] += q.big != 8 || q.next[1] != 8;
      agl_begin(&q, "1", &b, in, same, same, 0, 8); fails[4] += q.big != 0 || q.n != 0; alf_budget_dispose(&b); }
    fails[4] += getenv("VESUVIUS_GJ_NODE_BYTES") ? 0 : !(fabs(agl_node_bytes()-(double)ASM_GROW_MATERIAL_NODE_BYTES) < 1e-9);
    /* 6. 200 MB in blocks of 100 kB, of which every tenth stays, as in a real phase: glibc keeps what is freed between those, and it goes back when asked.  (The blocks that stay
     * have to be of the same kind: small ones would go into old holes of a busy heap, and glibc returns a run of freed blocks that nothing divides by itself.) */
    { enum { M = 2000, EVERY = 10 }; const size_t each = 100000; char **p = calloc(M, sizeof *p); double went = 0; size_t made = 0;
      for (size_t k = 0; p && k < M; k++) { p[k] = malloc(each); if (p[k]) { memset(p[k], 1, each); made++; } }
      for (size_t k = 0; p && k < M; k++) if (k%EVERY != EVERY-1) { free(p[k]); p[k] = NULL; }
      went = agl_give_back(); fails[5] += !p || made != M;
#if defined(__GLIBC__)
      double again = agl_give_back(); fails[5] += !(went > 100e6) || again > 32e6; held = went/1e6;      /* nothing is left for a second time */
#else
      fails[5] += went > 0;
#endif
      for (size_t k = 0; p && k < M; k++) free(p[k]);
      free(p); }
    int all = fails[0]+fails[1]+fails[2]+fails[3]+fails[4]+fails[5];
    fprintf(stderr, "[layer fill selftest] lanes: small pieces beside waiting large ones (%zu of %d) %s, a piece past the budget %s, the measured guard %s, a lost phase %s, off by default %s, freed memory given back (%.0f MB) %s: %d failures\n",
            beside, NS, fails[0] ? "FAIL" : "ok", fails[1] ? "FAIL" : "ok", fails[2] ? "FAIL" : "ok", fails[3] ? "FAIL" : "ok", fails[4] ? "FAIL" : "ok", held, fails[5] ? "FAIL" : "ok", all);
    return all;
}
