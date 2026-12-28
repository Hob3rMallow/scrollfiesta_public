












#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
#define ALA_GATE_LENDS 1        /* the loops' own condition: their workers are the pool's jobs */
#else
#define ALA_GATE_LENDS 0
#endif

typedef struct AlaGate {
    size_t loop;                /* the loop it serves (arc_batch.index) */
    int total, left, running, off;
    double limit, base, budget, used, peak, waited_s;   /* bytes; seconds */
    size_t waits, alone;
    int *next;                  /* the waiting groups in the loop's order, a list of node = group+1: next[0] the first, 0 = end */
    double *need;               /* bytes a group is expected to need */
    double (*held)(void);       /* the memory the process holds now (NULL: not measured) */
    ves_mutex_t lock;
#ifdef _WIN32
    CONDITION_VARIABLE changed;
#else
    pthread_cond_t changed;
#endif
} AlaGate;
#ifdef _WIN32
static AlaGate ala_gate;        /* SRWLOCK_INIT and CONDITION_VARIABLE_INIT are all zero */
#else
static AlaGate ala_gate = { .lock = PTHREAD_MUTEX_INITIALIZER, .changed = PTHREAD_COND_INITIALIZER };
#endif

static double ala_gate_held(void) { size_t bytes = 0; return apr_process_bytes(&bytes) ? (double)bytes : 0; }

static void ala_gate_changed(AlaGate *g)
{
#ifdef _WIN32
    WakeAllConditionVariable(&g->changed);
#else
    pthread_cond_broadcast(&g->changed);
#endif
}
static void ala_gate_wait(AlaGate *g)      /* the lock is held on entry and on return */
{
#ifdef _WIN32
    SleepConditionVariableSRW(&g->changed, &g->lock, INFINITE, 0);
#else
    pthread_cond_wait(&g->changed, &g->lock);
#endif
}

/* a loop of `total` groups; the caller fills need[] before the first take.  -1 = no memory for the lists (nothing kept) */
static int ala_gate_open(AlaGate *g, int total, double limit, double base)
{
    size_t n = (size_t)(total > 0 ? total : 0);
    g->next = malloc((n+1)*sizeof *g->next); g->need = malloc((n ? n : 1)*sizeof *g->need);
    if (!g->next || !g->need) { free(g->next); free(g->need); g->next = NULL; g->need = NULL; return -1; }
    for (size_t i = 0; i <= n; i++) g->next[i] = i < n ? (int)i+1 : 0;
    for (size_t i = 0; i < n; i++) g->need[i] = 0;
    g->total = g->left = (int)n; g->running = 0; g->used = g->peak = g->waited_s = 0; g->waits = g->alone = 0;
    g->limit = limit; g->base = base; g->budget = fmax(limit-base, 0.1*limit);
    return 0;
}

static int ala_gate_fits(const AlaGate *g, int i)
{
    if (g->used+g->need[i] > g->budget) return 0;
    return !g->held || g->need[i] < ASM_LAYER_GATE_MEASURE_GIB*1073741824.0 || g->held()+g->need[i] <= g->limit;
}

/* the first waiting group that fits, or the first of all with nothing in flight; waits for one.  -1 = none is left */
static int ala_gate_take(AlaGate *g, int lend)
{
    int got = -1, waited = 0; double since = 0;
    ves_mutex_lock(&g->lock);
    while (g->next && g->next[0]) {
        int prev = 0, at = g->next[0];
        if (g->running) while (at && !ala_gate_fits(g, at-1)) { prev = at; at = g->next[at]; }
        if (at) { got = at-1; g->next[prev] = g->next[at]; break; }
        if (!waited) { waited = 1; since = ves_clock_sec(); if (lend) VesPool_job_leave(); }
        ala_gate_wait(g);
    }
    if (got >= 0) {
        g->alone += (size_t)(!g->running && g->need[got] > g->budget);
        g->running++; g->used += g->need[got]; g->peak = fmax(g->peak, g->used);
    }
    if (waited) { g->waits++; g->waited_s += ves_clock_sec()-since; if (lend) VesPool_job_enter(); }
    ves_mutex_unlock(&g->lock);
    return got;
}

static void ala_gate_leave(AlaGate *g, int i)
{
    ves_mutex_lock(&g->lock);
    g->used -= g->need[i]; g->running--; g->left--;
    if (!g->left) {
        const double G = 1073741824.0;
        if (g->waits) fprintf(stderr, "[layer gate] loop %zu: %d groups done; at most %.1f of %.1f GiB expected in flight; %zu waits, %.0f s; "
                              "%zu larger than the budget ran alone\n", g->loop, g->total, g->peak/G, g->budget/G, g->waits, g->waited_s, g->alone);
        free(g->next); free(g->need); g->next = NULL; g->need = NULL;
    }
    ala_gate_changed(g);
    ves_mutex_unlock(&g->lock);
}

/* a loop's ticket: the record runs group `ticket`; with a limit, the first waiting group that fits */
static void ala_gate_job(AlaShared *sh, AlaJob *jobs, int total, int ticket)
{
    const double G = 1073741824.0, limit = ala_env_number(getenv("VESUVIUS_LAYER_MEMORY_GB"), 0, 1e6, ASM_LAYER_MEMORY_GB)*G;
    AlaGate *g = &ala_gate;
    int off = !(limit > 0);
    if (!off) {
        ves_mutex_lock(&g->lock);
        if (g->loop != arc_batch.index) {      /* the loop's first ticket */
            g->loop = arc_batch.index; g->held = ala_gate_held;
            g->off = ala_gate_open(g, total, limit, ala_gate_held()) != 0;
            double most = 0;
            for (int i = 0; !g->off && i < total; i++) {
                double nv = 0;
                for (size_t k = 0; k < jobs[i].count; k++) nv += (double)sh->run->charts[sh->order[jobs[i].first+k]].nv;
                int blocks = jobs[i].count > 1 && ala_blocks_use((size_t)nv);   /* (2026-12-25, BLOCKS) its solve never stands in memory as a whole */
                g->need[i] = blocks ? nv*ASM_LAYER_BLOCKS_BYTES_PER_VERTEX+ala_blocks_size*ASM_LAYER_GATE_BYTES_PER_VERTEX : nv*ASM_LAYER_GATE_BYTES_PER_VERTEX; most = fmax(most, g->need[i]);
            }
            fprintf(stderr, g->off ? "[layer gate] loop %zu: no memory for its lists; the groups run ungated\n" :
                    "[layer gate] loop %zu: %d groups, the largest expects %.1f GiB; %.1f GiB held, %.1f of %.1f GiB to give (VESUVIUS_LAYER_MEMORY_GB)\n",
                    g->loop, total, most/G, g->base/G, g->budget/G, limit/G);
        }
        off = g->off;
        ves_mutex_unlock(&g->lock);
    }
    int i = off ? ticket : ala_gate_take(g, ALA_GATE_LENDS);
    if (i < 0) return;                         /* cannot happen: a loop has as many tickets as groups */
    arc_job(sh, jobs+i, (size_t)i);
    if (!off) ala_gate_leave(g, i);
}

/* ---- selftest ---- */
static double ala_gate_test_held(void) { return 3*1073741824.0; }
static int ala_selftest_gate(void)
{
    enum { N = 400 };
    int fails = 0, seen[N] = {0}, over = 0;
    AlaGate g; memset(&g, 0, sizeof g); ves_mutex_init(&g.lock);
#ifdef _WIN32
    InitializeConditionVariable(&g.changed);
#else
    pthread_cond_init(&g.changed, NULL);
#endif
    /* a small group passes a large one that waits; the large one starts as soon as there is room */
    if (ala_gate_open(&g, 4, 10, 0)) return 1;
    g.need[0] = 8; g.need[1] = 7; g.need[2] = 2; g.need[3] = 1;
    fails += ala_gate_take(&g, 0) != 0; fails += ala_gate_take(&g, 0) != 2; ala_gate_leave(&g, 0);
    fails += ala_gate_take(&g, 0) != 1; fails += ala_gate_take(&g, 0) != 3; fails += g.waits != 0 || g.used != 10;
    ala_gate_leave(&g, 1); ala_gate_leave(&g, 2); ala_gate_leave(&g, 3); fails += g.next != NULL || g.left != 0 || g.used != 0;
    /* larger than the budget: it runs, alone */
    if (ala_gate_open(&g, 2, 10, 5)) return 1;
    fails += g.budget != 5; g.need[0] = 50; g.need[1] = 1;
    fails += ala_gate_take(&g, 0) != 0 || g.alone != 1; ala_gate_leave(&g, 0); fails += ala_gate_take(&g, 0) != 1; ala_gate_leave(&g, 1);
    /* the measured rule: 3 GiB held, a 2 GiB group does not fit a 4 GiB limit beside another; a small one does */
    { const double G = 1073741824.0; g.held = ala_gate_test_held;
      if (ala_gate_open(&g, 3, 4*G, 0)) return 1;
      g.need[0] = 1; g.need[1] = 2*G; g.need[2] = 5; fails += ala_gate_take(&g, 0) != 0 || ala_gate_take(&g, 0) != 2; ala_gate_leave(&g, 0); ala_gate_leave(&g, 2);
      fails += ala_gate_take(&g, 0) != 1; ala_gate_leave(&g, 1); g.held = NULL; }
    /* eight workers: every group once, never more in flight than the budget unless alone */
    if (ala_gate_open(&g, N, 100, 0)) return 1;
    for (int i = 0; i < N; i++) g.need[i] = i < 6 ? 60+5*i : 1+(i*7919)%23;
    g.need[3] = 130;
    int t;
#pragma omp parallel for schedule(dynamic,1) num_threads(8)
    for (t = 0; t < N; t++) {
        int i = ala_gate_take(&g, 0);
        ves_mutex_lock(&g.lock); if (i >= 0) seen[i]++; if (g.used > g.budget && g.running > 1) over++; ves_mutex_unlock(&g.lock);
        if (i < 0) continue;
        if (i < 6) ves_sleep_ms(3);
        ala_gate_leave(&g, i);
    }
    for (int i = 0; i < N; i++) fails += seen[i] != 1;
    fails += over != 0 || g.next != NULL || g.alone != 1;
    fprintf(stderr, "[layer gate selftest] (MEMORY_GB) order, passing, alone, measured and %d groups on 8 workers (%zu waits): %d failures\n", (int)N, g.waits, fails);
    return fails;
}
