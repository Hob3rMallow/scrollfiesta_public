/* Ordered memory admission. A change of order or available capacity wakes
 * waiters immediately; sleeping and unlocking are one atomic operation.
 * Every wake rechecks BOTH predicates under the same per-budget lock.
 * Admission order, retained-result accounting and oversized-alone policy are
 * unchanged. A worker waiting only for order is not a memory-capacity stall. */
typedef struct AlfBudget {
    double budget, used, peak_used, waited_s, kept;
    long next, running;
    size_t waits, alone, admitted, order_waits, capacity_waits;
    long *log;
    /* (afgw8) the MEASURED guard: with pieces running, a piece also waits while the available memory minus its need is
     * below `reserve` (0: off), rechecked every ASM_GROW_MEM_RECHECK_MS.  `avail` (NULL: alf_mem_available_quiet) lets the
     * selftest drive it.  `fraction` is the budget's share for the log (0: ASM_GROW_MEM_FRACTION). */
    double reserve, fraction, low_measured;
    size_t measured_waits;
    double (*avail)(void *ctx);
    void *avail_ctx;
    ves_mutex_t lock;
#ifdef _WIN32
    CONDITION_VARIABLE changed;
#else
    pthread_cond_t changed;
#endif
} AlfBudget;

static void alf_budget_init(AlfBudget *b, double budget)
{
    memset(b,0,sizeof *b); b->budget = budget;
    ves_mutex_init(&b->lock);
#ifdef _WIN32
    InitializeConditionVariable(&b->changed);
#else
    pthread_cond_init(&b->changed,NULL);
#endif
}

static void alf_budget_dispose(AlfBudget *b)
{
#ifdef _WIN32
    (void)b;
#else
    pthread_cond_destroy(&b->changed);
    pthread_mutex_destroy(&b->lock);
#endif
}

static void alf_budget_changed(AlfBudget *b)
{
#ifdef _WIN32
    WakeAllConditionVariable(&b->changed);
#else
    pthread_cond_broadcast(&b->changed);
#endif
}

/* (afgw8) wait for a change, or at most ms milliseconds (ms < 0: no timeout); the lock is held on entry and on return */
static void alf_budget_wait(AlfBudget *b, long ms)
{
#ifdef _WIN32
    SleepConditionVariableSRW(&b->changed,&b->lock,ms < 0 ? INFINITE : (DWORD)ms,0);
#else
    if (ms < 0) { pthread_cond_wait(&b->changed,&b->lock); return; }
    struct timespec ts; clock_gettime(CLOCK_REALTIME,&ts);
    ts.tv_sec += ms/1000; ts.tv_nsec += (ms%1000)*1000000L;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    pthread_cond_timedwait(&b->changed,&b->lock,&ts);
#endif
}

static void alf_budget_enter(AlfBudget *b, long k, double need, ApgInner *pool)
{
    double started = 0;
    int parked = 0, order_wait = 0, capacity_wait = 0, measured_wait = 0;
    ves_mutex_lock(&b->lock);
    for (;;) {
        int order = b->next != k;
        int capacity = !order && b->running > 0 && b->used+need > b->budget;
        int measured = 0;
        if (!order && !capacity && b->running > 0 && b->reserve > 0) {   /* (afgw8) the measured guard */
            double avail = b->avail ? b->avail(b->avail_ctx) : alf_mem_available_quiet();
            measured = !(avail-need >= b->reserve);
            if (measured) b->low_measured = b->low_measured > 0 ? fmin(b->low_measured,avail) : avail;
        }
        if (!order && !capacity && !measured) break;
        order_wait |= order; capacity_wait |= capacity; measured_wait |= measured;
        if (!parked) {
            parked = 1; started = ves_clock_sec();
            if (pool) {
#pragma omp critical(apg_inner)
                pool->parked++;
            }
        }
        alf_budget_wait(b, measured ? (long)ASM_GROW_MEM_RECHECK_MS : -1);
    }
    b->alone += (size_t)(b->running <= 0 && b->used+need > b->budget);
    if (b->log) b->log[b->admitted] = k;
    b->used += need; b->peak_used = fmax(b->peak_used,b->used);
    b->next = k+1; b->admitted++; b->running++;
    if (parked) {
        b->waits++; b->waited_s += ves_clock_sec()-started;
        b->order_waits += (size_t)order_wait; b->capacity_waits += (size_t)capacity_wait;
        b->measured_waits += (size_t)measured_wait;
        if (pool) {
#pragma omp critical(apg_inner)
            pool->parked--;
        }
    }
    alf_budget_changed(b); /* The next index can run before this piece finishes. */
    ves_mutex_unlock(&b->lock);
}

static void alf_budget_leave(AlfBudget *b, double need, double kept)
{
    ves_mutex_lock(&b->lock);
    b->used -= need-kept; b->kept += kept; b->running--;
    alf_budget_changed(b);
    ves_mutex_unlock(&b->lock);
}

static int alf_budget_unconstrained_test(void)
{
    enum { NP = 512 };
    long log[NP];
    int failures = 0;
    AlfBudget b;
    ApgInner pool;
    memset(&pool,0,sizeof pool); pool.threads = 8;
    alf_budget_init(&b,1024.0); b.log = log;
#ifdef _OPENMP
#pragma omp parallel num_threads(8)
    {
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
#pragma omp barrier
        if (tid == 0) ves_sleep_ms(2);
        for (long k = tid; k < NP; k += nt) {
            alf_budget_enter(&b,k,1.0,&pool);
            alf_budget_leave(&b,1.0,0);
        }
    }
#else
    for (long k = 0; k < NP; k++) {
        alf_budget_enter(&b,k,1.0,&pool); alf_budget_leave(&b,1.0,0);
    }
#endif
    for (long k = 0; k < NP; k++) failures += log[k] != k;
    failures += b.admitted != NP || b.running != 0 || b.used != 0 || pool.parked != 0 || b.capacity_waits != 0 ||
                b.measured_waits != 0;
    fprintf(stderr,"[layer fill selftest] budget wake: %zu ordered admissions, %zu order / %zu capacity waits; %d failures\n",
            b.admitted,b.order_waits,b.capacity_waits,failures);
    alf_budget_dispose(&b);
    return failures;
}

/* (afgw8) the measured guard: piece 1 fits the estimate budget but not the measured memory, so it waits while piece 0
 * runs and starts once piece 0 has freed its memory; a piece with nothing running starts below the reserve (alone) */
typedef struct { volatile double avail; } AlfMeasuredCtx;
static double alf_measured_avail(void *ctx) { return ((AlfMeasuredCtx *)ctx)->avail; }
static int alf_budget_measured_test(void)
{
    int failures = 0;
    long log[3] = {-1, -1, -1};
    AlfMeasuredCtx ctx; ctx.avail = 15;
    AlfBudget b; alf_budget_init(&b,100.0); b.log = log; b.reserve = 10; b.avail = alf_measured_avail; b.avail_ctx = &ctx;
#ifdef _OPENMP
    int team = 0;
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        team = omp_get_num_threads();
        if (team < 2) {                                       /* no second thread: the sequential path, no timing claim */
            alf_budget_enter(&b,0,5.0,NULL); alf_budget_leave(&b,5.0,0);
            ctx.avail = 100; alf_budget_enter(&b,1,10.0,NULL); alf_budget_leave(&b,10.0,0);
        } else if (omp_get_thread_num() == 0) {
            alf_budget_enter(&b,0,5.0,NULL);                 /* nothing running: admitted at once */
            ves_sleep_ms(1200);                               /* piece 1 meanwhile waits on the measured memory */
            ctx.avail = 100;                                  /* piece 0 frees its memory ... */
            alf_budget_leave(&b,5.0,0);                       /* ... and leaves (under the lock: thread 1 then reads 100) */
        } else {
            for (;;) {                                        /* piece 0 admitted first (the budget's own lock orders it) */
                ves_mutex_lock(&b.lock); int in = b.admitted >= 1; ves_mutex_unlock(&b.lock);
                if (in) break;
                ves_sleep_ms(1);
            }
            alf_budget_enter(&b,1,10.0,NULL);                 /* 15 - 10 < 10: waits */
            alf_budget_leave(&b,10.0,0);
        }
    }
    failures += log[0] != 0 || log[1] != 1 || b.used != 0 || b.running != 0;
    if (team >= 2) failures += b.measured_waits != 1 || !(b.low_measured == 15);
#else
    alf_budget_enter(&b,0,5.0,NULL); alf_budget_leave(&b,5.0,0); alf_budget_enter(&b,1,10.0,NULL); alf_budget_leave(&b,10.0,0);
#endif
    ctx.avail = 1;                                            /* nothing running: the reserve does not hold a piece back */
    double t0 = ves_clock_sec();
    alf_budget_enter(&b,2,10.0,NULL); alf_budget_leave(&b,10.0,0);
    failures += log[2] != 2 || ves_clock_sec()-t0 > 0.4 || b.running != 0;
    fprintf(stderr,"[layer fill selftest] (afgw8) measured guard: %zu measured wait(s), lowest %.0f; a piece alone starts below "
                   "the reserve; %d failures\n", b.measured_waits, b.low_measured, failures);
    alf_budget_dispose(&b);
    return failures;
}
