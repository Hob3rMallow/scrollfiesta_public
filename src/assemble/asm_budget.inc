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

static void alf_budget_enter(AlfBudget *b, long k, double need, ApgInner *pool)
{
    double started = 0;
    int parked = 0, order_wait = 0, capacity_wait = 0;
    ves_mutex_lock(&b->lock);
    while (b->next != k || (b->running > 0 && b->used+need > b->budget)) {
        order_wait |= b->next != k;
        capacity_wait |= b->next == k && b->running > 0 && b->used+need > b->budget;
        if (!parked) {
            parked = 1; started = ves_clock_sec();
            if (pool) {
#pragma omp critical(apg_inner)
                pool->parked++;
            }
        }
#ifdef _WIN32
        SleepConditionVariableSRW(&b->changed,&b->lock,INFINITE,0);
#else
        pthread_cond_wait(&b->changed,&b->lock);
#endif
    }
    b->alone += (size_t)(b->running <= 0 && b->used+need > b->budget);
    if (b->log) b->log[b->admitted] = k;
    b->used += need; b->peak_used = fmax(b->peak_used,b->used);
    b->next = k+1; b->admitted++; b->running++;
    if (parked) {
        b->waits++; b->waited_s += ves_clock_sec()-started;
        b->order_waits += (size_t)order_wait; b->capacity_waits += (size_t)capacity_wait;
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
    failures += b.admitted != NP || b.running != 0 || b.used != 0 || pool.parked != 0 || b.capacity_waits != 0;
    fprintf(stderr,"[layer fill selftest] budget wake: %zu ordered admissions, %zu order / %zu capacity waits; %d failures\n",
            b.admitted,b.order_waits,b.capacity_waits,failures);
    alf_budget_dispose(&b);
    return failures;
}
