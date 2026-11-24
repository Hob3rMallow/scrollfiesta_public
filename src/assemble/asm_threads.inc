/* Bound growth teams and inner-work accounting by the admitted runtime budget. */
#include "asm_threads.h"

static int alf_threads_bound(int runtime_max, const char *budget)
{
    return AsmThreads_bound(ASM_GROW_THREADS, runtime_max, budget);
}

static int alf_threads(void)
{
    return AsmThreads_limit(ASM_GROW_THREADS);
}

static int alf_threads_selftest(void)
{
    int fails = 0;
    fails += alf_threads_bound(8, NULL) != 8;
    /* (2026-10-27) the constant is a ceiling: a 64-thread budget gets 64 (it got 24), a larger one stops at it */
    fails += ASM_GROW_THREADS < 64 || alf_threads_bound(64, NULL) != 64;
    fails += alf_threads_bound(32, "48") != 32 || alf_threads_bound(64, "48") != 48;
    fails += alf_threads_bound(ASM_GROW_THREADS+64, NULL) != ASM_GROW_THREADS;
    fails += alf_threads_bound(8, "2") != 2;
    fails += alf_threads_bound(8, "64") != 8;
    fails += alf_threads_bound(8, "0") != 8;
    fails += alf_threads_bound(8, "-2") != 8;
    fails += alf_threads_bound(8, "2junk") != 8;
    fails += alf_threads_bound(8, "999999999999999999999999") != 8;
    fails += alf_threads_bound(0, "2") != 1;
    fails += alf_threads_bound(1, "2") != 1;
    fails += AsmThreads_bound(64, 8, "8") != 8;
    fails += AsmThreads_bound(2, 8, "8") != 2;
    fails += AsmThreads_bound(0, 8, "8") != 1;
    int expected = alf_threads(), actual = 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(expected)
    {
#pragma omp single
        actual = omp_get_num_threads();
    }
#endif
    fails += actual < 1 || actual > expected;
    fprintf(stderr, "[grow threads selftest] bounded team %d / %d: %d failures\n", actual, expected, fails);
    return fails;
}
