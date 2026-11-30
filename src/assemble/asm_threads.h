#ifndef ASM_THREADS_H
#define ASM_THREADS_H

#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* Explicit OpenMP teams and native helper pools must respect the same runtime
 * admission as implicit teams. A requested maximum can lower, never raise it. */
static inline int AsmThreads_bound(int requested, int runtime_max, const char *budget)
{
    int threads = requested > 0 ? requested : 1;
    int runtime = runtime_max > 0 ? runtime_max : 1;
    if (threads > runtime) threads = runtime;
    if (budget && *budget) {
        char *end = NULL;
        long admitted = strtol(budget, &end, 10);
        if (end != budget && !*end && admitted > 0 && admitted < threads)
            threads = (int)admitted;
    }
    return threads;
}

static inline int AsmThreads_limit(int requested)
{
#ifdef _OPENMP
    int runtime_max = omp_get_max_threads();
#else
    int runtime_max = 1;
#endif
    return AsmThreads_bound(requested, runtime_max, getenv("VESUVIUS_THREADS"));
}

#endif
