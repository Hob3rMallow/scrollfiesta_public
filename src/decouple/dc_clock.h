/* dc_clock.h -- wall and CPU seconds of the decoupler's steps (header only).
 *
 * A step's cores busy = its CPU seconds / its wall seconds: the log shows which steps run on one core.
 *   DcClock k; DcClock_start(&k); ... DcClock_lap(&k, &wall, &cpu); ... DcClock_lap(&k, &wall2, &cpu2);
 */
#ifndef DC_CLOCK_H
#define DC_CLOCK_H

#include "../common/ves_platform.h"

typedef struct { double t, c; } DcClock;

static inline void DcClock_start(DcClock *k)
{
    k->t = ves_clock_sec();
    k->c = ves_process_cpu_sec();
}

/* the wall and CPU seconds since the start or the last lap; restarts the clock */
static inline void DcClock_lap(DcClock *k, double *wall, double *cpu)
{
    double t = ves_clock_sec(), c = ves_process_cpu_sec();
    if (wall) *wall = t - k->t;
    if (cpu) *cpu = c - k->c;
    k->t = t; k->c = c;
}

static inline double DcClock_cores(double cpu, double wall) { return wall > 1e-6 ? cpu / wall : 0.0; }

#endif
