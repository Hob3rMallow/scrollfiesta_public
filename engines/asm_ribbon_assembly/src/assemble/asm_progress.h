/* Progress counters for the long loops of the assembly and the grow/join (2026-10-27, the user: "snipe counters into
 * everything in the assembly and grow/join path, please, so we have it for runs after these").  A loop that knows its
 * length calls AsmProgress_begin before it, AsmProgress_step per item (from any OpenMP thread), and AsmProgress_end after
 * it. Assembly fits and hole filling only report local counts. Other loops get
 *     [progress] <phase>: <done>/<total> (<pct>%), <elapsed> s, eta <eta> s
 * at the start, at most every ASM_PROGRESS_SECONDS, and at the end, each followed by the orchestrator's
 * "[orch] progress <done>/<total>" line.  The count is atomic; one thread prints.  Header-only: the .inc files that use it
 * include it themselves. */
#ifndef ASM_PROGRESS_H
#define ASM_PROGRESS_H

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "../common/ves_platform.h"

#define ASM_PROGRESS_SECONDS 30.0

typedef struct AsmProgress {
    const char *phase;
    size_t total;
    size_t done;
    double t0;
    double next;
} AsmProgress;

/* Group counts are not proportional to work. A single remaining fit
 * can have millions of vertices, launch its own guarded retry and then
 * split into more groups. Keep both the console and scheduler status
 * local to this pass. Remaining phases are decided from the geometry. */
static inline int AsmProgress_phase_only(const char *phase)
{
    return strncmp(phase,"layer assembly:",15)==0 || strncmp(phase,"layer fill:",11)==0;
}

static inline void AsmProgress_print(const AsmProgress *p, size_t done, double now)
{
    double elapsed = now - p->t0;
    if (AsmProgress_phase_only(p->phase)) {
        const char *status=done==p->total ? "loop complete" : "loop running";
        fprintf(stderr,"[progress] %s: %zu/%zu (loop count), %.0f s, eta unavailable from group count\n",
                p->phase,done,p->total,elapsed);
        fprintf(stderr,"[orch] status %s | %zu/%zu in this loop | %s | %.0f s\n",
                p->phase,done,p->total,status,elapsed);
        return;
    }
    double frac = p->total ? (double)done / (double)p->total : 1.0;
    double eta = frac > 0.0 ? elapsed * (1.0 - frac) / frac : 0.0;
    fprintf(stderr, "[progress] %s: %zu/%zu (%.1f%%), %.0f s, eta %.0f s\n", p->phase, done, p->total, 100.0 * frac,
            elapsed, eta);
    fprintf(stderr, "[orch] progress %zu/%zu\n", done, p->total);
}

static inline void AsmProgress_begin(AsmProgress *p, const char *phase, size_t total)
{
    p->phase = phase;
    p->total = total;
    p->done = 0;
    p->t0 = ves_clock_sec();
    p->next = p->t0 + ASM_PROGRESS_SECONDS;
    AsmProgress_print(p, 0, p->t0);
}

/* MSVC's OpenMP 2.0 has no atomic capture / read: the count is an atomic update, the reads of done and next outside the
 * critical section are display-only (at worst one print a step early or late). */
static inline void AsmProgress_step(AsmProgress *p, size_t n)
{
#ifdef _OPENMP
#pragma omp atomic
#endif
    p->done += n;
    double now = ves_clock_sec();
    if (now < p->next)
        return;
#ifdef _OPENMP
#pragma omp critical(asm_progress)
#endif
    {
        if (now >= p->next) {
            p->next = now + ASM_PROGRESS_SECONDS;
            AsmProgress_print(p, p->done, now);
        }
    }
}

static inline void AsmProgress_end(AsmProgress *p)
{
    AsmProgress_print(p, p->done, ves_clock_sec());
}

/* 0 when a begin / step / end sequence counts and reports as documented (sheet_assemble --selftest). */
static inline int AsmProgress_selftest(void)
{
    AsmProgress p;
    AsmProgress_begin(&p, "progress selftest", 10);
    int fails = p.done != 0 || p.total != 10;
    int i = 0;                                      /* MSVC OpenMP 2.0: the loop variable is declared outside the for */
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (i = 0; i < 10; i++)
        AsmProgress_step(&p, 1);
    fails += p.done != 10;
    p.next = 0.0;                                   /* force one throttled print */
    AsmProgress_step(&p, 0);
    fails += p.next <= 0.0;
    AsmProgress_end(&p);
    AsmProgress sample={"layer assembly: group solves (largest first)",93007,93006,0,0};
    fails+=!AsmProgress_phase_only(sample.phase) || !AsmProgress_phase_only("layer assembly: free piece solves")
        || !AsmProgress_phase_only("layer fill: holes") || AsmProgress_phase_only("inventory clean: cubes")
        || AsmProgress_phase_only("grow: contact search");
    AsmProgress_print(&sample, sample.done, 45296.);
    AsmProgress_print(&sample, sample.total, 52000.);
    fprintf(stderr, "[progress] selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

#endif /* ASM_PROGRESS_H */
