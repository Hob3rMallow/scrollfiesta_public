/* asm_grow_lanes.inc -- (2026-12-26, vesuvius-c-a0; EXPERIMENT, off by default) small pieces grow while large ones wait for memory.
 *
 * Why: the growth phase starts its pieces in one order, the large ones first, and a piece for which the memory budget has no room holds back every piece after it.
 * In the full PHerc0139 box (400,000 pieces, 64 cores) that is most of the phase: in each of six rounds eight or nine large pieces ran for 1,590 of 2,129 s, 55
 * threads waited, and the small pieces, which need next to no memory, stood behind them.
 *
 * VESUVIUS_GJ_LANES=1 (0 or unset = off): two lanes, the large pieces (those alf_growth_dispatch puts first) and the rest.  A free thread takes the next large piece when
 * the budget has room for it, else the next small one, and waits only when neither may start.  The small ones may hold AGL_SHARE of the budget beside the large ones, or
 * whatever those leave of it.  Each lane keeps its order, and the measured guard (ASM_GROW_MEM_RESERVE_FRACTION) holds for both; a piece past the budget runs when no other
 * piece of its lane does, and any piece when nothing runs.
 * After a large piece the memory that malloc keeps is given back (glibc), by one thread at a time and not more often than every AGL_TRIM_S.  In that box a phase ended with
 * 210 to 230 GiB resident, of which 95 to 105 GiB were freed blocks in the threads' arenas, and the run's peak (353 GiB) lies in this phase.  The guard now sees what is really
 * in use, and the peak falls.
 * VESUVIUS_GJ_NODE_BYTES=<64 to 4096>: what a large piece is taken to need for a node of its footprint, instead of ASM_GROW_MATERIAL_NODE_BYTES (1024).  There the first four
 * pieces of a phase, 32 to 36 million nodes each, had raised the resident memory by 65 to 86 GiB when they ended: 500 to 650 bytes a node, with the caches of their borrowed
 * threads and with what they had freed.  Leave it alone without a measured run: a slab of PHerc0175A overran 512 (about 840 B a node, see ASM_GROW_MATERIAL_NODE_BYTES).
 *
 * Scheduling only, like the budget itself: every piece grows against what lay there before the phase, and the grown papyrus is settled in the pieces' own order afterwards. */

#define AGL_SHARE .15                         /* of the budget, for the small pieces beside the large ones */
#define AGL_TRIM_S 5.0                        /* seconds: each hand-back walks all of malloc's lists, 0.2 to 1.3 s in that box */

typedef struct AglLanes {
    int on; long big, n, next[2], run[2];     /* lane 0: places 0 .. big-1 of the dispatch; lane 1: big .. n-1 */
    double used[2]; size_t beside;            /* small pieces started while a large one waited */
    int trimming; size_t trims; double trim_at, trim_s, trim_bytes;    /* a hand-back runs now; how many there were, when the next may start, their seconds and about how much went */
    const size_t *seq; const double *grid, *area; AlfBudget *b;
} AglLanes;

/* bytes a footprint node, from the environment or the constant */
static double agl_node_bytes(void)
{
    const char *env = getenv("VESUVIUS_GJ_NODE_BYTES"); char *end = NULL; double v = env && *env ? strtod(env, &end) : 0;
    return end && end != env && !*end && v >= 64 && v <= 4096 ? v : (double)ASM_GROW_MATERIAL_NODE_BYTES;
}

/* seq: the dispatch; grid and area by slot, as alf_grow_need takes them; b: the phase's budget, whose lock, waiting and figures are used */
static void agl_begin(AglLanes *q, const char *env, AlfBudget *b, const size_t *seq, const double *grid, const double *area, size_t n, int threads)
{
    memset(q, 0, sizeof *q); q->on = env && env[0] == '1' && !env[1]; q->n = (long)n; q->b = b; q->seq = seq; q->grid = grid; q->area = area;
    double total = 0; for (size_t k = 0; k < n; k++) total += grid[k];
    double least = total/(ASM_GROW_DISPATCH_BIG_SHARE*(double)(threads > 0 ? threads : 1));     /* alf_growth_dispatch's own measure */
    while (q->big < q->n && grid[seq[q->big]] >= least) q->big++;
    q->next[1] = q->big;
}

/* the lane whose next piece may start now, or -1.  avail: the memory available now, asked for only where the guard is on and something runs. */
static int agl_room(AglLanes *q, double need[2], int *measured)
{
    AlfBudget *b = q->b; long running = q->run[0]+q->run[1]; double avail = -1; *measured = 0;
    for (int l = 0; l < 2; l++) {
        if (q->next[l] >= (l ? q->n : q->big)) continue;
        size_t k = q->seq[q->next[l]]; need[l] = alf_grow_need(q->grid[k], q->area[k]);
        double cap = l ? fmax(AGL_SHARE*b->budget, b->budget-q->used[0]) : b->budget;
        if (q->run[l] > 0 && q->used[l]+need[l] > cap) continue;
        if (running > 0 && b->reserve > 0) {
            if (avail < 0) avail = b->avail ? b->avail(b->avail_ctx) : alf_mem_available_quiet();
            if (!(avail-need[l] >= b->reserve)) { *measured = 1; b->low_measured = b->low_measured > 0 ? fmin(b->low_measured, avail) : avail; continue; }
        }
        return l;
    }
    return -1;
}

/* The place in the dispatch of the piece this thread is to grow now, and its need; called once for each of the n pieces.  *failed: the phase is lost, hand out the rest at once. */
static long agl_take(AglLanes *q, ApgInner *pool, const int *failed, double *need)
{
    AlfBudget *b = q->b; double want[2] = {0, 0}, started = 0; int parked = 0, guard = 0, lane = -1, waited_for_memory = 0;
    ves_mutex_lock(&b->lock);
    for (;;) {
        int measured = 0;
        if (*failed) { lane = q->next[0] < q->big ? 0 : 1; want[lane] = 0; break; }
        lane = agl_room(q, want, &measured); if (lane >= 0) break;
        guard |= measured; waited_for_memory |= !measured;
        if (!parked) {
            parked = 1; started = ves_clock_sec();
            if (pool) {
#pragma omp critical(apg_inner)
                pool->parked++;
            }
        }
        alf_budget_wait(b, (long)ASM_GROW_MEM_RECHECK_MS);     /* a piece that ends wakes it; the time limit is for the measured guard and for a phase that failed */
    }
    long place = q->next[lane]++; *need = want[lane];
    q->beside += (size_t)(lane == 1 && q->next[0] < q->big && !*failed);
    b->alone += (size_t)(!q->run[lane] && want[lane] > b->budget);
    q->run[lane]++; q->used[lane] += want[lane]; b->running++; b->admitted++; b->used = q->used[0]+q->used[1]; b->peak_used = fmax(b->peak_used, b->used);
    if (parked) {
        b->waits++; b->waited_s += ves_clock_sec()-started; b->capacity_waits += (size_t)waited_for_memory; b->measured_waits += (size_t)guard;
        if (pool) {
#pragma omp critical(apg_inner)
            pool->parked--;
        }
    }
    ves_mutex_unlock(&b->lock);
    return place;
}

/* glibc keeps what is freed in blocks under 32 MB: hands it back; about how many bytes went */
static double agl_give_back(void)
{
#if defined(__GLIBC__)
    double before = alf_mem_private(); if (malloc_trim(0)) return fmax(0.0, before-alf_mem_private());
#endif
    return 0;
}

static void agl_leave(AglLanes *q, long place, double need)
{
    AlfBudget *b = q->b; int lane = place >= q->big;
    ves_mutex_lock(&b->lock);
    if (!lane && need > 0 && !q->trimming && ves_clock_sec() >= q->trim_at) {         /* the piece's need stays in the budget until its memory is back */
        q->trimming = 1; ves_mutex_unlock(&b->lock);
        double t0 = ves_clock_sec(), went = agl_give_back(), t1 = ves_clock_sec();
        ves_mutex_lock(&b->lock); q->trimming = 0; q->trims++; q->trim_s += t1-t0; q->trim_bytes += went; q->trim_at = t1+AGL_TRIM_S;
    }
    q->run[lane]--; q->used[lane] = q->run[lane] ? q->used[lane]-need : 0; b->running--; b->used = q->used[0]+q->used[1];
    alf_budget_changed(b);
    ves_mutex_unlock(&b->lock);
}

static void agl_log(const AglLanes *q)
{
    if (q->on) fprintf(stderr, "[piece grow] lanes (VESUVIUS_GJ_LANES): %ld large pieces, %ld small ones; %zu small ones started while a large one waited; malloc's freed memory given back %zu times, "
                               "about %.1f GiB, %.1f s; %.0f bytes a footprint node\n", q->big, q->n-q->big, q->beside, q->trims, q->trim_bytes/1073741824.0, q->trim_s, agl_node_bytes());
}
