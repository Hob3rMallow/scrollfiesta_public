#ifndef NPY_RANDOM_INCLUDED
#define NPY_RANDOM_INCLUDED

#include <stdint.h>
#include <stddef.h>

/* ============================================================================
 * npy_random.h -- numpy's default generator, bit for bit: numpy.random.
 * default_rng(seed) (SeedSequence -> PCG64, XSL-RR output) and the draws a C
 * port needs to reproduce a numpy program's random choices exactly.
 *
 * Written for the scroll-label-snap port (src/flatten/label_snap_seg.c): its
 * segment offset is the median over 12 sample tiles picked by
 * np.random.default_rng(0).choice(n_tiles, 12, replace=False). Checked against
 * numpy 2.4.6 and 2.5.4 (SeedSequence state, raw 64-bit draws, choice sets).
 *
 * Value type, no allocation. Not thread-safe per generator (one per caller).
 * ==========================================================================*/

typedef struct NpyRandom {
    uint64_t state_hi, state_lo;     /* PCG64 128-bit LCG state */
    uint64_t inc_hi, inc_lo;         /* stream increment (odd) */
    int      has_uint32;             /* numpy's buffered half of a 64-bit draw */
    uint32_t uinteger;
} NpyRandom;

/* np.random.default_rng(seed) for an integer seed in [0, 2^32): SeedSequence(seed) with no spawn key, its
 * generate_state(4, uint64) as PCG64's seed (high, low) and increment (high, low). */
void NpyRandom_default_rng(NpyRandom *g, uint32_t seed);

/* bit_generator.random_raw(): the next 64-bit output (advance, then XSL-RR). */
uint64_t NpyRandom_next64(NpyRandom *g);

/* numpy's next_uint32: the low half of a 64-bit draw, the high half kept for the next call. */
uint32_t NpyRandom_next32(NpyRandom *g);

/* random_bounded_uint64(off 0, rng, mask 0, use_masked false): uniform on [0, rng] inclusive, Lemire's method on a
 * 32-bit draw when rng fits 32 bits (the case of every index range here), else on a 64-bit draw. */
uint64_t NpyRandom_bounded(NpyRandom *g, uint64_t rng);

/* The SET Generator.choice(n, k, replace=False) returns for n <= 10000 (numpy's Floyd branch; its final shuffle only
 * reorders, and consumes draws after the set is fixed), written sorted ascending into out[k].
 * Returns 0, or -1 for k > n, k < 0 or n > 10000 (numpy's tail-shuffle branch, not reproduced). */
int NpyRandom_choice_set(NpyRandom *g, int64_t n, int64_t k, int64_t *out);

/* Unit tests against numpy's own vectors. Returns 0 if all pass. */
int NpyRandom_selftest(void);

#endif
