/* npy_random.c -- numpy's default_rng (SeedSequence + PCG64) and its bounded draws and Floyd choice, bit for bit.
 * Sources mirrored: numpy/random/bit_generator.pyx (SeedSequence: hashmix, mix, mix_entropy, generate_state),
 * numpy/random/src/pcg64/pcg64.h (pcg_setseq_128 step, XSL-RR output, srandom, next32 buffering),
 * numpy/random/src/distributions/distributions.c (random_bounded_uint64, buffered_bounded_lemire_uint32,
 * bounded_lemire_uint64) and numpy/random/_generator.pyx (Generator.choice, replace=False, Floyd's algorithm). */

#include "npy_random.h"

#include <stdio.h>

/* ---- 128-bit arithmetic in 64-bit halves (MSVC C has no __int128) ---- */

static void mul64(uint64_t a, uint64_t b, uint64_t *hi, uint64_t *lo)
{
    const uint64_t a0 = a & 0xFFFFFFFFu, a1 = a >> 32, b0 = b & 0xFFFFFFFFu, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
    *lo = (mid << 32) | (p00 & 0xFFFFFFFFu);
    *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

/* (hi, lo) = (ah, al) * (bh, bl) + (ch, cl) mod 2^128 */
static void muladd128(uint64_t ah, uint64_t al, uint64_t bh, uint64_t bl, uint64_t ch, uint64_t cl,
                      uint64_t *rh, uint64_t *rl)
{
    uint64_t hi = 0, lo = 0;
    mul64(al, bl, &hi, &lo);
    hi += ah * bl + al * bh;
    const uint64_t lo2 = lo + cl;
    hi += ch + (lo2 < lo ? 1u : 0u);
    *rh = hi;
    *rl = lo2;
}

#define PCG_MULT_HI 2549297995355413924ULL    /* PCG_DEFAULT_MULTIPLIER_128 */
#define PCG_MULT_LO 4865540595714422341ULL

static void pcg_step(NpyRandom *g)
{
    muladd128(g->state_hi, g->state_lo, PCG_MULT_HI, PCG_MULT_LO, g->inc_hi, g->inc_lo, &g->state_hi, &g->state_lo);
}

static uint64_t rotr64(uint64_t v, unsigned r)
{
    r &= 63u;
    return r == 0 ? v : (v >> r) | (v << (64u - r));
}

uint64_t NpyRandom_next64(NpyRandom *g)
{
    pcg_step(g);                                               /* pcg_setseq_128_xsl_rr_64_random_r: step, output */
    return rotr64(g->state_hi ^ g->state_lo, (unsigned)(g->state_hi >> 58));
}

uint32_t NpyRandom_next32(NpyRandom *g)
{
    if (g->has_uint32) {
        g->has_uint32 = 0;
        return g->uinteger;
    }
    const uint64_t next = NpyRandom_next64(g);
    g->has_uint32 = 1;
    g->uinteger = (uint32_t)(next >> 32);
    return (uint32_t)(next & 0xFFFFFFFFu);
}

/* ---- SeedSequence ---- */

#define SS_INIT_A 0x43b0d7e5u
#define SS_MULT_A 0x931e8875u
#define SS_INIT_B 0x8b51f9ddu
#define SS_MULT_B 0x58f38dedu
#define SS_MIX_MULT_L 0xca01f9ddu
#define SS_MIX_MULT_R 0x4973f715u
#define SS_XSHIFT 16u
#define SS_POOL 4

static uint32_t hashmix(uint32_t value, uint32_t *hash_const)
{
    value ^= *hash_const;
    *hash_const *= SS_MULT_A;
    value *= *hash_const;
    value ^= value >> SS_XSHIFT;
    return value;
}

static uint32_t mix(uint32_t x, uint32_t y)
{
    uint32_t result = SS_MIX_MULT_L * x - SS_MIX_MULT_R * y;
    result ^= result >> SS_XSHIFT;
    return result;
}

void NpyRandom_default_rng(NpyRandom *g, uint32_t seed)
{
    /* entropy = _int_to_uint32_array(seed) = [seed] (also [0] for 0); no spawn key */
    const uint32_t entropy[1] = {seed};
    const size_t n_entropy = 1;
    uint32_t pool[SS_POOL];
    uint32_t hc = SS_INIT_A;
    for (size_t i = 0; i < SS_POOL; i++)
        pool[i] = hashmix(i < n_entropy ? entropy[i] : 0u, &hc);
    for (size_t s = 0; s < SS_POOL; s++)
        for (size_t d = 0; d < SS_POOL; d++)
            if (s != d)
                pool[d] = mix(pool[d], hashmix(pool[s], &hc));
    /* (no entropy words beyond the pool) */
    /* generate_state(4, uint64) = 8 uint32 words from the cycled pool, viewed little-endian as 4 uint64 */
    uint32_t w[8];
    uint32_t hb = SS_INIT_B;
    for (size_t i = 0; i < 8; i++) {
        uint32_t v = pool[i % SS_POOL];
        v ^= hb;
        hb *= SS_MULT_B;
        v *= hb;
        v ^= v >> SS_XSHIFT;
        w[i] = v;
    }
    uint64_t st[4];
    for (size_t i = 0; i < 4; i++)
        st[i] = (uint64_t)w[2 * i] | ((uint64_t)w[2 * i + 1] << 32);
    /* pcg64_set_seed(seed = {st[0], st[1]}, inc = {st[2], st[3]}) -> pcg_setseq_128_srandom_r */
    g->state_hi = 0;
    g->state_lo = 0;
    g->inc_hi = (st[2] << 1) | (st[3] >> 63);
    g->inc_lo = (st[3] << 1) | 1u;
    pcg_step(g);
    const uint64_t lo = g->state_lo + st[1];
    g->state_hi = g->state_hi + st[0] + (lo < g->state_lo ? 1u : 0u);
    g->state_lo = lo;
    pcg_step(g);
    g->has_uint32 = 0;
    g->uinteger = 0;
}

/* ---- bounded draws ---- */

static uint32_t bounded_lemire32(NpyRandom *g, uint32_t rng)
{
    const uint32_t rng_excl = rng + 1u;
    uint64_t m = (uint64_t)NpyRandom_next32(g) * rng_excl;
    uint32_t leftover = (uint32_t)(m & 0xFFFFFFFFu);
    if (leftover < rng_excl) {
        const uint32_t threshold = (uint32_t)((UINT32_MAX - rng) % rng_excl);
        while (leftover < threshold) {
            m = (uint64_t)NpyRandom_next32(g) * rng_excl;
            leftover = (uint32_t)(m & 0xFFFFFFFFu);
        }
    }
    return (uint32_t)(m >> 32);
}

static uint64_t bounded_lemire64(NpyRandom *g, uint64_t rng)
{
    const uint64_t rng_excl = rng + 1u;
    uint64_t hi = 0, lo = 0;
    mul64(NpyRandom_next64(g), rng_excl, &hi, &lo);
    if (lo < rng_excl) {
        const uint64_t threshold = (UINT64_MAX - rng) % rng_excl;
        while (lo < threshold)
            mul64(NpyRandom_next64(g), rng_excl, &hi, &lo);
    }
    return hi;
}

uint64_t NpyRandom_bounded(NpyRandom *g, uint64_t rng)
{
    if (rng == 0) return 0;
    if (rng <= 0xFFFFFFFFu) {
        if (rng == 0xFFFFFFFFu) return (uint64_t)NpyRandom_next32(g);
        return (uint64_t)bounded_lemire32(g, (uint32_t)rng);
    }
    if (rng == UINT64_MAX) return NpyRandom_next64(g);
    return bounded_lemire64(g, rng);
}

/* ---- Generator.choice(n, k, replace=False), Floyd branch ---- */

int NpyRandom_choice_set(NpyRandom *g, int64_t n, int64_t k, int64_t *out)
{
    if (k < 0 || k > n || n > 10000) return -1;
    int64_t got = 0;
    for (int64_t j = n - k; j < n; j++) {
        const int64_t val = (int64_t)NpyRandom_bounded(g, (uint64_t)j);
        int seen = 0;
        for (int64_t q = 0; q < got; q++)
            seen = seen || out[q] == val;
        out[got++] = seen ? j : val;           /* numpy: insert j when val is already in the set */
    }
    for (int64_t a = 1; a < k; a++) {          /* sort ascending (k is small) */
        const int64_t v = out[a];
        int64_t b = a;
        while (b > 0 && out[b - 1] > v) {
            out[b] = out[b - 1];
            b--;
        }
        out[b] = v;
    }
    return 0;
}

/* ---- selftest: numpy 2.4.6 and 2.5.4 vectors (2026-11-04) ---- */

int NpyRandom_selftest(void)
{
    int fails = 0;
    NpyRandom g;
    NpyRandom_default_rng(&g, 0);
    const uint64_t raw[3] = {0xa30febcfd9c2825fULL, 0x4510bdf882d9d721ULL, 0x0a7d3da94ecde8b8ULL};
    for (int i = 0; i < 3; i++) {
        const uint64_t v = NpyRandom_next64(&g);
        if (v != raw[i]) {
            fprintf(stderr, "npy_random: default_rng(0) draw %d = %016llx, numpy %016llx\n", i,
                    (unsigned long long)v, (unsigned long long)raw[i]);
            fails++;
        }
    }
    static const struct { int64_t n; int64_t want[12]; } cases[] = {
        {12, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}},
        {13, {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12}},
        {68, {1, 2, 4, 11, 16, 18, 30, 36, 43, 48, 53, 62}},
        {133, {2, 5, 9, 22, 33, 38, 63, 78, 85, 103, 106, 121}},
        {386, {6, 15, 28, 67, 101, 116, 192, 239, 250, 312, 318, 352}},
        {393, {6, 15, 29, 68, 103, 118, 196, 243, 254, 317, 324, 358}},
        {1637, {26, 66, 122, 286, 439, 501, 832, 1036, 1062, 1329, 1383, 1494}},
        {10000, {165, 409, 752, 1752, 2695, 3076, 5106, 6363, 6493, 8131, 8496, 9127}},
    };
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        int64_t got[12];
        NpyRandom_default_rng(&g, 0);
        if (NpyRandom_choice_set(&g, cases[c].n, 12, got) != 0) {
            fprintf(stderr, "npy_random: choice(%lld, 12) refused\n", (long long)cases[c].n);
            fails++;
            continue;
        }
        for (int i = 0; i < 12; i++) {
            if (got[i] != cases[c].want[i]) {
                fprintf(stderr, "npy_random: choice(%lld, 12)[%d] = %lld, numpy %lld\n", (long long)cases[c].n, i,
                        (long long)got[i], (long long)cases[c].want[i]);
                fails++;
                break;
            }
        }
    }
    NpyRandom_default_rng(&g, 0);
    int64_t tiny[3];
    if (NpyRandom_choice_set(&g, 2, 3, tiny) != -1) {
        fprintf(stderr, "npy_random: k > n not refused\n");
        fails++;
    }
    fprintf(stderr, "  npy_random selftest: %s\n", fails ? "FAILED" : "ok");
    return fails;
}
