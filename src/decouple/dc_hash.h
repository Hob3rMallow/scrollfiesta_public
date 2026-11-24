#ifndef DC_HASH_INCLUDED
#define DC_HASH_INCLUDED

/* ============================================================================
 * dc_hash.h -- a small open-addressing map from a 64-bit key to an int32 value
 * (arena-allocated, power-of-two capacity, linear probing). Header-only; every
 * function is static inline. Keys of all ones (UINT64_MAX) are reserved.
 * ==========================================================================*/

#include <stdint.h>
#include <string.h>
#include "../common/arena.h"

typedef struct {
    uint64_t *key;
    int32_t  *val;
    size_t    cap;      /* power of two */
    size_t    n;
} DcHash;

static inline void DcHash_init(Arena_T arena, DcHash *h, size_t expect)
{
    size_t cap = 64;
    while (cap < 2 * expect + 16) cap <<= 1;
    h->key = (uint64_t *)ARENA_ALLOC(arena, cap * sizeof *h->key);
    h->val = (int32_t *)ARENA_ALLOC(arena, cap * sizeof *h->val);
    memset(h->key, 0xff, cap * sizeof *h->key);
    h->cap = cap; h->n = 0;
}

static inline size_t dc_hash_mix(uint64_t k)
{
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
    return (size_t)k;
}

/* the slot of key (existing or empty); -1 when the table is full */
static inline long DcHash_slot(const DcHash *h, uint64_t key)
{
    size_t m = h->cap - 1, i = dc_hash_mix(key) & m;
    for (size_t probe = 0; probe < h->cap; probe++, i = (i + 1) & m)
        if (h->key[i] == key || h->key[i] == UINT64_MAX) return (long)i;
    return -1;
}

/* value of key, or -1 */
static inline int32_t DcHash_get(const DcHash *h, uint64_t key)
{
    long s = DcHash_slot(h, key);
    return (s >= 0 && h->key[s] == key) ? h->val[s] : -1;
}

/* insert key -> val when absent; returns the stored value (existing or new), -1 when full */
static inline int32_t DcHash_put(DcHash *h, uint64_t key, int32_t val)
{
    long s = DcHash_slot(h, key);
    if (s < 0) return -1;
    if (h->key[s] == key) return h->val[s];
    h->key[s] = key; h->val[s] = val; h->n++;
    return val;
}

static inline uint64_t DcHash_key2(uint32_t a, uint32_t b) { return ((uint64_t)a << 32) | (uint64_t)b; }

#endif
