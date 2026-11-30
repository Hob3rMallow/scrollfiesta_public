/* Immutable buffers shared only by an explicitly cloned handle family.
 * Local hits need no synchronization. Each local slot pins its entry; a miss
 * acquires the replacement before releasing an evicted entry, so an allocation
 * failure cannot corrupt the old slot. At most one extra chunk per concurrent
 * miss is transiently live. Entries with no pins are immediately returned to
 * the OS; no unbounded secondary cache or malloc arena holds chunk pages.
 * Bucket locks serialize publication of a complete read, not voxel sampling.
 * Bucket -> stats is the only nested lock order.
 * (2026-10-27) RETENTION (ZarrU8_set_retention; off by default): a bucket keeps
 * up to `keep` entries with no pins on its idle list, newest first, and drops
 * the oldest past that; a kept entry stays in its bucket's chain, so dropping
 * one needs no other bucket's lock.  The buffers a retaining family drops go to
 * its pool, which its loads take before new pages (a fresh 2 MiB buffer was
 * ~70% of a load on SPICYBOY at 32 threads).  Lock order: bucket -> stats and
 * bucket -> pool; stats and pool are leaves. */
#define ZU_SHARED_BUCKETS 256
#define ZU_SHARED_POOL_MAX 64   /* (2026-10-27) dropped buffers a retaining family holds for its next loads */

typedef struct ZuSharedChunk {
    struct ZuSharedChunk *next;
    struct ZuSharedChunk *idle_prev, *idle_next;   /* (2026-10-27) its bucket's idle list while kept with no pin */
    long key[3];
    uint8_t *data;
    size_t refs;
    int missing, mapped;
} ZuSharedChunk;

typedef struct ZuSharedBucket {
    ves_mutex_t lock;
    ZuSharedChunk *head;
    ZuSharedChunk *idle_new, *idle_old;   /* (2026-10-27) its entries with no pin, newest first: how many, at most how many */
    size_t idle, keep;
} ZuSharedBucket;

typedef struct ZuSharedCache {
    ZuSharedBucket bucket[ZU_SHARED_BUCKETS];
    ves_mutex_t stats_lock;
    ZarrU8CacheStats stats;
    size_t nbytes;
    ves_mutex_t pool_lock;                /* (2026-10-27) guards pool / pool_n */
    uint8_t *pool[ZU_SHARED_POOL_MAX];
    size_t pool_n;
} ZuSharedCache;

static size_t zu_hash(long cz, long cy, long cx)
{
    /* Widen before multiplication: Windows long is 32 bits, and real scroll
     * chunk coordinates overflow the legacy signed-long products. */
    uint64_t h = (uint64_t)cz*73856093u ^ (uint64_t)cy*19349663u ^ (uint64_t)cx*83492791u;
    return (size_t)h;
}

static void zu_mutex_destroy(ves_mutex_t *lock)
{
#ifdef _WIN32
    (void)lock;
#else
    pthread_mutex_destroy(lock);
#endif
}

static ZuSharedCache *zu_shared_new(size_t nbytes)
{
    ZuSharedCache *cache = calloc(1, sizeof *cache);
    if (!cache) return NULL;
    cache->nbytes = nbytes;
    cache->stats.handles = 1;
    ves_mutex_init(&cache->stats_lock);
    ves_mutex_init(&cache->pool_lock);
    for (size_t i = 0; i < ZU_SHARED_BUCKETS; i++) ves_mutex_init(&cache->bucket[i].lock);
    return cache;
}

/* (2026-10-27) a recycled chunk buffer, or NULL */
static uint8_t *zu_pool_get(ZuSharedCache *cache)
{
    uint8_t *data = NULL;
    ves_mutex_lock(&cache->pool_lock);
    if (cache->pool_n) data = cache->pool[--cache->pool_n];
    ves_mutex_unlock(&cache->pool_lock);
    return data;
}

/* (2026-10-27) a buffer the family no longer uses: to its pool when the bucket retains (lock held), it is a read buffer
 * (never a mapped view) and the pool has room; else back to the system */
static void zu_buffer_give(ZuSharedCache *cache, const ZuSharedBucket *bucket, uint8_t *data, int mapped)
{
    if (data && !mapped && bucket->keep) {
        ves_mutex_lock(&cache->pool_lock);
        if (cache->pool_n < ZU_SHARED_POOL_MAX) { cache->pool[cache->pool_n++] = data; data = NULL; }
        ves_mutex_unlock(&cache->pool_lock);
    }
    zu_buffer_free(data,cache->nbytes,mapped);
}

static void zu_idle_unlink(ZuSharedBucket *bucket, ZuSharedChunk *entry)
{
    if (entry->idle_prev) entry->idle_prev->idle_next = entry->idle_next; else bucket->idle_new = entry->idle_next;
    if (entry->idle_next) entry->idle_next->idle_prev = entry->idle_prev; else bucket->idle_old = entry->idle_prev;
    entry->idle_prev = entry->idle_next = NULL; bucket->idle--;
}

static void zu_idle_push(ZuSharedBucket *bucket, ZuSharedChunk *entry)
{
    entry->idle_prev = NULL; entry->idle_next = bucket->idle_new;
    if (bucket->idle_new) bucket->idle_new->idle_prev = entry; else bucket->idle_old = entry;
    bucket->idle_new = entry; bucket->idle++;
}

/* an entry with no pin out of its bucket (lock held): its link, the accounting, its buffer, itself */
static void zu_shared_drop(ZuSharedCache *cache, ZuSharedBucket *bucket, ZuSharedChunk *entry)
{
    ZuSharedChunk **link = &bucket->head;
    while (*link != entry) link = &(*link)->next;
    *link = entry->next;
    ves_mutex_lock(&cache->stats_lock);
    cache->stats.chunks--;
    if (entry->data) cache->stats.bytes -= cache->nbytes;
    ves_mutex_unlock(&cache->stats_lock);
    zu_buffer_give(cache,bucket,entry->data,entry->mapped);
    free(entry);
}

/* (2026-10-27) a bucket's idle entries down to its keep, the oldest first (lock held) */
static void zu_idle_trim(ZuSharedCache *cache, ZuSharedBucket *bucket)
{
    while (bucket->idle > bucket->keep) {
        ZuSharedChunk *old = bucket->idle_old;
        zu_idle_unlink(bucket,old);
        ves_mutex_lock(&cache->stats_lock);
        cache->stats.idle_chunks--;
        ves_mutex_unlock(&cache->stats_lock);
        zu_shared_drop(cache,bucket,old);
    }
}

static ZuSharedChunk *zu_shared_acquire(ZarrU8 *z, long cz, long cy, long cx)
{
    ZuSharedCache *cache = z->shared;
    ZuSharedBucket *bucket = cache->bucket + zu_hash(cz,cy,cx)%ZU_SHARED_BUCKETS;
    ZuSharedChunk *entry = NULL;
    ves_mutex_lock(&bucket->lock);
    for (entry = bucket->head; entry; entry = entry->next) {
        if (entry->key[0] == cz && entry->key[1] == cy && entry->key[2] == cx) {
            int kept = entry->refs == 0;            /* (2026-10-27) an entry retention kept */
            if (kept) zu_idle_unlink(bucket,entry);
            entry->refs++;
            z->shared_hits++;
            ves_mutex_lock(&cache->stats_lock);
            cache->stats.shared_hits++;
            if (kept) { cache->stats.idle_chunks--; cache->stats.retained_hits++; }
            ves_mutex_unlock(&cache->stats_lock);
            ves_mutex_unlock(&bucket->lock);
            return entry;
        }
    }
    entry = calloc(1, sizeof *entry);
    if (entry) {
        char path[1500];
        FILE *file = NULL;
        int reused = 0;
        snprintf(path, sizeof path, "%s/0/%ld/%ld/%ld", z->root,cz,cy,cx);
#if ZARR_U8_MAPPED_CHUNKS
        entry->data = zu_map(path,cache->nbytes);
        entry->mapped = entry->data != NULL;
#endif
        if (!entry->data) {
        file = fopen(path,"rb");
        if (file) {
            if (bucket->keep) { entry->data = zu_pool_get(cache); reused = entry->data != NULL; }   /* (2026-10-27) */
            if (!entry->data) entry->data = zu_slot_alloc(cache->nbytes);
            if (!entry->data) {
                fclose(file); free(entry); ves_mutex_unlock(&bucket->lock);
                return NULL;
            }
            if (fread(entry->data,1,cache->nbytes,file) != cache->nbytes) entry->missing = 1;
            fclose(file);
        } else entry->missing = 1;
        }
        if (entry->missing) {
            /* Legacy semantics: a short chunk, including its readable prefix,
             * is all fill. A missing entry needs no full zero-filled buffer. */
            zu_buffer_give(cache,bucket,entry->data,entry->mapped); entry->data = NULL;
        }
        entry->key[0] = cz; entry->key[1] = cy; entry->key[2] = cx;
        entry->refs = 1;
        entry->next = bucket->head; bucket->head = entry;
        z->loads++;
        ves_mutex_lock(&cache->stats_lock);
        cache->stats.loads++;
        cache->stats.pool_reuses += (size_t)reused;
        cache->stats.chunks++;
        if (entry->data) cache->stats.bytes += cache->nbytes;
        if (cache->stats.chunks > cache->stats.peak_chunks) cache->stats.peak_chunks = cache->stats.chunks;
        if (cache->stats.bytes > cache->stats.peak_bytes) cache->stats.peak_bytes = cache->stats.bytes;
        ves_mutex_unlock(&cache->stats_lock);
    }
    ves_mutex_unlock(&bucket->lock);
    return entry;
}

static void zu_shared_release(ZuSharedCache *cache, ZuSharedChunk *entry)
{
    ZuSharedBucket *bucket = NULL;
    if (!entry) return;
    bucket = cache->bucket + zu_hash(entry->key[0],entry->key[1],entry->key[2])%ZU_SHARED_BUCKETS;
    ves_mutex_lock(&bucket->lock);
    if (--entry->refs == 0) {
        if (bucket->keep) {                     /* (2026-10-27) kept, newest first; the oldest past the bucket's keep dropped */
            zu_idle_push(bucket,entry);
            ves_mutex_lock(&cache->stats_lock);
            cache->stats.idle_chunks++;
            ves_mutex_unlock(&cache->stats_lock);
            zu_idle_trim(cache,bucket);
        } else zu_shared_drop(cache,bucket,entry);
    }
    ves_mutex_unlock(&bucket->lock);
}

int ZarrU8_set_retention(ZarrU8 *z, size_t keep_bytes)
{
    if (!z || !z->shared) return -1;
    ZuSharedCache *cache = z->shared;
    size_t chunks = cache->nbytes ? keep_bytes/cache->nbytes : 0;
    size_t keep = chunks/ZU_SHARED_BUCKETS+(size_t)(chunks%ZU_SHARED_BUCKETS != 0);
    for (size_t i = 0; i < ZU_SHARED_BUCKETS; i++) {
        ZuSharedBucket *bucket = cache->bucket+i;
        ves_mutex_lock(&bucket->lock);
        bucket->keep = keep;
        zu_idle_trim(cache,bucket);
        ves_mutex_unlock(&bucket->lock);
    }
    if (!keep) {                                /* off: no bucket gives to the pool any more; its buffers back to the system */
        ves_mutex_lock(&cache->pool_lock);
        for (size_t i = 0; i < cache->pool_n; i++) zu_slot_free(cache->pool[i],cache->nbytes);
        cache->pool_n = 0;
        ves_mutex_unlock(&cache->pool_lock);
    }
    return 0;
}

int ZarrU8_clone(ZarrU8 *dst, const ZarrU8 *src)
{
    if (!dst || !src || dst == src || !src->shared) return -1;
    memset(dst,0,sizeof *dst);
    memcpy(dst->root,src->root,sizeof dst->root);
    memcpy(dst->shape,src->shape,sizeof dst->shape);
    memcpy(dst->chunk,src->chunk,sizeof dst->chunk);
    memcpy(dst->csh,src->csh,sizeof dst->csh);
    memcpy(dst->cmask,src->cmask,sizeof dst->cmask);
    dst->pow2 = src->pow2; dst->slot_limit = src->slot_limit;
    dst->shared = src->shared;
    ves_mutex_lock(&dst->shared->stats_lock);
    dst->shared->stats.handles++;
    ves_mutex_unlock(&dst->shared->stats_lock);
    return 0;
}

void ZarrU8_cache_stats(const ZarrU8 *z, ZarrU8CacheStats *out)
{
    if (!out) return;
    memset(out,0,sizeof *out);
    if (!z || !z->shared) return;
    ves_mutex_lock(&z->shared->stats_lock);
    *out = z->shared->stats;
    ves_mutex_unlock(&z->shared->stats_lock);
}

static void zu_shared_close(ZuSharedCache *cache)
{
    size_t handles = 0;
    if (!cache) return;
    ves_mutex_lock(&cache->stats_lock);
    handles = --cache->stats.handles;
    ves_mutex_unlock(&cache->stats_lock);
    if (handles) return;
    /* Each handle drops its slots before dropping its family reference: what is left, retention kept. */
    for (size_t i = 0; i < ZU_SHARED_BUCKETS; i++) {
        ZuSharedChunk *entry = cache->bucket[i].head;
        while (entry) {
            ZuSharedChunk *next = entry->next;
            zu_buffer_free(entry->data,cache->nbytes,entry->mapped);
            free(entry);
            entry = next;
        }
        zu_mutex_destroy(&cache->bucket[i].lock);
    }
    for (size_t i = 0; i < cache->pool_n; i++) zu_slot_free(cache->pool[i],cache->nbytes);
    zu_mutex_destroy(&cache->pool_lock);
    zu_mutex_destroy(&cache->stats_lock);
    free(cache);
}
