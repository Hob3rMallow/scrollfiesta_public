/* asm_piece_grow.inc -- the post-layout repair: every laid-out piece grows into the material the prediction missed
 * (2026-10-21).
 *
 * The user, on the PHerc0358 21^3 annotator sheet ("these are very promising and chock full of ink but the fragments
 * are too small"): "post-layout where we look for missed material now that we have meshes and the UV placement, going
 * back *to* the volumetric data and also the predictions", "we should also try extending meshes directly using the
 * fiber predictions at their boundaries", and "(or consider a recursive strategy for bay-filling.)".  Goal: every region
 * of the annotator +50% area of good, correct material.
 *
 * Measured first (the 21^3, bk_v2 + v22 + tile cut): 72% of the ribbon pieces' boundary is OPEN -- no surface across
 * it -- and past it the F0 probability still carries a ridge below the 0.35 threshold (94-100% of open-boundary points
 * 3-16 vox out, PHerc0358 centred 4x5x5) and the CT a crest as often as on the sheet; the mesher covers 97.7% of the
 * predicted foreground, so the prediction's holes bound the pieces.  No local evidence says WHICH layer a point is on:
 * 5 vox off a sheet along its normal half the points still find a ridge within +-2 vox, fibres as often as on it, and
 * the fibre direction agrees within 15 deg 70% of the time (86% along the sheet).  The identity is the piece's own
 * continuity, the F0 bridge's rule (closeup_f0bridge.h): grow ring by ring from the piece and snap each new node only to
 * the evidence nearest its prediction.
 *
 * One piece, on the hole fill's 1-vox UV grid (alf_piece: covered nodes carry the 3-D point of the face over them,
 * filled holes their harmonic continuation), inside the piece's own grid (its layout bounding box: the region pack
 * places pieces by box, ASM_READING_RIBBON_GAP apart, so a grown piece never meets another in the ribbon):
 *   LEVELS (the user's recursive bay fill): the footprint F (covered, filled, grown) is closed at radius r for r in
 *     ASM_GROW_RADII, then the whole grid; at each level the candidates are the empty nodes of closing_r(F) next to
 *     F, ring after ring, so a bay fills from its walls and each level re-closes the footprint the previous one grew;
 *   PREDICTION: each 4-neighbour y of a candidate x already in F gives P(y) + R(y) (x - y) (R the orthonormal frame
 *     nearest the one-sided or central differences of P around y, so a prediction keeps the grid's 1 vox spacing);
 *   SNAP: the probability profile along the normal (+-ASM_GROW_SEARCH_VOX, trilinear, /255, [1 2 1]/4 smoothed): the
 *     ridge (local maximum >= ASM_GROW_P_LO, located between samples by a parabola) nearest the current surface, within
 *     ASM_GROW_BAND_SNAP_VOX of it while tracing and ASM_GROW_FIT_TOL of the solved surface to grow;
 *   SOLVE (v4): the band's 3-D points balance that signal against the piece's normals and the grid's metric in one
 *     least-squares solve, re-traced and re-solved ASM_GROW_TRACE_RUNS times (pipeline_constants.h, ASM_GROW_METRIC);
 *   REFUSED when: there is no such ridge; it does not stand ASM_GROW_PROMINENCE over the higher of the profile's
 *     minima within ASM_GROW_PROM_REACH_VOX either side (a merged band, or the crushed core's background); a second
 *     ridge within ASM_GROW_AMBIG_VOX stands out nearly as much (ASM_GROW_AMBIG_RATIO: two touching sheets); the CT
 *     shows a gap at the ridge (both flanks ASM_GROW_CT_GAP grey brighter than the ridge point: the ridge
 *     of a merged band sits between its two sheets); the fibre axis turns more than ASM_GROW_FIBRE_TURN_DEG from a
 *     neighbour's in the tangent plane where both see fibres (presence >= ASM_GROW_FIBRE_MIN); another laid-out piece's
 *     surface lies within ASM_GROW_OTHER_VOX of the point (material another piece already shows); or the piece's own
 *     surface lies within ASM_GROW_SELF_VOX of it more than ASM_GROW_SELF_UV vox away in its frame (a fold back over
 *     itself, the same papyrus twice).
 * A node refused from one side is tried again when a neighbour on another side is grown.  Every piece's fill joins the
 * point hash before anything grows; the pieces then grow in parallel (asm_repair_layer_fill.inc, alf_grow_all), and
 * the resolution takes them largest first, dropping what a larger piece's growth already shows, so no papyrus is
 * claimed twice.  Grown cells become GROW faces beside the export (stage6_grow.vmesh, chart ids in
 * stage6_grow_chart.i32: the rim chart), never inside it; the render mesh stage6_filled.vmesh is every registered
 * source face, then the fill, then the growth.  Without a probability volume nothing grows. */

#include <assert.h>

typedef struct ApgEvidence {
    ZarrU8 *prob;              /* F0 probability, round(255 p) (f0_prob_zarr) */
    ZarrU8 *ct;                /* the scan (nullable) */
    ZarrU8 *fp, *fx, *fy;      /* fibre presence, nx, ny (fiber_field_infer; nullable) */
} ApgEvidence;

/* (v9k) The growth's thread pool as a piece sees it: pieces not yet started (waiting) and running (active), the pool's
 * size.  Once none waits, a piece's band solves borrow the idle threads for their independent blocks. */
typedef struct ApgInner { int threads; long waiting, active, parked; } ApgInner;   /* (v9w) parked: threads waiting on the
                                                                                     * phase's memory budget */

typedef struct ApgStats {
    size_t pieces_tried, pieces_grown, nodes, faces, candidates, rings, levels;
    size_t refused_none, refused_far, refused_ambig, refused_thick, refused_gap, refused_fibre, refused_other, refused_self;
    size_t refused_stretch, solves, solve_failed, solve_unknowns_max;
    size_t resolved_overlap, resolved_detached;   /* the resolution (alf_resolve): nodes another piece's growth claimed first */
    size_t gap_filled, gap_refused;               /* the fill after the growth (alf_fill_growth): kept / refused by a guard */
    size_t ct_band, refused_ct_fibre;             /* (v11h) accepted onto the CT band where F0 is silent (at the acceptance step);
                                                   * refused there for no fibre presence */
    size_t fronts, resolution_fronts;             /* v6: join witnesses recorded while growing / by the resolution */
    double seconds, solve_seconds;
    /* (v9d) CPU seconds by phase, summed over the pieces: the piece's raster and fill (alf_piece), the levels' closings,
     * the band search, the predictions, the ridge traces, the acceptance (ridge, fibre, guards), the commit (stretch,
     * filaments, owners), the strips' gap fill; the slowest piece's wall time */
    double t_raster, t_fill, t_levels, t_band, t_pred, t_trace, t_accept, t_commit, t_gapfill, t_piece_max;
    double t_factor;   /* (v9i) of solve_seconds, the sparse factorization and solve alone (the rest: the system's assembly) */
    size_t solves_split, solve_blocks, solves_parallel;   /* (v9k) solves split into blocks, their blocks, solved on borrowed threads */
    size_t chunk_reads;   /* (v9x) 128^3 evidence chunks read from disk (cache misses of the borrowed threads' handles) */
    size_t seed_scan_nodes, seed_front_nodes; /* frontier search work, independent of grid allocation */
    double grid_bytes, grid_bytes_max, grid_dense_bytes;   /* (v10) the paged grids' memory at their most (summed, the largest)
                                                             * and the dense grids' 32 B a node over the same pieces */
    ApgInner *inner;   /* (v9k) the pool (NULL: none to borrow); never summed */
    const AgtHook *window;   /* (fill mode) the target's hook for EVERY growing piece: the growth window (agt_hook_near3) */
    AgtHook *target;   /* (fill mode) the target's hook when this piece is the target group (asm_grow_target_types.inc); never summed */
} ApgStats;

static void apg_stats_add(ApgStats *to, const ApgStats *s)
{
    to->pieces_tried += s->pieces_tried; to->pieces_grown += s->pieces_grown; to->nodes += s->nodes; to->faces += s->faces;
    to->candidates += s->candidates; to->rings += s->rings; to->levels += s->levels; to->refused_none += s->refused_none;
    to->refused_far += s->refused_far; to->refused_ambig += s->refused_ambig; to->refused_thick += s->refused_thick;
    to->refused_gap += s->refused_gap; to->refused_fibre += s->refused_fibre; to->refused_other += s->refused_other;
    to->refused_self += s->refused_self; to->refused_stretch += s->refused_stretch; to->solves += s->solves;
    to->solve_failed += s->solve_failed; to->resolved_overlap += s->resolved_overlap; to->resolved_detached += s->resolved_detached;
    to->gap_filled += s->gap_filled; to->gap_refused += s->gap_refused;
    to->ct_band += s->ct_band; to->refused_ct_fibre += s->refused_ct_fibre;
    to->fronts += s->fronts; to->resolution_fronts += s->resolution_fronts;
    if (s->solve_unknowns_max > to->solve_unknowns_max) to->solve_unknowns_max = s->solve_unknowns_max;
    to->solve_seconds += s->solve_seconds;
    to->t_raster += s->t_raster; to->t_fill += s->t_fill; to->t_levels += s->t_levels; to->t_band += s->t_band;
    to->t_pred += s->t_pred; to->t_trace += s->t_trace; to->t_accept += s->t_accept; to->t_commit += s->t_commit;
    to->t_gapfill += s->t_gapfill; to->t_piece_max = fmax(to->t_piece_max, s->t_piece_max); to->t_factor += s->t_factor;
    to->solves_split += s->solves_split; to->solve_blocks += s->solve_blocks; to->solves_parallel += s->solves_parallel;
    to->chunk_reads += s->chunk_reads;
    to->seed_scan_nodes += s->seed_scan_nodes; to->seed_front_nodes += s->seed_front_nodes;
    to->grid_bytes += s->grid_bytes; to->grid_bytes_max = fmax(to->grid_bytes_max, s->grid_bytes_max);
    to->grid_dense_bytes += s->grid_dense_bytes;
}

static void apg_evidence_free(ApgEvidence *e)
{
    ZarrU8 **z[5] = {&e->prob, &e->ct, &e->fp, &e->fx, &e->fy};
    for (int k = 0; k < 5; k++) if (*z[k]) { ZarrU8_close(*z[k]); free(*z[k]); *z[k] = NULL; }
}

/* (v9x) the chunks the handles read from disk so far (their caches' misses) */
static size_t apg_evidence_reads(const ApgEvidence *e)
{
    const ZarrU8 *z[5] = {e->prob, e->ct, e->fp, e->fx, e->fy}; size_t n = 0;
    for (int k = 0; k < 5; k++) if (z[k]) n += z[k]->loads;
    return n;
}

/* the same volumes on handles of the caller's own (the zarr reader's chunk cache is not shared between threads); the
 * fibre field's three, read only where a node is accepted, cache at most ASM_GROW_FIBRE_CACHE_SLOTS chunks */
static int apg_evidence_clone(const ApgEvidence *src, ApgEvidence *dst)
{
    memset(dst, 0, sizeof *dst);
    ZarrU8 *const from[5] = {src->prob, src->ct, src->fp, src->fx, src->fy};
    ZarrU8 **to[5] = {&dst->prob, &dst->ct, &dst->fp, &dst->fx, &dst->fy};
    for (int k = 0; k < 5; k++) {
        if (!from[k]) continue;
        ZarrU8 *z = calloc(1, sizeof *z);
        if (!z || ZarrU8_clone(z, from[k])) { free(z); apg_evidence_free(dst); return -1; }
        z->slot_limit = k >= 2 ? ASM_GROW_FIBRE_CACHE_SLOTS : ASM_GROW_EVIDENCE_CACHE_SLOTS;   /* (v9w) prob / CT capped too */
        *to[k] = z;
    }
    return 0;
}

/* ---- a 3-D point hash of every laid-out surface: xyz, the piece frame uv, the piece ---------------------------- */

typedef struct ApgHash {
    size_t *head, *next; float *xyz, *uv; int32_t *piece;
    size_t *bucket_key, *bucket_head, bucket_cap, bucket_used; /* occupied ORIGINAL buckets; chains and query order unchanged */
    uint64_t *bucket_bits; size_t *bucket_rank; /* sealed read-only heads, compacted by original bucket number */
    uint8_t *grown;   /* [cap]: 1 = a point of an earlier grow-join round's fill or growth (v7): a fold over it is
                       * judged at ASM_GROW_SELF_UV_GROWN, as over the piece's own growth, not at ASM_GROW_SELF_UV */
    size_t n, cap, mask; double cell;
    int grow;         /* (v9x) 1: the buckets double as the points fill them (apg_hash_add); only for a hash whose queries
                       * never read which point answered (a piece's own growth: apg_hash_conflict_dup without hit) */
    int compact;      /* (2026-11-28) 1: sealed in BUCKET ORDER (apg_hash_compact): each occupied bucket's points contiguous in
                       * their chain's order, bucket_head[r] .. bucket_head[r+1] for the r-th occupied bucket, and no `next` */
} ApgHash;

static size_t apg_cell_key(const ApgHash *h, long a, long b, long c)
{
    uint64_t k = (uint64_t)a*73856093u ^ (uint64_t)b*19349663u ^ (uint64_t)c*83492791u;
    return (size_t)((k*0x9E3779B97F4A7C15ull) >> 20) & h->mask;
}

static size_t apg_bucket_slot(size_t key, size_t mask)
{
    uint64_t x = (uint64_t)key*0x9E3779B97F4A7C15ull;
    return (size_t)(x^(x >> 32)) & mask;
}

static int apg_bucket_reserve(ApgHash *h)
{
    if (h->bucket_cap > SIZE_MAX/2) return -1;
    size_t cap = h->bucket_cap ? 2*h->bucket_cap : 1024;
    if (cap > SIZE_MAX/sizeof(size_t)) return -1;
    size_t *keys = calloc(cap, sizeof *keys), *heads = malloc(cap*sizeof *heads);
    if (!keys || !heads) { free(keys); free(heads); return -1; }
    for (size_t i = 0; i < h->bucket_cap; i++) if (h->bucket_key[i]) {
        size_t j = apg_bucket_slot(h->bucket_key[i], cap-1);
        while (keys[j]) j = (j+1) & (cap-1);
        keys[j] = h->bucket_key[i]; heads[j] = h->bucket_head[i];
    }
    free(h->bucket_key); free(h->bucket_head);
    h->bucket_key = keys; h->bucket_head = heads; h->bucket_cap = cap; return 0;
}

static size_t apg_popcount64(uint64_t x)
{
    x -= (x >> 1) & 0x5555555555555555ull;
    x = (x & 0x3333333333333333ull)+((x >> 2) & 0x3333333333333333ull);
    x = (x+(x >> 4)) & 0x0F0F0F0F0F0F0F0Full;
    return (size_t)((x*0x0101010101010101ull) >> 56);
}

static int apg_hash_seal(ApgHash *h)
{
    if (h->head || h->bucket_bits) return 0;
    size_t words = (h->mask+1)/64;
    if (h->bucket_used > SIZE_MAX/sizeof(size_t)) return -1;
    uint64_t *bits = calloc(words, sizeof *bits); size_t *rank = malloc(words*sizeof *rank);
    size_t *heads = h->bucket_used ? malloc(h->bucket_used*sizeof *heads) : NULL;
    if (!bits || !rank || (h->bucket_used && !heads)) { free(bits); free(rank); free(heads); return -1; }
    for (size_t i = 0; i < h->bucket_cap; i++) if (h->bucket_key[i]) {
        size_t key = h->bucket_key[i]-1; bits[key/64] |= (uint64_t)1 << (key%64);
    }
    size_t total = 0;
    for (size_t i = 0; i < words; i++) { rank[i] = total; total += apg_popcount64(bits[i]); }
    for (size_t i = 0; i < h->bucket_cap; i++) if (h->bucket_key[i]) {
        size_t key = h->bucket_key[i]-1; uint64_t bit = (uint64_t)1 << (key%64);
        heads[rank[key/64]+apg_popcount64(bits[key/64] & (bit-1))] = h->bucket_head[i];
    }
    free(h->bucket_key); free(h->bucket_head); h->bucket_key = NULL; h->bucket_head = heads; h->bucket_cap = 0;
    h->bucket_bits = bits; h->bucket_rank = rank;
    fprintf(stderr, "[surface hash] %zu points, %zu occupied buckets; head storage %zu -> %zu bytes (original keys/chains)\n",
            h->n, h->bucket_used, (h->mask+1)*sizeof(size_t), words*(sizeof(uint64_t)+sizeof(size_t))+h->bucket_used*sizeof(size_t));
    return 0;
}

/* (2026-11-28, an entire scroll) COMPACT: a sealed hash's points moved into BUCKET ORDER -- the r-th occupied bucket's
 * chain at bucket_head[r] .. bucket_head[r+1]-1, newest point first, exactly the order its chain walked -- so the 8 B a
 * point of `next` go and the arrays shrink to their size.  Every walk (apg_hash_range) visits the same points in the same
 * order and reads the same values; only the numbers a query hands back (hit) change, and every caller reads the hash's
 * own arrays with them.  A compact hash takes no more points.  A dense or unsealed hash is left as it is.  Each chain is
 * walked by one thread, its links read before they are overwritten with the points' places; the arrays are then moved
 * one at a time (the extra memory at its most: 8 B an occupied bucket + 12 B a point). */
static int apg_hash_compact(ApgHash *h)
{
    if (h->compact || h->head || !h->bucket_bits) return 0;
    const size_t used = h->bucket_used, n = h->n;
    if (used >= SIZE_MAX/sizeof(size_t)-1 || used > (size_t)LONG_MAX || n > SIZE_MAX/(3*sizeof(float))) return -1;
    size_t *start = malloc((used+1)*sizeof *start); if (!start) return -1;
    const long nu = (long)used; long r = 0, k = 0;
#pragma omp parallel for schedule(dynamic, 4096)
    for (r = 0; r < nu; r++) {
        size_t len = 0;
        for (size_t i = h->bucket_head[r]; i != SIZE_MAX; i = h->next[i]) len++;
        start[r] = len;
    }
    size_t at = 0;
    for (size_t b = 0; b < used; b++) { size_t len = start[b]; start[b] = at; at += len; }
    start[used] = at;
    if (at != n) { free(start); return -1; }          /* every point lies on exactly one chain */
#pragma omp parallel for schedule(dynamic, 4096)
    for (r = 0; r < nu; r++) {
        size_t pos = start[r];
        for (size_t i = h->bucket_head[r]; i != SIZE_MAX; ) { size_t nx = h->next[i]; h->next[i] = pos++; i = nx; }
    }
    const size_t *to = h->next; const long nn = (long)n;
    if (n > (size_t)LONG_MAX) { free(start); return -1; }
    {
        float *x = malloc((n ? 3*n : 1)*sizeof *x); if (!x) { free(start); return -1; }
#pragma omp parallel for schedule(static)
        for (k = 0; k < nn; k++) memcpy(x+3*to[k], h->xyz+3*(size_t)k, 3*sizeof *x);
        free(h->xyz); h->xyz = x;
    }
    {
        float *u = malloc((n ? 2*n : 1)*sizeof *u); if (!u) { free(start); return -1; }
#pragma omp parallel for schedule(static)
        for (k = 0; k < nn; k++) { u[2*to[k]] = h->uv[2*(size_t)k]; u[2*to[k]+1] = h->uv[2*(size_t)k+1]; }
        free(h->uv); h->uv = u;
    }
    {
        int32_t *pc = malloc((n ? n : 1)*sizeof *pc); if (!pc) { free(start); return -1; }
#pragma omp parallel for schedule(static)
        for (k = 0; k < nn; k++) pc[to[k]] = h->piece[k];
        free(h->piece); h->piece = pc;
    }
    {
        uint8_t *gw = malloc(n ? n : 1); if (!gw) { free(start); return -1; }
#pragma omp parallel for schedule(static)
        for (k = 0; k < nn; k++) gw[to[k]] = h->grown[k];
        free(h->grown); h->grown = gw;
    }
    free(h->next); h->next = NULL;
    free(h->bucket_head); h->bucket_head = start;
    h->cap = n; h->compact = 1;
    return 0;
}

static size_t *apg_hash_write_head(ApgHash *h, size_t key);

/* A later insertion can reopen the dictionary without changing any chain. */
static int apg_hash_unseal(ApgHash *h)
{
    if (h->compact) return -1;                         /* a compact hash takes no more points */
    ApgHash map; memset(&map, 0, sizeof map);
    if (apg_bucket_reserve(&map)) return -1;
    size_t at = 0, words = (h->mask+1)/64;
    for (size_t w = 0; w < words; w++) if (h->bucket_bits[w]) {
        for (size_t b = 0; b < 64; b++) if (h->bucket_bits[w] & ((uint64_t)1 << b)) {
            size_t *head = apg_hash_write_head(&map, 64*w+b);
            if (!head) { free(map.bucket_key); free(map.bucket_head); return -1; }
            *head = h->bucket_head[at++];
        }
    }
    free(h->bucket_bits); free(h->bucket_rank); free(h->bucket_head);
    h->bucket_bits = NULL; h->bucket_rank = NULL; h->bucket_key = map.bucket_key; h->bucket_head = map.bucket_head;
    h->bucket_cap = map.bucket_cap; h->bucket_used = map.bucket_used; return 0;
}

static size_t apg_hash_first(const ApgHash *h, size_t key)
{
    assert(!h->compact);                               /* a compact hash is walked with apg_hash_range */
    if (h->head) return h->head[key];
    if (h->bucket_bits) {
        uint64_t bit = (uint64_t)1 << (key%64), word = h->bucket_bits[key/64];
        return (word & bit) ? h->bucket_head[h->bucket_rank[key/64]+apg_popcount64(word & (bit-1))] : SIZE_MAX;
    }
    if (!h->bucket_cap) return SIZE_MAX;
    size_t stored = key+1, slot = apg_bucket_slot(stored, h->bucket_cap-1);
    while (h->bucket_key[slot] && h->bucket_key[slot] != stored) slot = (slot+1) & (h->bucket_cap-1);
    return h->bucket_key[slot] ? h->bucket_head[slot] : SIZE_MAX;
}

static size_t *apg_hash_write_head(ApgHash *h, size_t key)
{
    if (h->compact) return NULL;                       /* a compact hash takes no more points */
    if (h->head) return h->head+key;
    if (h->bucket_bits && apg_hash_unseal(h)) return NULL;
    size_t stored = key+1, slot = apg_bucket_slot(stored, h->bucket_cap-1);
    while (h->bucket_key[slot] && h->bucket_key[slot] != stored) slot = (slot+1) & (h->bucket_cap-1);
    if (h->bucket_key[slot]) return h->bucket_head+slot;
    if (h->bucket_used+1 > h->bucket_cap/2) {
        if (apg_bucket_reserve(h)) return NULL;
        slot = apg_bucket_slot(stored, h->bucket_cap-1);
        while (h->bucket_key[slot]) slot = (slot+1) & (h->bucket_cap-1);
    }
    h->bucket_key[slot] = stored; h->bucket_head[slot] = SIZE_MAX; h->bucket_used++;
    return h->bucket_head+slot;
}

/* (2026-11-28, an entire scroll) A chain walk that works on every hash, compact or chained:
 *     size_t end = 0; for (size_t i = apg_hash_range(h, key, &end); i != SIZE_MAX; i = apg_hash_step(h, i, end))
 * visits the points of key's bucket newest first, as the chains always did. */
static size_t apg_hash_range(const ApgHash *h, size_t key, size_t *end)
{
    *end = SIZE_MAX;
    if (!h->compact) return apg_hash_first(h, key);
    uint64_t bit = (uint64_t)1 << (key%64), word = h->bucket_bits[key/64];
    if (!(word & bit)) return SIZE_MAX;
    size_t r = h->bucket_rank[key/64]+apg_popcount64(word & (bit-1));
    *end = h->bucket_head[r+1];
    return h->bucket_head[r] < *end ? h->bucket_head[r] : SIZE_MAX;
}

static inline size_t apg_hash_step(const ApgHash *h, size_t i, size_t end)
{
    if (h->compact) return i+1 < end ? i+1 : SIZE_MAX;
    return h->next[i];
}

/* (2026-11-28) the point arrays at exactly `cap` points (never shrinking).  A hash whose size is known before its first point
 * (the round's surface hash, a dedup group's) skips the doubling: it left up to half the arrays unused (col27's round 6:
 * 595 M points in 2^30 slots) and copied them at every step.  Keys, chains and every query are unchanged. */
static int apg_hash_reserve(ApgHash *h, size_t cap)
{
    if (cap <= h->cap) return 0;
    if (h->compact || cap > SIZE_MAX/(3*sizeof(float))) return -1;
    size_t *nx = realloc(h->next, cap*sizeof *nx); if (!nx) return -1; h->next = nx;
    float *x = realloc(h->xyz, 3*cap*sizeof *x); if (!x) return -1; h->xyz = x;
    float *uu = realloc(h->uv, 2*cap*sizeof *uu); if (!uu) return -1; h->uv = uu;
    int32_t *pc = realloc(h->piece, cap*sizeof *pc); if (!pc) return -1; h->piece = pc;
    uint8_t *gw = realloc(h->grown, cap); if (!gw) return -1; h->grown = gw;
    h->cap = cap;
    return 0;
}

static int apg_hash_init_mode(ApgHash *h, size_t expect, double cell, int sparse)
{
    memset(h, 0, sizeof *h);
    if (expect > SIZE_MAX/2) return -1;
    size_t buckets = 1024;
    while (buckets < 2*expect) { if (buckets > SIZE_MAX/2) return -1; buckets *= 2; }
    h->mask = buckets-1; h->cell = cell;
    if (sparse) return apg_bucket_reserve(h);
    if (buckets > SIZE_MAX/sizeof *h->head) return -1;
    h->head = malloc(buckets*sizeof *h->head); if (!h->head) return -1;
    for (size_t i = 0; i < buckets; i++) h->head[i] = SIZE_MAX;
    return 0;
}

static int apg_hash_init(ApgHash *h, size_t expect, double cell)
{
    return apg_hash_init_mode(h, expect, cell, 0);
}

static int apg_hash_init_surface(ApgHash *h, size_t expect, double cell)
{
    return apg_hash_init_mode(h, expect, cell, expect >= ASM_GROW_SPARSE_HASH_MIN_POINTS);
}

static void apg_hash_free(ApgHash *h)
{
    free(h->head); free(h->next); free(h->xyz); free(h->uv); free(h->piece); free(h->grown);
    free(h->bucket_key); free(h->bucket_head); free(h->bucket_bits); free(h->bucket_rank); memset(h, 0, sizeof *h);
}

/* (v9x) the chains rebuilt over `buckets` (a power of two) heads, every point in index order -- each chain then runs from
 * its newest point down, as the additions left it */
static int apg_hash_rehash(ApgHash *h, size_t buckets)
{
    if (h->compact || buckets > SIZE_MAX/sizeof *h->head) return -1;
    size_t *head = malloc(buckets*sizeof *head); if (!head) return -1;
    for (size_t i = 0; i < buckets; i++) head[i] = SIZE_MAX;
    free(h->head); h->head = head; h->mask = buckets-1;
    /* Dynamically growing private hashes keep their existing dense policy. */
    free(h->bucket_key); free(h->bucket_head); h->bucket_key = h->bucket_head = NULL;
    free(h->bucket_bits); free(h->bucket_rank); h->bucket_bits = NULL; h->bucket_rank = NULL;
    h->bucket_cap = h->bucket_used = 0;
    for (size_t i = 0; i < h->n; i++) {
        const float *p = h->xyz+3*i;
        size_t key = apg_cell_key(h, (long)floor(p[0]/h->cell), (long)floor(p[1]/h->cell), (long)floor(p[2]/h->cell));
        h->next[i] = h->head[key]; h->head[key] = i;
    }
    return 0;
}

static int apg_hash_add(ApgHash *h, const float p[3], double u, double v, int32_t piece)
{
    if (h->grow && h->n >= h->mask+1 && apg_hash_rehash(h, 2*(h->mask+1))) return -1;   /* (v9x) one point a bucket at most */
    if (h->compact) return -1;                         /* a compact hash takes no more points */
    if (h->n == h->cap && (h->cap > SIZE_MAX/2 || apg_hash_reserve(h, h->cap ? 2*h->cap : (size_t)1 << 16))) return -1;
    size_t key = apg_cell_key(h, (long)floor(p[0]/h->cell), (long)floor(p[1]/h->cell), (long)floor(p[2]/h->cell));
    size_t *head = apg_hash_write_head(h, key); if (!head) return -1;
    size_t i = h->n++;
    memcpy(h->xyz+3*i, p, 3*sizeof *p); h->uv[2*i] = (float)u; h->uv[2*i+1] = (float)v; h->piece[i] = piece; h->grown[i] = 0;
    h->next[i] = *head; *head = i;
    return 0;
}

/* (gw4, 2026-11-29) THE SURFACE HASH BUILT IN PARALLEL, bit for bit the serial build.  agj_hash_build added the round's points
 * one at a time -- a random probe of the sparse head table each, the table rehashed at every doubling -- then sealed and
 * compacted: one busy core for ~80 s of col27's mid window at 64 threads (the 64-thread profile's samples after each SOLID
 * pass), and linear in the scroll.  Its result depends only on the points' keys and their order: a sealed hash keeps its
 * buckets in KEY order (the bitmap's rank), each bucket's chain runs from its newest point down, and the compact hash lays
 * exactly those chains out in that order.  So: every point's key (the same apg_cell_key of the same floors) in parallel;
 * the points sorted by key -- a stable partition by the key's top bits, then each part by (key, insertion index), a total
 * order, so the sort is the same on every platform -- and each bucket's run read newest first; the bitmap, the ranks and
 * the bucket heads (compact: the runs' starts) from the sorted keys; the arrays gathered in bucket order (compact) or
 * written in insertion order with each point's chain successor (chained).  apg_hash_build_runs_selftest compares every
 * field with the serial build's.  Sparse surface hashes only; a dense one, or a tiny one, is built as before. */
typedef struct ApgRun {             /* nv points of one chart in order: xyz[3 v], uv by AsmChart_point (chart NULL: 0, 0) */
    const AsmChart *chart; const float *xyz; size_t nv; int32_t piece; uint8_t grown;
} ApgRun;

typedef struct { uint64_t key, idx; } ApgKeyIdx;
static int apg_keyidx_order(const void *x, const void *y)
{
    const ApgKeyIdx *a = (const ApgKeyIdx *)x, *b = (const ApgKeyIdx *)y;
    if (a->key != b->key) return a->key < b->key ? -1 : 1;
    return a->idx < b->idx ? -1 : (a->idx > b->idx);
}

/* the serial build, as agj_hash_build made it: init, the arrays at their size, the points one at a time, seal, compact */
static int apg_hash_build_runs_serial(ApgHash *h, size_t expect, double cell, const ApgRun *runs, size_t nr, int compact)
{
    size_t points = 0;
    for (size_t r = 0; r < nr; r++) points += runs[r].nv;
    if (apg_hash_init_surface(h, expect, cell) || apg_hash_reserve(h, points)) return -1;
    for (size_t r = 0; r < nr; r++) {
        const ApgRun *R = runs+r;
        for (size_t v = 0; v < R->nv; v++) {
            double uv[2] = {0, 0};
            if (R->chart) AsmChart_point(R->chart, v, uv);
            if (apg_hash_add(h, R->xyz+3*v, uv[0], uv[1], R->piece)) return -1;
            h->grown[h->n-1] = R->grown;
        }
    }
    return apg_hash_seal(h) || (compact && apg_hash_compact(h)) ? -1 : 0;
}

static size_t apg_run_of(const size_t *base, size_t nr, size_t idx)  /* the run holding point idx: base[r] <= idx < base[r+1] */
{
    size_t lo = 0, hi = nr;
    while (hi-lo > 1) { size_t mid = lo+(hi-lo)/2; if (base[mid] <= idx) lo = mid; else hi = mid; }
    return lo;
}

static int apg_hash_build_runs(ApgHash *h, size_t expect, double cell, const ApgRun *runs, size_t nr, int compact, int threads)
{
    size_t points = 0;
    for (size_t r = 0; r < nr; r++) points += runs[r].nv;
    if (expect < ASM_GROW_SPARSE_HASH_MIN_POINTS || points < ASM_GROW_SPARSE_HASH_MIN_POINTS || threads < 2 || nr < 2 ||
        points > (size_t)LONG_MAX/4 || points > SIZE_MAX/(3*sizeof(float)))
        return apg_hash_build_runs_serial(h, expect, cell, runs, nr, compact);
    if (apg_hash_init_mode(h, expect, cell, 1)) return -1;             /* the serial build's mask and cell */
    free(h->bucket_key); free(h->bucket_head); h->bucket_key = h->bucket_head = NULL; h->bucket_cap = 0;
    const size_t n = points, words = (h->mask+1)/64;
    int keybits = 0; while (((size_t)1 << keybits) <= h->mask) keybits++;   /* the keys: < mask+1 = 2^keybits */
    const int B = keybits < 12 ? keybits : 12, shift = keybits-B;
    const size_t nbins = (size_t)1 << B, T = (size_t)threads;
    size_t *base = malloc((nr+1)*sizeof *base), *ord = malloc(n*sizeof *ord), *hist = calloc(T*nbins, sizeof *hist);
    size_t *bin0 = malloc((nbins+1)*sizeof *bin0), *cnt = calloc(T+1, sizeof *cnt), *heads = NULL, *nx = NULL, *rank = NULL;
    uint64_t *K = malloc(n*sizeof *K), *bits = NULL;
    float *xyz = malloc(3*n*sizeof *xyz), *uv = malloc(2*n*sizeof *uv); int32_t *pc = malloc(n*sizeof *pc); uint8_t *gw = malloc(n);
    int bad = 0;
    if (!compact) nx = malloc(n*sizeof *nx);
    if (!base || !ord || !hist || !bin0 || !cnt || !K || !xyz || !uv || !pc || !gw || (!compact && !nx)) goto fail;
    base[0] = 0;
    for (size_t r = 0; r < nr; r++) base[r+1] = base[r]+runs[r].nv;
    {   /* every point's key; chained: its arrays in insertion order too */
        long nrl = (long)nr, rq = 0;
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads)
        for (rq = 0; rq < nrl; rq++) {
            const ApgRun *R = runs+rq; const size_t b0 = base[rq];
            for (size_t v = 0; v < R->nv; v++) {
                const float *p = R->xyz+3*v;
                K[b0+v] = (uint64_t)apg_cell_key(h, (long)floor(p[0]/h->cell), (long)floor(p[1]/h->cell), (long)floor(p[2]/h->cell));
                if (!compact) {
                    double q[2] = {0, 0};
                    if (R->chart) AsmChart_point(R->chart, v, q);
                    memcpy(xyz+3*(b0+v), p, 3*sizeof *p); uv[2*(b0+v)] = (float)q[0]; uv[2*(b0+v)+1] = (float)q[1];
                    pc[b0+v] = R->piece; gw[b0+v] = R->grown;
                }
            }
        }
    }
    {   /* the stable partition by the key's top B bits: per-thread counts over contiguous index ranges, bins then threads */
        long Tl = (long)T, t = 0;
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (t = 0; t < Tl; t++) {
            const size_t lo = n*(size_t)t/T, hi = n*((size_t)t+1)/T; size_t *hh = hist+(size_t)t*nbins;
            for (size_t i = lo; i < hi; i++) hh[K[i] >> shift]++;
        }
        size_t at = 0;
        for (size_t b = 0; b < nbins; b++) {
            bin0[b] = at;
            for (size_t u = 0; u < T; u++) { size_t c = hist[u*nbins+b]; hist[u*nbins+b] = at; at += c; }
        }
        bin0[nbins] = at;
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (t = 0; t < Tl; t++) {
            const size_t lo = n*(size_t)t/T, hi = n*((size_t)t+1)/T; size_t *hh = hist+(size_t)t*nbins;
            for (size_t i = lo; i < hi; i++) ord[hh[K[i] >> shift]++] = i;
        }
    }
    {   /* each part by (key, index): it holds its points in index order already */
        long nb = (long)nbins, bq = 0;
#pragma omp parallel num_threads(threads)
        {
            ApgKeyIdx *tmp = NULL; size_t tcap = 0;
#pragma omp for schedule(dynamic, 1)
            for (bq = 0; bq < nb; bq++) {
                const size_t s = bin0[bq], m = bin0[bq+1]-s;
                if (m < 2 || bad) continue;
                if (m > tcap) {
                    free(tmp); tcap = m; tmp = (ApgKeyIdx *)malloc(m*sizeof *tmp);
                    if (!tmp) {
                        tcap = 0;
#pragma omp atomic
                        bad |= 1;
                        continue;
                    }
                }
                int sorted = 1;
                for (size_t k = 0; k < m; k++) {
                    tmp[k].key = K[ord[s+k]]; tmp[k].idx = ord[s+k];
                    if (k && tmp[k].key < tmp[k-1].key) sorted = 0;
                }
                if (sorted) continue;                                   /* already by (key, index) */
                qsort(tmp, m, sizeof *tmp, apg_keyidx_order);
                for (size_t k = 0; k < m; k++) ord[s+k] = (size_t)tmp[k].idx;
            }
            free(tmp);
        }
        if (bad) goto fail;
    }
    {   /* the buckets: a run of equal keys each, in key order; per-thread counts of the runs starting in a position range */
        long Tl = (long)T, t = 0;
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (t = 0; t < Tl; t++) {
            const size_t lo = n*(size_t)t/T, hi = n*((size_t)t+1)/T; size_t c = 0;
            for (size_t p = lo; p < hi; p++) c += (size_t)(p == 0 || K[ord[p]] != K[ord[p-1]]);
            cnt[t+1] = c;
        }
        for (size_t u = 0; u < T; u++) cnt[u+1] += cnt[u];
        const size_t used = cnt[T];
        bits = calloc(words ? words : 1, sizeof *bits); rank = malloc((words ? words : 1)*sizeof *rank);
        heads = malloc((compact ? used+1 : (used ? used : 1))*sizeof *heads);
        if (!bits || !rank || !heads) goto fail;
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (t = 0; t < Tl; t++) {
            const size_t lo = n*(size_t)t/T, hi = n*((size_t)t+1)/T;
            /* the rank of the bucket position lo lies in, less one at a run start: cnt[t] runs start before lo (cnt[0] = 0
             * wraps to SIZE_MAX; position 0 always starts a run, which brings it to 0) */
            size_t r = cnt[t]-1;
            for (size_t p = lo; p < hi; p++) {
                const uint64_t key = K[ord[p]];
                const int first = p == 0 || key != K[ord[p-1]], last = p+1 == n || K[ord[p+1]] != key;
                if (first) {
                    r++;
                    const uint64_t m = (uint64_t)1 << (key%64);
#pragma omp atomic
                    bits[key/64] |= m;
                    if (compact) heads[r] = p;
                }
                if (!compact) {
                    nx[ord[p]] = first ? SIZE_MAX : ord[p-1];
                    if (last) heads[r] = ord[p];
                }
            }
        }
        if (compact) heads[used] = n;
        size_t total = 0;
        for (size_t w = 0; w < words; w++) { rank[w] = total; total += apg_popcount64(bits[w]); }
        if (total != used) goto fail;
        if (compact) {   /* each bucket's run newest first, the arrays gathered into bucket order */
#pragma omp parallel for schedule(static, 1) num_threads(threads)
            for (t = 0; t < Tl; t++) {
                const size_t lo = n*(size_t)t/T, hi = n*((size_t)t+1)/T;
                size_t r = 0;
                {   /* the bucket holding position lo: the last run start at or before it */
                    size_t a = 0, z = used;
                    while (z-a > 1) { size_t mid = a+(z-a)/2; if (heads[mid] <= lo) a = mid; else z = mid; }
                    r = a;
                }
                for (size_t p = lo; p < hi; p++) {
                    while (heads[r+1] <= p) r++;
                    const size_t s = heads[r], e = heads[r+1], dst = s+(e-1-p), idx = ord[p];
                    const size_t rr = apg_run_of(base, nr, idx), v = idx-base[rr];
                    const ApgRun *R = runs+rr;
                    double q[2] = {0, 0};
                    if (R->chart) AsmChart_point(R->chart, v, q);
                    memcpy(xyz+3*dst, R->xyz+3*v, 3*sizeof *xyz); uv[2*dst] = (float)q[0]; uv[2*dst+1] = (float)q[1];
                    pc[dst] = R->piece; gw[dst] = R->grown;
                }
            }
        }
        h->n = n; h->cap = n; h->xyz = xyz; h->uv = uv; h->piece = pc; h->grown = gw; h->next = nx;
        h->bucket_used = used; h->bucket_bits = bits; h->bucket_rank = rank; h->bucket_head = heads; h->compact = compact ? 1 : 0;
        fprintf(stderr, "[surface hash] %zu points, %zu occupied buckets; head storage %zu -> %zu bytes (original keys/chains)\n",
                h->n, h->bucket_used, (h->mask+1)*sizeof(size_t), words*(sizeof(uint64_t)+sizeof(size_t))+h->bucket_used*sizeof(size_t));
    }
    free(base); free(ord); free(hist); free(bin0); free(cnt); free(K);
    return 0;
fail:
    free(base); free(ord); free(hist); free(bin0); free(cnt); free(K); free(bits); free(rank); free(heads); free(nx);
    free(xyz); free(uv); free(pc); free(gw);
    apg_hash_free(h);
    return -1;
}

/* The hash's points of the charts the ribbon left out (its minimum piece area: on the 4x5x5 651 of 714 pieces, 2.9 M of
 * 9.1 M vox^2), v5d: the growth ran past them unseen, and painted back into F0 its sheets fused with theirs on the next
 * layer (the re-assembly's stacked refusals x3).  Such a point is the same sheet when it lies within ASM_GROW_ABSORB_VOX
 * of the node's tangent plane (the growth runs over the fragment: its material joins the piece), the next layer --
 * a material contact -- otherwise. */
#define APG_ABSORBABLE (-2)

/* A FRONT record (v6, the grow-join rounds, asm_grow_join.inc): one physical point in two pieces' layouts -- (ua, va) in
 * piece a's frame, (ub, vb) in piece b's -- where a's growth met b's surface in its tangent plane, or the resolution
 * dropped a's growth because b's already shows that papyrus.  The joins' witness rows. */
typedef struct ApgFront { int32_t a, b; float ua, va, ub, vb; } ApgFront;
typedef struct ApgFronts { ApgFront *f; size_t n, cap; } ApgFronts;

/* (v11) A RIM reason, the growth ledger grow_rims.csv (the user, 2026-10-23: "we didn't actually grow the areas we wanted
 * to grow"): an empty node beside the piece's rim as the growth round left it, with the reason the band last refused
 * it -- 1 no ridge, 2 ridge too far, 3 ambiguous, 4 merged band, 5 CT gap, 6 fibre turn, 7 another piece's surface, 8 the
 * piece's own fold, 9 stretch, 10 the strips' far ridge -- its last predicted 3-D point and its layout position; every
 * ASM_GROW_RIM_WHY_STRIDE-th such node of a piece. */
typedef struct ApgRim { float z, y, x, u, v; uint8_t why; } ApgRim;
typedef struct ApgRims { ApgRim *r; size_t n, cap; } ApgRims;

static int apg_rim_push(ApgRims *rs, const float p[3], double u, double v, uint8_t why)
{
    if (rs->n == rs->cap) {
        size_t cap = rs->cap ? 2*rs->cap : 1024; ApgRim *nr = realloc(rs->r, cap*sizeof *nr);
        if (!nr) return -1; rs->r = nr; rs->cap = cap;
    }
    ApgRim *r = rs->r+rs->n++;
    r->z = p[0]; r->y = p[1]; r->x = p[2]; r->u = (float)u; r->v = (float)v; r->why = why;
    return 0;
}

static void apg_rims_free(ApgRims *rs) { free(rs->r); memset(rs, 0, sizeof *rs); }

static int apg_front_push(ApgFronts *fr, int32_t a, int32_t b, double ua, double va, double ub, double vb)
{
    if (fr->n == fr->cap) {
        size_t cap = fr->cap ? 2*fr->cap : 1024; ApgFront *nf = realloc(fr->f, cap*sizeof *nf);
        if (!nf) return -1; fr->f = nf; fr->cap = cap;
    }
    ApgFront *f = fr->f+fr->n++;
    f->a = a; f->b = b; f->ua = (float)ua; f->va = (float)va; f->ub = (float)ub; f->vb = (float)vb;
    return 0;
}

static void apg_fronts_free(ApgFronts *fr) { free(fr->f); memset(fr, 0, sizeof *fr); }

static int apg_fronts_append(ApgFronts *to, const ApgFronts *from)
{
    for (size_t i = 0; i < from->n; i++) {
        const ApgFront *f = from->f+i;
        if (apg_front_push(to, f->a, f->b, f->ua, f->va, f->ub, f->vb)) return -1;
    }
    return 0;
}

/* ---- (2026-12-11, gjheap2) a thread's cache of freed blocks, by exact size and kind ---------------------------------
 * (ASM_GROW_TC_BYTES) The growth's node lists, FIFOs, fibre maps, paged layers and closing scratch take their blocks
 * here and give them back here: a block given back waits on its thread for the next request of its size and kind.  Kind
 * 0 is malloc's (plain free() still frees one right), kind 1 ag_sys_alloc's.  A block handed back holds what its last
 * owner left (mode 2: poisoned), as malloc's might: every value is written before it is read (apg_selftest_keep grows a
 * piece with the cache off, on and poisoned and gets the same bits; apg_selftest_tc). */
typedef struct ApgTcSlot { void *p; size_t bytes, stamp; int kind; } ApgTcSlot;
typedef struct ApgTc { ApgTcSlot slot[ASM_GROW_TC_SLOTS]; size_t bytes, clock, hits, misses; } ApgTc;
static VES_THREAD_LOCAL ApgTc apg_tc;
static int apg_tc_mode = 1;      /* 0 none (malloc and free as before), 1 cached, 2 cached and poisoned at every hand-back
                                  * (selftests: apg_selftest_keep sets it with apg_keep_mode) */
static void *ag_sys_alloc(size_t n);
static void ag_sys_free(void *p, size_t n);

/* the bytes a block holds (a system block: whole pages) */
static size_t apg_tc_held(int kind, size_t bytes) { return kind ? (bytes+4095) & ~(size_t)4095 : bytes; }

static void apg_tc_let_go(int kind, void *p, size_t bytes)
{
    if (kind) ag_sys_free(p, bytes); else free(p);
}

/* a block of `bytes` (kind 0: malloc's, 1: ag_sys_alloc's): this thread's newest kept one of that size and kind, else a
 * new one.  NULL: out of memory */
static void *apg_tc_get(int kind, size_t bytes)
{
    ApgTc *tc = &apg_tc;
    if (apg_tc_mode && bytes >= (kind ? 1 : ASM_GROW_TC_MIN_BYTES)) {
        size_t best = ASM_GROW_TC_SLOTS;
        for (size_t s = 0; s < ASM_GROW_TC_SLOTS; s++) {
            const ApgTcSlot *t = tc->slot+s;
            if (t->p && t->kind == kind && t->bytes == bytes && (best == ASM_GROW_TC_SLOTS || t->stamp > tc->slot[best].stamp))
                best = s;
        }
        if (best < ASM_GROW_TC_SLOTS) {
            void *p = tc->slot[best].p;
            tc->bytes -= apg_tc_held(kind, bytes); memset(tc->slot+best, 0, sizeof tc->slot[best]); tc->hits++;
            if (apg_tc_mode == 2) memset(p, 0xA5, bytes);
            return p;
        }
        tc->misses++;
    }
    return kind ? ag_sys_alloc(bytes) : malloc(bytes ? bytes : 1);
}

/* block p (NULL: nothing) of `bytes`, as apg_tc_get gave it or as malloc / ag_sys_alloc made it, back: kept on this
 * thread (its oldest let go while the kept would pass ASM_GROW_TC_BYTES or ASM_GROW_TC_SLOTS), else let go */
static void apg_tc_put(int kind, void *p, size_t bytes)
{
    if (!p) return;
    ApgTc *tc = &apg_tc;
    const size_t held = apg_tc_held(kind, bytes);
    if (!apg_tc_mode || bytes < (kind ? 1 : ASM_GROW_TC_MIN_BYTES) || held > ASM_GROW_TC_BYTES/4) {
        apg_tc_let_go(kind, p, bytes);
        return;
    }
    for (;;) {
        size_t empty = ASM_GROW_TC_SLOTS, oldest = ASM_GROW_TC_SLOTS;
        for (size_t s = 0; s < ASM_GROW_TC_SLOTS; s++) {
            if (!tc->slot[s].p) { if (empty == ASM_GROW_TC_SLOTS) empty = s; continue; }
            if (oldest == ASM_GROW_TC_SLOTS || tc->slot[s].stamp < tc->slot[oldest].stamp) oldest = s;
        }
        if (empty < ASM_GROW_TC_SLOTS && tc->bytes+held <= ASM_GROW_TC_BYTES) {
            ApgTcSlot *t = tc->slot+empty;
            t->p = p; t->bytes = bytes; t->kind = kind; t->stamp = ++tc->clock; tc->bytes += held;
            return;
        }
        assert(oldest < ASM_GROW_TC_SLOTS);               /* full, or past the bytes: something is kept */
        const ApgTcSlot o = tc->slot[oldest];
        memset(tc->slot+oldest, 0, sizeof tc->slot[oldest]); tc->bytes -= apg_tc_held(o.kind, o.bytes);
        apg_tc_let_go(o.kind, o.p, o.bytes);
    }
}

/* realloc's, kind 0: a block of new_bytes holding the first min(old_bytes, new_bytes) of p's (p NULL: none), p back to
 * the cache.  NULL: out of memory, p still the caller's */
static void *apg_tc_realloc(void *p, size_t old_bytes, size_t new_bytes)
{
    void *nv = apg_tc_get(0, new_bytes);
    if (!nv) return NULL;
    if (p) { memcpy(nv, p, old_bytes < new_bytes ? old_bytes : new_bytes); apg_tc_put(0, p, old_bytes); }
    return nv;
}

/* this thread's kept blocks let go (selftests; a worker's cache lives as long as its thread, like its keep) */
static void apg_tc_release(void)
{
    ApgTc *tc = &apg_tc;
    for (size_t s = 0; s < ASM_GROW_TC_SLOTS; s++) if (tc->slot[s].p) apg_tc_let_go(tc->slot[s].kind, tc->slot[s].p, tc->slot[s].bytes);
    memset(tc, 0, sizeof *tc);
}

/* ---- (v9x) node lists the size of what they list (2026-10-23) -------------------------------------------------
 * The worker 21^3 v9t2m run peaked at 578 GB in round 2's growth: 64 threads, each on a joined group's grid of up to 375 M
 * nodes, a grid ~5x its group's footprint (the layout box and the growth's margin); a 32^3's groups are ~3.5x those.  The
 * grids' breadth-first queues, bands and hole lists were W x H arrays of size_t (8 B a node each).  ApgNodes is a list in
 * push order (holes, bands, queues whose order the computation reads back); ApgFifo a ring the size of a flood's front
 * (the outside floods, of which only the node set is kept).  The same nodes in the same order: the output is unchanged. */
typedef struct ApgNodes { size_t *v; size_t n, cap; } ApgNodes;

static int apg_nodes_push(ApgNodes *l, size_t x)
{
    if (l->n == l->cap) {
        size_t cap = l->cap ? 2*l->cap : 4096; size_t *nv = apg_tc_realloc(l->v, l->cap*sizeof *l->v, cap*sizeof *nv);   /* gjheap2 */
        if (!nv) return -1;
        l->v = nv; l->cap = cap;
    }
    l->v[l->n++] = x;
    return 0;
}

static void apg_nodes_free(ApgNodes *l) { apg_tc_put(0, l->v, l->cap*sizeof *l->v); memset(l, 0, sizeof *l); }

typedef struct ApgFifo { size_t *v; size_t head, n, cap; } ApgFifo;   /* cap 0 or a power of two */

static int apg_fifo_push(ApgFifo *f, size_t x)
{
    if (f->n == f->cap) {                              /* full: unwrapped into a ring twice the size */
        size_t cap = f->cap ? 2*f->cap : 4096; size_t *nv = apg_tc_get(0, cap*sizeof *nv);   /* gjheap2 */
        if (!nv) return -1;
        for (size_t i = 0; i < f->n; i++) nv[i] = f->v[(f->head+i) & (f->cap-1)];
        apg_tc_put(0, f->v, f->cap*sizeof *f->v); f->v = nv; f->head = 0; f->cap = cap;
    }
    f->v[(f->head+f->n) & (f->cap-1)] = x; f->n++;
    return 0;
}

static size_t apg_fifo_pop(ApgFifo *f)
{
    size_t x = f->v[f->head];
    f->head = (f->head+1) & (f->cap-1); f->n--;
    return x;
}

static void apg_fifo_free(ApgFifo *f) { apg_tc_put(0, f->v, f->cap*sizeof *f->v); memset(f, 0, sizeof *f); }

/* (v9x) the fibre axes measured at a piece's known nodes, by node (open addressing; key node + 1, 0 empty): the W x H
 * cache (12 B + a flag a node) held the few nodes next to accepted ones */
typedef struct ApgFibMap { size_t *key; float *val; size_t n, cap; } ApgFibMap;   /* cap 0 or a power of two */

static size_t apg_fib_slot(size_t key, size_t mask) { return (size_t)(((uint64_t)key*0x9E3779B97F4A7C15ull) >> 24) & mask; }

static int apg_fib_grow(ApgFibMap *m)
{
    size_t cap = m->cap ? 2*m->cap : 4096;
    size_t *key = apg_tc_get(0, cap*sizeof *key); float *val = apg_tc_get(0, 3*cap*sizeof *val);   /* gjheap2 */
    if (!key || !val) { apg_tc_put(0, key, cap*sizeof *key); apg_tc_put(0, val, 3*cap*sizeof *val); return -1; }
    memset(key, 0, cap*sizeof *key);                  /* every slot empty (calloc's zeros) */
    for (size_t s = 0; s < m->cap; s++) if (m->key[s]) {
        size_t t = apg_fib_slot(m->key[s], cap-1);
        while (key[t]) t = (t+1) & (cap-1);
        key[t] = m->key[s]; memcpy(val+3*t, m->val+3*s, 3*sizeof *val);
    }
    apg_tc_put(0, m->key, m->cap*sizeof *m->key); apg_tc_put(0, m->val, 3*m->cap*sizeof *m->val);
    m->key = key; m->val = val; m->cap = cap;
    return 0;
}

static void apg_fib_free(ApgFibMap *m)
{
    apg_tc_put(0, m->key, m->cap*sizeof *m->key); apg_tc_put(0, m->val, 3*m->cap*sizeof *m->val);   /* gjheap2 */
    memset(m, 0, sizeof *m);
}

/* 1 when a point of ANOTHER piece lies within other_r of q (a left-out chart's point only when it lies more than
 * ASM_GROW_ABSORB_VOX off the plane through q of unit normal n; without n like any other piece's), 2 when the piece's
 * own surface lies within self_r of q but more than self_uv away from (u, v) in its frame, else 0.  hit (nullable): the
 * other piece's point on 1. */
/* (v8j) dup_ratio > 0: own material also counts as a fold when it lies much nearer in 3-D than in the layout -- farther
 * than dup_ratio x the 3-D distance + ASM_GROW_DUP_SLACK_UV away in the frame (the same surface lies about as far in both;
 * a growth reaching into a trail from both its sides covers the same papyrus a few cells apart, under self_uv) */
static int apg_hash_conflict_dup(const ApgHash *h, const double q[3], const double *n, int32_t piece, double u, double v,
                                 double other_r, double self_r, double self_uv, double dup_ratio, size_t *hit);
static int apg_hash_conflict(const ApgHash *h, const double q[3], const double *n, int32_t piece, double u, double v,
                             double other_r, double self_r, double self_uv, size_t *hit)
{
    return apg_hash_conflict_dup(h, q, n, piece, u, v, other_r, self_r, self_uv, 0, hit);
}

/* (fill mode) as apg_hash_conflict_dup, and with absorb_prov_vox > 0 a point of ANOTHER piece that is PROVISIONAL (grown: an
 * earlier round's fill, growth or membrane) and lies within absorb_prov_vox of the plane through q is passed over as the same
 * sheet (*absorbed set): the target's own growth takes that papyrus; the foreign faces under it are trimmed after the round.
 * A source point never absorbs. */
static int apg_hash_conflict_tgt(const ApgHash *h, const double q[3], const double *n, int32_t piece, double u, double v,
                                 double other_r, double self_r, double self_uv, double dup_ratio, size_t *hit, double absorb_prov_vox,
                                 int *absorbed)
{
    double r = fmax(other_r, self_r);
    long a0 = (long)floor((q[0]-r)/h->cell), a1 = (long)floor((q[0]+r)/h->cell);
    long b0 = (long)floor((q[1]-r)/h->cell), b1 = (long)floor((q[1]+r)/h->cell);
    long c0 = (long)floor((q[2]-r)/h->cell), c1 = (long)floor((q[2]+r)/h->cell);
    int self = 0;
    for (long a = a0; a <= a1; a++) for (long b = b0; b <= b1; b++) for (long c = c0; c <= c1; c++) {
        size_t end = 0; for (size_t i = apg_hash_range(h, apg_cell_key(h, a, b, c), &end); i != SIZE_MAX; i = apg_hash_step(h, i, end)) {
            const float *p = h->xyz+3*i;
            double d2 = (p[0]-q[0])*(p[0]-q[0])+(p[1]-q[1])*(p[1]-q[1])+(p[2]-q[2])*(p[2]-q[2]);
            if (d2 > r*r) continue;
            if (h->piece[i] != piece) {
                if (h->piece[i] == APG_ABSORBABLE && n &&
                    fabs((p[0]-q[0])*n[0]+(p[1]-q[1])*n[1]+(p[2]-q[2])*n[2]) <= ASM_GROW_ABSORB_VOX) continue;
                if (absorb_prov_vox > 0 && n && h->piece[i] >= 0 && h->grown[i] &&
                    fabs((p[0]-q[0])*n[0]+(p[1]-q[1])*n[1]+(p[2]-q[2])*n[2]) <= absorb_prov_vox) { if (absorbed) *absorbed = 1; continue; }
                if (d2 <= other_r*other_r) { if (hit) *hit = i; return 1; }
                continue;
            }
            if (d2 <= self_r*self_r) {
                double du = h->uv[2*i]-u, dv = h->uv[2*i+1]-v, lim = h->grown[i] ? fmin(self_uv, ASM_GROW_SELF_UV_GROWN) : self_uv;
                if (du*du+dv*dv > lim*lim) self = 1;
                else if (dup_ratio > 0 && sqrt(du*du+dv*dv) > dup_ratio*sqrt(d2)+ASM_GROW_DUP_SLACK_UV) self = 1;
            }
        }
    }
    return self ? 2 : 0;
}

static int apg_hash_conflict_dup(const ApgHash *h, const double q[3], const double *n, int32_t piece, double u, double v,
                                 double other_r, double self_r, double self_uv, double dup_ratio, size_t *hit)
{
    double r = fmax(other_r, self_r);
    long a0 = (long)floor((q[0]-r)/h->cell), a1 = (long)floor((q[0]+r)/h->cell);
    long b0 = (long)floor((q[1]-r)/h->cell), b1 = (long)floor((q[1]+r)/h->cell);
    long c0 = (long)floor((q[2]-r)/h->cell), c1 = (long)floor((q[2]+r)/h->cell);
    int self = 0;
    for (long a = a0; a <= a1; a++) for (long b = b0; b <= b1; b++) for (long c = c0; c <= c1; c++) {
        size_t end = 0; for (size_t i = apg_hash_range(h, apg_cell_key(h, a, b, c), &end); i != SIZE_MAX; i = apg_hash_step(h, i, end)) {
            const float *p = h->xyz+3*i;
            double d2 = (p[0]-q[0])*(p[0]-q[0])+(p[1]-q[1])*(p[1]-q[1])+(p[2]-q[2])*(p[2]-q[2]);
            if (d2 > r*r) continue;            /* (a hash collision from another cell is just far) */
            if (h->piece[i] != piece) {
                if (h->piece[i] == APG_ABSORBABLE && n &&
                    fabs((p[0]-q[0])*n[0]+(p[1]-q[1])*n[1]+(p[2]-q[2])*n[2]) <= ASM_GROW_ABSORB_VOX) continue;
                if (d2 <= other_r*other_r) { if (hit) *hit = i; return 1; }
                continue;
            }
            if (d2 <= self_r*self_r) {
                double du = h->uv[2*i]-u, dv = h->uv[2*i+1]-v, lim = h->grown[i] ? fmin(self_uv, ASM_GROW_SELF_UV_GROWN) : self_uv;
                if (du*du+dv*dv > lim*lim) self = 1;
                else if (dup_ratio > 0 && sqrt(du*du+dv*dv) > dup_ratio*sqrt(d2)+ASM_GROW_DUP_SLACK_UV) self = 1;
            }
        }
    }
    return self ? 2 : 0;
}

/* ---- the evidence ------------------------------------------------------------------------------------------- */

static double apg_tri(ZarrU8 *z, const double p[3])
{
    double f0 = floor(p[0]), f1 = floor(p[1]), f2 = floor(p[2]);
    double w0 = p[0]-f0, w1 = p[1]-f1, w2 = p[2]-f2, acc = 0;
    uint8_t v[8];                                      /* (v9q) the block by one chunk lookup; the same sum, in order */
    ZarrU8_get8(z, (long)f0, (long)f1, (long)f2, v);
    for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) for (int c = 0; c < 2; c++)
        acc += (a ? w0 : 1-w0)*(b ? w1 : 1-w1)*(c ? w2 : 1-w2)*(double)v[4*a+2*b+c];
    return acc;
}

/* the fibre at p: presence 0..1 and the unit axis (z, y, x); presence 0 without a field */
static double apg_fibre(const ApgEvidence *ev, const double p[3], double d[3])
{
    d[0] = d[1] = d[2] = 0;
    if (!ev->fp || !ev->fx || !ev->fy) return 0;
    double pres = ZarrU8_sample(ev->fp, p[0], p[1], p[2])/255.0;
    double dx = ((double)ZarrU8_sample(ev->fx, p[0], p[1], p[2])-128.0)/127.0, dy = ((double)ZarrU8_sample(ev->fy, p[0], p[1], p[2])-128.0)/127.0;
    double dz2 = 1-dx*dx-dy*dy;
    d[0] = dz2 > 0 ? sqrt(dz2) : 0; d[1] = dy; d[2] = dx;     /* the field's (x, y, z), folded to d_z >= 0 -> (z, y, x) */
    return pres;
}

/* the angle (degrees, 0..90) between two fibre axes projected into the plane of unit normal n */
static double apg_axis_angle(const double a[3], const double b[3], const double n[3])
{
    double pa[3], pb[3], an = a[0]*n[0]+a[1]*n[1]+a[2]*n[2], bn = b[0]*n[0]+b[1]*n[1]+b[2]*n[2], la = 0, lb = 0, dot = 0;
    for (int k = 0; k < 3; k++) { pa[k] = a[k]-an*n[k]; pb[k] = b[k]-bn*n[k]; la += pa[k]*pa[k]; lb += pb[k]*pb[k]; }
    if (!(la > 1e-12) || !(lb > 1e-12)) return 0;
    for (int k = 0; k < 3; k++) dot += pa[k]*pb[k];
    double c = fabs(dot)/sqrt(la*lb);
    return acos(c > 1 ? 1 : c)*57.29577951308232;   /* 180 / pi */
}

enum { APG_OK = 0, APG_NONE, APG_FAR, APG_AMBIG, APG_THICK, APG_GAP };
#define APG_K ((int)(2*ASM_GROW_SEARCH_VOX/ASM_GROW_STEP_VOX+1.5))

/* The prominence of profile sample k: sm[k] over the higher of the two minima within reach either side; 0 where a side
 * has no sample.  (2026-10-27) Computed on demand for the best ridge and its close rivals only -- apg_snap_w had computed
 * it at all APG_K samples through library fmin/fmax calls (~6% of the C4 growth workers' stack samples).  The comparisons
 * are fmin's and fmax's on these values: finite or a NaN fmin skips, never -0 (trilinear sums of non-negative terms). */
static double apg_prominence(const double *sm, int k, int reach)
{
    double lo = INFINITY, hi = INFINITY;
    for (int t = k-reach; t < k; t++) if (t >= 0 && sm[t] < lo) lo = sm[t];
    for (int t = k+1; t <= k+reach; t++) if (t < APG_K && sm[t] < hi) hi = sm[t];
    return (isfinite(lo) && isfinite(hi)) ? sm[k]-(lo > hi ? lo : hi) : 0;
}

/* The probability ridge nearest the prediction along n within snap_vox: *s its offset, *prominence how far it stands
 * out.  Returns APG_OK or the refusal. */
/* Sample an entire straight profile from the evidence handle's most
 * recent chunk when it is already pinned. The two end positions bound
 * all intermediate positions because the offset increases monotonically.
 * Require room for both interpolation corners and the scan limits.
 * A miss, change of chunk or a boundary uses the regular accessor.
 *
 * No pointer is kept between calls. This worker owns its evidence handle.
 * Consume the same eight bytes in z/y/x order with the same rounding.
 */
static int agv_ray(ZarrU8 *z,const double p[3],const double n[3],int count,
                   double reach,double *out,int probability)
{
    if(!z || !z->last_valid || !z->pow2 ||
        z->chunk[0]!=128 || z->chunk[1]!=128 || z->chunk[2]!=128)return 0;
    double last=-reach+(count-1)*ASM_GROW_STEP_VOX;
    for(int d=0;d<3;d++) {
        double start=(double)z->last_key[d]*128.;
        double end=start+127.;
        if (z->shape[d]-1<end)end=(double)(z->shape[d]-1);
        double lo=p[d]+(-reach)*n[d],hi=p[d]+last*n[d];
        if(!(lo>=start && lo<end && hi>=start && hi<end && start>=0 && end<=INT_MAX))return 0;
    }
    const uint8_t *src=z->last_data;
    z->hits+=(size_t)count;
    if(!src){for(int k=0;k<count;k++)out[k]=0.;return 1;}
    for(int k=0;k<count;k++){
        double o=-reach+k*ASM_GROW_STEP_VOX;
        double a=p[0]+o*n[0],b=p[1]+o*n[1],c=p[2]+o*n[2];
        int iz=(int)a,iy=(int)b,ix=(int)c;
        double fz=a-(double)iz,fy=b-(double)iy,fx=c-(double)ix;
        const uint8_t *v=src+(((iz&127)*128+(iy&127))*128+(ix&127));
        double acc=0.,w=(1.-fz)*(1.-fy);
        acc+=w*(1.-fx)*(double)v[0];acc+=w*fx*(double)v[1];
        w=(1.-fz)*fy;
        acc+=w*(1.-fx)*(double)v[128];acc+=w*fx*(double)v[129];
        w=fz*(1.-fy);
        acc+=w*(1.-fx)*(double)v[16384];acc+=w*fx*(double)v[16385];
        w=fz*fy;
        acc+=w*(1.-fx)*(double)v[16512];acc+=w*fx*(double)v[16513];
        out[k]=probability?acc/255.:acc;
    }
    return 1;
}


static int apg_snap_w(const ApgEvidence *ev, const double pred[3], const double n[3], double snap_vox, double *s, double *prominence)
{
    double raw[APG_K], sm[APG_K], q[3];
    if(!agv_ray(ev->prob,pred,n,APG_K,ASM_GROW_SEARCH_VOX,raw,1))
    for (int k = 0; k < APG_K; k++) {
        double o = -ASM_GROW_SEARCH_VOX+k*ASM_GROW_STEP_VOX;
        for (int d = 0; d < 3; d++) q[d] = pred[d]+o*n[d];
        raw[k] = apg_tri(ev->prob, q)/255.0;
    }
    for (int k = 0; k < APG_K; k++) sm[k] = .25*raw[k > 0 ? k-1 : k]+.5*raw[k]+.25*raw[k+1 < APG_K ? k+1 : k];
    int best = -1; double best_off = INFINITY;
    for (int k = 1; k+1 < APG_K; k++) {
        if (!(sm[k] >= ASM_GROW_P_LO) || sm[k] < sm[k-1] || sm[k] < sm[k+1]) continue;
        double o = fabs(-ASM_GROW_SEARCH_VOX+k*ASM_GROW_STEP_VOX);
        if (o < best_off) { best_off = o; best = k; }
    }
    if (best < 0) return APG_NONE;
    if (best_off > snap_vox) return APG_FAR;
    /* prominence: the ridge over the higher of the two minima within PROM_REACH_VOX either side (a ridge standing out of
     * the crushed core's high background is a sheet; on the PHerc0358 centred 4x5x5 93% of on-sheet points have one >=
     * 0.04 within 1 vox, 2% of points 2.5-5 vox off the sheet) */
    int reach = (int)(ASM_GROW_PROM_REACH_VOX/ASM_GROW_STEP_VOX+0.5);
    double prom_best = apg_prominence(sm, best, reach);
    *prominence = prom_best;
    if (prom_best < ASM_GROW_PROMINENCE) return APG_THICK;
    for (int k = 1; k+1 < APG_K; k++) {      /* a second ridge close by, standing out nearly as much: two sheets touching */
        if (k == best || sm[k] < sm[k-1] || sm[k] < sm[k+1] || !(sm[k] >= ASM_GROW_P_LO)) continue;
        if (fabs((double)(k-best))*ASM_GROW_STEP_VOX <= ASM_GROW_AMBIG_VOX && apg_prominence(sm, k, reach) >= ASM_GROW_AMBIG_RATIO*prom_best)
            return APG_AMBIG;
    }
    *s = -ASM_GROW_SEARCH_VOX+best*ASM_GROW_STEP_VOX;
    {   /* between the samples: the vertex of the parabola through the maximum and its two neighbours (the 0.5 vox steps
         * would otherwise quantize the signal the band solve fits) */
        double curv = sm[best-1]-2*sm[best]+sm[best+1];
        if (curv < -1e-12) { double t = .5*(sm[best-1]-sm[best+1])/curv; *s += fmax(-.5, fmin(.5, t))*ASM_GROW_STEP_VOX; }
    }
    if (ev->ct) {                            /* a CT trough at the ridge: the ridge of a merged band, between its sheets */
        double c0, flank_p = -INFINITY, flank_m = -INFINITY;
        for (int d = 0; d < 3; d++) q[d] = pred[d]+*s*n[d];
        c0 = apg_tri(ev->ct, q);
        for (double o = 1.0; o <= 2.51; o += 0.5) {
            for (int d = 0; d < 3; d++) q[d] = pred[d]+(*s+o)*n[d];
            flank_p = fmax(flank_p, apg_tri(ev->ct, q));
            for (int d = 0; d < 3; d++) q[d] = pred[d]+(*s-o)*n[d];
            flank_m = fmax(flank_m, apg_tri(ev->ct, q));
        }
        if (flank_p-c0 >= ASM_GROW_CT_GAP && flank_m-c0 >= ASM_GROW_CT_GAP) return APG_GAP;
    }
    return APG_OK;
}

/* ---- one piece ------------------------------------------------------------------------------------------------ */

static int apg_known(uint8_t s) { return s == 1 || s == 4 || s == 5; }

#define APG_CT_K ((int)(2*ASM_GROW_CT_BAND_SEARCH_VOX/ASM_GROW_STEP_VOX+1.5))

/* (v11h) The CT band on a sampled profile v[APG_CT_K] (every STEP from -CT_BAND_SEARCH): bright = at least CT_BAND_FRAC x
 * ref; the run of bright samples whose centre is nearest the prediction is the band.  1 when it is one sheet (width within
 * [MIN, MAX], not reaching the window's ends), its centre within CT_BAND_TOL of the prediction and no other run within
 * CT_BAND_AMBIG of its edges; *s = the centre's offset.  (ASM_GROW_CT_BAND_*; selftest apg_selftest_ct_band) */
static int apg_ct_band_profile(const double *v, double ref, double *s)
{
    int a[APG_CT_K], b[APG_CT_K], n = 0, best = -1; double thr = ASM_GROW_CT_BAND_FRAC*ref, best_d = INFINITY;
    for (int k = 0; k < APG_CT_K;) {
        if (!(v[k] >= thr)) { k++; continue; }
        a[n] = k; while (k < APG_CT_K && v[k] >= thr) k++; b[n] = k-1; n++;
    }
    for (int r = 0; r < n; r++) {
        double c = fabs(-ASM_GROW_CT_BAND_SEARCH_VOX+.5*(double)(a[r]+b[r])*ASM_GROW_STEP_VOX);
        if (c < best_d) { best_d = c; best = r; }
    }
    if (best < 0 || best_d > ASM_GROW_CT_BAND_TOL_VOX) return 0;
    if (a[best] == 0 || b[best] == APG_CT_K-1) return 0;        /* the band leaves the window: its width is unknown */
    double width = (double)(b[best]-a[best]+1)*ASM_GROW_STEP_VOX;
    if (width < ASM_GROW_CT_BAND_MIN_VOX || width > ASM_GROW_CT_BAND_MAX_VOX) return 0;
    for (int r = 0; r < n; r++) {
        if (r == best) continue;
        double gap = (double)(r < best ? a[best]-b[r] : a[r]-b[best])*ASM_GROW_STEP_VOX;
        if (gap <= ASM_GROW_CT_BAND_AMBIG_VOX) return 0;
    }
    *s = -ASM_GROW_CT_BAND_SEARCH_VOX+.5*(double)(a[best]+b[best])*ASM_GROW_STEP_VOX;
    return 1;
}

/* (v11h) the CT band along n through pt (the solved surface point), judged by apg_ct_band_profile */
static int apg_ct_band(const ApgEvidence *ev, const double pt[3], const double n[3], double ref, double *s)
{
    double v[APG_CT_K], q[3];
    for (int k = 0; k < APG_CT_K; k++) {
        double o = -ASM_GROW_CT_BAND_SEARCH_VOX+k*ASM_GROW_STEP_VOX;
        for (int d = 0; d < 3; d++) q[d] = pt[d]+o*n[d];
        v[k] = apg_tri(ev->ct, q);
    }
    return apg_ct_band_profile(v, ref, s);
}

static int apg_selftest_ct_band(void)
{
    int fails = 0; double v[APG_CT_K], s = 0; const double ref = 160;
    const int K = APG_CT_K, mid = K/2;                      /* sample mid sits at offset 0; 2 samples per vox */
    for (int k = 0; k < K; k++) v[k] = 60;                  /* 1. a 6-vox sheet centred 0.5 vox past the prediction */
    for (int k = mid-5; k <= mid+6; k++) v[k] = 150;
    if (!apg_ct_band_profile(v, ref, &s) || fabs(s-0.25) > 0.26) { fprintf(stderr, "  ct band selftest FAIL: a centred sheet (s %.2f)\n", s); fails++; }
    for (int k = 0; k < K; k++) v[k] = 60;                  /* 2. a 14-vox merged band: too wide */
    for (int k = mid-14; k <= mid+13; k++) v[k] = 150;
    if (apg_ct_band_profile(v, ref, &s)) { fprintf(stderr, "  ct band selftest FAIL: a merged band accepted\n"); fails++; }
    for (int k = 0; k < K; k++) v[k] = 60;                  /* 3. a sheet 2.5 vox off the prediction */
    for (int k = mid; k <= mid+10; k++) v[k] = 150;
    if (apg_ct_band_profile(v, ref, &s)) { fprintf(stderr, "  ct band selftest FAIL: a sheet 2.5 vox off accepted\n"); fails++; }
    for (int k = 0; k < K; k++) v[k] = 60;                  /* 4. two sheets 1 vox apart: touching, ambiguous */
    for (int k = mid-5; k <= mid+5; k++) v[k] = 150;
    for (int k = mid+8; k <= mid+14; k++) v[k] = 150;
    if (apg_ct_band_profile(v, ref, &s)) { fprintf(stderr, "  ct band selftest FAIL: touching sheets accepted\n"); fails++; }
    for (int k = 0; k < K; k++) v[k] = 60;                  /* 5. the next wrap 3 vox away is no objection */
    for (int k = mid-5; k <= mid+5; k++) v[k] = 150;
    for (int k = mid+12; k <= mid+15; k++) v[k] = 150;
    if (!apg_ct_band_profile(v, ref, &s) || fabs(s) > 0.26) { fprintf(stderr, "  ct band selftest FAIL: a sheet beside the next wrap refused (s %.2f)\n", s); fails++; }
    for (int k = 0; k < K; k++) v[k] = 100;                 /* 6. nothing bright enough (0.75 x 160 = 120) */
    if (apg_ct_band_profile(v, ref, &s)) { fprintf(stderr, "  ct band selftest FAIL: a dark profile accepted\n"); fails++; }
    fprintf(stderr, "  [grow selftest] CT band where F0 is silent (window +-%.0f vox, frac %.2f, width %.0f-%.0f vox, tol %.1f, ambig %.1f): %s\n",
            (double)ASM_GROW_CT_BAND_SEARCH_VOX, (double)ASM_GROW_CT_BAND_FRAC, (double)ASM_GROW_CT_BAND_MIN_VOX, (double)ASM_GROW_CT_BAND_MAX_VOX,
            (double)ASM_GROW_CT_BAND_TOL_VOX, (double)ASM_GROW_CT_BAND_AMBIG_VOX, fails ? "FAIL" : "ok");
    return fails;
}

/* the 1-D squared distance transform of f (Felzenszwalb & Huttenlocher) into d; v, z scratch (n, n+1) */
static void apg_edt_1d(const double *f, size_t n, double *d, size_t *v, double *z)
{
    size_t k = 0;
    v[0] = 0; z[0] = -INFINITY; z[1] = INFINITY;
    for (size_t q = 1; q < n; q++) {
        double s = ((f[q]+(double)q*(double)q)-(f[v[k]]+(double)v[k]*(double)v[k]))/(2.0*((double)q-(double)v[k]));
        while (s <= z[k]) {
            k--;
            s = ((f[q]+(double)q*(double)q)-(f[v[k]]+(double)v[k]*(double)v[k]))/(2.0*((double)q-(double)v[k]));
        }
        k++; v[k] = q; z[k] = s; z[k+1] = INFINITY;
    }
    k = 0;
    for (size_t q = 0; q < n; q++) {
        while (z[k+1] < (double)q) k++;
        double dq = (double)q-(double)v[k];
        d[q] = dq*dq+f[v[k]];
    }
}

/* (v9x) The squared distance transform on a W x H grid into d2, as float clamped at APG_EDT_CAP (2^24: every integer up
 * to it exact).  Its one use compares d2 with r^2 <= 128^2 (apg_allowed), and the clamped transform decides each such
 * comparison as the exact one: a squared distance at most r^2 comes from a parabola whose offset is at most r^2, under the
 * cap, so it and its value stay exact, and a distance past r^2 stays past it (every term is its own value or the cap).
 * The set nodes: the known nodes of state (r2 < 0: the dilation), else, in place, the nodes of d2 farther than sqrt(r2)
 * (the erosion of that dilation) -- the N-byte set array and the 8-byte d2 of a node are gone (a 375 M-node group's
 * closing held 3.4 GB of them; it holds 1.5 GB). */
#define APG_EDT_CAP 16777216.0
static void apg_edt(Arena_T arena, const uint8_t *state, double r2, size_t W, size_t H, float *d2)
{
    Arena_Mark mark = Arena_save(arena);
    size_t L = W > H ? W : H;
    double *f = ARENA_ALLOC(arena, L*sizeof *f), *d = ARENA_ALLOC(arena, L*sizeof *d), *z = ARENA_ALLOC(arena, (L+1)*sizeof *z);
    size_t *v = ARENA_ALLOC(arena, L*sizeof *v);
    const double big = 1e12;
    for (size_t j = 0; j < H; j++) {
        for (size_t i = 0; i < W; i++) f[i] = (r2 < 0 ? apg_known(state[j*W+i]) : !(d2[j*W+i] <= r2)) ? 0 : big;
        apg_edt_1d(f, W, d, v, z);
        for (size_t i = 0; i < W; i++) d2[j*W+i] = (float)fmin(d[i], APG_EDT_CAP);
    }
    for (size_t i = 0; i < W; i++) {
        for (size_t j = 0; j < H; j++) f[j] = d2[j*W+i];
        apg_edt_1d(f, H, d, v, z);
        for (size_t j = 0; j < H; j++) d2[j*W+i] = (float)fmin(d[j], APG_EDT_CAP);
    }
    Arena_restore(arena, mark);
}

/* allowed = closing_r(footprint) on the grid (r <= 0: every node); the outermost two rings of the grid stay out (the
 * grid is the layout box plus two grid steps) */
static void apg_allowed(Arena_T arena, const uint8_t *state, size_t W, size_t H, double r, uint8_t *allowed)
{
    size_t N = W*H;
    if (r <= 0) {
        for (size_t j = 0; j < H; j++) for (size_t i = 0; i < W; i++) allowed[j*W+i] = (uint8_t)(i >= 2 && j >= 2 && i+2 < W && j+2 < H);
        return;
    }
    assert(r*r <= APG_EDT_CAP);
    Arena_Mark mark = Arena_save(arena);
    float *d2 = ARENA_ALLOC(arena, N*sizeof *d2);
    apg_edt(arena, state, -1.0, W, H, d2);               /* the dilation: within r of the footprint */
    apg_edt(arena, state, r*r, W, H, d2);                /* its erosion: farther than r from the dilation's outside */
    for (size_t j = 0; j < H; j++) for (size_t i = 0; i < W; i++) {
        size_t k = j*W+i;
        allowed[k] = (uint8_t)(d2[k] > r*r && i >= 2 && j >= 2 && i+2 < W && j+2 < H);
    }
    Arena_restore(arena, mark);
}

#include "asm_grid_pages.inc"   /* (v10) the paged grid the growth and the fill run on */

/* (v11h) the papyrus brightness beside node x: the mean CT at its known 4-neighbours' points (0 without any) */
static double apg_ct_reference(const ApgEvidence *ev, const AgGeo *g, const AgLayer *P, const AgLayer *state, size_t x)
{
    size_t nb[4]; int m = ag_nb4(g, x, nb), n = 0; double sum = 0;
    for (int k = 0; k < m; k++) {
        if (!apg_known(ag_u8(state, nb[k]))) continue;
        const float *p = ag_p3(P, nb[k]); double q[3] = {p[0], p[1], p[2]};
        sum += apg_tri(ev->ct, q); n++;
    }
    return n ? sum/n : 0;
}

/* J = dP/du, dP/dv at node y from its known neighbours (central where both, one-sided otherwise); 0 ok.  (v10) On a paged grid
 * (asm_grid_pages.inc), as everything of the growth's below */
static int apg_jacobian(const AgGeo *g, const AgLayer *P, const AgLayer *state, size_t y, double h, double J[2][3])
{
    size_t i = ag_ci(g, y), j = ag_cj(g, y), Ws = g->Ws;
    for (int axis = 0; axis < 2; axis++) {
        size_t lo = y, hi = y;
        if (axis == 0) { if (i > 0 && apg_known(ag_u8(state, y-1))) lo = y-1; if (i+1 < g->W && apg_known(ag_u8(state, y+1))) hi = y+1; }
        else { if (j > 0 && apg_known(ag_u8(state, y-Ws))) lo = y-Ws; if (j+1 < g->H && apg_known(ag_u8(state, y+Ws))) hi = y+Ws; }
        if (lo == hi) return -1;
        double span = (lo == y || hi == y) ? h : 2*h;
        const float *ph = ag_p3(P, hi), *pl = ag_p3(P, lo);
        for (int d = 0; d < 3; d++) J[axis][d] = ((double)ph[d]-(double)pl[d])/span;
    }
    return 0;
}

/* the fibre axis at known node y into out (measured once, cached in m; 0 0 0 = no fibre there).  (v9x) A known node's point
 * never moves while the piece grows, so a measurement the full map could not keep is the same measured again */
static void apg_node_fibre(const ApgEvidence *ev, const AgLayer *P, ApgFibMap *m, size_t y, float out[3])
{
    size_t s = SIZE_MAX;
    if (2*(m->n+1) <= m->cap || !apg_fib_grow(m)) {
        s = apg_fib_slot(y+1, m->cap-1);
        while (m->key[s] && m->key[s] != y+1) s = (s+1) & (m->cap-1);
        if (m->key[s]) { memcpy(out, m->val+3*s, 3*sizeof *out); return; }
    }
    const float *py = ag_p3(P, y);
    double p[3] = {py[0], py[1], py[2]}, d[3];
    double pres = apg_fibre(ev, p, d);
    for (int k = 0; k < 3; k++) out[k] = pres >= ASM_GROW_FIBRE_MIN ? (float)d[k] : 0.0f;
    if (s != SIZE_MAX) { m->key[s] = y+1; memcpy(m->val+3*s, out, 3*sizeof *out); m->n++; }
}

/* the 4-neighbours of node x on the grid (up to 4) */
static int apg_nb4(size_t x, size_t W, size_t H, size_t nb[4])
{
    size_t i = x%W, j = x/W; int m = 0;
    if (i > 0) nb[m++] = x-1;
    if (i+1 < W) nb[m++] = x+1;
    if (j > 0) nb[m++] = x-W;
    if (j+1 < H) nb[m++] = x+W;
    return m;
}

#define APG_BAND 6                         /* state: a node of the band being fitted (predicted, not yet grown) */
static double apg_trace_u = -1, apg_trace_v = -1;   /* selftest diagnostics: one node's band history (u < 0: off) */

static int apg_known_or_band(uint8_t s) { return apg_known(s) || s == APG_BAND; }

/* 1 when node x and its 8 neighbours are all held: footprint, or band nodes accepted this round */
static int apg_block_held(const AgGeo *g, const AgLayer *state, const AgLayer *acc, size_t x)
{
    long i = (long)ag_ci(g, x), j = (long)ag_cj(g, x);
    for (long dj = -1; dj <= 1; dj++) for (long di = -1; di <= 1; di++) {
        long a = i+di, b = j+dj;
        if (a < 0 || b < 0 || a >= (long)g->W || b >= (long)g->H) return 0;
        size_t y = ag_at(g, (size_t)a, (size_t)b); uint8_t s = ag_u8(state, y);
        if (!(apg_known(s) || (s == APG_BAND && ag_u8(acc, y)))) return 0;
    }
    return 1;
}

/* 1 when a fine cell with corner x, all four corners held, leaves the growth band [1/STRETCH, STRETCH]: its two
 * triangles as the emission writes them -- (i,j)(i+1,j)(i+1,j+1) and (i,j)(i+1,j+1)(i,j+1), uv on the grid -- through
 * the emission's own full-Jacobian measure (alf_growth_cell_fits).  A corner is held when it is x, footprint
 * (apg_known), or a node committing with x: pending == want, and in state APG_BAND when band_only (the march's
 * accepted band; the gap closing passes its continued candidates).  Edge lengths alone pass a sheared rhombus: the 10-26
 * C4 readback had 21,449 grown faces outside the band (sigma up to 4.6), every one a finest-level cell, which the
 * emission writes without a coarse test to refuse. */
static int apg_cell_sheared(const AgGeo *g, const AgLayer *P, const AgLayer *state, const AgLayer *pending, uint8_t want,
                            int band_only, size_t x, double h)
{
    long i = (long)ag_ci(g, x), j = (long)ag_cj(g, x);
    for (long cj = j-1; cj <= j; cj++) for (long ci = i-1; ci <= i; ci++) {
        if (ci < 0 || cj < 0 || ci+1 >= (long)g->W || cj+1 >= (long)g->H) continue;
        size_t corner[4] = {ag_at(g, (size_t)ci, (size_t)cj), ag_at(g, (size_t)ci+1, (size_t)cj),
                            ag_at(g, (size_t)ci+1, (size_t)cj+1), ag_at(g, (size_t)ci, (size_t)cj+1)};
        int held = 1;
        for (int k = 0; k < 4 && held; k++) {
            uint8_t s = ag_u8(state, corner[k]);
            held = corner[k] == x || apg_known(s) ||
                   (pending && ag_u8(pending, corner[k]) == want && (!band_only || s == APG_BAND));
        }
        if (!held) continue;
        float xyz[12]; const double uv[8] = {0, 0, h, 0, h, h, 0, h}; int32_t faces[6] = {0, 1, 2, 0, 2, 3};
        for (int k = 0; k < 4; k++) memcpy(xyz+3*k, ag_p3(P, corner[k]), 3*sizeof(float));
        AsmChart cell = {0}; AsmMetricFace metric[2]; AsmMetricStats measured;
        cell.nv = 4; cell.nf = 2; cell.xyz = xyz; cell.faces = faces;
        if (AsmMetric_prepare(&cell, metric)) return 1;     /* a collapsed cell has no isometry to keep */
        AsmMetric_measure_encoded_uv64(&cell, metric, uv, &measured);
        if (measured.invalid || !AsmMetric_in_band(measured.minimum, measured.maximum, 1.0/ASM_GROW_STRETCH, ASM_GROW_STRETCH))
            return 1;
    }
    return 0;
}

/* J = dP/du, dP/dv at y over its known-or-band neighbours (central where both, one-sided otherwise); 0 ok */
static int apg_jacobian_band(const AgGeo *g, const AgLayer *P, const AgLayer *state, size_t y, double h, double J[2][3])
{
    size_t i = ag_ci(g, y), j = ag_cj(g, y), Ws = g->Ws;
    for (int axis = 0; axis < 2; axis++) {
        size_t lo = y, hi = y;
        if (axis == 0) { if (i > 0 && apg_known_or_band(ag_u8(state, y-1))) lo = y-1; if (i+1 < g->W && apg_known_or_band(ag_u8(state, y+1))) hi = y+1; }
        else { if (j > 0 && apg_known_or_band(ag_u8(state, y-Ws))) lo = y-Ws; if (j+1 < g->H && apg_known_or_band(ag_u8(state, y+Ws))) hi = y+Ws; }
        if (lo == hi) return -1;
        double span = (lo == y || hi == y) ? h : 2*h;
        const float *ph = ag_p3(P, hi), *pl = ag_p3(P, lo);
        for (int d = 0; d < 3; d++) J[axis][d] = ((double)ph[d]-(double)pl[d])/span;
    }
    return 0;
}

/* ---- the band solve (v4) ---------------------------------------------------------------------------------------- */

/* R = the orthonormal frame nearest J (the polar factor of the 3 x 2 Jacobian, J[0] = dP/du, J[1] = dP/dv):
 * R = J (J^T J)^(-1/2), (J^T J)^(-1/2) = [[c + s, -b], [-b, a + s]] / (s t) with a, b, c the entries of J^T J,
 * s = sqrt(a c - b^2), t = sqrt(a + c + 2 s); n = R[0] x R[1].  0 ok, -1 for a degenerate J. */
static int apg_polar(const double J[2][3], double R[2][3], double n[3])
{
    double a = 0, b = 0, c = 0;
    for (int d = 0; d < 3; d++) { a += J[0][d]*J[0][d]; b += J[0][d]*J[1][d]; c += J[1][d]*J[1][d]; }
    double det = a*c-b*b;
    if (!(a > 1e-12) || !(c > 1e-12) || !(det > 1e-6*a*c)) return -1;
    double s = sqrt(det), t = sqrt(a+c+2*s), k = 1/(s*t);
    for (int d = 0; d < 3; d++) {
        R[0][d] = ((c+s)*J[0][d]-b*J[1][d])*k;
        R[1][d] = ((a+s)*J[1][d]-b*J[0][d])*k;
    }
    n[0] = R[0][1]*R[1][2]-R[0][2]*R[1][1]; n[1] = R[0][2]*R[1][0]-R[0][0]*R[1][2]; n[2] = R[0][0]*R[1][1]-R[0][1]*R[1][0];
    double len = sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
    if (!(len > 1e-9)) return -1;
    for (int d = 0; d < 3; d++) n[d] /= len;
    return 0;
}

/* the frame of node y: a band node's from its held and band neighbours, a held node's from its held neighbours only
 * (the footprint's frames do not follow the band's iterate) */
static int apg_frame(const AgGeo *g, const AgLayer *P, const AgLayer *state, size_t y, double h, double R[2][3], double n[3])
{
    double J[2][3];
    if (ag_u8(state, y) == APG_BAND ? apg_jacobian_band(g, P, state, y, h, J) : apg_jacobian(g, P, state, y, h, J)) return -1;
    return apg_polar(J, R, n);
}

/* every band node's frame (R: 6 per node) and normal; ok[q] = 0 where it has none */
static void apg_band_frames(const AgGeo *g, const AgLayer *P, const AgLayer *state, double h, const size_t *band, size_t nb,
                            double *R, double *nrm, uint8_t *ok)
{
    for (size_t q = 0; q < nb; q++) {
        double Rq[2][3], n[3];
        ok[q] = (uint8_t)!apg_frame(g, P, state, band[q], h, Rq, n);
        for (int a = 0; a < 2; a++) for (int d = 0; d < 3; d++) R[6*q+3*(size_t)a+(size_t)d] = ok[q] ? Rq[a][d] : 0;
        for (int d = 0; d < 3; d++) nrm[3*q+(size_t)d] = ok[q] ? n[d] : 0;
    }
}

/* the band's normal equations: the lower triangle as COO triplets (sparse_solve.h sums duplicates), and b */
struct ApgBandCache;
typedef struct ApgSystem { int *row, *col; double *val, *b; size_t n, cap; struct ApgBandCache *cache; } ApgSystem;   /* cache: NULL, or the ring's (apg_solve_blocks) */

static int apg_sys_add(ApgSystem *s, size_t r, size_t c, double v)
{
    if (r < c) { size_t t = r; r = c; c = t; }
    if (s->n == s->cap) {
        size_t cap = s->cap ? 2*s->cap : (size_t)1 << 16;
        int *nr = realloc(s->row, cap*sizeof *nr); if (!nr) return -1; s->row = nr;
        int *nc = realloc(s->col, cap*sizeof *nc); if (!nc) return -1; s->col = nc;
        double *nv = realloc(s->val, cap*sizeof *nv); if (!nv) return -1; s->val = nv;
        s->cap = cap;
    }
    s->row[s->n] = (int)r; s->col[s->n] = (int)c; s->val[s->n] = v; s->n++;
    return 0;
}

/* w M (symmetric 3 x 3) into the diagonal block of unknown node p: its lower triangle */
static int apg_sys_diag(ApgSystem *s, size_t p, const double M[3][3], double w)
{
    for (int a = 0; a < 3; a++) for (int c = 0; c <= a; c++) if (apg_sys_add(s, 3*p+(size_t)a, 3*p+(size_t)c, w*M[a][c])) return -1;
    return 0;
}

/* w M (symmetric) into the block coupling unknown nodes p != q */
static int apg_sys_off(ApgSystem *s, size_t p, size_t q, const double M[3][3], double w)
{
    for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) if (apg_sys_add(s, 3*p+(size_t)a, 3*q+(size_t)c, w*M[a][c])) return -1;
    return 0;
}

/* lambda |sum_k c_k X(node_k)|^2 over one stencil, each node a band unknown (loc >= 0) or held */
static int apg_sys_stencil(ApgSystem *s, const AgLayer *loc, const AgLayer *P, const size_t *node, const double *c, int m, double lambda)
{
    double held[3] = {0, 0, 0};
    for (int k = 0; k < m; k++) if (ag_i32(loc, node[k]) < 0) { const float *pk = ag_p3(P, node[k]); for (int d = 0; d < 3; d++) held[d] += c[k]*(double)pk[d]; }
    for (int k = 0; k < m; k++) {
        if (ag_i32(loc, node[k]) < 0) continue;
        size_t p = (size_t)ag_i32(loc, node[k]);
        for (int d = 0; d < 3; d++) s->b[3*p+(size_t)d] -= lambda*c[k]*held[d];
        for (int l = 0; l <= k; l++) {
            if (ag_i32(loc, node[l]) < 0) continue;
            size_t q = (size_t)ag_i32(loc, node[l]);
            for (int d = 0; d < 3; d++) if (apg_sys_add(s, 3*p+(size_t)d, 3*q+(size_t)d, lambda*c[k]*c[l])) return -1;
        }
    }
    return 0;
}

/* Band normal equations. Each diagonal 3x3 triangle is present for
 * every unknown. The regularizing stencils touch just the three diagonal
 * components of an off-diagonal block. Other components are emitted by
 * the metric face, in their normal orientation. Sum each term into its
 * own cell in event order, starting at +0, as sp_repeat_ccs does.
 *
 * Neither the topology nor the numeric zero pattern is guessed. An
 * unvisited edge has no cells. Its first contribution creates all three
 * like-coordinate rows even when a coefficient vanishes. A wider-than-
 * expected stencil stays on the uncompressed triplet path for new edges.
 */
typedef struct AgvNeighbours {
    unsigned count;
    struct { unsigned other,slot; } edge[12];
} AgvNeighbours;
static int agv_start(ApgSystem *s,size_t nb)
{
    for (size_t i=0;i<nb;i++)
        for (size_t a=0;a<3;a++) for (size_t b=0;b<=a;b++)
            if (apg_sys_add(s,3*i+a,3*i+b,0.)) return -1;
    return 0;
}
static int agv_diag(ApgSystem *s, AgvNeighbours *g, size_t p,const double m[3][3],double w)
{
    if(!g)return apg_sys_diag(s,p,m,w);
    double *row=s->val+6*p;
    row[0]+=w*m[0][0]; row[1]+=w*m[1][0]; row[2]+=w*m[1][1];
    row[3]+=w*m[2][0]; row[4]+=w*m[2][1]; row[5]+=w*m[2][2];
    return 0;
}
static int agv_accum(ApgSystem *s,AgvNeighbours *g,size_t p,size_t q,double x,double y,double z)
{
    if (g) {
        if (p==q) {
            double *d=s->val+6*p;
            d[0]+=x;d[2]+=y;d[5]+=z;
            return 0;
        }
        size_t lo=p<q?p:q, hi=p<q?q:p;
        AgvNeighbours *a=g+lo;
        for (unsigned j=0;j<a->count;j++) if(a->edge[j].other==hi) {
            double *v=s->val+a->edge[j].slot;
            v[0]+=x;v[1]+=y;v[2]+=z;
            return 0;
        }
        if(a->count<12 && s->n<=UINT32_MAX-3) {
            a->edge[a->count].other=(unsigned)hi;
            a->edge[a->count++].slot=(unsigned)s->n;
        }
    }
    /* +0 reproduces the first update even when a value is signed zero. */
    return apg_sys_add(s,3*p,3*q,0.+x) || apg_sys_add(s,3*p+1,3*q+1,0.+y) ||
           apg_sys_add(s,3*p+2,3*q+2,0.+z) ? -1 : 0;
}
static int agv_off(ApgSystem *s,AgvNeighbours *g,size_t p,size_t q,const double m[3][3],double w)
{
    if(!g)return apg_sys_off(s,p,q,m,w);
    if (agv_accum(s,g,p,q,w*m[0][0],w*m[1][1],w*m[2][2]))return -1;
    for (size_t a=0;a<3;a++) for (size_t d=0;d<3;d++)
        if (a!=d && apg_sys_add(s,3*p+a,3*q+d,w*m[a][d])) return -1;
    return 0;
}

static int agv_stencil(ApgSystem *s, AgvNeighbours *nearby, const AgLayer *loc, const AgLayer *P, const size_t *node, const double *c, int m, double lambda)
{
    if(!nearby)return apg_sys_stencil(s,loc,P,node,c,m,lambda);
    double held[3] = {0, 0, 0};
    for (int k = 0; k < m; k++) if (ag_i32(loc, node[k]) < 0) { const float *pk = ag_p3(P, node[k]); for (int d = 0; d < 3; d++) held[d] += c[k]*(double)pk[d]; }
    for (int k = 0; k < m; k++) {
        if (ag_i32(loc, node[k]) < 0) continue;
        size_t p = (size_t)ag_i32(loc, node[k]);
        for (int d = 0; d < 3; d++) s->b[3*p+(size_t)d] -= lambda*c[k]*held[d];
        for (int l = 0; l <= k; l++) {
            if (ag_i32(loc, node[l]) < 0) continue;
            size_t q = (size_t)ag_i32(loc, node[l]);
            double value=lambda*c[k]*c[l];
            if(agv_accum(s,nearby,p,q,value,value,value))return -1;
        }
    }
    return 0;
}


/* (v9k) the threads a piece may borrow now: 1 while a piece waits, else 1 + the idle ones per running piece; (v9w) a
 * thread parked on the memory budget is idle -- no piece can start until a running one ends, so its core is lent */
static int apg_inner_threads(ApgInner *in)
{
    if (!in) return 1;
    long w = 0, a = 0, p = 0;
#pragma omp critical(apg_inner)
    { w = in->waiting; a = in->active; p = in->parked; }
    if ((w > 0 && p <= 0) || a <= 0) return 1;
    long share = 1+((long)in->threads-a)/a;
    return (int)(share < 1 ? 1 : share > ASM_GROW_INNER_MAX ? ASM_GROW_INNER_MAX : share);
}

/* (v9k) The band system (3 nb unknowns, s's lower-triangle triplets and rhs) solved by its independent blocks: the band
 * nodes the triplets couple, by union-find; one block = the one solve; else each block its own SPD solve, largest first,
 * on the pool's idle threads when it lends them.  Exact: the system is block-diagonal across the blocks.  x: in the
 * start, out the solution.  0 ok, -1 a block's solve failed. */
/* (2026-10-27, vesuvius-c-22) A ring's band across its trace runs (ASM_GROW_TRACE_RUNS solves of ONE band: the same triplet
 * pattern, new values): the block split, each block's triplet routing and, per block past SPARSE_DENSE_MAX, the CCS slots,
 * ordering and symbolic factor (Sparse_repeat_solve) are made at the first run and kept while the pattern is the same --
 * the uncached path's arithmetic and stats exactly (apg_selftest_band_cache).  The per-solve ordering, symbolic elimination
 * and CCS build were ~18% of the C4 growth workers' stack samples. */
/* (2026-12-10, gjheap) The buffers outlive the ring: the next ring's band reuses them (apg_band_cache_reset frees only
 * the blocks' solvers) and they grow only past their capacity.  Every ring had freed ~14 band-sized arrays and allocated
 * them again; on Windows each band-sized block is its own VirtualAlloc under the process heap's one lock, and the PHerc0257
 * 42^3 take-in's 16 growth workers spent ~70% of their waits there (cdb stacks, 2026-12-10).  The same values in the same
 * places: the output is unchanged. */
typedef struct ApgBandCache {
    size_t nb, nt, K;                    /* the pattern's band nodes and triplets; its blocks (0: nothing cached) */
    int *row, *col;                      /* the pattern */
    size_t *bn, *bt, *ns, *ts, *order;   /* per block: nodes, triplets, their starts; largest first */
    int32_t *blk, *lid;                  /* per node: its block and its index there */
    uint32_t *dst;                       /* per triplet: its place in the block-ordered arrays (gjheap: 4 B, was 8) */
    int *tr, *tc;                        /* the block-ordered triplets' local rows and columns */
    SparseRepeat_T *rep;                 /* [K] each block's repeated solver (K == 1: the whole band's); NULL past K */
    size_t cap_t, cap_n, cap_k;          /* (gjheap) capacities: triplets (row col dst tr tc), nodes (blk lid), blocks */
} ApgBandCache;

/* (gjheap) a capacity past `want`: a quarter more than the last, so a growing band reallocates every few rings */
static size_t apg_cache_grow(size_t cap, size_t want)
{
    size_t next = cap + cap/4;
    if (next < want) next = want;
    return next < 16 ? 16 : next;
}

static int apg_block_size_order(const void *a, const void *b)
{
    const size_t *x = a, *y = b;                       /* (size, block): larger first, then the lower block */
    return x[0] != y[0] ? (x[0] < y[0] ? 1 : -1) : (x[1] > y[1])-(x[1] < y[1]);
}

/* order[] = the K blocks, largest (bn) first, ties in block order: the stable order apg_solve_blocks's insertion sort
 * gives, in O(K log K) (the sort was O(K^2): ~9% of the C4 growth workers' samples once the band cache held the rest) */
static int apg_blocks_largest_first(Arena_T arena, const size_t *bn, size_t K, size_t *order)
{
    Arena_Mark mark = Arena_save(arena);                  /* (gjheap) the sort keys on the worker's arena */
    size_t *key = ARENA_ALLOC(arena, 2*(K ? K : 1)*sizeof *key);
    for (size_t k = 0; k < K; k++) { key[2*k] = bn[k]; key[2*k+1] = k; }
    qsort(key, K, 2*sizeof *key, apg_block_size_order);
    for (size_t k = 0; k < K; k++) order[k] = key[2*k+1];
    Arena_restore(arena, mark);
    return 0;
}

/* (gjheap) the ring's pattern dropped -- its blocks' solvers freed, every rep[] entry NULL again -- the buffers kept */
static void apg_band_cache_reset(ApgBandCache *c)
{
    for (size_t k = 0; c->rep && k < c->K; k++) Sparse_repeat_free(c->rep+k);
    c->nb = c->nt = c->K = 0;
}

static void apg_band_cache_free(ApgBandCache *c)
{
    apg_band_cache_reset(c);
    free(c->row); free(c->col); free(c->bn); free(c->bt); free(c->ns); free(c->ts); free(c->order);
    free(c->blk); free(c->lid); free(c->dst); free(c->tr); free(c->tc); free(c->rep);
    memset(c, 0, sizeof *c);
}

/* (gjheap) room for n triplets, nb nodes (blocks > 1 only) and K blocks; contents are not kept (the build rewrites them).
 * rep[] comes back all NULL. -1: out of memory (the cache then holds no pattern; apg_band_cache_free releases it). */
static int apg_band_cache_reserve(ApgBandCache *c, size_t n, size_t nb, size_t K)
{
    if (n > c->cap_t || !c->row) {
        size_t cap = apg_cache_grow(c->cap_t, n);
        free(c->row); free(c->col); free(c->dst); free(c->tr); free(c->tc);
        c->row = malloc(cap*sizeof *c->row); c->col = malloc(cap*sizeof *c->col); c->dst = malloc(cap*sizeof *c->dst);
        c->tr = malloc(cap*sizeof *c->tr); c->tc = malloc(cap*sizeof *c->tc);
        c->cap_t = cap;
        if (!c->row || !c->col || !c->dst || !c->tr || !c->tc) { c->cap_t = 0; return -1; }
    }
    if (nb && (nb > c->cap_n || !c->blk)) {
        size_t cap = apg_cache_grow(c->cap_n, nb);
        free(c->blk); free(c->lid);
        c->blk = malloc(cap*sizeof *c->blk); c->lid = malloc(cap*sizeof *c->lid);
        c->cap_n = cap;
        if (!c->blk || !c->lid) { c->cap_n = 0; return -1; }
    }
    if (K > c->cap_k || !c->rep) {
        size_t cap = apg_cache_grow(c->cap_k, K);
        free(c->bn); free(c->bt); free(c->ns); free(c->ts); free(c->order); free(c->rep);   /* rep[]: all NULL (reset) */
        c->bn = malloc(cap*sizeof *c->bn); c->bt = malloc(cap*sizeof *c->bt); c->ns = malloc((cap+1)*sizeof *c->ns);
        c->ts = malloc((cap+1)*sizeof *c->ts); c->order = malloc(cap*sizeof *c->order); c->rep = calloc(cap, sizeof *c->rep);
        c->cap_k = cap;
        if (!c->bn || !c->bt || !c->ns || !c->ts || !c->order || !c->rep) { c->cap_k = 0; return -1; }
    }
    return 0;
}

/* the split and the routing, as apg_solve_blocks makes them */
static int apg_band_cache_build(Arena_T arena, ApgBandCache *c, size_t nb, const ApgSystem *s)
{
    apg_band_cache_reset(c);
    size_t n = s->n;
    if (n > (size_t)UINT32_MAX) return -1;               /* dst's 4 bytes (Sparse_repeat_solve takes int counts anyway) */
    if (apg_band_cache_reserve(c, n, 0, 1)) return -1;
    if (n) { memcpy(c->row, s->row, n*sizeof *c->row); memcpy(c->col, s->col, n*sizeof *c->col); }
    Arena_Mark mark = Arena_save(arena);
    UnionFind uf = UF_new(arena, (int32_t)nb);
    for (size_t t = 0; t < n; t++) { int32_t a = s->row[t]/3, b = s->col[t]/3; if (a != b) uf_union(&uf, a, b); }
    if (uf.count <= 1) { Arena_restore(arena, mark); c->nb = nb; c->nt = n; c->K = 1; return 0; }   /* rep[0] NULL */
    size_t K = 0;
    int32_t *root_blk = ARENA_ALLOC(arena, nb*sizeof *root_blk);
    for (size_t v = 0; v < nb; v++) root_blk[v] = -1;
    for (size_t v = 0; v < nb; v++) {
        int32_t rt = uf_find(&uf, (int32_t)v);
        if (root_blk[rt] < 0) root_blk[rt] = (int32_t)K++;
    }
    if (apg_band_cache_reserve(c, n, nb, K)) { Arena_restore(arena, mark); return -1; }
    for (size_t v = 0; v < nb; v++) c->blk[v] = root_blk[uf_find(&uf, (int32_t)v)];
    Arena_restore(arena, mark);
    c->nb = nb; c->nt = n;
    memset(c->bn, 0, K*sizeof *c->bn); memset(c->bt, 0, K*sizeof *c->bt);
    mark = Arena_save(arena);
    size_t *tf = ARENA_ALLOC(arena, (K ? K : 1)*sizeof *tf);   /* (gjheap) scratch on the worker's arena */
    c->K = K;
    for (size_t v = 0; v < nb; v++) c->lid[v] = (int32_t)c->bn[c->blk[v]]++;
    for (size_t t = 0; t < n; t++) c->bt[c->blk[s->row[t]/3]]++;
    c->ns[0] = c->ts[0] = 0;
    for (size_t k = 0; k < K; k++) { c->ns[k+1] = c->ns[k]+c->bn[k]; c->ts[k+1] = c->ts[k]+c->bt[k]; tf[k] = c->ts[k]; }
    for (size_t t = 0; t < n; t++) {
        int32_t a = s->row[t]/3, b = s->col[t]/3; size_t k = (size_t)c->blk[a], at = tf[k]++;
        c->dst[t] = (uint32_t)at; c->tr[at] = 3*c->lid[a]+s->row[t]%3; c->tc[at] = 3*c->lid[b]+s->col[t]%3;
    }
    Arena_restore(arena, mark);
    return apg_blocks_largest_first(arena, c->bn, K, c->order);
}

static int apg_solve_blocks_cached(Arena_T arena, size_t nb, const ApgSystem *s, double *x, ApgStats *st)
{
    ApgBandCache *c = s->cache;
    int same = c->K && c->nb == nb && c->nt == s->n &&
               (!s->n || (!memcmp(c->row, s->row, s->n*sizeof *s->row) && !memcmp(c->col, s->col, s->n*sizeof *s->col)));
    if (!same && apg_band_cache_build(arena, c, nb, s)) { apg_band_cache_free(c); return -1; }
    if (c->K == 1) return Sparse_repeat_solve(c->rep, (int)(3*nb), (int)s->n, s->row, s->col, s->val, s->b, x) ? -1 : 0;
    Arena_Mark mark = Arena_save(arena);
    size_t K = c->K;
    double *tv = ARENA_ALLOC(arena, (s->n ? s->n : 1)*sizeof *tv), *bb = ARENA_ALLOC(arena, 3*nb*sizeof *bb), *xx = ARENA_ALLOC(arena, 3*nb*sizeof *xx);
    for (size_t t = 0; t < s->n; t++) tv[c->dst[t]] = s->val[t];
    for (size_t v = 0; v < nb; v++) {
        size_t base = 3*(c->ns[c->blk[v]]+(size_t)c->lid[v]);
        for (int d = 0; d < 3; d++) { bb[base+(size_t)d] = s->b[3*v+(size_t)d]; xx[base+(size_t)d] = x[3*v+(size_t)d]; }
    }
    int nt = apg_inner_threads(st->inner), bad = 0; long q = 0, nk = (long)K;
    if ((size_t)nt > K) nt = (int)K;
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1) if (nt > 1)
    for (q = 0; q < nk; q++) {
        size_t k = c->order[q];
        if (Sparse_repeat_solve(c->rep+k, (int)(3*c->bn[k]), (int)c->bt[k], c->tr+c->ts[k], c->tc+c->ts[k], tv+c->ts[k], bb+3*c->ns[k], xx+3*c->ns[k])) {
#pragma omp atomic
            bad |= 1;
        }
    }
    if (!bad) for (size_t v = 0; v < nb; v++) {
        size_t base = 3*(c->ns[c->blk[v]]+(size_t)c->lid[v]);
        for (int d = 0; d < 3; d++) x[3*v+(size_t)d] = xx[base+(size_t)d];
    }
    st->solves_split++; st->solve_blocks += K; st->solves_parallel += nt > 1;
    Arena_restore(arena, mark);
    return bad ? -1 : 0;
}

static int apg_solve_blocks(Arena_T arena, size_t nb, const ApgSystem *s, double *x, ApgStats *st)
{
    if (s->cache) return apg_solve_blocks_cached(arena, nb, s, x, st);
    Arena_Mark mark = Arena_save(arena);
    UnionFind uf = UF_new(arena, (int32_t)nb);
    for (size_t t = 0; t < s->n; t++) { int32_t a = s->row[t]/3, b = s->col[t]/3; if (a != b) uf_union(&uf, a, b); }
    if (uf.count <= 1) {
        Arena_restore(arena, mark);
        return Sparse_solve_sym((int)(3*nb), (int)s->n, s->row, s->col, s->val, s->b, x, SPARSE_SPD) ? -1 : 0;
    }
    size_t K = 0;
    int32_t *root_blk = ARENA_ALLOC(arena, nb*sizeof *root_blk), *blk = ARENA_ALLOC(arena, nb*sizeof *blk);
    int32_t *lid = ARENA_ALLOC(arena, nb*sizeof *lid);
    for (size_t v = 0; v < nb; v++) root_blk[v] = -1;
    for (size_t v = 0; v < nb; v++) {
        int32_t rt = uf_find(&uf, (int32_t)v);
        if (root_blk[rt] < 0) root_blk[rt] = (int32_t)K++;
        blk[v] = root_blk[rt];
    }
    size_t *bn = ARENA_CALLOC(arena, K, sizeof *bn), *bt = ARENA_CALLOC(arena, K, sizeof *bt);
    size_t *ns = ARENA_ALLOC(arena, (K+1)*sizeof *ns), *ts = ARENA_ALLOC(arena, (K+1)*sizeof *ts), *tf = ARENA_ALLOC(arena, K*sizeof *tf);
    for (size_t v = 0; v < nb; v++) lid[v] = (int32_t)bn[blk[v]]++;
    for (size_t t = 0; t < s->n; t++) bt[blk[s->row[t]/3]]++;
    ns[0] = ts[0] = 0;
    for (size_t k = 0; k < K; k++) { ns[k+1] = ns[k]+bn[k]; ts[k+1] = ts[k]+bt[k]; tf[k] = ts[k]; }
    int *tr = ARENA_ALLOC(arena, (s->n ? s->n : 1)*sizeof *tr), *tc = ARENA_ALLOC(arena, (s->n ? s->n : 1)*sizeof *tc);
    double *tv = ARENA_ALLOC(arena, (s->n ? s->n : 1)*sizeof *tv), *bb = ARENA_ALLOC(arena, 3*nb*sizeof *bb), *xx = ARENA_ALLOC(arena, 3*nb*sizeof *xx);
    for (size_t t = 0; t < s->n; t++) {
        int32_t a = s->row[t]/3, b = s->col[t]/3; size_t k = (size_t)blk[a], at = tf[k]++;
        tr[at] = 3*lid[a]+s->row[t]%3; tc[at] = 3*lid[b]+s->col[t]%3; tv[at] = s->val[t];
    }
    for (size_t v = 0; v < nb; v++) {
        size_t base = 3*(ns[blk[v]]+(size_t)lid[v]);
        for (int d = 0; d < 3; d++) { bb[base+(size_t)d] = s->b[3*v+(size_t)d]; xx[base+(size_t)d] = x[3*v+(size_t)d]; }
    }
    size_t *order = ARENA_ALLOC(arena, K*sizeof *order);
    for (size_t k = 0; k < K; k++) order[k] = k;
    for (size_t i = 1; i < K; i++) {                                /* largest first */
        size_t t = order[i], j = i; while (j > 0 && bn[order[j-1]] < bn[t]) { order[j] = order[j-1]; j--; } order[j] = t;
    }
    int nt = apg_inner_threads(st->inner), bad = 0; long q = 0, nk = (long)K;
    if ((size_t)nt > K) nt = (int)K;
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1) if (nt > 1)
    for (q = 0; q < nk; q++) {
        size_t k = order[q];
        if (Sparse_solve_sym((int)(3*bn[k]), (int)bt[k], tr+ts[k], tc+ts[k], tv+ts[k], bb+3*ns[k], xx+3*ns[k], SPARSE_SPD)) {
#pragma omp atomic
            bad |= 1;
        }
    }
    if (!bad) for (size_t v = 0; v < nb; v++) {
        size_t base = 3*(ns[blk[v]]+(size_t)lid[v]);
        for (int d = 0; d < 3; d++) x[3*v+(size_t)d] = xx[base+(size_t)d];
    }
    st->solves_split++; st->solve_blocks += K; st->solves_parallel += nt > 1;
    Arena_restore(arena, mark);
    return bad ? -1 : 0;
}

/* One solve over the band (band[0..nb), loc[band[q]] = q, every other node -1): the X minimizing
 *   sum w (n.(X - r))^2 + METRIC sum_edges |T (X_j - X_i - R (u_j - u_i))|^2 + BEND (|X_uu|^2 + 2 |X_uv|^2 + |X_vv|^2)
 *   + PROX |X - X_prev|^2
 * with the held nodes fixed (pipeline_constants.h, ASM_GROW_METRIC).  R / nrm / ok: the band nodes' frames, normals and
 * whether they have one; tgt / wt: their ridge points and weights.  An edge's frame is the mean of its two ends' (a held
 * end's from its held neighbours), T the projector onto that frame's plane.  P is updated in place.  x: 3 nb scratch.
 * 0 ok, -1 out of memory, 1 the solve failed (P unchanged). */
static int apg_band_solve(Arena_T arena, const size_t *band, size_t nb, const AgLayer *loc, const AgGeo *g, const AgLayer *state,
                          double h, AgLayer *P, const double *R, const double *nrm, const uint8_t *ok, const double *tgt,
                          const double *wt, ApgSystem *s, double *x, ApgStats *st)
{
    static const double c3[3] = {1, -2, 1}, c4[4] = {1, -1, -1, 1};
    double started = ves_clock_sec();
    const size_t W = g->W, H = g->H, Ws = g->Ws;
    if (!nb || 3*nb > (size_t)INT_MAX) return 1;
    s->n = 0;
    Arena_Mark emit_mark=Arena_save(arena);
    AgvNeighbours *nearby=NULL;
    if(s->cache && nb>=32 && nb<=1000000) {
        nearby=ARENA_CALLOC(arena,nb,sizeof *nearby);
        if(agv_start(s,nb))return -1;
    }
    for (size_t k = 0; k < 3*nb; k++) s->b[k] = 0;
    for (size_t q = 0; q < nb; q++) {
        size_t xn = band[q]; const double *n = nrm+3*q; double M[3][3]; const float *px = ag_p3(P, xn);
        /* the signal, and the proximal term */
        for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) M[a][c] = wt[q]*n[a]*n[c]+(a == c ? ASM_GROW_PROX : 0.0);
        if (agv_diag(s, nearby, q, M, 1.0)) return -1;
        double nr = wt[q]*(n[0]*tgt[3*q]+n[1]*tgt[3*q+1]+n[2]*tgt[3*q+2]);
        for (int d = 0; d < 3; d++) {
            s->b[3*q+(size_t)d] += nr*n[d]+ASM_GROW_PROX*(double)px[d];
            x[3*q+(size_t)d] = px[d];
        }
        /* the metric along each grid edge, once (a band-band edge from its end with the lower band index) */
        size_t nbr[4]; int m = ag_nb4(g, xn, nbr);
        for (int e = 0; e < m; e++) {
            size_t y = nbr[e]; uint8_t sy = ag_u8(state, y); int band_y = sy == APG_BAND, have_x = ok[q], have_y = 0;
            if (!band_y && !apg_known(sy)) continue;
            if (band_y && (size_t)ag_i32(loc, y) < q) continue;
            double Ry[2][3], ny[3], Rm[2][3];
            if (band_y) {
                size_t ly = (size_t)ag_i32(loc, y);
                have_y = ok[ly];
                for (int a = 0; a < 2; a++) for (int d = 0; d < 3; d++) Ry[a][d] = R[6*ly+3*(size_t)a+(size_t)d];
            } else have_y = !apg_frame(g, P, state, y, h, Ry, ny);
            if (!have_x && !have_y) continue;
            for (int a = 0; a < 2; a++) for (int d = 0; d < 3; d++) {
                double rx = have_x ? R[6*q+3*(size_t)a+(size_t)d] : 0, ry = have_y ? Ry[a][d] : 0;
                Rm[a][d] = (have_x && have_y) ? .5*(rx+ry) : rx+ry;
            }
            double nm[3] = {Rm[0][1]*Rm[1][2]-Rm[0][2]*Rm[1][1], Rm[0][2]*Rm[1][0]-Rm[0][0]*Rm[1][2], Rm[0][0]*Rm[1][1]-Rm[0][1]*Rm[1][0]};
            double len = sqrt(nm[0]*nm[0]+nm[1]*nm[1]+nm[2]*nm[2]);
            if (!(len > 1e-9)) continue;
            for (int d = 0; d < 3; d++) nm[d] /= len;
            double di = (double)ag_ci(g, y)-(double)ag_ci(g, xn), dj = (double)ag_cj(g, y)-(double)ag_cj(g, xn), t[3], Tt[3];
            for (int d = 0; d < 3; d++) t[d] = (di*Rm[0][d]+dj*Rm[1][d])*h;
            for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) M[a][c] = (a == c ? 1.0 : 0.0)-nm[a]*nm[c];
            if (agv_diag(s, nearby, q, M, ASM_GROW_METRIC)) return -1;
            if (band_y) {
                size_t p2 = (size_t)ag_i32(loc, y);
                for (int a = 0; a < 3; a++) { Tt[a] = 0; for (int c = 0; c < 3; c++) Tt[a] += M[a][c]*t[c]; }
                if (agv_diag(s, nearby, p2, M, ASM_GROW_METRIC) || agv_off(s, nearby, q, p2, M, -ASM_GROW_METRIC)) return -1;
                for (int d = 0; d < 3; d++) { s->b[3*q+(size_t)d] -= ASM_GROW_METRIC*Tt[d]; s->b[3*p2+(size_t)d] += ASM_GROW_METRIC*Tt[d]; }
            } else {
                double gv[3]; const float *pyv = ag_p3(P, y);
                for (int d = 0; d < 3; d++) gv[d] = (double)pyv[d]-t[d];
                for (int a = 0; a < 3; a++) { double v = 0; for (int c = 0; c < 3; c++) v += M[a][c]*gv[c]; s->b[3*q+(size_t)a] += ASM_GROW_METRIC*v; }
            }
        }
        /* the thin plate: u and v second differences, and the twist, each stencil once (from its first band node) */
        long i = (long)ag_ci(g, xn), j = (long)ag_cj(g, xn);
        for (int axis = 0; axis < 2; axis++) for (int o = -1; o <= 1; o++) {
            long ci = axis == 0 ? i-o : i, cj = axis == 0 ? j : j-o;      /* the stencil's centre; x is node o + 1 of it */
            long li = axis == 0 ? ci-1 : ci, lj = axis == 0 ? cj : cj-1, ri = axis == 0 ? ci+1 : ci, rj = axis == 0 ? cj : cj+1;
            if (li < 0 || lj < 0 || ri >= (long)W || rj >= (long)H) continue;
            size_t node[3] = {ag_at(g, (size_t)li, (size_t)lj), ag_at(g, (size_t)ci, (size_t)cj), ag_at(g, (size_t)ri, (size_t)rj)};
            int fine = 1;
            for (int k = 0; k < 3; k++) {
                uint8_t sk = ag_u8(state, node[k]);
                if (!apg_known_or_band(sk)) fine = 0;
                if (k < o+1 && sk == APG_BAND) fine = 0;     /* a band node before x emits it */
            }
            if (fine && agv_stencil(s, nearby, loc, P, node, c3, 3, ASM_GROW_BEND)) return -1;
        }
        for (int cell = 0; cell < 4; cell++) {                          /* the four cells with x as a corner */
            long ai = i-(cell & 1), aj = j-(cell >> 1);
            if (ai < 0 || aj < 0 || ai+1 >= (long)W || aj+1 >= (long)H) continue;
            size_t a0 = ag_at(g, (size_t)ai, (size_t)aj), node[4] = {a0, a0+1, a0+Ws, a0+Ws+1};
            int fine = 1;
            for (int k = 0; k < 4; k++) {
                uint8_t sk = ag_u8(state, node[k]);
                if (!apg_known_or_band(sk)) fine = 0;
                if (node[k] < xn && sk == APG_BAND) fine = 0;    /* the first band corner emits it */
            }
            if (fine && agv_stencil(s, nearby, loc, P, node, c4, 4, 2*ASM_GROW_BEND)) return -1;
        }
    }
    if (s->n > (size_t)INT_MAX) return 1;
    Arena_restore(arena,emit_mark);
    st->solves++;
    if (3*nb > st->solve_unknowns_max) st->solve_unknowns_max = 3*nb;
    double factoring = ves_clock_sec();
    int rc = apg_solve_blocks(arena, nb, s, x, st);   /* (v9k) by its independent blocks */
    st->t_factor += ves_clock_sec()-factoring;
    st->solve_seconds += ves_clock_sec()-started;
    if (rc) { st->solve_failed++; return 1; }
    for (size_t k = 0; k < 3*nb; k++) if (!isfinite(x[k])) { st->solve_failed++; return 1; }
    for (size_t q = 0; q < nb; q++) { float *pq = ag_p3w(P, band[q]); for (int d = 0; d < 3; d++) pq[d] = (float)x[3*q+(size_t)d]; }
    return 0;
}

/* Grow one piece on its fill grid (state 1 covered, 4 filled, 2 or 3 empty; P the 3-D points; owner the chart).
 * Band by band: the empty allowed nodes within ASM_GROW_BAND steps of the nodes the last round grew (at a level's
 * start, of the whole footprint) are predicted, depth by depth, from their neighbours' orthonormal frames; then
 * ASM_GROW_TRACE_RUNS times every node traces its ridge along the current surface's normal and the band is solved
 * (apg_band_solve: the signal against the metric and the thin plate, the footprint fixed).  A node grows where the solved
 * surface lies within ASM_GROW_FIT_TOL of a ridge, none of its grid edges to a held or growing neighbour is stretched
 * past ASM_GROW_STRETCH, the guards pass, and it stays two nodes thick and connected to the footprint (no filaments). */
/* (v9m) A piece's evidence for its borrowed threads: thread 0 the piece's own handles, thread t a clone made (serially,
 * before the parallel loop) on first use, with small caches (ASM_GROW_INNER_CACHE_SLOTS: a band is local) */
typedef struct ApgPool { const ApgEvidence *own; ApgEvidence clone[ASM_GROW_INNER_MAX]; uint8_t made[ASM_GROW_INNER_MAX]; } ApgPool;

static int apg_pool_ready(ApgPool *pl, int nt)
{
    for (int t = 1; t < nt && t < ASM_GROW_INNER_MAX; t++) if (!pl->made[t]) {
        if (apg_evidence_clone(pl->own, pl->clone+t)) return -1;
        ZarrU8 *z[5] = {pl->clone[t].prob, pl->clone[t].ct, pl->clone[t].fp, pl->clone[t].fx, pl->clone[t].fy};
        for (int k = 0; k < 5; k++) if (z[k]) z[k]->slot_limit = ASM_GROW_INNER_CACHE_SLOTS;
        pl->made[t] = 1;
    }
    return 0;
}

static const ApgEvidence *apg_pool_get(const ApgPool *pl, int t) { return t <= 0 || t >= ASM_GROW_INNER_MAX ? pl->own : pl->clone+t; }

static void apg_pool_free(ApgPool *pl, ApgStats *st)
{
    for (int t = 1; t < ASM_GROW_INNER_MAX; t++) if (pl->made[t]) {
        if (st) st->chunk_reads += apg_evidence_reads(pl->clone+t);   /* (v9x) */
        apg_evidence_free(pl->clone+t); pl->made[t] = 0;
    }
}

static int apg_node_order(const void *a, const void *b)
{
    size_t x = *(const size_t *)a, y = *(const size_t *)b; return (x > y)-(x < y);
}

static int apg_u64_order(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x > y)-(x < y);
}

/* the Morton interleave of three 10-bit chunk coordinates (z, y, x): 30 bits, neighbouring chunks close in the order */
static uint64_t apg_chunk_morton(long cz, long cy, long cx)
{
    uint64_t key = 0, c[3] = {(uint64_t)cz & 1023u, (uint64_t)cy & 1023u, (uint64_t)cx & 1023u};
    for (int b = 0; b < 10; b++) for (int d = 0; d < 3; d++) key |= ((c[d] >> b) & 1u) << (3*b+(2-d));
    return key;
}

/* (2026-10-28, vesuvius-c-22) The band's evidence reads in chunk order.  The trace runs and the acceptance's phase 1 read
 * every band node's ridge (APG_K trilinear probability samples), its CT and its fibre through handles that keep
 * ASM_GROW_EVIDENCE_CACHE_SLOTS chunks and free the rest.  The band's BFS order is ASM_GROW_BAND row-major sweeps of the whole
 * front, so a front spanning more chunks than the cache re-read every chunk at every sweep (PHerc0306B 32^3 round 2: 79 M
 * chunk loads, 154 TiB, for 3.6 M band solves).  ord = the band's indices by the Morton key of the chunk holding each node's
 * point (ties in band order).  Exact: those loops read the evidence read-only and write only node q's own slots, so any
 * order gives the same values (apg_selftest_chunk_order). */
static size_t apg_chunk_order_min = ASM_GROW_CHUNK_ORDER_MIN;   /* selftest control: SIZE_MAX = the band's own order */
static void apg_chunk_order(Arena_T arena, const ApgEvidence *ev, const AgLayer *P, const size_t *band, size_t nb, size_t *ord)
{
    for (size_t q = 0; q < nb; q++) ord[q] = q;
    if (nb < apg_chunk_order_min || nb < 2 || !ev || !ev->prob || nb > (size_t)UINT32_MAX) return;
    const ZarrU8 *z = ev->prob;
    Arena_Mark mark = Arena_save(arena);
    uint64_t *key = ARENA_ALLOC(arena, nb*sizeof *key);
    for (size_t q = 0; q < nb; q++) {
        const float *p = ag_p3(P, band[q]); long c[3];
        for (int d = 0; d < 3; d++) {
            double f = floor((double)p[d]); long v = isfinite(f) && f > 0 ? (long)fmin(f, 1e9) : 0;
            c[d] = z->pow2 ? v >> z->csh[d] : v/z->chunk[d];
        }
        key[q] = apg_chunk_morton(c[0], c[1], c[2]) << 32 | (uint64_t)q;
    }
    qsort(key, nb, sizeof *key, apg_u64_order);
    for (size_t q = 0; q < nb; q++) ord[q] = (size_t)(key[q] & 0xffffffffu);
    Arena_restore(arena, mark);
}

/* The first ring starts at every known node. Later rings start ONLY at the last commit's nodes: inspect their
 * empty neighbours, then restore the original row-major seed order. The BFS, solve order and gates stay identical.
 * Keeping the dense path also gives the regression test an independent reference on paged and padded grids. */
/* (fill mode) P, nr: the node positions and the target's growth window (NULL: no window); a seed needs a known
 * neighbour inside it, in both modes */
static int apg_band_seeds(const AgGeo *g, const AgLayer *state, const AgLayer *allowed, int whole,
                          const AgLayer *fresh, const ApgNodes *front, AgLayer *depth, ApgNodes *queue, ApgStats *st,
                          const AgLayer *P, const AgtHook *nr)
{
    queue->n = 0;
    if (front) {
        if (st) st->seed_front_nodes += front->n;
        for (size_t t = 0; t < front->n; t++) {
            if (nr && !agt_hook_near3(nr, ag_p3(P, front->v[t]))) continue;
            size_t nb[4]; int m = ag_nb4(g, front->v[t], nb);
            for (int q = 0; q < m; q++) {
                size_t k = nb[q]; uint8_t sk = ag_u8(state, k);
                if (apg_known(sk) || sk == APG_BAND || !ag_allowed_at(g, allowed, whole, k)) continue;
                if (apg_nodes_push(queue, k)) return -1;
            }
        }
        if (queue->n > 1) qsort(queue->v, queue->n, sizeof *queue->v, apg_node_order);
        size_t kept = 0;
        for (size_t t = 0; t < queue->n; t++)
            if (!kept || queue->v[t] != queue->v[kept-1]) queue->v[kept++] = queue->v[t];
        queue->n = kept;
    } else {
        for (size_t p = 0; p < g->npages; p++) {
            size_t k0 = 0, n = ag_page_nodes(g, p, &k0);
            if (!n || (!ag_own(state, p) && !ag_near_own(g, state, p))) continue;
            if (st) st->seed_scan_nodes += n;
            for (size_t t = 0; t < n; t++) {
                size_t k = k0+t; uint8_t sk = ag_u8(state, k);
                if (apg_known(sk) || !ag_allowed_at(g, allowed, whole, k) || sk == APG_BAND) continue;
                size_t nb[4]; int m = ag_nb4(g, k, nb), touch = 0;
                for (int q = 0; q < m; q++)
                    touch |= apg_known(ag_u8(state, nb[q])) && ag_u8(fresh, nb[q]) && (!nr || agt_hook_near3(nr, ag_p3(P, nb[q])));
                if (touch && apg_nodes_push(queue, k)) return -1;
            }
        }
    }
    for (size_t t = 0; t < queue->n; t++) ag_set_u8(depth, queue->v[t], 1);
    return depth->bad ? -1 : 0;
}

static int apg_selftest_frontier(void)
{
    int fails = 0; uint64_t rng = 20261024;
    for (int trial = 0; trial < 24; trial++) {
        AgGeo g; ag_geo_init(&g, trial%3 == 0 ? 2053 : trial%3 == 1 ? 1031 : 79, 37);
        const uint8_t zero = 0;
        AgLayer state, allowed, fresh, da, db;
        AgLayer *layers[5] = {&state, &allowed, &fresh, &da, &db};
        memset(&state, 0, sizeof state); memset(&allowed, 0, sizeof allowed); memset(&fresh, 0, sizeof fresh);
        memset(&da, 0, sizeof da); memset(&db, 0, sizeof db);
        ApgNodes front = {0}, a = {0}, b = {0}; int bad = 0;
        for (int k = 0; k < 5; k++) if (ag_layer_init(layers[k], &g, 1, &zero, NULL)) bad = 1;
        if (!bad) for (size_t j = 0; j < g.H; j++) for (size_t i = 0; i < g.W; i++) {
            size_t x = ag_at(&g, i, j); rng = rng*6364136223846793005ull+1;
            unsigned r = (unsigned)(rng >> 32); uint8_t s = r%7 == 0 ? 1 : r%11 == 0 ? 4 : r%13 == 0 ? 5 : r%17 == 0 ? APG_BAND : 0;
            if (s) ag_set_u8(&state, x, s);
            if (r%3) ag_set_u8(&allowed, x, 1);
            if (apg_known(s) && r%5 == 0) {
                ag_set_u8(&fresh, x, 1);
                if (apg_nodes_push(&front, x)) bad = 1;
                if (r%2 && apg_nodes_push(&front, x)) bad = 1; /* duplicate and reverse order cannot change the seeds */
            }
        }
        for (size_t i = 0; i < front.n/2; i++) { size_t x = front.v[i]; front.v[i] = front.v[front.n-1-i]; front.v[front.n-1-i] = x; }
        if (!bad) bad = apg_band_seeds(&g, &state, &allowed, trial%2, &fresh, NULL, &da, &a, NULL, NULL, NULL) ||
                        apg_band_seeds(&g, &state, &allowed, trial%2, &fresh, &front, &db, &b, NULL, NULL, NULL);
        if (!bad && (a.n != b.n || (a.n && memcmp(a.v, b.v, a.n*sizeof *a.v)))) bad = 1;
        if (!bad) for (size_t i = 0; i < a.n; i++) if (ag_u8(&da, a.v[i]) != ag_u8(&db, a.v[i])) bad = 1;
        fails += bad;
        apg_nodes_free(&front); apg_nodes_free(&a); apg_nodes_free(&b);
        for (int k = 0; k < 5; k++) ag_layer_free(layers[k]);
    }
    fprintf(stderr, "[piece grow] sparse frontier selftest: 24 paged-grid/order cases, %d failures\n", fails);
    return fails;
}

/* apg_cell_sheared: a cell is measured only when all four corners are held, and a rhombus whose four edges all pass the
 * edge test (the old 4b) is refused once its triangles leave [1/STRETCH, STRETCH] */
static int apg_selftest_cell_shear(void)
{
    int fails = 0; const double h = 1.0;
    /* angle between the grid's u and v edges in 3-D; x's edge neighbours: -1 held, 0 empty, 1 unaccepted band nodes,
     * 2 gap-closing candidates committing with x (pending 2, not band); gap = the gap closing's call (pending 2, any
     * state) instead of the march's (accepted band nodes only) */
    const struct { double degrees; int hole; int gap; int want; const char *what; } cases[] = {
        {90, -1, 0, 0, "isometric cell kept"}, {19, -1, 0, 1, "19-degree rhombus with unit edges refused"},
        {80, -1, 0, 0, "80-degree shear inside the band kept"}, {19, 0, 0, 0, "sheared cell with an empty corner not measured"},
        {19, 1, 0, 0, "sheared cell with an unaccepted band corner not measured"},
        {19, 2, 1, 1, "gap closing: rhombus completed by nodes committing together refused"},
        {80, 2, 1, 0, "gap closing: mild shear among committing nodes kept"},
        {19, 2, 0, 0, "march: gap candidates are not accepted band nodes"},
    };
    for (size_t c = 0; c < sizeof cases/sizeof cases[0]; c++) {
        AgGeo g; ag_geo_init(&g, 3, 3);
        const uint8_t zero = 0; const float origin[3] = {0, 0, 0};
        AgLayer state, acc, P; memset(&state, 0, sizeof state); memset(&acc, 0, sizeof acc); memset(&P, 0, sizeof P);
        int bad = ag_layer_init(&state, &g, 1, &zero, NULL) || ag_layer_init(&acc, &g, 1, &zero, NULL) ||
                  ag_layer_init(&P, &g, 3*sizeof(float), origin, NULL);
        double t = cases[c].degrees*3.14159265358979323846/180.0;
        for (size_t j = 0; !bad && j < g.H; j++) for (size_t i = 0; i < g.W; i++) {
            size_t x = ag_at(&g, i, j); float *p = ag_p3w(&P, x);
            p[0] = 5.0f; p[1] = (float)((double)j*h*sin(t)); p[2] = (float)(((double)i+(double)j*cos(t))*h);
            ag_set_u8(&state, x, 1);
        }
        size_t x = ag_at(&g, 1, 1);                       /* the candidate: a band node accepted this round */
        if (!bad) { ag_set_u8(&state, x, cases[c].gap ? 3 : APG_BAND); ag_set_u8(&acc, x, cases[c].gap ? 2 : 1); }
        if (!bad && cases[c].hole >= 0)       /* each cell around x has two of x's edge neighbours: release them all */
            for (size_t j = 0; j < g.H; j++) for (size_t i = 0; i < g.W; i++) {
                size_t y = ag_at(&g, i, j);
                if (y == x || !(i == 1 || j == 1)) continue;
                if (cases[c].hole == 0) ag_set_u8(&state, y, 0);
                else if (cases[c].hole == 1) { ag_set_u8(&state, y, APG_BAND); ag_set_u8(&acc, y, 0); }
                else { ag_set_u8(&state, y, 3); ag_set_u8(&acc, y, 2); }
            }
        /* the old edge test passes every case here: all grid edges have unit length */
        int got = bad ? -1 : cases[c].gap ? apg_cell_sheared(&g, &P, &state, &acc, 2, 0, x, h)
                                          : apg_cell_sheared(&g, &P, &state, &acc, 1, 1, x, h);
        int fail = bad || got != cases[c].want;
        if (fail) fprintf(stderr, "  [grow selftest] cell shear FAIL: %s (got %d, want %d)\n", cases[c].what, got, cases[c].want);
        fails += fail;
        ag_layer_free(&state); ag_layer_free(&acc); ag_layer_free(&P);
    }
    fprintf(stderr, "[piece grow] cell shear selftest: %zu cases (complete cells measured with the emission's Jacobian), %d failures\n",
            sizeof cases/sizeof cases[0], fails);
    return fails;
}

/* No first prediction can be made unless an initial known (or already band) node supplies the exact frame used by
 * prediction. Without one, no P/state/owner write or refusal/contact record can occur; every later level sees the same
 * input. This is a feasibility test, not a piece-size filter. The caller still fills holes and retains every source.
 * Count the footprint in the scan already required for the piece's diagnostic. Once one frame exists, stop testing
 * frames; a normal sheet does not pay for a Jacobian at every node. Pre-existing band nodes conservatively keep work. */
static int apg_initial_frame(const AgGeo *g, const AgLayer *P, const AgLayer *state, double h, size_t *footprint)
{
    int usable = 0; *footprint = 0;
    for (size_t p = 0; p < g->npages; p++) {
        size_t k0 = 0, n = ag_page_nodes(g, p, &k0); if (!ag_own(state, p)) continue;
        for (size_t t = 0; t < n; t++) {
            size_t x = k0+t; uint8_t s = ag_u8(state, x);
            *footprint += apg_known(s);
            if (!usable && apg_known_or_band(s)) {
                double J[2][3], R[2][3], normal[3];
                usable = !apg_jacobian_band(g, P, state, x, h, J) && !apg_polar(J, R, normal);
            }
        }
    }
    return usable;
}

/* (2026-12-10, gjheap) A growth worker's kept band buffers (ASM_GROW_KEEP_BYTES): the band cache's arrays, the band
 * system's triplets and the band, queue and front lists pass from piece to piece on the worker's own thread instead of
 * going back to the process heap at each piece's end.  The keep holds no pattern, no solver and no list entries between
 * pieces (reset), only buffers and their capacities, and every value is written before it is read: apg_selftest_keep
 * grows a piece on poisoned kept buffers and gets the same bits.  busy: a piece on this thread holds them (a nested piece
 * would start empty). */
typedef struct ApgKeep {
    ApgBandCache bcache;
    int *row, *col; double *val; size_t cap;        /* the band system's triplet arrays: cap entries each */
    ApgNodes bandl, queue, front;
    int busy;
} ApgKeep;
static VES_THREAD_LOCAL ApgKeep apg_keep;
static int apg_keep_mode = 1;                       /* selftest control: 0 = none (each piece allocates and frees, as
                                                     * before), 1 = kept, 2 = kept and poisoned at every take */
static size_t apg_keep_max = ASM_GROW_KEEP_BYTES;   /* selftest control */

static size_t apg_keep_bytes(const ApgKeep *k)
{
    const ApgBandCache *c = &k->bcache;
    return c->cap_t*(4*sizeof(int)+sizeof(uint32_t)) + c->cap_n*2*sizeof(int32_t) +
           (c->cap_k ? c->cap_k*(3*sizeof(size_t)+sizeof(SparseRepeat_T)) + 2*(c->cap_k+1)*sizeof(size_t) : 0) +
           k->cap*(2*sizeof(int)+sizeof(double)) + (k->bandl.cap+k->queue.cap+k->front.cap)*sizeof(size_t);
}

static void apg_keep_free(ApgKeep *k)
{
    apg_band_cache_free(&k->bcache);
    free(k->row); free(k->col); free(k->val);
    apg_nodes_free(&k->bandl); apg_nodes_free(&k->queue); apg_nodes_free(&k->front);
    memset(k, 0, sizeof *k);
}

/* this thread's keep back to the heap (selftests; a worker's keep lives as long as its thread) */
static void apg_keep_release(void)
{
    if (!apg_keep.busy) apg_keep_free(&apg_keep);
}

/* every kept byte overwritten (selftest: a result that read a kept value would change) */
static void apg_keep_poison(ApgKeep *k)
{
    ApgBandCache *c = &k->bcache;
    if (c->cap_t && c->row) {
        memset(c->row, 0xA5, c->cap_t*sizeof *c->row); memset(c->col, 0xA5, c->cap_t*sizeof *c->col);
        memset(c->dst, 0xA5, c->cap_t*sizeof *c->dst); memset(c->tr, 0xA5, c->cap_t*sizeof *c->tr);
        memset(c->tc, 0xA5, c->cap_t*sizeof *c->tc);
    }
    if (c->cap_n && c->blk) { memset(c->blk, 0xA5, c->cap_n*sizeof *c->blk); memset(c->lid, 0xA5, c->cap_n*sizeof *c->lid); }
    if (c->cap_k && c->bn) {                        /* rep[] stays all NULL: a reset cache holds no solver */
        memset(c->bn, 0xA5, c->cap_k*sizeof *c->bn); memset(c->bt, 0xA5, c->cap_k*sizeof *c->bt);
        memset(c->ns, 0xA5, (c->cap_k+1)*sizeof *c->ns); memset(c->ts, 0xA5, (c->cap_k+1)*sizeof *c->ts);
        memset(c->order, 0xA5, c->cap_k*sizeof *c->order);
    }
    if (k->cap && k->row) {
        memset(k->row, 0xA5, k->cap*sizeof *k->row); memset(k->col, 0xA5, k->cap*sizeof *k->col);
        memset(k->val, 0xA5, k->cap*sizeof *k->val);
    }
    ApgNodes *l[3] = {&k->bandl, &k->queue, &k->front};
    for (int q = 0; q < 3; q++) if (l[q]->cap && l[q]->v) memset(l[q]->v, 0xA5, l[q]->cap*sizeof *l[q]->v);
}

/* the keep's buffers into a starting piece, the keep left empty and busy; k NULL: the piece starts with none, as before */
static void apg_keep_take(ApgKeep *k, ApgBandCache *bc, ApgSystem *sys, ApgNodes *bandl, ApgNodes *queue, ApgNodes *front)
{
    memset(bc, 0, sizeof *bc); memset(bandl, 0, sizeof *bandl); memset(queue, 0, sizeof *queue); memset(front, 0, sizeof *front);
    sys->row = sys->col = NULL; sys->val = NULL; sys->cap = sys->n = 0;
    if (!k) return;
    if (apg_keep_mode == 2) apg_keep_poison(k);
    *bc = k->bcache; sys->row = k->row; sys->col = k->col; sys->val = k->val; sys->cap = k->cap;
    *bandl = k->bandl; *queue = k->queue; *front = k->front;
    memset(k, 0, sizeof *k);
    k->busy = 1;
}

/* the ending piece's buffers into the keep (reset, while they total at most apg_keep_max), else freed; k left not busy */
static void apg_keep_return(ApgKeep *k, ApgBandCache *bc, ApgSystem *sys, ApgNodes *bandl, ApgNodes *queue, ApgNodes *front)
{
    apg_band_cache_reset(bc);
    ApgKeep back; memset(&back, 0, sizeof back);
    back.bcache = *bc; back.row = sys->row; back.col = sys->col; back.val = sys->val; back.cap = sys->cap;
    back.bandl = *bandl; back.queue = *queue; back.front = *front;
    back.bandl.n = back.queue.n = back.front.n = 0;
    if (!back.row || !back.col || !back.val || !back.cap) {   /* none, or a failed first allocation: one array missing */
        free(back.row); free(back.col); free(back.val); back.row = back.col = NULL; back.val = NULL; back.cap = 0;
    }
    if (k && apg_keep_bytes(&back) <= apg_keep_max) *k = back;   /* busy 0 */
    else { apg_keep_free(&back); if (k) memset(k, 0, sizeof *k); }
    memset(bc, 0, sizeof *bc); sys->row = sys->col = NULL; sys->val = NULL; sys->cap = sys->n = 0;
    memset(bandl, 0, sizeof *bandl); memset(queue, 0, sizeof *queue); memset(front, 0, sizeof *front);
}

/* preflight=0 is retained only as the selftest's reference through the complete old level/prediction path. */
static int apg_piece_run(Arena_T arena, const ApgEvidence *ev, const ApgHash *hash, ApgHash *local, int32_t piece, const AgGeo *g,
                     double u0, double v0, double h, AgLayer *P, AgLayer *state, AgLayer *owner, ApgStats *st, ApgFronts *fronts,
                     double *grid_bytes, ApgRims *rims, int preflight)
{
    const size_t W = g->W, H = g->H; int rc = -1;
    Arena_Mark mark = Arena_save(arena);
    const uint8_t z8 = 0; const int32_t m1 = -1;
    AgtHook *tg = st->target && st->target->root == (size_t)piece ? st->target : NULL;   /* (fill mode) this is the target group */
    const AgtHook *nr = st->window;                                                        /* (fill mode) the growth window, every piece */
    /* (v10) the band's flags, its local ids and the front marks, paged as the piece's grid (asm_grid_pages.inc) */
    AgLayer allowed, depth, acc, keep, fresh, loc, front_seen, why_l;   /* (v11) why_l: the band's last refusal per node */
    AgLayer *layers[8] = {&allowed, &depth, &acc, &keep, &fresh, &loc, &front_seen, &why_l};
    for (int q = 0; q < 8; q++) memset(layers[q], 0, sizeof *layers[q]);
    ApgNodes bandl, queue, front;                     /* the newest commit, independent of the full sheet's area */
    ApgFibMap fib; memset(&fib, 0, sizeof fib);       /* (v9x) the known nodes' fibre axes, by node */
    ApgSystem sys; memset(&sys, 0, sizeof sys);
    ApgBandCache bcache;                              /* (2026-10-27) one ring's band, its trace runs */
    ApgKeep *kept = apg_keep_mode && !apg_keep.busy ? &apg_keep : NULL;   /* (gjheap) this worker's kept buffers */
    apg_keep_take(kept, &bcache, &sys, &bandl, &queue, &front);
    sys.cache = &bcache;
    ApgPool pool; memset(&pool, 0, sizeof pool); pool.own = ev;      /* (v9m) the borrowed threads' evidence */
    static const double radii[] = ASM_GROW_RADII;
    const size_t n_levels = sizeof radii/sizeof radii[0];
    size_t level_grown[16] = {0}, level_rounds[16] = {0}, level_failed[16] = {0}, level_allowed[16] = {0}, footprint = 0;
    size_t solves_before = st->solves; double peak_bytes = 0;
    double tp = ves_clock_sec();
    int has_frame = apg_initial_frame(g, P, state, h, &footprint);
    st->t_levels += ves_clock_sec()-tp;             /* account for the preflight against the level work it avoids */
    st->pieces_tried++;
    if (preflight && !has_frame) {
        fprintf(stderr, "[piece grow] piece %d: grid %zux%zu, footprint %zu, grown 0 (+0%%), 0 solves; "
                        "no usable initial frame, level work skipped\n", (int)piece, W, H, footprint);
        if (grid_bytes) *grid_bytes = 0;
        rc = 0; goto done;
    }
    for (int q = 0; q < 6; q++) if (ag_layer_init(layers[q], g, q == 5 ? sizeof(int32_t) : 1, q == 5 ? (const void *)&m1 : (const void *)&z8, NULL)) goto done;
    if (fronts && ag_layer_init(&front_seen, g, 1, &z8, NULL)) goto done;          /* v6: one front record per node */
    if (rims && ag_layer_init(&why_l, g, 1, &z8, NULL)) goto done;                 /* (v11) the rim ledger's reasons */
    /* the levels: the closings of ASM_GROW_RADII, the whole grid, then the strips (v5b): the closing of radius
     * ASM_GROW_GAP_CLOSE solved without a signal -- the thin plate and the metric carry the surface across slots a few
     * nodes wide between accepted surface, where the F0 ridge broke between fibre bundles -- and kept where the guards
     * pass and the F0 profile does not put the sheet elsewhere (a ridge farther than ASM_GROW_BAND_SNAP_VOX) */
    for (size_t level = 0; level <= n_levels+1; level++) {
        int strips = level == n_levels+1;
        if (strips && !(ASM_GROW_GAP_CLOSE > 0)) break;
        double tl = ves_clock_sec();
        double r = strips ? ASM_GROW_GAP_CLOSE : level < n_levels ? radii[level] : 0;
        int whole = !(r > 0);                          /* (v10) the whole grid off its two rings: a test, no layer */
        if (whole) ag_layer_clear(&allowed, 0);
        else if (ag_closing(g, state, r, &allowed)) goto done;
        st->levels++;
        if (level < 16) {                              /* (v10) the open allowed nodes, the dense count's */
            size_t open = 0;
            if (whole) {
                size_t inner = (W > 4 && H > 4) ? (W-4)*(H-4) : 0, known_inner = 0;
                for (size_t p = 0; p < g->npages; p++) {
                    size_t k0 = 0, n = ag_page_nodes(g, p, &k0); if (!ag_own(state, p)) continue;
                    for (size_t t = 0; t < n; t++) known_inner += ag_allowed_at(g, &allowed, 1, k0+t) && apg_known(ag_u8(state, k0+t));
                }
                open = inner-known_inner;
            } else for (size_t p = 0; p < g->npages; p++) {
                size_t k0 = 0, n = ag_page_nodes(g, p, &k0); if (!ag_own(&allowed, p)) continue;
                for (size_t t = 0; t < n; t++) open += ag_u8(&allowed, k0+t) && !apg_known(ag_u8(state, k0+t));
            }
            level_allowed[level] += open;
        }
        ag_layer_fill0(&fresh);                        /* fresh = the known nodes (own state pages only hold any) */
        for (size_t p = 0; p < g->npages; p++) {
            size_t k0 = 0, n = ag_page_nodes(g, p, &k0); if (!ag_own(state, p)) continue;
            for (size_t t = 0; t < n; t++) if (apg_known(ag_u8(state, k0+t))) ag_set_u8(&fresh, k0+t, 1);
        }
        st->t_levels += ves_clock_sec()-tl;
        for (int round = 0; round < ASM_GROW_MAX_RINGS; round++) {
            /* 1. the band: BFS from the fresh front through empty allowed nodes, ASM_GROW_BAND deep.  (v10) The seeds in
             *    node order, a page skipped where neither it nor a page beside it holds a node of its own state (no known
             *    neighbour there) */
            double t0 = ves_clock_sec();
            size_t n_band = 0, head = 0;
            ag_layer_fill0(&depth);
            queue.n = bandl.n = 0;
            if (apg_band_seeds(g, state, &allowed, whole, &fresh, round ? &front : NULL, &depth, &queue, st, P, nr)) goto done;
            while (head < queue.n) {
                size_t x = queue.v[head++];
                if (apg_nodes_push(&bandl, x)) goto done;
                uint8_t dx = ag_u8(&depth, x);
                if (dx >= ASM_GROW_BAND) continue;
                size_t nb[4]; int m = ag_nb4(g, x, nb);
                for (int q = 0; q < m; q++) {
                    size_t y = nb[q];
                    if (ag_u8(&depth, y) || apg_known(ag_u8(state, y)) || !ag_allowed_at(g, &allowed, whole, y)) continue;
                    ag_set_u8(&depth, y, (uint8_t)(dx+1));
                    if (apg_nodes_push(&queue, y)) goto done;
                }
            }
            size_t *band = bandl.v; n_band = bandl.n;   /* (v9x) the band is complete: no push moves it this round */
            double t1 = ves_clock_sec(); st->t_band += t1-t0;
            if (!n_band) break;
            st->rings++;
            /* 2. predictions, depth by depth (the BFS order), from held and already predicted neighbours, each through
             *    its orthonormal frame (the raw Jacobian kept every snap's tilt as stretch: v3) */
            size_t n_pred = 0;
            for (size_t q = 0; q < n_band; q++) {
                size_t x = band[q], nb[4]; int m = ag_nb4(g, x, nb);
                double pred[3] = {0, 0, 0}; int used = 0; uint8_t dx = ag_u8(&depth, x);
                for (int k = 0; k < m; k++) {
                    size_t y = nb[k]; uint8_t sy = ag_u8(state, y);
                    if (!apg_known_or_band(sy) || (sy == APG_BAND && ag_u8(&depth, y) >= dx)) continue;
                    double J[2][3], Ry[2][3], ny[3];
                    if (apg_jacobian_band(g, P, state, y, h, J) || apg_polar(J, Ry, ny)) continue;
                    double du = ((double)ag_ci(g, x)-(double)ag_ci(g, y))*h, dv = ((double)ag_cj(g, x)-(double)ag_cj(g, y))*h;
                    const float *py = ag_p3(P, y);
                    for (int d = 0; d < 3; d++) pred[d] += (double)py[d]+Ry[0][d]*du+Ry[1][d]*dv;
                    used++;
                }
                if (!used) { ag_set_u8(&depth, x, 0); continue; }       /* unreachable this round */
                float *px = ag_p3w(P, x);
                for (int d = 0; d < 3; d++) px[d] = (float)(pred[d]/used);
                ag_set_u8(state, x, APG_BAND); band[n_pred++] = x;
            }
            n_band = n_pred;
            double t2 = ves_clock_sec(); st->t_pred += t2-t1;
            if (!n_band) break;
            /* 3. the trace runs: every node traces its ridge along the current normal, then the band is solved */
            Arena_Mark round_mark = Arena_save(arena);
            double *R = ARENA_ALLOC(arena, 6*n_band*sizeof *R), *nrm = ARENA_ALLOC(arena, 3*n_band*sizeof *nrm);
            double *tgt = ARENA_ALLOC(arena, 3*n_band*sizeof *tgt), *wt = ARENA_ALLOC(arena, n_band*sizeof *wt);
            double *xs = ARENA_ALLOC(arena, 3*n_band*sizeof *xs);
            uint8_t *ok = ARENA_ALLOC(arena, n_band);
            sys.b = ARENA_ALLOC(arena, 3*n_band*sizeof *sys.b);
            size_t *eord = ARENA_ALLOC(arena, n_band*sizeof *eord);   /* (2026-10-28) the evidence loops' node order */
            apg_chunk_order(arena, ev, P, band, n_band, eord);
            for (size_t q = 0; q < n_band; q++) ag_set_i32(&loc, band[q], (int32_t)q);
            int solved = 1;
            for (int run = 0; run < (strips ? 1 : ASM_GROW_TRACE_RUNS) && solved; run++) {
                apg_band_frames(g, P, state, h, band, n_band, R, nrm, ok);
                int nt = n_band >= ASM_GROW_INNER_MIN_NODES ? apg_inner_threads(st->inner) : 1;   /* (v9m) borrowed threads */
                if (nt > 1 && apg_pool_ready(&pool, nt)) goto done;
                long qq = 0, nbl = (long)n_band;
#pragma omp parallel for num_threads(nt) schedule(static) if (nt > 1)
                for (qq = 0; qq < nbl; qq++) {
                    size_t q = eord[qq], x = band[q]; const ApgEvidence *e = apg_pool_get(&pool, omp_get_thread_num());
                    wt[q] = 0;
                    const float *px = ag_p3(P, x);
                    double p3[3] = {px[0], px[1], px[2]}, s = 0, prom = 0;
                    for (int d = 0; d < 3; d++) tgt[3*q+(size_t)d] = p3[d];   /* weight 0 times stale arena memory is NaN */
                    if (strips || !ok[q] || apg_snap_w(e, p3, nrm+3*q, ASM_GROW_BAND_SNAP_VOX, &s, &prom) != APG_OK) continue;
                    for (int d = 0; d < 3; d++) tgt[3*q+(size_t)d] = p3[d]+s*nrm[3*q+(size_t)d];
                    wt[q] = fmin(1.0, prom/ASM_GROW_PROM_FULL);
                    if (run) wt[q] /= 1+(s/ASM_GROW_TRACE_SIGMA)*(s/ASM_GROW_TRACE_SIGMA);   /* robust after the first run */
                }
                st->t_trace += ves_clock_sec()-t2;
                int rr = apg_band_solve(arena, band, n_band, &loc, g, state, h, P, R, nrm, ok, tgt, wt, &sys, xs, st);
                t2 = ves_clock_sec();
                if (rr < 0) goto done;
                if (rr > 0) { solved = 0; if (level < 16) level_failed[level]++; }
            }
            apg_band_cache_reset(&bcache);  /* the next ring's band is another pattern (gjheap: its buffers kept) */
            /* 4. acceptance: a ridge within FIT_TOL of the solved surface, the fibre and the guards.  (v9m) Phase 1 reads each
             *    node's ridge, its fibre and both hashes (read-only here) in parallel on the borrowed threads, each with its own
             *    evidence; phase 2 decides serially in the band's order, as before */
            double t3 = ves_clock_sec();
            if (solved) apg_band_frames(g, P, state, h, band, n_band, R, nrm, ok);
            int8_t *a_why = ARENA_ALLOC(arena, n_band), *a_c = ARENA_ALLOC(arena, n_band), *a_ct = ARENA_ALLOC(arena, n_band);
            int8_t *a_abs = ARENA_ALLOC(arena, n_band);   /* (fill mode) the node passed over another group's provisional point on its sheet */
            double *a_s = ARENA_ALLOC(arena, n_band*sizeof *a_s), *a_fp = ARENA_ALLOC(arena, n_band*sizeof *a_fp);
            double *a_dn = ARENA_ALLOC(arena, 3*n_band*sizeof *a_dn); size_t *a_hit = ARENA_ALLOC(arena, n_band*sizeof *a_hit);
            if (solved) {
                int nt = n_band >= ASM_GROW_INNER_MIN_NODES ? apg_inner_threads(st->inner) : 1;
                if (nt > 1 && apg_pool_ready(&pool, nt)) goto done;
                long qq = 0, nbl = (long)n_band;
#pragma omp parallel for num_threads(nt) schedule(static) if (nt > 1)
                for (qq = 0; qq < nbl; qq++) {
                    size_t q = eord[qq], x = band[q]; const ApgEvidence *e = apg_pool_get(&pool, omp_get_thread_num());
                    a_why[q] = -1; a_c[q] = 0; a_hit[q] = SIZE_MAX; a_fp[q] = 0; a_s[q] = 0; a_ct[q] = 0; a_abs[q] = 0;
                    for (int d = 0; d < 3; d++) a_dn[3*q+(size_t)d] = 0;
                    if (!ok[q]) continue;
                    const float *px = ag_p3(P, x);
                    double pt[3] = {px[0], px[1], px[2]}, s = 0, prom = 0; const double *nn = nrm+3*q;
                    int why = apg_snap_w(e, pt, nn, strips ? ASM_GROW_BAND_SNAP_VOX : ASM_GROW_FIT_TOL, &s, &prom);
                    if (strips) why = why == APG_FAR ? APG_FAR : APG_OK;   /* no signal needed; only one that contradicts */
                    if (why == APG_NONE && !strips && (ASM_GROW_CT_BAND || (tg && tg->ct_band)) && e->ct) {   /* (v11h) F0 silent: the CT's papyrus band, gated; (fill mode) for the target group */
                        double ref = apg_ct_reference(e, g, P, state, x);
                        if (ref > 0 && apg_ct_band(e, pt, nn, ref, &s)) { why = APG_OK; a_ct[q] = 1; }
                    }
                    a_s[q] = s; a_why[q] = (int8_t)why;
                    if (why != APG_OK) continue;
                    if (ev->fp) a_fp[q] = apg_fibre(e, pt, a_dn+3*q);
                    size_t hit = SIZE_MAX;
                    double ux = u0+(double)ag_ci(g, x)*h, vx = v0+(double)ag_cj(g, x)*h;
                    int absorbed = 0;
                    int cc = apg_hash_conflict_tgt(hash, pt, nn, piece, ux, vx, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, ASM_GROW_DUP_RATIO, &hit,
                                                   tg && tg->absorb_prov ? (double)ASM_TARGET_SAME_SHEET_VOX : 0.0, &absorbed);
                    if (!cc) cc = apg_hash_conflict_dup(local, pt, nn, piece, ux, vx, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV_GROWN, ASM_GROW_DUP_RATIO, NULL);
                    a_c[q] = (int8_t)cc; a_hit[q] = hit; a_abs[q] = (int8_t)absorbed;
                }
            }
            for (size_t q = 0; q < n_band; q++) {
                size_t x = band[q]; ag_set_u8(&acc, x, 0);
                if (!solved) continue;
                st->candidates++;
                if (!ok[q]) { st->refused_none++; if (rims) ag_set_u8(&why_l, x, 1); continue; }
                const float *px = ag_p3(P, x);
                double pt[3] = {px[0], px[1], px[2]}, s = a_s[q]; const double *nn = nrm+3*q; int why = a_why[q];
                if (strips && why == APG_FAR) { st->gap_refused++; if (rims) ag_set_u8(&why_l, x, 10); continue; }
                if (apg_trace_u >= 0 && fabs(u0+(double)ag_ci(g, x)*h-apg_trace_u) < .25 && fabs(v0+(double)ag_cj(g, x)*h-apg_trace_v) < .25)
                    fprintf(stderr, "    trace level %zu round %d: depth %d solved z %.2f n (%.2f %.2f %.2f) ridge %.2f (%d) w %.3f\n", level,
                            round, ag_u8(&depth, x), pt[0], nn[0], nn[1], nn[2], s, why, wt[q]);
                if (why != APG_OK) {
                    if (why == APG_NONE) st->refused_none++; else if (why == APG_FAR) st->refused_far++;
                    else if (why == APG_AMBIG) st->refused_ambig++; else if (why == APG_THICK) st->refused_thick++; else st->refused_gap++;
                    if (rims) ag_set_u8(&why_l, x, (uint8_t)why);
                    continue;
                }
                if (ev->fp) {
                    size_t nb[4]; int m = ag_nb4(g, x, nb); const double *dn = a_dn+3*q; int turned = 0;
                    if (a_fp[q] >= ASM_GROW_FIBRE_MIN) for (int k = 0; k < m && !turned; k++) {
                        if (!apg_known(ag_u8(state, nb[k]))) continue;
                        float fy[3]; apg_node_fibre(ev, P, &fib, nb[k], fy);
                        if (fy[0] == 0 && fy[1] == 0 && fy[2] == 0) continue;
                        double dy[3] = {fy[0], fy[1], fy[2]};
                        turned = apg_axis_angle(dn, dy, nn) > ASM_GROW_FIBRE_TURN_DEG;
                    }
                    if (turned) { st->refused_fibre++; if (rims) ag_set_u8(&why_l, x, 6); continue; }
                }
                /* (v11h) a CT-band node without fibre presence is no papyrus of this sheet */
                if (a_ct[q] && ev->fp && a_fp[q] < ASM_GROW_FIBRE_MIN) { st->refused_ct_fibre++; if (rims) ag_set_u8(&why_l, x, 11); continue; }
                /* every laid-out surface and fill (hash, shared and read-only), then the piece's own growth (local, in exact
                 * grid coordinates: a fold over itself beyond ASM_GROW_SELF_UV_GROWN) -- read in phase 1 */
                size_t hit = a_hit[q];
                int c = a_c[q];
                /* a FRONT (v6): another laid-out piece's surface in this node's tangent plane -- the point in both layouts,
                 * this piece's through the node's frame (R: the grid's u and v directions in 3-D) */
                if (c == 1 && fronts && hit != SIZE_MAX && hash->piece[hit] >= 0 && !ag_u8(&front_seen, x)) {
                    const float *ph = hash->xyz+3*hit; double d[3] = {ph[0]-pt[0], ph[1]-pt[1], ph[2]-pt[2]};
                    if (fabs(d[0]*nn[0]+d[1]*nn[1]+d[2]*nn[2]) <= ASM_GROW_ABSORB_VOX) {
                        const double *ru = R+6*q, *rv = R+6*q+3;
                        double du = (d[0]*ru[0]+d[1]*ru[1]+d[2]*ru[2])/h, dv = (d[0]*rv[0]+d[1]*rv[1]+d[2]*rv[2])/h;
                        if (apg_front_push(fronts, piece, hash->piece[hit], u0+(double)ag_ci(g, x)*h+du, v0+(double)ag_cj(g, x)*h+dv,
                                           hash->uv[2*hit], hash->uv[2*hit+1])) goto done;
                        ag_set_u8(&front_seen, x, 1); st->fronts++;
                    }
                }
                if (c == 1) { st->refused_other++; if (rims) ag_set_u8(&why_l, x, 7); continue; }
                if (c == 2) { st->refused_self++; if (rims) ag_set_u8(&why_l, x, 8); continue; }
                ag_set_u8(&acc, x, 1); if (rims) ag_set_u8(&why_l, x, 0); if (a_ct[q]) st->ct_band++;
            }
            double t4 = ves_clock_sec(); st->t_accept += t4-t3;
            /* 4b. the metric: no grid edge to a held or accepted neighbour stretched past STRETCH, and no complete fine cell
             *     with a triangle outside [1/STRETCH, STRETCH] (apg_cell_sheared; decided on a snapshot) */
            for (size_t q = 0; q < n_band; q++) {
                size_t x = band[q], nb[4]; int m = ag_nb4(g, x, nb); ag_set_u8(&keep, x, 0);
                if (!ag_u8(&acc, x)) continue;
                const float *px = ag_p3(P, x);
                for (int k = 0; k < m; k++) {
                    size_t y = nb[k]; uint8_t sy = ag_u8(state, y);
                    if (!(apg_known(sy) || (sy == APG_BAND && ag_u8(&acc, y)))) continue;
                    double l2 = 0; const float *py = ag_p3(P, y);
                    for (int d = 0; d < 3; d++) { double e = (double)py[d]-(double)px[d]; l2 += e*e; }
                    double l = sqrt(l2)/h;
                    if (l > ASM_GROW_STRETCH || l < 1/ASM_GROW_STRETCH) { ag_set_u8(&keep, x, 1); break; }
                }
                if (!ag_u8(&keep, x) && apg_cell_sheared(g, P, state, &acc, 1, 1, x, h)) ag_set_u8(&keep, x, 1);
            }
            for (size_t q = 0; q < n_band; q++) {
                size_t x = band[q];
                if (ag_u8(&keep, x)) { ag_set_u8(&acc, x, 0); st->refused_stretch++; if (rims) ag_set_u8(&why_l, x, 9); }
            }
            /* 5. no filaments: an opening of footprint + accepted by a 3 x 3 square keeps only accepted nodes inside a full
             *    3 x 3 block of it (anything narrower than three nodes goes: the v1 bakes' spikes), then only what stays
             *    connected to the footprint through accepted nodes is grown */
            for (size_t q = 0; q < n_band; q++) {          /* pass 1: band nodes whose whole 3 x 3 block is held */
                size_t x = band[q]; ag_set_u8(&keep, x, 0);
                if (ag_u8(&acc, x) && apg_block_held(g, state, &acc, x)) ag_set_u8(&keep, x, 2);
            }
            for (size_t q = 0; q < n_band; q++) {          /* pass 2: an accepted node within one step (8-way) of such a block */
                size_t x = band[q]; if (!ag_u8(&acc, x) || ag_u8(&keep, x)) continue;
                long i = (long)ag_ci(g, x), j = (long)ag_cj(g, x); int close_by = 0;
                for (long dj = -1; dj <= 1 && !close_by; dj++) for (long di = -1; di <= 1 && !close_by; di++) {
                    long a = i+di, b = j+dj;
                    if ((di == 0 && dj == 0) || a < 0 || b < 0 || a >= (long)W || b >= (long)H) continue;
                    size_t y = ag_at(g, (size_t)a, (size_t)b); uint8_t sy = ag_u8(state, y);
                    if (sy == APG_BAND) close_by = ag_u8(&keep, y) == 2;
                    else if (apg_known(sy)) close_by = apg_block_held(g, state, &acc, y);
                }
                ag_set_u8(&keep, x, close_by ? 1 : 0);
            }
            for (size_t q = 0; q < n_band; q++) { size_t x = band[q]; ag_set_u8(&acc, x, (uint8_t)(ag_u8(&acc, x) && ag_u8(&keep, x))); }
            head = 0; queue.n = 0;
            for (size_t q = 0; q < n_band; q++) {
                size_t x = band[q]; if (!ag_u8(&acc, x)) continue;
                size_t nb[4]; int m = ag_nb4(g, x, nb), touch = 0;
                for (int k = 0; k < m; k++) touch |= apg_known(ag_u8(state, nb[k]));
                if (touch) { ag_set_u8(&acc, x, 2); if (apg_nodes_push(&queue, x)) goto done; }
            }
            while (head < queue.n) {
                size_t x = queue.v[head++], nb[4]; int m = ag_nb4(g, x, nb);
                for (int k = 0; k < m; k++)
                    if (ag_u8(state, nb[k]) == APG_BAND && ag_u8(&acc, nb[k]) == 1) { ag_set_u8(&acc, nb[k], 2); if (apg_nodes_push(&queue, nb[k])) goto done; }
            }
            /* 6. commit the solved points; the rest of the band is empty again; the grown nodes are the next front */
            size_t grown = 0;
            ag_layer_fill0(&fresh);
            front.n = 0;
            for (size_t q = 0; q < n_band; q++) {
                size_t x = band[q]; ag_set_i32(&loc, x, -1);
                if (ag_u8(&acc, x) != 2) { ag_set_u8(state, x, 2); continue; }
                ag_set_u8(state, x, 5); ag_set_u8(&fresh, x, 1); grown++;
                if (apg_nodes_push(&front, x)) goto done;
                /* The continuation record owns both the count and coordinates. */
                if (tg && a_abs[q] && agt_absorbed_push(tg, ag_p3(P, x))) goto done;
                if (strips) st->gap_filled++; else st->nodes++;
                size_t nb[4]; int m = ag_nb4(g, x, nb);
                for (int k = 0; k < m; k++) if (apg_known(ag_u8(state, nb[k]))) { ag_set_i32(owner, x, ag_i32(owner, nb[k])); break; }
                if (apg_hash_add(local, ag_p3(P, x), u0+(double)ag_ci(g, x)*h, v0+(double)ag_cj(g, x)*h, piece)) goto done;
            }
            /* a node grown in this round may have been committed before its neighbours: the owner of a node reached only
             * through other new nodes comes from them, until every grown node has one (they are connected to the footprint) */
            for (int changed = 1; changed;) {
                changed = 0;
                for (size_t q = 0; q < n_band; q++) {
                    size_t x = band[q]; if (ag_u8(state, x) != 5 || ag_i32(owner, x) >= 0) continue;
                    size_t nb[4]; int m = ag_nb4(g, x, nb);
                    for (int k = 0; k < m; k++) if (apg_known(ag_u8(state, nb[k])) && ag_i32(owner, nb[k]) >= 0) { ag_set_i32(owner, x, ag_i32(owner, nb[k])); changed = 1; break; }
                }
            }
            Arena_restore(arena, round_mark); sys.b = NULL;
            st->t_commit += ves_clock_sec()-t4;
            if (level < 16) { level_grown[level] += grown; level_rounds[level]++; }
            {
                double b = ag_layer_bytes(P)+ag_layer_bytes(state)+ag_layer_bytes(owner);
                for (int q = 0; q < 8; q++) b += layers[q]->pg ? ag_layer_bytes(layers[q]) : 0;
                peak_bytes = fmax(peak_bytes, b);
            }
            for (int q = 0; q < 8; q++) if (layers[q]->bad) goto done;
            if (P->bad || state->bad || owner->bad) goto done;
            if (!grown) break;
        }
    }
    if (rims) {   /* (v11) the rim ledger: every empty node beside a known one that the band last refused, strided */
        size_t seen = 0;
        for (size_t p = 0; p < g->npages; p++) {
            size_t k0 = 0, n = ag_page_nodes(g, p, &k0); if (!ag_own(&why_l, p)) continue;
            for (size_t t = 0; t < n; t++) {
                size_t x = k0+t, nb[4]; uint8_t w = ag_u8(&why_l, x); int beside = 0;
                if (!w || apg_known(ag_u8(state, x))) continue;
                int m = ag_nb4(g, x, nb);
                for (int e = 0; e < m && !beside; e++) beside = apg_known(ag_u8(state, nb[e]));
                if (!beside) continue;
                if (tg) {   /* (fill mode) every such node inside the target's rect, unstrided, for the certificate */
                    double ux = u0+(double)ag_ci(g, x)*h, vx = v0+(double)ag_cj(g, x)*h;
                    if (agt_hook_inside(tg, ux, vx) && agt_rows_push(&tg->rows, ag_p3(P, x), w)) goto done;
                }
                if (seen++ % ASM_GROW_RIM_WHY_STRIDE) continue;
                if (apg_rim_push(rims, ag_p3(P, x), u0+(double)ag_ci(g, x)*h, v0+(double)ag_cj(g, x)*h, w)) goto done;
            }
        }
    }
    {
        char text[1024]; size_t at = 0, grown_all = 0;
        for (size_t level = 0; level <= n_levels+1 && level < 16; level++) {
            grown_all += level_grown[level];
            if (at+96 < sizeof text)
                at += (size_t)snprintf(text+at, sizeof text-at, "%s %s%g %zu/%zu in %zu%s", level ? "," : "", level == n_levels+1 ? "strips r" : "r",
                                       level < n_levels ? radii[level] : level == n_levels ? 0.0 : (double)ASM_GROW_GAP_CLOSE,
                                       level_grown[level], level_allowed[level], level_rounds[level], level_failed[level] ? " FAILED SOLVE" : "");
        }
        /* (v10) the grid's memory at its most: its pages of its own against the dense grid's 32 B a node */
        fprintf(stderr, "[piece grow] piece %d: grid %zux%zu, footprint %zu, grown %zu (+%.0f%%), %zu solves; level grown/open-allowed in rounds:%s; "
                        "grid memory %.1f MB (%.0f%% of dense)\n",
                (int)piece, W, H, footprint, grown_all, footprint ? 100.0*(double)grown_all/(double)footprint : 0.0, st->solves-solves_before, text,
                peak_bytes/1048576.0, W*H ? 100.0*peak_bytes/(32.0*(double)W*(double)H) : 0.0);
        if (grown_all) st->pieces_grown++;
    }
    if (grid_bytes) *grid_bytes = peak_bytes;
    rc = 0;
done:
    apg_keep_return(kept, &bcache, &sys, &bandl, &queue, &front);   /* (gjheap) kept for the next piece, or freed */
    apg_pool_free(&pool, st);
    apg_fib_free(&fib);
    for (int q = 0; q < 8; q++) ag_layer_free(layers[q]);
    Arena_restore(arena, mark);
    return rc;
}

static int apg_piece(Arena_T arena, const ApgEvidence *ev, const ApgHash *hash, ApgHash *local, int32_t piece, const AgGeo *g,
                     double u0, double v0, double h, AgLayer *P, AgLayer *state, AgLayer *owner, ApgStats *st, ApgFronts *fronts,
                     double *grid_bytes, ApgRims *rims)
{
    return apg_piece_run(arena, ev, hash, local, piece, g, u0, v0, h, P, state, owner, st, fronts, grid_bytes, rims, 1);
}

/* Run the full reference on empty/one/two-node, collinear, singular and valid footprints. Compare every grid value,
 * semantic counter, ordered contact/rim/target record and inserted hash point, including pre-existing ledger rows.
 * The usable L and mixed covered/filled/grown states are controls against a size-based refusal. */
static int apg_selftest_preflight(const char *dir)
{
    char path[700]; ZarrU8 prob; ApgEvidence ev = {0}; int fails = 0, tested = 0, skipped = 0;
    snprintf(path, sizeof path, "%s/prob0.zarr", dir);
    if (ZarrU8_open(&prob, path)) return 1;
    ev.prob = &prob;
    for (int shape = 0; shape < 3; shape++) for (int kind = 0; kind < 14; kind++) {
        AgGeo g; ag_geo_init(&g, shape == 0 ? 134 : shape == 1 ? 2053 : 79, shape == 0 ? 134 : 37);
        size_t ci = shape == 1 ? 1023 : g.W/2, cj = g.H/2;
        Arena_T arena = Arena_new(); AgLayer P[2], state[2], owner[2];
        memset(P, 0, sizeof P); memset(state, 0, sizeof state); memset(owner, 0, sizeof owner);
        ApgStats st[2]; ApgFronts front[2]; ApgRims rim[2]; ApgHash hash = {0}, local[2]; AgtHook hook[2];
        memset(st, 0, sizeof st); memset(front, 0, sizeof front); memset(rim, 0, sizeof rim);
        memset(local, 0, sizeof local); memset(hook, 0, sizeof hook);
        const uint8_t zero = 0; const float zero3[3] = {0, 0, 0}; const int32_t minus1 = -1;
        int bad = apg_hash_init(&hash, 16, ASM_GROW_HASH_CELL), expected = kind >= 12;
        for (int arm = 0; arm < 2; arm++) {
            bad |= ag_layer_init(&P[arm], &g, 3*sizeof(float), zero3, NULL) ||
                ag_layer_init(&state[arm], &g, 1, &zero, NULL) || ag_layer_init(&owner[arm], &g, sizeof(int32_t), &minus1, NULL) ||
                apg_hash_init(&local[arm], 16, ASM_GROW_HASH_CELL);
            hook[arm].root = 7; hook[arm].sim.a = hook[arm].sim.scale = 1;
            hook[arm].rect[2] = (double)g.W; hook[arm].rect[3] = (double)g.H;
            hook[arm].has_box3 = kind%2;
            for (int d = 0; d < 3; d++) { hook[arm].box3[2*d] = -10; hook[arm].box3[2*d+1] = 128; }
            st[arm].target = &hook[arm]; st[arm].window = &hook[arm];
            bad |= apg_front_push(&front[arm], 3, 4, 1, 2, 3, 4) || apg_rim_push(&rim[arm], zero3, 5, 6, 7) ||
                agt_rows_push(&hook[arm].rows, zero3, 8);
        }
        if (!bad) for (int dy = -4; dy <= 4; dy++) for (int dx = -4; dx <= 4; dx++) {
            int held = kind == 1 ? dx == 0 && dy == 0 :
                kind == 2 ? dy == 0 && (dx == 0 || dx == 1) :
                kind == 3 ? dx == 0 && (dy == 0 || dy == 1) :
                kind == 4 ? dx == dy && (dx == 0 || dx == 1) :
                kind == 5 ? dy == 0 : kind == 6 ? dx == 0 :
                kind == 10 ? dx == dy :
                kind == 9 ? (dx == 0 && abs(dy) <= 1) || (dy == 0 && abs(dx) <= 1) :
                kind >= 7 ? (dx == 0 && (dy == 0 || dy == 1)) || (dx == 1 && dy == 0) : 0;
            if (!held) continue;
            size_t x = ag_at(&g, (size_t)((long)ci+dx), (size_t)((long)cj+dy));
            float p[3] = {40, (float)(40+dy), (float)(40+dx)};
            if (kind == 7) { p[0] = (float)(dx+dy); p[1] = 2*p[0]; p[2] = 3*p[0]; }
            if (kind == 8) p[0] = p[1] = p[2] = 40;
            if (kind == 9) { p[1] = (float)(40+abs(dy)); p[2] = (float)(40+abs(dx)); }
            if (kind == 11) { p[0] = 0; p[1] = (float)(dy*1e-7); p[2] = (float)(dx*1e-7); }
            for (int arm = 0; arm < 2; arm++) {
                memcpy(ag_p3w(&P[arm], x), p, sizeof p);
                ag_set_u8(&state[arm], x, (uint8_t)(kind == 13 ? dx ? 4 : dy ? 5 : 1 : 1));
                ag_set_i32(&owner[arm], x, 19);
            }
        }
        size_t footprint = 0;
        if (!bad) bad = apg_initial_frame(&g, &P[0], &state[0], 1, &footprint) != expected;
        for (int arm = 0; arm < 2 && !bad; arm++) {
            double bytes = -1;
            bad |= apg_piece_run(arena, &ev, &hash, &local[arm], 7, &g, 0, 0, 1,
                &P[arm], &state[arm], &owner[arm], &st[arm], &front[arm], &bytes, &rim[arm], arm) != 0;
        }
        if (!bad) {
            for (size_t p = 0; p < g.npages; p++) {
                size_t k0 = 0, n = ag_page_nodes(&g, p, &k0);
                for (size_t t = 0; t < n; t++) {
                    size_t x = k0+t;
                    bad |= ag_u8(&state[0], x) != ag_u8(&state[1], x) || ag_i32(&owner[0], x) != ag_i32(&owner[1], x) ||
                        memcmp(ag_p3(&P[0], x), ag_p3(&P[1], x), 3*sizeof(float)) != 0;
                }
            }
            bad |= front[0].n != front[1].n || rim[0].n != rim[1].n || local[0].n != local[1].n ||
                hook[0].rows.n != hook[1].rows.n || hook[0].n_abs != hook[1].n_abs;
            if (!bad) {
                bad |= memcmp(front[0].f, front[1].f, front[0].n*sizeof *front[0].f) != 0;
                for (size_t i = 0; i < rim[0].n; i++) {
                    const ApgRim *a = rim[0].r+i, *b = rim[1].r+i;
                    bad |= a->z != b->z || a->y != b->y || a->x != b->x || a->u != b->u || a->v != b->v || a->why != b->why;
                }
                for (size_t i = 0; i < hook[0].rows.n; i++) {
                    const AgtRow *a = hook[0].rows.r+i, *b = hook[1].rows.r+i;
                    bad |= a->z != b->z || a->y != b->y || a->x != b->x || a->why != b->why;
                }
                if (local[0].n) bad |= memcmp(local[0].xyz, local[1].xyz, 3*local[0].n*sizeof(float)) != 0 ||
                    memcmp(local[0].uv, local[1].uv, 2*local[0].n*sizeof(float)) != 0 ||
                    memcmp(local[0].piece, local[1].piece, local[0].n*sizeof(int32_t)) != 0;
            }
            if (!expected) {
                skipped++;
                bad |= st[0].nodes || st[0].solves || st[0].candidates || st[0].gap_filled || st[0].gap_refused ||
                    st[1].levels || st[1].rings || st[1].seed_scan_nodes || front[0].n != 1 || rim[0].n != 1 || hook[0].rows.n != 1;
            }
            ApgStats semantic[2]; memcpy(semantic, st, sizeof semantic);
            for (int arm = 0; arm < 2; arm++) {
                ApgStats *s = semantic+arm;
                s->levels = s->rings = s->seed_scan_nodes = s->seed_front_nodes = 0;
                s->seconds = s->solve_seconds = s->t_raster = s->t_fill = s->t_levels = s->t_band = s->t_pred = s->t_trace = 0;
                s->t_accept = s->t_commit = s->t_gapfill = s->t_piece_max = s->t_factor = 0;
                s->window = NULL; s->target = NULL;
            }
            bad |= memcmp(semantic, semantic+1, sizeof *semantic) != 0;
        }
        if (bad) fprintf(stderr, "  frame preflight mismatch: shape %d kind %d expected frame %d, footprint %zu\n", shape, kind, expected, footprint);
        fails += bad; tested++;
        for (int arm = 0; arm < 2; arm++) {
            ag_layer_free(&P[arm]); ag_layer_free(&state[arm]); ag_layer_free(&owner[arm]); apg_hash_free(&local[arm]);
            apg_fronts_free(&front[arm]); apg_rims_free(&rim[arm]); free(hook[arm].rows.r); free(hook[arm].absorbed);
        }
        apg_hash_free(&hash); Arena_dispose(&arena);
    }
    {   /* Pre-existing band nodes are conservative controls, even though normal callers supply none. */
        enum { K = 5 }; AgGeo g; AgLayer P, state; float p[3*K*K] = {0}; uint8_t s[K*K] = {0}; size_t footprint = 0;
        ag_geo_flat(&g, K, K); ag_layer_flat(&P, &g, p, 3*sizeof(float)); ag_layer_flat(&state, &g, s, 1);
        s[12] = 1; s[13] = s[17] = APG_BAND; p[3*13+1] = 1; p[3*17+2] = 1;
        fails += !apg_initial_frame(&g, &P, &state, 1, &footprint) || footprint != 1;
        s[12] = APG_BAND;
        fails += !apg_initial_frame(&g, &P, &state, 1, &footprint) || footprint != 0;
    }
    ZarrU8_close(&prob);
    fprintf(stderr, "[piece grow] frame preflight selftest: %d reference/output cases, %d no-frame cases, 2 band controls, %d failures\n",
            tested, skipped, fails);
    return fails;
}
