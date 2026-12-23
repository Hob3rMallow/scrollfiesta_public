/* Ordered greedy grouping, production hierarchy/ejection mode.
 *
 * At a batch boundary freeze the current chart groups. Connect two such groups if a
 * candidate in the batch touches both. Candidates in different connected components
 * cannot merge, detach or rejoin each other's charts. Within each component replay
 * the original sorted order, including candidates that were joined at batch entry:
 * an earlier ejection can undo one. Repartition after the barrier for every batch.
 */
typedef struct AlaGroupState {
    const AsmRun *run;
    const AsmWinding *winding;
    AlaUnion *u;
    AlaStack *stack, *overlap;
    const AlaCert *cert;
    const double *area;
    const uint8_t *none, *candidate;
    uint8_t *join, *status, *mark;
    double fraction;
} AlaGroupState;

typedef struct AlaGroupWorker {
    Arena_T arena;
    AlaCert cert;
    double seconds;
    size_t lists;
} AlaGroupWorker;

/* Only the fast path uses the queue and per-chart scratch exclusively.
 * The general and diagnostic paths also need adjacent CSR offsets. */
static int ala_batch_scratch(const AlaCert *x)
{
    return x->side && !x->check_side;
}

static int ala_hier_candidate(AlaGroupState *s, AlaGroupWorker *worker,
                              const AlaCand *candidate, AlaGroupStats *stats)
{
    size_t i = candidate->rel;
    if (s->join[i]) return 0;
    const AsmRelation *r = s->run->rels+i;
    size_t a = (size_t)r->a, b = (size_t)r->b;
    uint8_t pa, pb, q = (r->flags & ASM_REL_PARITY) != 0;
    size_t ra = ala_find(s->u, a, &pa), rb = ala_find(s->u, b, &pb);
    if (ra == rb) {
        if ((uint8_t)(pa ^ pb) != q) s->status[i] = 4;
        else {
            if (s->cert->side && s->winding->cross[i].valid) s->cert->side[ra].ready = 0;
            s->join[i] = 1; s->status[i] = 2;
        }
        return 0;
    }
    size_t small = s->u->size[ra] <= s->u->size[rb] ? ra : rb;
    size_t big = small == ra ? rb : ra;
    if (candidate->cls > 0 && ala_stacked(s->u, s->overlap, small, big)) {
        s->status[i] = 3;
        return 0;
    }
    if (candidate->cls > 0 && ala_stacked(s->u, s->stack, small, big)) {
        if (!worker->arena) {
            worker->arena = Arena_new();
            if (!ala_batch_scratch(s->cert)) {
                worker->cert = *s->cert;
                ala_cert_scratch(worker->arena, s->run->n_charts, &worker->cert);
                worker->cert.side = s->cert->side;
                worker->cert.hop = s->cert->hop;
                worker->cert.owner_tail = s->cert->owner_tail;
                worker->cert.check_side = s->cert->check_side;
            }
        }
        int made = ala_hier_union(worker->arena, s->run, s->winding, s->u, s->join,
                                  s->stack, s->overlap, i, &worker->cert, s->area, s->none,
                                  s->mark, s->candidate, s->status, s->fraction, stats);
        s->status[i] = made ? 1 : 3;
        return made;
    }
    if (s->cert->side) s->cert->side[small].ready = 0;
    ala_link(s->u, a, b, q);
    s->join[i] = 1;
    s->status[i] = 1;
    return 1;
}

enum { ALA_GROUP_BATCH = 512 };

typedef struct AlaGroupBatch {
    int root_count, list_count;
    int parent[2*ALA_GROUP_BATCH], head[2*ALA_GROUP_BATCH], list[ALA_GROUP_BATCH];
    int slot[ALA_GROUP_BATCH], next[ALA_GROUP_BATCH];
    size_t root[2*ALA_GROUP_BATCH], tag[2*ALA_GROUP_BATCH], next_tag;
    int *root_slot;                 /* zero if absent, otherwise slot + 1 */
    size_t queue_start[2*ALA_GROUP_BATCH];
    size_t *owner;                  /* chart to this batch's globally unique component tag */
    AlaGroupStats effect[ALA_GROUP_BATCH];
} AlaGroupBatch;

static int ala_batch_slot(AlaGroupBatch *b, size_t root)
{
    int slot = b->root_slot[root];
    if (slot) return slot-1;
    slot = b->root_count++;
    b->root_slot[root] = slot+1;
    b->root[slot] = root;
    b->parent[slot] = slot;
    b->head[slot] = -1;
    b->tag[slot] = 0;
    return slot;
}

static int ala_batch_root(AlaGroupBatch *b, int slot)
{
    while (b->parent[slot] != slot) {
        b->parent[slot] = b->parent[b->parent[slot]];
        slot = b->parent[slot];
    }
    return slot;
}

static void ala_partition_batch(AlaGroupBatch *b, const AlaGroupState *s, const AlaCand *cand, int count)
{
    b->root_count = b->list_count = 0;
    for (int k = 0; k < count; k++) {
        const AsmRelation *r = s->run->rels+cand[k].rel;
        int a = ala_batch_slot(b, ala_find(s->u, (size_t)r->a, NULL));
        int other = ala_batch_slot(b, ala_find(s->u, (size_t)r->b, NULL));
        b->slot[k] = a;
        a = ala_batch_root(b, a);
        b->parent[ala_batch_root(b, other)] = a;
    }
    /* Prepending in reverse index order preserves the total order in each list. */
    for (int k = count-1; k >= 0; k--) {
        int group = ala_batch_root(b, b->slot[k]);
        if (b->head[group] == -1) {
            b->list[b->list_count++] = group;
            b->queue_start[group] = 0;
            b->tag[group] = ++b->next_tag;
        }
        b->next[k] = b->head[group];
        b->head[group] = k;
    }
    for (int i = 0; i < b->root_count; i++) {
        size_t root = b->root[i];
        if (b->list_count > 1 && (s->cert->side || s->cert->owner_tail)) {
            /* Link only appends. Label the new suffix once with the root
             * as of this partition. A detach clears all affected tails.
             * root_slot is idle during parallel work, so map the labels
             * to lists there. Both maps stay frozen through the barrier. */
            uint32_t *tail = s->cert->side ? &s->cert->side[root].tail_plus_one
                                               : s->cert->owner_tail+root;
            size_t first = *tail ? s->u->next[*tail-1] : root;
            for (size_t c = first; c != SIZE_MAX; c = s->u->next[c]) b->owner[c] = root;
            *tail = (uint32_t)(s->u->tail[root]+1);
            int group = ala_batch_root(b, i);
            b->root_slot[root] = group+1;
            b->queue_start[group] += s->u->size[root];
        } else {
            b->root_slot[root] = 0;
            if (b->list_count > 1) {
                size_t tag = b->tag[ala_batch_root(b, i)];
                for (size_t c = root; c != SIZE_MAX; c = s->u->next[c]) b->owner[c] = tag;
            }
        }
    }
    if (b->list_count > 1 && ala_batch_scratch(s->cert)) {
        /* Each active root belongs to exactly one list. The sum of
         * chart counts bounds all concurrent queues, even if a list
         * splits and rejoins its groups. A single list starts at zero. */
        size_t next = 0;
        for (int k = 0; k < b->list_count; ++k) {
            int list = b->list[k];
            size_t size = b->queue_start[list];
            b->queue_start[list] = next;
            next += size;
        }
    }
}

static void ala_add_hier_effect(AlaGroupStats *sum, const AlaGroupStats *effect)
{
    sum->certified_folds += effect->certified_folds;
    sum->certified_fused += effect->certified_fused;
    sum->hier_refused += effect->hier_refused;
    sum->hier_rollbacks += effect->hier_rollbacks;
    sum->hier_unions += effect->hier_unions;
    sum->hier_ejected += effect->hier_ejected;
    sum->hier_area += effect->hier_area;  /* retain the serial floating-point summation order */
}

static void ala_hier_passes(Arena_T arena, AlaGroupState *s, const AlaCand *cand, size_t n,
                            int workers, AlaGroupStats *stats)
{
#ifndef _OPENMP
    workers = 1;
#endif
    if ((size_t)workers > n) workers = (int)n;
    if (workers < 1) workers = 1;
    AlaGroupWorker *pool = ARENA_CALLOC(arena, (size_t)workers, sizeof *pool);
    pool[0].arena = arena;
    pool[0].cert = *s->cert;
    AlaGroupBatch *batch = NULL;
    if (workers > 1) {
        batch = ARENA_CALLOC(arena, 1, sizeof *batch);
        size_t charts = s->run->n_charts;
        batch->root_slot = ARENA_CALLOC(arena, charts ? charts : 1, sizeof *batch->root_slot);
        batch->owner = ARENA_CALLOC(arena, charts ? charts : 1, sizeof *batch->owner);
    }
    for (int pass = 0; pass < ASM_LAYER_EJECT_PASSES; pass++) {
        size_t made = 0;
        double start = ves_clock_sec(), last_report = start;
        if (!batch) {
            for (size_t k = 0; k < n; k++) made += ala_hier_candidate(s, pool, cand+k, stats);
        } else {
            for (int t = 0; t < workers; t++) { pool[t].lists = 0; pool[t].seconds = 0; }
            for (size_t offset = 0; offset < n; offset += ALA_GROUP_BATCH) {
                int count = (int)(n-offset < ALA_GROUP_BATCH ? n-offset : ALA_GROUP_BATCH);
                ala_partition_batch(batch, s, cand+offset, count);
                s->stack->batch_owner = s->overlap->batch_owner = batch->list_count > 1 ? batch->owner : NULL;
                s->stack->batch_slot = s->overlap->batch_slot =
                    batch->list_count > 1 && (s->cert->side || s->cert->owner_tail)
                    ? batch->root_slot : NULL;
                memset(batch->effect, 0, (size_t)count*sizeof *batch->effect);
                int added = 0, list_index;
#pragma omp parallel for schedule(dynamic,1) num_threads(workers) reduction(+:added) if(batch->list_count > 1)
                for (list_index = 0; list_index < batch->list_count; list_index++) {
                    int tid = 0;
#ifdef _OPENMP
                    tid = omp_get_thread_num();
#endif
                    AlaGroupWorker *worker = pool+tid;
                    double begin = ves_clock_sec();
                    int list = batch->list[list_index];
                    if (ala_batch_scratch(s->cert)) {
                        /* pos[] and in[] only touch charts in this list.
                         * first[] is a BFS queue with a disjoint slice. */
                        worker->cert = *s->cert;
                        worker->cert.first += batch->queue_start[list];
                    }
                    for (int k = batch->head[list]; k >= 0; k = batch->next[k])
                        added += ala_hier_candidate(s, worker, cand+offset+k, batch->effect+k);
                    worker->seconds += ves_clock_sec()-begin;
                    worker->lists++;
                }
                if (s->stack->batch_slot)
                    for (int i = 0; i < batch->root_count; ++i) batch->root_slot[batch->root[i]] = 0;
                made += (size_t)added;
                for (int k = 0; k < count; k++) ala_add_hier_effect(stats, batch->effect+k);
                double now = ves_clock_sec();
                if (now-last_report >= 60.0 || offset+(size_t)count == n) {
                    int used = 0; double active = 0;
                    for (int t = 0; t < workers; t++) { used += pool[t].lists != 0; active += pool[t].seconds; }
                    fprintf(stderr, "[layer grouping] pass %d: %zu/%zu candidates, %d workers, %.1f worker-seconds in %.1f s\n",
                            pass+1, offset+(size_t)count, n, used, active, now-start);
                    last_report = now;
                }
            }
        }
        stats->hier_passes = (size_t)pass+1;
        if (!made) break;
    }
    s->stack->batch_owner = s->overlap->batch_owner = NULL;
    s->stack->batch_slot = s->overlap->batch_slot = NULL;
    for (int t = 1; t < workers; t++) if (pool[t].arena) Arena_dispose(&pool[t].arena);
}
