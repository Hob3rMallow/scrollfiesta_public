/* In the first hierarchy pass and its repeats all selected edges lie within
 * a union root. A proposal between roots adds exactly one interface edge.
 * Cache the two independent breadth-first forests in aw_union_pos order.
 * A valid cycle clears the cached prefix. Links only append to that prefix.
 * A detach invalidates affected lists before rebuilding. A temporary forest
 * for the second check expires before either rollback or commit.
 *
 * A batch assigns an entire root to one worker. Foreign probes must check
 * immutable ownership before reading a mutable root or any cached chart.
 * Use the general certificate for an inherited edge set. */
typedef struct AlaProbeOrder { size_t rank, edge; int32_t a,b; } AlaProbeOrder;
static int ala_probe_order(const void *a, const void *b)
{
    const AlaProbeOrder *x = a, *y = b;
    if (x->rank != y->rank) return x->rank < y->rank ? -1 : 1;
    return x->edge < y->edge ? -1 : x->edge > y->edge;
}

/* Keep the fields needed by a winding traversal next to the per-chart
 * adjacency, in its original relation order. The signed turn is the
 * original float. Combining the three lifts before applying the parent
 * offset would change the rounding at strict winding thresholds. */
static void ala_side_prepare(Arena_T arena, const AsmRun *run, const AsmWinding *w, AlaCert *x)
{
    size_t nc = run->n_charts, n = x->adj_first[nc];
    x->side = ARENA_CALLOC(arena,nc ? nc : 1,sizeof *x->side);
    x->hop = ARENA_ALLOC(arena,(n ? n : 1)*sizeof *x->hop);
    for (size_t c = 0; c < nc; ++c) {
        x->side[c].first = (uint32_t)x->adj_first[c];
        x->side[c].last = (uint32_t)x->adj_first[c+1];
        for (size_t j = x->adj_first[c]; j < x->adj_first[c+1]; ++j) {
            size_t i = x->adj[j];
            const AsmRelation *r = run->rels+i;
            const AsmWindingCross *v = w->cross+i;
            AlaHop *h = x->hop+j;
            h->rel = (uint32_t)i;
            h->reverse = (size_t)r->b == c;
            h->other = (uint32_t)(h->reverse ? r->a : r->b);
            h->parity = (r->flags & ASM_REL_PARITY) != 0;
            h->valid = v->valid;
            if (h->valid) {
                h->from = h->reverse ? v->lift_b : v->lift_a;
                h->turn = h->reverse ? -v->cross : v->cross;
                h->to = h->reverse ? v->lift_a : v->lift_b;
            }
        }
    }
}

/* ready is one past the last chart ID in the previously visited prefix.
 * A link between disjoint roots appends a list and exactly one bridge.
 * Without a valid new cycle, each reachable suffix component touches
 * the old prefix along one valid bridge. The original traversal order
 * and arithmetic stay unchanged inside the prefix. A detach invalidates
 * each affected chart before a new list can be constructed. */
static void ala_side_build(const AlaUnion *u, const uint8_t *join, const AlaCert *x, size_t root)
{
    AlaSide *s = x->side;
    const uint32_t end = s[root].ready;
    const size_t first = end ? u->next[end-1] : root;
    if (first == SIZE_MAX) return;
    const uint32_t prefix = end ? s[end-1].rank+1 : 0;
    uint32_t rank = prefix;
    size_t *queue = x->first, head = 0, tail = 0;
    for (size_t c = first; c != SIZE_MAX; c = u->next[c]) {
        s[c].component = UINT32_MAX;
        s[c].rank = rank++;
    }
    if (end) {
        for (size_t c = first; c != SIZE_MAX; c = u->next[c]) {
            for (size_t j = s[c].first; j < s[c].last; ++j) {
                const AlaHop *h = x->hop+j;
                if (!h->valid || !join[h->rel]) continue;
                size_t o = h->other;
                if (s[o].rank >= prefix) continue;
                /* This hop points back towards the prefix. Apply its
                 * opposite turn in the same order as the original BFS. */
                s[c].off = s[o].off + h->to - h->turn - h->from;
                s[c].component = s[o].component;
                queue[tail++] = c;
                break;
            }
        }
    }
    for (size_t seed = first; ; ) {
        while (head < tail) {
            size_t c = queue[head++];
            for (size_t j = s[c].first; j < s[c].last; ++j) {
                const AlaHop *h = x->hop+j;
                if (!h->valid || !join[h->rel]) continue;
                size_t other = h->other;
                if (s[other].component != UINT32_MAX) continue;
                s[other].off = s[c].off + h->from + h->turn - h->to;
                s[other].component = s[c].component;
                queue[tail++] = other;
            }
        }
        while (seed != SIZE_MAX && s[seed].component != UINT32_MAX) seed = u->next[seed];
        if (seed == SIZE_MAX) break;
        s[seed].off = 0.0;
        s[seed].component = (uint32_t)seed;
        queue[tail++] = seed;
    }
    s[root].ready = (uint32_t)(u->tail[root]+1);
}

/* A measured turn can require a search of the whole root. Let cheaper
 * witnesses establish a refusal first. Cap the waiting list and handle
 * any excess immediately, with identical reachability semantics. */
enum { ALA_FOLD_WAIT = 32 };
typedef struct AlaFoldProbe {
    size_t start, goal, via, b, id, limit;
} AlaFoldProbe;

/* Both directions of each joined edge share the same validity bit.
 * Search from each endpoint with via removed. If either search runs out
 * of vertices the components are disjoint. Expand the shorter queue
 * first so that a small component can prove separation immediately.
 * The queues grow inwards in the root's share of the batch scratch.
 * Each chart belongs to just one queue, including the visited prefix. */
static int ala_side_separated(AlaCert *x, const uint8_t *join, size_t start, size_t goal, size_t via,
                              size_t limit)
{
    size_t *queue = x->first;
    size_t left = 0, right = limit, lo = 0, hi = limit;
    int separated = 1;
    queue[lo++] = start;
    queue[--hi] = goal;
    x->in[start] = 1;
    x->in[goal] = 2;
    while (left < lo && right > hi && separated) {
        int forward = lo-left <= right-hi;
        uint8_t side = forward ? 1 : 2;
        size_t c = forward ? queue[left++] : queue[--right];
        for (size_t j = x->side[c].first; j < x->side[c].last; ++j) {
            const AlaHop *h = x->hop+j;
            if (!h->valid || !join[h->rel]) continue;
            size_t other = h->other;
            if (other == via || x->in[other] == side) continue;
            if (x->in[other]) { separated = 0; break; }
            x->in[other] = side;
            if (forward) queue[lo++] = other;
            else queue[--hi] = other;
        }
    }
    while (lo) x->in[queue[--lo]] = 0;
    while (hi < limit) x->in[queue[hi++]] = 0;
    return separated;
}

/* The roots have exactly one proposed interface. A measured intermediate
 * can separate the witnesses only on its own side of that bridge. Apply
 * the same turn test as aw_fold_certified, then test all selected, valid
 * paths from that witness to the bridge without the intermediate. */
static int ala_side_fold(const AsmRun *run, AlaUnion *u,
                         const uint8_t *join, const AlaStack *st, size_t ra, size_t rb,
                         const AsmRelation *r, const AsmWindingPair *p, size_t b,
                         double aa, double bb, double shift, AlaCert *x,
                         AlaFoldProbe *wait, size_t *pending, size_t id)
{
    if (p->via < 0 || (size_t)p->via >= run->n_charts || p->via == p->a || p->via == p->b) return 0;
    const size_t via = (size_t)p->via;
    const int on_b = ala_neighbour_in_root(u, st, via, rb);
    if (!on_b && !ala_neighbour_in_root(u, st, via, ra)) return 0;
    const size_t goal = (size_t)(on_b ? r->b : r->a);
    if (x->side[via].component != x->side[goal].component) return 0;
    const double vv = x->side[via].off + (on_b ? shift : 0.0) + p->lift_via;
    const double t1 = vv-aa, t2 = bb-vv;
    if (!isfinite(t1) || !isfinite(t2) || (t1 > 0) == (t2 > 0) ||
        fabs(t1) < ASM_WINDING_FUSED_RAD || fabs(t1) >= 3.0*ASM_WINDING_FUSED_RAD ||
        fabs(t2) < ASM_WINDING_FUSED_RAD || fabs(t2) >= 3.0*ASM_WINDING_FUSED_RAD) return 0;
    size_t start = on_b ? b : ((size_t)p->a == b ? (size_t)p->b : (size_t)p->a);
    if (start == goal) return 0;
    if (via == goal) return 1;
    size_t limit = u->size[on_b ? rb : ra];
    if (*pending == ALA_FOLD_WAIT) return ala_side_separated(x,join,start,goal,via,limit);
    wait[(*pending)++] = (AlaFoldProbe){start,goal,via,b,id,limit};
    return 1;
}

static void ala_side_conflicts(const AsmRun *run, const AsmWinding *w, AlaUnion *u,
                              const uint8_t *join, const AlaStack *st, size_t ra, size_t rb, size_t rel,
                              AlaCert *x, int32_t *fp, size_t *count, size_t *total, AlaGroupStats *gs)
{
    const AsmRelation *r = run->rels+rel;
    const AsmWindingCross *v = w->cross+rel;
    if (!v->valid) { *count = *total = 0; gs->certified_folds++; return; }
    ala_side_build(u,join,x,ra);
    ala_side_build(u,join,x,rb);
    const AlaSide *s = x->side;
    const size_t ca = s[r->a].component, cb = s[r->b].component;
    /* Keep the original weighted mean and its evaluation order, even with
     * just one vote. The threshold is strict. */
    double want = s[r->a].off + v->lift_a + v->cross - v->lift_b;
    double weight = r->seam_len > 0.0 ? r->seam_len : 1.0;
    double g = (0.0+(want-s[r->b].off)*weight)/(0.0+weight);
    double shift = 0.0+(g-0.0+0.0);
    size_t small = u->size[ra]<u->size[rb] ? ra : rb, big = small == ra ? rb : ra;
    size_t n = 0, walls = 0;
    AlaProbeOrder found[ASM_WINDING_FUSED_CAP];
    AlaFoldProbe wait[ALA_FOLD_WAIT];
    size_t pending = 0;
    for (size_t c = small; c != SIZE_MAX; c = u->next[c]) {
        if (s[c].component != (small==ra ? ca : cb)) continue;
        for (size_t j = w->pair_first[c]; j < w->pair_first[c+1]; j++) {
            size_t id = w->pair_list[j];
            const AsmWindingPair *p = w->pair+id;
            size_t o = (size_t)p->a == c ? (size_t)p->b : (size_t)p->a;
            if (!ala_neighbour_in_root(u,st,o,big) || s[o].component != (big==ra ? ca : cb)) continue;
            size_t b = small==rb ? c : o;
            double aa = s[p->a].off + ((size_t)p->a == b ? shift : 0.0) + p->lift_a;
            double bb = s[p->b].off + ((size_t)p->b == b ? shift : 0.0) + p->lift_b;
            if (!(fabs(bb-aa) < ASM_WINDING_FUSED_RAD)) continue;
            if (!p->wall && !ASM_WINDING_EJECT_DUPLICATES) continue;
            if (p->via_valid && ala_side_fold(run,u,join,st,ra,rb,r,p,b,aa,bb,shift,x,wait,&pending,id)) continue;
            walls += p->wall != 0;
            if (n < ASM_WINDING_FUSED_CAP)
                found[n] = (AlaProbeOrder){s[b].rank,id,p->a,p->b};
            n++;
            /* The hierarchy discards an over-cap list without consuming
             * any pairs. Once a wall has been certified, no later pair
             * can change that refusal or its two statistics. Report a
             * saturated total and leave the unused output untouched. */
            if (n > ASM_WINDING_FUSED_CAP && walls) {
                *count = ASM_WINDING_FUSED_CAP;
                *total = ASM_WINDING_FUSED_CAP + 1;
                gs->certified_fused++;
                return;
            }
        }
    }
    for (size_t k = 0; k < pending; ++k) {
        const AlaFoldProbe *q = wait+k;
        if (ala_side_separated(x,join,q->start,q->goal,q->via,q->limit)) continue;
        const AsmWindingPair *p = w->pair+q->id;
        walls += p->wall != 0;
        if (n < ASM_WINDING_FUSED_CAP)
            found[n] = (AlaProbeOrder){s[q->b].rank,q->id,p->a,p->b};
        n++;
    }
    /* The reference visits side B in union-list order, then each adjacency
     * in pair index order. The cover consumes this order. Over-cap lists
     * are refused outright without reading any individual pairs. */
    if (n <= ASM_WINDING_FUSED_CAP) {
        if ((small == ra || pending) && n > 1) qsort(found,n,sizeof *found,ala_probe_order);
        for (size_t i = 0; i < n; i++) { fp[2*i]=found[i].a; fp[2*i+1]=found[i].b; }
    }
    *total = n; *count = n < ASM_WINDING_FUSED_CAP ? n : ASM_WINDING_FUSED_CAP;
    if (!n) gs->certified_folds++; else if (walls) gs->certified_fused++;
}

static int ala_initial_conflicts(Arena_T arena, const AsmRun *run, const AsmWinding *w, AlaUnion *u,
                                 const uint8_t *join, const AlaStack *st, size_t ra, size_t rb, size_t rel,
                                 AlaCert *x, int32_t *fp, size_t *n, size_t *total, AlaGroupStats *gs)
{
    if (!x->side)
        return ala_conflicts(arena,run,w,u,join,st,ra,rb,rel,x,fp,ASM_WINDING_FUSED_CAP,n,total,gs);
    AlaGroupStats fast = {0};
    ala_side_conflicts(run,w,u,join,st,ra,rb,rel,x,fp,n,total,&fast);
    if (x->check_side) {
        int32_t baseline[2*ASM_WINDING_FUSED_CAP];
        size_t bn, bt; AlaGroupStats old = {0};
        if (ala_conflicts(arena,run,w,u,join,st,ra,rb,rel,x,baseline,ASM_WINDING_FUSED_CAP,&bn,&bt,&old) ||
            bn != *n || (bt != *total && !(bt > bn && *total == ASM_WINDING_FUSED_CAP+1)) ||
            old.certified_folds != fast.certified_folds ||
            old.certified_fused != fast.certified_fused ||
            (bt == bn && memcmp(fp,baseline,2*bn*sizeof *fp))) {
            fprintf(stderr,"[layer grouping] certificate mismatch for relation %zu\n",rel);
            abort();
        }
    }
    gs->certified_folds += fast.certified_folds;
    gs->certified_fused += fast.certified_fused;
    return 0;
}

/* The hierarchy has a fresh cover, with no earlier ejections to exclude.
 * Preserve the original greedy sequence, including equal-cost ID ties.
 * Each edge leaves the hit counts exactly once, even for repeated pairs. */
static void ala_side_cover(AlaCert *x, const double *area, const int32_t *pairs, size_t n,
                           const uint8_t *none, size_t *out, size_t *n_out)
{
    if (!x->side) {
        ala_eject_cover(area,pairs,n,none,out,n_out);
        return;
    }
    size_t id[2*ASM_WINDING_FUSED_CAP], ends[2*ASM_WINDING_FUSED_CAP], used = 0;
    size_t hits[2*ASM_WINDING_FUSED_CAP];
    *n_out = 0;
    for (size_t i = 0; i < 2*n; ++i) {
        size_t chart = (size_t)pairs[i], slot = x->pos[chart];
        if (slot == SIZE_MAX) {
            x->pos[chart] = slot = used++;
            id[slot] = chart;
            hits[slot] = 0;
        }
        ends[i] = slot;
        if (!(i & 1) || slot != ends[i-1]) ++hits[slot];
    }
    for (size_t k = 0; k < used; ++k) x->pos[id[k]] = SIZE_MAX;
    for (;;) {
        size_t best = SIZE_MAX;
        double cost = INFINITY;
        for (size_t k = 0; k < used; ++k) {
            if (!hits[k]) continue;
            double next = area[id[k]]/(double)hits[k];
            if (next < cost || (best != SIZE_MAX && next == cost && id[k] < id[best])) {
                best = k;
                cost = next;
            }
        }
        if (best == SIZE_MAX) break;
        out[(*n_out)++] = id[best];
        for (size_t i = 0; i < n; ++i) {
            size_t a = ends[2*i], b = ends[2*i+1];
            if (a == SIZE_MAX || (a != best && b != best)) continue;
            --hits[a];
            if (a != b) --hits[b];
            ends[2*i] = SIZE_MAX;
        }
    }
    if (x->check_side) {
        size_t reference[2*ASM_WINDING_FUSED_CAP], count;
        ala_eject_cover(area,pairs,n,none,reference,&count);
        if (count != *n_out || memcmp(out,reference,count*sizeof *out)) {
            fprintf(stderr,"[layer grouping] different ordered ejection cover\n");
            abort();
        }
    }
}
