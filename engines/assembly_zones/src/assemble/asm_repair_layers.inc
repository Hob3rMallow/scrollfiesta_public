/* asm_repair_layers.inc -- the layer assembly (2026-10-20).
 *
 * The bottom-up merges certified pieces two at a time and repairs every union
 * locally.  A union whose two halves were flattened independently and are now
 * joined along several seams (a loop around a hole, a sheet meeting itself
 * across a cube corner) asks a local repair to reconcile two layouts; it
 * stalls or is refused, and on PHerc0358 4x5x5 (2026-10-19) the case spent
 * 34 minutes for 366 pieces, 82% of its attempt time unproductive.
 *
 * This case decides the groups FIRST and flattens each group ONCE, jointly
 * (the user, 2026-10-20: "glue if it makes sense and just fix the distortion
 * afterwards ... what is important is getting a preliminary flattening with
 * correct, LARGE chart geometry, and no welds"):
 *   1. the bottom-up's own preparation (source re-certification, the
 *      reconstruction re-gate, the layer-cut guard, certified leaves);
 *   2. grouping: charts are united along original cuts, relate's joins,
 *      SHORT and then WEAK evidence (CROSSWRAP, LAYER_CUT, CONTACT, SWITCHED,
 *      DROPPED and TORN relations never join), refusing a union that would
 *      put a STACKED pair (ASM_LAYER_STACK_*) into one group or contradict
 *      the mirror parity of a seam already inside it;
 *   3. per group, a rigid seed from the audit's witness rows (Procrustes
 *      along a spanning tree, then Gauss-Seidel sweeps), and one symmetric-
 *      Dirichlet SLIM over every face of the group whose seam term is the
 *      same witness rows the audit measures (they are linear in the UV);
 *   4. verification of the GLUE, not of the polish: a joined seam the solve
 *      cannot close is dropped, and two charts of one group that land on top
 *      of each other (ASM_LAYER_OVERLAP_*) are stacked material -- two wraps
 *      joined through some path, or a duplicate surface -- so they become a
 *      cannot-link and the group is regrouped along its own joins.  Metric
 *      excursions, self-overlaps and small overlaps are RECORDED for the
 *      follow-up distortion pass, never a reason to split;
 *   5. the finisher's tear policy, pack, proposal and independent audit.
 * Charts keep their own vertices: seams are penalties on the audit's witness
 * rows, never a weld.  Groups never share a chart or a relation, so they are
 * solved in parallel and touch only their own charts' coordinate buffers. */

#include "asm_progress.h"
#include "asm_seam_remesh.h"
#include "../common/maxflow.h"
#include "../flatten/progressive_embedding.h"
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
#include "../common/ves_pool.h"
#endif
#include <sys/types.h>
#include <sys/stat.h>

typedef struct AlaUnion {
    size_t *parent, *size, *next, *tail;   /* union-find with member lists */
    uint8_t *parity;                        /* mirror parity to the parent */
} AlaUnion;

static size_t ala_find(AlaUnion *u, size_t x, uint8_t *parity)
{
    uint8_t p = 0; size_t r = x;
    while (u->parent[r] != r) { p ^= u->parity[r]; r = u->parent[r]; }
    /* path compression with parity: every node on the path points at the root */
    uint8_t q = p; size_t y = x;
    while (u->parent[y] != y) {
        size_t up = u->parent[y]; uint8_t py = u->parity[y];
        u->parent[y] = r; u->parity[y] = q; q ^= py; y = up;
    }
    if (parity) *parity = p;
    return r;
}

/* -1 never a join of this case; 0 an original cut between two charts;
 * 1 relate's join; 2 SHORT; 3 WEAK; 4 a layer-cut drop; 5 a cross-wrap veto.  A relation without source witnesses
 * could never pass the audit's seam test, so it is never a join here. */
/* (2026-10-29 night; the default since pe22, 2026-10-30: ASM_LAYER_CHILD_REJOIN, VESUVIUS_LAYER_CHILD_REJOIN=0 turns it off;
 * read once at the case's start) a contact child may
 * rejoin the chart it was split from, at the cross-wrap veto's class 5 -- joined last, the cheapest join in an overlap's
 * minimum cut -- unless relate marked the seam a contact, a cross-wrap, a layer cut, dropped or switched.  PHerc0306B 32^3
 * pe18 (worker 27509): 20,497 of its 30,309 tears are child/parent seams, among them 1,172 of the 1,349 between two big
 * pieces and 2,347 of the 2,404 slits inside one piece.  The stacked-layer certificate, the overlap cuts and the ring cut
 * decide each one as any other join.  Off (-1/0) = the contact split's rule: never. */
static int ala_child_rejoin = -1;

/* (2026-10-30, pe22) an on/off switch: the environment value when set ("1" on, anything else off), else the default */
static int ala_switch(const char *env, int dflt)
{
    return env ? env[0] == '1' : dflt != 0;
}

/* (2026-11-16) the follow-up pass's rounds: a single digit in the environment ("0" = off, for an A/B), else
 * ASM_LAYER_POLISH_ROUNDS */
static int ala_polish_rounds(const char *env)
{
    return env && env[0] >= '0' && env[0] <= '9' && !env[1] ? env[0]-'0' : ASM_LAYER_POLISH_ROUNDS;
}

/* (2026-12-25, vesuvius-c-a0; EXPERIMENT, off) FOLLOW_TRIM, read once per case (ASM_LAYER_FOLLOW_TRIM) */
static int ala_follow_trim_on = 0;

/* candidate[] = 1 for the charts the follow-up pass may put out of their group: those with under 99% of their area inside the
 * 25% band and, unless overlaps are left to the face-level trim, the smaller chart of every pair in contact. */
static void ala_follow_candidates(const AsmRun *run, const int64_t *contact, size_t n_contact, const double *bad, size_t n_bad, int overlaps_too,
                                  uint8_t *candidate)
{
    for (size_t q = 0; overlaps_too && q < n_contact; q++) {
        size_t a = (size_t)(contact[q] >> 32), b = (size_t)(contact[q] & 0xffffffff);
        candidate[run->charts[a].area3d <= run->charts[b].area3d ? a : b] = 1;
    }
    for (size_t q = 0; q < n_bad; q++) if (bad[5*q+4] < .99) candidate[(size_t)bad[5*q]] = 1;
}

/* (EJECT) VESUVIUS_LAYER_EJECT: unset = dflt; "1" eject (the cheaper-chart cover), "2" relax (only a fused or duplicated pair
 * refuses: cycles, unreached and untested pairs do not), "3" no certificate veto at the grouping (fused walls are left to the
 * rounds' minimum cut), "4" (2026-11-25) the hierarchy's ejection without its permanence (ala_hier_union); anything else
 * 0, the all-or-nothing veto. */
static int ala_eject_mode(const char *env, int dflt)
{
    if (!env) return dflt;
    return env[0] >= '1' && env[0] <= '4' && !env[1] ? env[0]-'0' : 0;
}

static int ala_class(const AsmRun *run, const AsmRelation *r, const uint8_t *mask)
{
    if (r->a < 0 || r->b < 0 || (size_t)r->a >= run->n_charts || (size_t)r->b >= run->n_charts || r->a == r->b) return -1;
    if (!mask[r->a] || !mask[r->b]) return -1;
    if (r->corr_first < 0 || r->corr_count < 6 || (size_t)r->corr_first+(size_t)r->corr_count > run->n_corr) return -1;
    if (!(r->continuity & (ASM_CONT_SOURCE | ASM_CONT_CUT | ASM_CONT_VERIFIED))) return -1;
    if (AsmContactSplit_pair(run, r))   /* a contact child never rejoins the chart it was split from (the experiment aside) */
        return ala_child_rejoin == 1 && !(r->flags & (ASM_REL_CONTACT | ASM_REL_CROSSWRAP | ASM_REL_LAYER_CUT | ASM_REL_DROPPED |
                                                      ASM_REL_SWITCHED)) ? 5 : -1;
    /* the vetoes, last (ASM_LAYER_JOIN_*; the tests of ahb_rejoinable_layer_cut / ahb_rejoinable_crosswrap) */
    if (ASM_LAYER_JOIN_LAYER_CUT && (r->flags & ASM_REL_LAYER_CUT) && (r->flags & ASM_REL_DROPPED) &&
        !(r->flags & (ASM_REL_CONTACT | ASM_REL_CROSSWRAP | ASM_REL_TORN))) return 4;
    if (ASM_LAYER_JOIN_CROSSWRAP && (r->flags & ASM_REL_CROSSWRAP) && !(r->flags & (ASM_REL_CONTACT | ASM_REL_TORN))) return 5;
    if (r->flags & (ASM_REL_TORN | ASM_REL_CONTACT | ASM_REL_LAYER_CUT | ASM_REL_CROSSWRAP)) return -1;
    if (r->continuity & ASM_CONT_CUT) return 0;
    if (r->flags & (ASM_REL_DROPPED | ASM_REL_SWITCHED)) return -1;
    if (AsmRel_is_join(r)) return 1;
    if (r->flags & ASM_REL_SHORT) return 2;
    if (r->flags & ASM_REL_WEAK) return 3;
    return -1;
}

typedef struct AlaCand { size_t rel; int cls; double score; } AlaCand;
static int ala_cand_order(const void *x, const void *y)
{
    const AlaCand *a = x, *b = y;
    if (a->cls != b->cls) return a->cls < b->cls ? -1 : 1;
    if (a->score != b->score) return a->score > b->score ? -1 : 1;
    return a->rel < b->rel ? -1 : a->rel > b->rel;
}

#include "asm_layer_order.inc"

static int64_t ala_pair_key(size_t a, size_t b)
{ return (int64_t)(a < b ? a : b) << 32 | (int64_t)(a < b ? b : a); }

/* (2026-10-27, vesuvius-c-22) The FIRST relation or layer pair (index order) joining two charts, either way round, from
 * an open-addressed table filled in index order: what a linear scan of every relation / layer pair per query found.
 * A negative end never names a chart (the scans compared size_t casts).  The glue rounds' contact rows took two such
 * scans per contact -- serial, ~1e5 contacts x 3.4e6 layer pairs in a 32^3 box's round 0. */
typedef struct AlaPairIndex { uint64_t *key; size_t *at; size_t mask; } AlaPairIndex;
static uint64_t ala_pair_ukey(size_t a, size_t b)
{ size_t lo = a < b ? a : b, hi = a < b ? b : a; return (uint64_t)lo << 32 | (uint64_t)hi; }
static size_t ala_pair_slot(uint64_t k)
{ k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33; return (size_t)k; }
static void ala_pair_index_init(Arena_T arena, AlaPairIndex *x, size_t n)
{
    size_t cap = 16; while (cap < 2*n+16) cap <<= 1;
    x->key = ARENA_ALLOC(arena, cap*sizeof *x->key); x->at = ARENA_ALLOC(arena, cap*sizeof *x->at); x->mask = cap-1;
    for (size_t k = 0; k < cap; k++) x->key[k] = UINT64_MAX;
}
static void ala_pair_index_put(AlaPairIndex *x, int32_t a, int32_t b, size_t at)   /* the first entry of a pair stays */
{
    if (a < 0 || b < 0) return;
    uint64_t k = ala_pair_ukey((size_t)a, (size_t)b);
    for (size_t s = ala_pair_slot(k) & x->mask;; s = (s+1) & x->mask) {
        if (x->key[s] == k) return;
        if (x->key[s] == UINT64_MAX) { x->key[s] = k; x->at[s] = at; return; }
    }
}
static size_t ala_pair_index_get(const AlaPairIndex *x, size_t a, size_t b)
{
    if (a > UINT32_MAX || b > UINT32_MAX) return SIZE_MAX;
    uint64_t k = ala_pair_ukey(a, b);
    for (size_t s = ala_pair_slot(k) & x->mask;; s = (s+1) & x->mask) {
        if (x->key[s] == k) return x->at[s];
        if (x->key[s] == UINT64_MAX) return SIZE_MAX;
    }
}

/* (2026-10-27, vesuvius-c-22) Every relation touching each chart (either end; a chart's own cut relation once), in
 * relation order.  The eviction, detachment and cut loops scanned every relation per chart, and ala_evictable rebuilt
 * a group's join graph from every relation per candidate: the same relations in the same order, from this list. */
typedef struct AlaTouch { size_t *first, *list; size_t n_charts, n_rels; int valid; } AlaTouch;
static void ala_touch_build(Arena_T arena, const AsmRun *run, AlaTouch *t)
{
    size_t nc = run->n_charts, nr = run->n_rels; t->n_charts = nc; t->n_rels = nr;
    t->valid=1;
    t->first = ARENA_CALLOC(arena, nc+1, sizeof *t->first);
    for (size_t i = 0; i < nr; i++) {
        int32_t a = run->rels[i].a, b = run->rels[i].b;
        if((size_t)a>=nc || (size_t)b>=nc)t->valid=0;
        if (a >= 0 && (size_t)a < nc) t->first[(size_t)a+1]++;
        if (b >= 0 && (size_t)b < nc && b != a) t->first[(size_t)b+1]++;
    }
    for (size_t c = 0; c < nc; c++) t->first[c+1] += t->first[c];
    t->list = ARENA_ALLOC(arena, (t->first[nc] ? t->first[nc] : 1)*sizeof *t->list);
    size_t *fill = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *fill);
    if (nc) memcpy(fill, t->first, nc*sizeof *fill);
    for (size_t i = 0; i < nr; i++) {
        int32_t a = run->rels[i].a, b = run->rels[i].b;
        if (a >= 0 && (size_t)a < nc) t->list[fill[a]++] = i;
        if (b >= 0 && (size_t)b < nc && b != a) t->list[fill[b]++] = i;
    }
}

/* Cannot-link chart pairs as a CSR over charts (both directions): the layer
 * probes' stacked pairs, and the pairs earlier rounds found on top of each
 * other in a group's flattening (extra[], keys a << 32 | b). */
typedef struct AlaStack {
    size_t *first, *other, pairs;
    const size_t *batch_owner;   /* immutable membership while independent candidate lists execute */
    const int *batch_slot;       /* optional pre-batch root to current list */
} AlaStack;
static int ala_stack_pair(const AsmRun *run, const AsmLayerPair *l, const uint8_t *mask)
{
    size_t nc = run->n_charts;
    if (l->a < 0 || l->b < 0 || l->a == l->b || (size_t)l->a >= nc || (size_t)l->b >= nc) return 0;
    return mask[l->a] && mask[l->b] && l->count >= ASM_LAYER_STACK_HITS && l->d_median >= ASM_LAYER_STACK_VOX;
}
static void ala_stack_build(Arena_T arena, const AsmRun *run, const uint8_t *mask, const int64_t *extra, size_t n_extra, AlaStack *st,
                            int layers)
{
    size_t nc = run->n_charts;
    st->batch_owner = NULL;
    st->batch_slot = NULL;
    /* No inherited overlaps. ala_stacked tests pairs before accessing
     * either array. A full array and two scans would both be empty. */
    if (!layers && !n_extra) {
        st->first = st->other = NULL;
        st->pairs = 0;
        return;
    }
    st->first = ARENA_CALLOC(arena, nc+1, sizeof *st->first); st->pairs = 0;
    for (int pass = 0; pass < 2; pass++) {
        size_t *fill = NULL;
        if (pass) {
            for (size_t c = 0; c < nc; c++) st->first[c+1] += st->first[c];
            st->other = ARENA_ALLOC(arena, (st->first[nc] ? st->first[nc] : 1)*sizeof *st->other);
            fill = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *fill); memcpy(fill, st->first, nc*sizeof *fill);
        }
        for (size_t i = 0; i < run->n_layers+n_extra; i++) {
            size_t a, b;
            if (i < run->n_layers) {
                const AsmLayerPair *l = run->layers+i; if (!layers || !ala_stack_pair(run, l, mask)) continue;
                a = (size_t)l->a; b = (size_t)l->b;
            }
            else {
                int64_t key = extra[i-run->n_layers]; a = (size_t)(key >> 32); b = (size_t)(key & 0xffffffff);
                if (a >= nc || b >= nc || a == b || !mask[a] || !mask[b]) continue;
            }
            if (!pass) { st->first[a+1]++; st->first[b+1]++; st->pairs++; }
            else { st->other[fill[a]++] = b; st->other[fill[b]++] = a; }
        }
    }
}

/* A foreign root may be changing concurrently. It cannot become this root in the batch.
 * Test immutable ownership before reading or path-compressing its forest. */
static int ala_neighbour_in_root(AlaUnion *u, const AlaStack *st, size_t chart, size_t root)
{
    if (st->batch_slot) {
        /* Every root in this batch has a current label. An idle component
         * can have stale labels from before a split. Its parent array is
         * immutable this batch, so read it without compressing paths. */
        if (st->batch_slot[st->batch_owner[chart]] != st->batch_slot[st->batch_owner[root]]) return 0;
        while (u->parent[chart] != chart) chart = u->parent[chart];
        return chart == root;
    }
    return (!st->batch_owner || st->batch_owner[chart] == st->batch_owner[root]) &&
           ala_find(u, chart, NULL) == root;
}

/* 1 when some member of root `small` cannot share a group with some member of `big`. */
static int ala_stacked(AlaUnion *u, const AlaStack *st, size_t small, size_t big)
{
    if (!st->pairs) return 0;
    for (size_t m = small; m != SIZE_MAX; m = u->next[m])
        for (size_t k = st->first[m]; k < st->first[m+1]; k++)
            if (ala_neighbour_in_root(u, st, st->other[k], big)) return 1;
    return 0;
}

typedef struct AlaGroupStats {
    size_t candidates[6], joined[6], refused_stack, refused_parity, cycles, stacked_pairs;
    size_t certified_folds, certified_fused;   /* stacked unions the certificate let through / found fusing two wraps */
    size_t eject_unions, eject_refused, ejected_new;   /* (EJECT) unions let through by ejecting / refused on layer loss / charts ejected */
    double ejected_area;                               /* (EJECT) their area */
    /* (EJECT 4, 2026-11-25) unions made by detaching a conflict's cover / charts detached / detachments undone (the loss
     * over the bound, or the union still not clean) / conflicts refused outright (a candidate's own chart in the cover, or
     * more pairs than one judgement lists) / passes; the area those unions lost (the cover and what it cut off) */
    size_t hier_unions, hier_ejected, hier_rollbacks, hier_refused, hier_passes;
    double hier_area;
} AlaGroupStats;

/* (2026-10-27, vesuvius-c-22) The certificate's run-sized scratch, made once per grouping: every candidate union used
 * to allocate four chart-sized arrays and scan every relation twice (PHerc0306B 32^3 pass 1: 804 s of serial grouping
 * over ~6e4 certificates).  Between calls owner[] and pos[] hold SIZE_MAX and in[] 0 at every chart; first[] is
 * written at the union's charts only (AsmWinding_union reads it nowhere else); adj[] lists each chart's relations
 * between two distinct charts in relation order -- so each chart's joined relations inside the union come out in the
 * order the two global scans gave them, and the verdict is the scans' (ala_selftest_union_local). */
typedef struct AlaSide {
    double off;
    uint32_t rank, component, ready, tail_plus_one, first, last;
} AlaSide;
typedef struct AlaHop {
    uint32_t rel, other;
    float from, turn, to;
    uint8_t valid, reverse, parity;
} AlaHop;
typedef struct AlaCert {
    size_t *owner, *pos, *first, *adj_first, *adj;
    uint8_t *in;
    AlaSide *side;
    AlaHop *hop;
    int check_side;
    uint32_t *owner_tail;
} AlaCert;

static void ala_cert_scratch(Arena_T arena, size_t nc, AlaCert *x)
{
    x->side = NULL; x->hop = NULL; x->check_side = 0; x->owner_tail = NULL;
    x->owner = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *x->owner); x->pos = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *x->pos);
    x->first = ARENA_ALLOC(arena, (nc+1)*sizeof *x->first); x->in = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    for (size_t c = 0; c < nc; c++) x->owner[c] = x->pos[c] = SIZE_MAX;
}

static void ala_cert_build(Arena_T arena, const AsmRun *run, AlaCert *x)
{
    size_t nc = run->n_charts, nr = run->n_rels;
    ala_cert_scratch(arena, nc, x);
    x->adj_first = ARENA_CALLOC(arena, nc+1, sizeof *x->adj_first);
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        if (r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= nc || (size_t)r->b >= nc) continue;
        x->adj_first[(size_t)r->a+1]++; x->adj_first[(size_t)r->b+1]++;
    }
    for (size_t c = 0; c < nc; c++) x->adj_first[c+1] += x->adj_first[c];
    x->adj = ARENA_ALLOC(arena, (x->adj_first[nc] ? x->adj_first[nc] : 1)*sizeof *x->adj);
    size_t *fill = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *fill);
    if (nc) memcpy(fill, x->adj_first, nc*sizeof *fill);
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        if (r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= nc || (size_t)r->b >= nc) continue;
        x->adj[fill[r->a]++] = i; x->adj[fill[r->b]++] = i;
    }
}

static int ala_size_order(const void *x, const void *y)
{ size_t a = *(const size_t *)x, b = *(const size_t *)y; return (a > b)-(a < b); }

/* The stacked-layer certificate on one candidate union (AsmWinding_union, the bottom-up's own): the members of roots ra
 * and rb, their seams joined so far and the candidate relation.  1 = only folds or turns between the union's stacked
 * layer pairs (one sheet); 0 = a fused wall, a duplicated surface, a wrap shortcut or an unreached pair.  The work is
 * the union's own: x is ala_cert_build's scratch, restored before the return. */
static int ala_union_certified(Arena_T arena, const AsmRun *run, const AsmWinding *w, AlaUnion *u, const uint8_t *join,
                               size_t ra, size_t rb, size_t rel, AlaGroupStats *gs, AlaCert *x)
{
    size_t n = 0; Arena_Mark mark = Arena_save(arena);
    for (size_t m = ra; m != SIZE_MAX; m = u->next[m]) n++;
    for (size_t m = rb; m != SIZE_MAX; m = u->next[m]) n++;
    size_t *chart = ARENA_ALLOC(arena, (n ? n : 1)*sizeof *chart), *ids = ARENA_ALLOC(arena, (n ? n : 1)*sizeof *ids);
    n = 0;
    for (size_t m = ra; m != SIZE_MAX; m = u->next[m]) { chart[n++] = m; x->owner[m] = ra; x->in[m] = 1; }
    for (size_t m = rb; m != SIZE_MAX; m = u->next[m]) { chart[n++] = m; x->owner[m] = rb; x->in[m] = 1; }
    if (n) memcpy(ids, chart, n*sizeof *ids);
    qsort(ids, n, sizeof *ids, ala_size_order);
    size_t total = 0;
    for (size_t k = 0; k < n; k++) total += x->adj_first[ids[k]+1]-x->adj_first[ids[k]];
    size_t *list = ARENA_ALLOC(arena, (total ? total : 1)*sizeof *list), at = 0;
    for (size_t k = 0; k < n; k++) {   /* the CSR in chart order, each chart's relations in relation order */
        size_t c = ids[k]; x->first[c] = at;
        for (size_t j = x->adj_first[c]; j < x->adj_first[c+1]; j++) {
            size_t i = x->adj[j]; const AsmRelation *r = run->rels+i;
            if ((join[i] || i == rel) && x->in[r->a] && x->in[r->b]) list[at++] = i;
        }
        x->first[c+1] = at;
    }
    AsmWindingVerdict v; memset(&v, 0, sizeof v);
    int ok = !AsmWinding_union_pos(w, run, arena, chart, n, x->owner, ra, rb, x->first, list, x->pos, &v) && v.tested && !v.fused &&
             !v.double_surface && !v.cycles && !v.unreached;
    for (size_t k = 0; k < n; k++) { x->owner[chart[k]] = SIZE_MAX; x->in[chart[k]] = 0; }
    if (ok) gs->certified_folds++; else if (v.fused) gs->certified_fused++;
    Arena_restore(arena, mark);
    return ok;
}

/* (EJECT) A lower bound on the area any cover of the conflict pairs must eject: a feasible weighted-vertex-cover dual that
 * gives each pair only the area both its charts still have (ahb_layer_loss_bound).  pair[2 i], [2 i + 1] are chart ids,
 * area[] the charts' areas by id. */
static double ala_eject_bound(const double *area, const int32_t *pair, size_t n)
{
    size_t chart[2*ASM_WINDING_FUSED_CAP], used = 0; double left[2*ASM_WINDING_FUSED_CAP], bound = 0;
    if (n > ASM_WINDING_FUSED_CAP) n = ASM_WINDING_FUSED_CAP;
    for (size_t i = 0; i < n; i++) {
        size_t slot[2];
        for (size_t j = 0; j < 2; j++) {
            size_t c = (size_t)pair[2*i+j], k = 0;
            while (k < used && chart[k] != c) k++;
            if (k == used) { chart[used] = c; left[used++] = area[c]; }
            slot[j] = k;
        }
        double take = fmin(left[slot[0]], left[slot[1]]);
        bound += take; left[slot[0]] -= take;
        if (slot[1] != slot[0]) left[slot[1]] -= take;
    }
    return bound;
}

/* (EJECT) The greedy weighted cover of the conflict pairs: while a pair is uncovered, eject the chart of least area per
 * uncovered pair it covers (ties to the lower chart id).  ejected[] marks the charts out already: they cover their pairs.
 * out[] gets the newly ejected charts (*n_out); returns their area. */
static double ala_eject_cover(const double *area, const int32_t *pair, size_t n, const uint8_t *ejected, size_t *out, size_t *n_out)
{
    uint8_t covered[ASM_WINDING_FUSED_CAP]; size_t chart[2*ASM_WINDING_FUSED_CAP], used = 0; double lost = 0;
    if (n > ASM_WINDING_FUSED_CAP) n = ASM_WINDING_FUSED_CAP;
    *n_out = 0;
    for (size_t i = 0; i < n; i++) {
        covered[i] = ejected[pair[2*i]] || ejected[pair[2*i+1]];
        for (size_t j = 0; j < 2; j++) {
            size_t c = (size_t)pair[2*i+j], k = 0;
            while (k < used && chart[k] != c) k++;
            if (k == used) chart[used++] = c;
        }
    }
    qsort(chart, used, sizeof *chart, ala_size_order);   /* ascending ids: the first of equal costs wins */
    for (;;) {
        size_t best = SIZE_MAX; double best_cost = INFINITY;
        for (size_t k = 0; k < used; k++) {
            size_t c = chart[k], hits = 0;
            for (size_t i = 0; i < n; i++) if (!covered[i] && ((size_t)pair[2*i] == c || (size_t)pair[2*i+1] == c)) hits++;
            if (!hits) continue;
            double cost = area[c]/(double)hits;
            if (cost < best_cost) { best_cost = cost; best = c; }
        }
        if (best == SIZE_MAX) break;
        out[(*n_out)++] = best; lost += area[best];
        for (size_t i = 0; i < n; i++) if ((size_t)pair[2*i] == best || (size_t)pair[2*i+1] == best) covered[i] = 1;
    }
    return lost;
}

/* (EJECT) The certificate on one candidate union as the bottom-up's merge phase judges it (ASM_LAYER_EJECT): the fused wall
 * pairs and the duplicated surfaces between the two sides are conflicts the cheaper-chart cover ejects (eject[], for the
 * rest of the run); 1 = the union goes ahead (wrap-crossing cycles, unreached and untested pairs do not refuse), 0 = refused,
 * the cover's lower bound beyond ASM_LAYER_EJECT_FRACTION x the smaller side, or a failed judgement.  The same chart list
 * and seam CSR as ala_union_certified; carea[] = every chart's area by id. */
static int ala_union_eject(Arena_T arena, const AsmRun *run, const AsmWinding *w, AlaUnion *u, const uint8_t *join,
                           size_t ra, size_t rb, size_t rel, AlaGroupStats *gs, AlaCert *x, const double *carea, uint8_t *eject,
                           int mode)
{
    size_t n = 0; Arena_Mark mark = Arena_save(arena);
    for (size_t m = ra; m != SIZE_MAX; m = u->next[m]) n++;
    for (size_t m = rb; m != SIZE_MAX; m = u->next[m]) n++;
    size_t *chart = ARENA_ALLOC(arena, (n ? n : 1)*sizeof *chart), *ids = ARENA_ALLOC(arena, (n ? n : 1)*sizeof *ids);
    n = 0;
    double side_a = 0, side_b = 0;
    for (size_t m = ra; m != SIZE_MAX; m = u->next[m]) { chart[n++] = m; x->owner[m] = ra; x->in[m] = 1; side_a += carea[m]; }
    for (size_t m = rb; m != SIZE_MAX; m = u->next[m]) { chart[n++] = m; x->owner[m] = rb; x->in[m] = 1; side_b += carea[m]; }
    if (n) memcpy(ids, chart, n*sizeof *ids);
    qsort(ids, n, sizeof *ids, ala_size_order);
    size_t total = 0;
    for (size_t k = 0; k < n; k++) total += x->adj_first[ids[k]+1]-x->adj_first[ids[k]];
    size_t *list = ARENA_ALLOC(arena, (total ? total : 1)*sizeof *list), at = 0;
    for (size_t k = 0; k < n; k++) {
        size_t c = ids[k]; x->first[c] = at;
        for (size_t j = x->adj_first[c]; j < x->adj_first[c+1]; j++) {
            size_t i = x->adj[j]; const AsmRelation *r = run->rels+i;
            if ((join[i] || i == rel) && x->in[r->a] && x->in[r->b]) list[at++] = i;
        }
        x->first[c+1] = at;
    }
    AsmWindingVerdict v; memset(&v, 0, sizeof v);
    int32_t *fp = ARENA_ALLOC(arena, 2*ASM_WINDING_FUSED_CAP*sizeof *fp); size_t nf = 0;
    int ok = !AsmWinding_union_fused_pos(w, run, arena, chart, n, x->owner, ra, rb, x->first, list, x->pos, &v, fp, ASM_WINDING_FUSED_CAP, &nf);
    if (ok && v.double_surface && ASM_WINDING_EJECT_DUPLICATES) {   /* the duplicated surfaces too: the full judgement lists them */
        AsmWindingVerdict v2; memset(&v2, 0, sizeof v2); size_t n2 = 0;
        ok = !AsmWinding_union_fused(w, run, arena, chart, n, x->owner, ra, rb, x->first, list, &v2, fp, ASM_WINDING_FUSED_CAP, 1, &n2);
        if (ok) { v = v2; nf = n2; }
    }
    if (ok && nf && mode == 2) { ok = 0; gs->eject_refused++; }   /* (EJECT 2) a fused or duplicated pair still refuses: no ejection */
    else if (ok && nf) {
        double bound = ala_eject_bound(carea, fp, nf), limit = fmin(side_a, side_b)*ASM_LAYER_EJECT_FRACTION;
        if (isfinite(bound) && isfinite(limit) && bound > limit+1e-9*fmax(1, fmax(side_a, side_b))) { ok = 0; gs->eject_refused++; }
        else {
            size_t *out = ARENA_ALLOC(arena, 2*ASM_WINDING_FUSED_CAP*sizeof *out), no = 0;
            gs->ejected_area += ala_eject_cover(carea, fp, nf, eject, out, &no);
            for (size_t k = 0; k < no; k++) eject[out[k]] = 1;
            gs->ejected_new += no; gs->eject_unions++;
        }
    }
    for (size_t k = 0; k < n; k++) { x->owner[chart[k]] = SIZE_MAX; x->in[chart[k]] = 0; }
    if (ok) gs->certified_folds++; else if (v.fused) gs->certified_fused++;
    Arena_restore(arena, mark);
    return ok;
}
























/* (EJECT 4) the area of root r's group (charts' areas by id) */
static double ala_group_area(const AlaUnion *u, size_t r, const double *carea)
{
    double a = 0;
    for (size_t m = r; m != SIZE_MAX; m = u->next[m]) a += carea[m];
    return a;
}

/* (EJECT 4) join a's and b's groups, the parity between a and b q (the grouping's attach rule); nothing when one group */
static void ala_link(AlaUnion *u, size_t a, size_t b, uint8_t q)
{
    uint8_t pa, pb;
    size_t ra = ala_find(u, a, &pa), rb = ala_find(u, b, &pb);
    if (ra == rb) return;
    size_t small = u->size[ra] <= u->size[rb] ? ra : rb, big = small == ra ? rb : ra;
    u->parent[small] = big; u->parity[small] = (uint8_t)(pa ^ pb ^ q);
    u->size[big] += u->size[small]; u->next[u->tail[big]] = small; u->tail[big] = u->tail[small];
}

/* (EJECT 4) the conflict pairs between root ra's and root rb's groups into fp[2 k], fp[2 k + 1] (at most cap): with the
 * certificate (w) its fused wall pairs and duplicated surfaces -- cycles, unreached and untested pairs are no conflict --,
 * without it every stacked pair between the two.  *n listed, *total found (> *n: the listing was cut short).  The
 * certificate's scratch is x (ala_cert_build), restored before the return.  -1 when the judgement fails. */
static int ala_conflicts(Arena_T arena, const AsmRun *run, const AsmWinding *w, AlaUnion *u, const uint8_t *join,
                         const AlaStack *st, size_t ra, size_t rb, size_t rel, AlaCert *x, int32_t *fp, size_t cap,
                         size_t *n, size_t *total, AlaGroupStats *gs)
{
    *n = *total = 0;
    if (!w || !ASM_LAYER_STACK_CERTIFICATE) {
        size_t small = u->size[ra] <= u->size[rb] ? ra : rb, big = small == ra ? rb : ra;
        for (size_t m = small; m != SIZE_MAX; m = u->next[m])
            for (size_t k = st->first[m]; k < st->first[m+1]; k++)
                if (ala_neighbour_in_root(u, st, st->other[k], big)) {
                    if (*n < cap) { fp[2*(*n)] = (int32_t)m; fp[2*(*n)+1] = (int32_t)st->other[k]; (*n)++; }
                    (*total)++;
                }
        return 0;
    }
    size_t nn = 0; Arena_Mark mark = Arena_save(arena);
    for (size_t m = ra; m != SIZE_MAX; m = u->next[m]) nn++;
    for (size_t m = rb; m != SIZE_MAX; m = u->next[m]) nn++;
    size_t *chart = ARENA_ALLOC(arena, (nn ? nn : 1)*sizeof *chart), *ids = ARENA_ALLOC(arena, (nn ? nn : 1)*sizeof *ids);
    nn = 0;
    for (size_t m = ra; m != SIZE_MAX; m = u->next[m]) { chart[nn++] = m; x->owner[m] = ra; x->in[m] = 1; }
    for (size_t m = rb; m != SIZE_MAX; m = u->next[m]) { chart[nn++] = m; x->owner[m] = rb; x->in[m] = 1; }
    if (nn) memcpy(ids, chart, nn*sizeof *ids);
    qsort(ids, nn, sizeof *ids, ala_size_order);
    size_t tot = 0;
    for (size_t k = 0; k < nn; k++) tot += x->adj_first[ids[k]+1]-x->adj_first[ids[k]];
    size_t *list = ARENA_ALLOC(arena, (tot ? tot : 1)*sizeof *list), at = 0;
    for (size_t k = 0; k < nn; k++) {   /* the CSR in chart order, each chart's relations in relation order (ala_union_eject's) */
        size_t c = ids[k]; x->first[c] = at;
        for (size_t j = x->adj_first[c]; j < x->adj_first[c+1]; j++) {
            size_t i = x->adj[j]; const AsmRelation *r = run->rels+i;
            if ((join[i] || i == rel) && x->in[r->a] && x->in[r->b]) list[at++] = i;
        }
        x->first[c+1] = at;
    }
    AsmWindingVerdict v; memset(&v, 0, sizeof v); size_t nf = 0;
    int bad = AsmWinding_union_fused_pos(w, run, arena, chart, nn, x->owner, ra, rb, x->first, list, x->pos, &v, fp, cap, &nf);
    if (!bad && v.double_surface && ASM_WINDING_EJECT_DUPLICATES) {   /* the duplicated surfaces too: the full judgement lists them */
        AsmWindingVerdict v2; memset(&v2, 0, sizeof v2); size_t n2 = 0;
        bad = AsmWinding_union_fused(w, run, arena, chart, nn, x->owner, ra, rb, x->first, list, &v2, fp, cap, 1, &n2);
        if (!bad) { v = v2; nf = n2; }
    }
    for (size_t k = 0; k < nn; k++) { x->owner[chart[k]] = SIZE_MAX; x->in[chart[k]] = 0; }
    if (!bad) {
        *n = nf; *total = v.fused+(ASM_WINDING_EJECT_DUPLICATES ? v.double_surface : 0);
        if (!*total) gs->certified_folds++; else if (v.fused) gs->certified_fused++;
    }
    Arena_restore(arena, mark);
    return bad ? -1 : 0;
}

/* (EJECT 4) detach charts out[0..n) from their groups: each of their joined candidate relations (iscand) is undone, its
 * index appended to saved[] and its verdict to saved_stat[] (rstat[] then says 3, stacked), and every group they were
 * in is rebuilt from its other members' remaining joins -- it stays whole as its connected components.  mark[] (charts;
 * 0 on entry and on return) is scratch.  Returns how many relations were undone. */
static size_t ala_detach(Arena_T arena, AlaUnion *u, const AsmRun *run, const AlaCert *x, uint8_t *join, const uint8_t *iscand,
                         uint8_t *rstat, const size_t *out, size_t n, uint8_t *mark, size_t *saved, uint8_t *saved_stat)
{
    Arena_Mark m0 = Arena_save(arena);
    size_t *roots = ARENA_ALLOC(arena, (n ? n : 1)*sizeof *roots), nroots = 0, total = 0;
    for (size_t k = 0; k < n; k++) {
        size_t r = ala_find(u, out[k], NULL); int seen = 0;
        for (size_t j = 0; j < nroots; j++) seen |= roots[j] == r;
        if (!seen) { roots[nroots++] = r; total += u->size[r]; }
    }
    size_t *mem = ARENA_ALLOC(arena, (total ? total : 1)*sizeof *mem), nm = 0;
    for (size_t j = 0; j < nroots; j++) for (size_t m = roots[j]; m != SIZE_MAX; m = u->next[m]) mem[nm++] = m;
    size_t ns = 0;
    for (size_t k = 0; k < n; k++) {
        size_t c = out[k]; mark[c] = 1;
        for (size_t j = x->adj_first[c]; j < x->adj_first[c+1]; j++) {
            size_t i = x->adj[j];
            if (!iscand[i] || !join[i]) continue;
            join[i] = 0; saved[ns] = i; saved_stat[ns] = rstat[i]; rstat[i] = 3; ns++;
        }
    }
    for (size_t q = 0; q < nm; q++) {
        size_t m = mem[q];
        u->parent[m] = m; u->size[m] = 1; u->next[m] = SIZE_MAX; u->tail[m] = m; u->parity[m] = 0;
        if (x->side) x->side[m].tail_plus_one = x->side[m].ready = 0;
        if (x->owner_tail) x->owner_tail[m] = 0;
    }
    for (size_t q = 0; q < nm; q++) {
        size_t c = mem[q]; if (mark[c]) continue;
        if (x->side) {
            /* Each surviving edge is in both adjacency lists. The first
             * endpoint in the pre-detach order is the only one that
             * could link two groups. Preserve a/b order for size ties. */
            const AlaSide *s = x->side;
            for (size_t j = s[c].first; j < s[c].last; ++j) {
                const AlaHop *h = x->hop+j;
                size_t i = h->rel, o = h->other;
                if (!join[i] || !iscand[i] || s[o].rank < s[c].rank) continue;
                ala_link(u, h->reverse ? o : c, h->reverse ? c : o, h->parity);
            }
            continue;
        }
        for (size_t j = x->adj_first[c]; j < x->adj_first[c+1]; j++) {
            size_t i = x->adj[j]; if (!iscand[i] || !join[i]) continue;
            const AsmRelation *r = run->rels+i;
            ala_link(u, (size_t)r->a, (size_t)r->b, (r->flags & ASM_REL_PARITY) ? 1 : 0);
        }
    }
    for (size_t k = 0; k < n; k++) mark[out[k]] = 0;
    Arena_restore(arena, m0);
    return ns;
}

/* (EJECT 4) undo ala_detach: its relations joined again with their verdicts (the groups as they were) */
static void ala_rejoin(AlaUnion *u, const AsmRun *run, uint8_t *join, uint8_t *rstat, const size_t *saved, const uint8_t *saved_stat,
                       size_t n)
{
    for (size_t k = 0; k < n; k++) {
        const AsmRelation *r = run->rels+saved[k];
        join[saved[k]] = 1; rstat[saved[k]] = saved_stat[k];
        ala_link(u, (size_t)r->a, (size_t)r->b, (r->flags & ASM_REL_PARITY) ? 1 : 0);
    }
}

/* (EJECT 4) the bound on the area one union may lose: ASM_LAYER_EJECT_HIER_FRACTION, or the experiment's
 * VESUVIUS_LAYER_EJECT_FRACTION (a number in [0, 1]) */
static double ala_hier_fraction(const char *env)
{
    if (env && *env) {
        char *end = NULL; double f = strtod(env, &end);
        if (end && end != env && !*end && f >= 0 && f <= 1) return f;
    }
    return ASM_LAYER_EJECT_HIER_FRACTION;
}

#include "asm_layer_side_cache.inc"

/* (EJECT 4) one stacked union of candidate rel by the hierarchy's rule.  1 = joined (the cover detached, the union made),
 * 0 = refused (u, join and rstat as on entry). */
static int ala_hier_union(Arena_T arena, const AsmRun *run, const AsmWinding *w, AlaUnion *u, uint8_t *join, const AlaStack *st,
                          const AlaStack *sx, size_t rel, AlaCert *x, const double *carea, const uint8_t *none, uint8_t *mark,
                          const uint8_t *iscand, uint8_t *rstat, double frac, AlaGroupStats *gs)
{
    const AsmRelation *r = run->rels+rel;
    size_t a = (size_t)r->a, b = (size_t)r->b;
    uint8_t q = (r->flags & ASM_REL_PARITY) ? 1 : 0;
    size_t ra = ala_find(u, a, NULL), rb = ala_find(u, b, NULL);
    Arena_Mark mark0 = Arena_save(arena);
    int32_t *fp = ARENA_ALLOC(arena, 2*ASM_WINDING_FUSED_CAP*sizeof *fp);
    size_t nf = 0, total = 0, ncover = 0;
    int joined = 0;
    if (ala_initial_conflicts(arena, run, w, u, join, st, ra, rb, rel, x, fp, &nf, &total, gs)) { gs->hier_refused++; goto out; }
    if (!total) {
        if (x->side) x->side[u->size[ra] <= u->size[rb] ? ra : rb].ready = 0;
        ala_link(u, a, b, q); join[rel] = 1; joined = 1; goto out;
    }   /* folds, turns, cycles or unreached pairs only */
    if (total > nf) { gs->hier_refused++; goto out; }   /* more conflict than one judgement lists: a wall, not a stray chart */
    size_t *cover = ARENA_ALLOC(arena, 2*nf*sizeof *cover);
    ala_side_cover(x, carea, fp, nf, none, cover, &ncover);
    for (size_t k = 0; k < ncover; k++) if (cover[k] == a || cover[k] == b) { gs->hier_refused++; goto out; }
    double side_a = ala_group_area(u, ra, carea), side_b = ala_group_area(u, rb, carea);
    size_t cap_saved = 0;
    for (size_t k = 0; k < ncover; k++) cap_saved += x->adj_first[cover[k]+1]-x->adj_first[cover[k]];
    size_t *saved = ARENA_ALLOC(arena, (cap_saved ? cap_saved : 1)*sizeof *saved);
    uint8_t *saved_stat = ARENA_ALLOC(arena, cap_saved ? cap_saved : 1);
    size_t ns = ala_detach(arena, u, run, x, join, iscand, rstat, cover, ncover, mark, saved, saved_stat);
    size_t ra2 = ala_find(u, a, NULL), rb2 = ala_find(u, b, NULL);
    double lost = side_a+side_b-ala_group_area(u, ra2, carea)-ala_group_area(u, rb2, carea);
    int ok = ra2 != rb2 && lost <= frac*fmin(side_a, side_b)+1e-9*fmax(1.0, fmax(side_a, side_b));
    if (ok) {
        size_t small = u->size[ra2] <= u->size[rb2] ? ra2 : rb2, big = small == ra2 ? rb2 : ra2;
        if (ala_stacked(u, sx, small, big)) ok = 0;
        else if (ala_stacked(u, st, small, big)) {
            size_t n2 = 0, t2 = 0;
            ok = !ala_initial_conflicts(arena, run, w, u, join, st, ra2, rb2, rel, x, fp, &n2, &t2, gs) && !t2;
            if (x->side) x->side[ra2].ready = x->side[rb2].ready = 0;
        }
    }
    if (!ok) { ala_rejoin(u, run, join, rstat, saved, saved_stat, ns); gs->hier_rollbacks++; goto out; }
    if (x->side) x->side[u->size[ra2] <= u->size[rb2] ? ra2 : rb2].ready = 0;
    ala_link(u, a, b, q); join[rel] = 1; joined = 1;
    gs->hier_unions++; gs->hier_ejected += ncover; gs->hier_area += lost;
out:
    Arena_restore(arena, mark0);
    return joined;
}

#include "asm_layer_group_parallel.inc"

/* Greedy grouping over the charts of mask[], from the candidate relations
 * (allowed[] narrows them when not NULL).  join[rel] is written for every
 * candidate: 1 inside a group (tree or consistent cycle), else 0; mirror[c]
 * is the chart's parity relative to its root root_of[c]. */
static void ala_group_mode(Arena_T arena, const AsmRun *run, const uint8_t *mask, const uint8_t *allowed,
                      const int64_t *extra, size_t n_extra, uint8_t *join, uint8_t *mirror,
                      size_t *root_of, AlaGroupStats *gs, uint8_t *decision, const AsmWinding *w, uint8_t *eject, int eject_mode,
                      int workers, const char *cache_mode)
{
    size_t nc = run->n_charts, nr = run->n_rels;
    memset(gs, 0, sizeof *gs);
    AlaUnion u;
    u.parent = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *u.parent); u.size = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *u.size);
    u.next = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *u.next); u.tail = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *u.tail);
    u.parity = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    for (size_t c = 0; c < nc; c++) { u.parent[c] = c; u.size[c] = 1; u.next[c] = SIZE_MAX; u.tail[c] = c; }
    /* the layer probes' stacked pairs (the certificate may let a fold through) and the overlap cannot-links (absolute) */
    AlaStack st, sx; ala_stack_build(arena, run, mask, NULL, 0, &st, 1); ala_stack_build(arena, run, mask, extra, n_extra, &sx, 0);
    gs->stacked_pairs = st.pairs+sx.pairs;
    AlaCand *cand = ARENA_ALLOC(arena, (nr ? nr : 1)*sizeof *cand); size_t n = 0;
    for (size_t i = 0; i < nr; i++) {
        if (allowed && !allowed[i]) continue;
        const AsmRelation *r = run->rels+i;
        if (eject && r->a >= 0 && r->b >= 0 && (size_t)r->a < nc && (size_t)r->b < nc && (eject[r->a] || eject[r->b])) {
            join[i] = 0; if (decision) decision[i] = 0; continue;   /* (EJECT) an ejected chart joins nothing */
        }
        int cls = ala_class(run, r, mask); if (cls < 0) continue;
        join[i] = 0;
        cand[n++] = (AlaCand){i, cls, (double)r->corr_count/(1.0+(isfinite(r->rms) ? r->rms : 1e9))};
        gs->candidates[cls]++;
    }
    ala_sort_candidates(run, cand, n);   /* (2026-12-24) ala_cand_order, unless VESUVIUS_LAYER_ORDER */
    Arena_Mark cert_mark = Arena_save(arena); AlaCert cert; memset(&cert, 0, sizeof cert);
    if ((w && ASM_LAYER_STACK_CERTIFICATE) || eject_mode == 4) ala_cert_build(arena, run, &cert);   /* (EJECT 4) its adj[] lists */
    double *carea = NULL;   /* (EJECT 1, 2, 4) every chart's area, for the cover and the sides */
    if (((eject_mode == 1 || eject_mode == 2) && w && ASM_LAYER_STACK_CERTIFICATE) || eject_mode == 4) {
        carea = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *carea);
        for (size_t c = 0; c < nc; c++) carea[c] = isfinite(run->charts[c].area3d) && run->charts[c].area3d > 0 ? run->charts[c].area3d : 0;
    }
    if (eject_mode == 4) {   /* (EJECT 4) the hierarchy's ejection, detached charts free to join elsewhere: its own loop */
        uint8_t *iscand = ARENA_CALLOC(arena, nr ? nr : 1, 1), *rstat = ARENA_CALLOC(arena, nr ? nr : 1, 1);
        uint8_t *hmark = ARENA_CALLOC(arena, nc ? nc : 1, 1), *none = ARENA_CALLOC(arena, nc ? nc : 1, 1);
        for (size_t k = 0; k < n; k++) iscand[cand[k].rel] = 1;
        double frac = ala_hier_fraction(getenv("VESUVIUS_LAYER_EJECT_FRACTION"));
        AlaGroupState state = {run, w, &u, &st, &sx, &cert, carea, none, iscand, join, rstat, hmark, frac};

        int pristine = 1;
        for (size_t i = 0; i < nr && pristine; i++) pristine = !join[i];
        if (ASM_LAYER_STACK_CERTIFICATE && w && w->n_charts == nc && w->n_rels == nr &&
            w->n_pairs && w->pair_first && w->pair_list && pristine && nc <= UINT32_MAX &&
            nr <= UINT32_MAX && cert.adj_first[nc] <= UINT32_MAX &&
            (!cache_mode || strcmp(cache_mode,"0"))) {
            ala_side_prepare(arena,run,w,&cert);
            cert.check_side = cache_mode && !strcmp(cache_mode,"check");
        }
        if (!cert.side && allowed && workers > 1 && nc && nc <= UINT32_MAX &&
            n > (size_t)ALA_GROUP_BATCH) {
            /* The member list of a root grows by appending. A split or
               rollback invalidates every entry of each affected list. */
            cert.owner_tail = ARENA_CALLOC(arena,nc,sizeof *cert.owner_tail);
        }
        ala_hier_passes(arena, &state, cand, n, workers, gs);
        for (size_t k = 0; k < n; k++) {   /* the verdicts the passes ended on */
            size_t i = cand[k].rel;
            if (join[i]) { gs->joined[cand[k].cls]++; if (rstat[i] == 2) gs->cycles++; }
            else if (rstat[i] == 4) gs->refused_parity++;
            else gs->refused_stack++;
            if (decision) decision[i] = join[i] ? rstat[i] : rstat[i] == 4 ? 4 : 3;
        }
        Arena_restore(arena, cert_mark);
        for (size_t c = 0; c < nc; c++) if (mask[c]) { uint8_t p; root_of[c] = ala_find(&u, c, &p); mirror[c] = p; }
        return;
    }
    for (size_t k = 0; k < n; k++) {
        const AsmRelation *r = run->rels+cand[k].rel;
        uint8_t pa, pb, q = (r->flags & ASM_REL_PARITY) ? 1 : 0;
        size_t ra = ala_find(&u, (size_t)r->a, &pa), rb = ala_find(&u, (size_t)r->b, &pb);
        if (ra == rb) {
            if ((uint8_t)(pa ^ pb) != q) { gs->refused_parity++; if (decision) decision[cand[k].rel] = 4; continue; }
            join[cand[k].rel] = 1; gs->cycles++; gs->joined[cand[k].cls]++; if (decision) decision[cand[k].rel] = 2; continue;
        }
        size_t small = u.size[ra] <= u.size[rb] ? ra : rb, big = small == ra ? rb : ra;
        if (cand[k].cls > 0 && (ala_stacked(&u, &sx, small, big) ||
            (eject_mode != 3 && ala_stacked(&u, &st, small, big) && !(w && ASM_LAYER_STACK_CERTIFICATE &&
              (carea ? ala_union_eject(arena, run, w, &u, join, ra, rb, cand[k].rel, gs, &cert, carea, eject, eject_mode)
                     : ala_union_certified(arena, run, w, &u, join, ra, rb, cand[k].rel, gs, &cert)))))) {
            gs->refused_stack++; if (decision) decision[cand[k].rel] = 3; continue;
        }
        /* attach small under big: parity(small) chosen so mirror_a ^ mirror_b == q */
        u.parent[small] = big; u.parity[small] = (uint8_t)(pa ^ pb ^ q);
        u.size[big] += u.size[small]; u.next[u.tail[big]] = small; u.tail[big] = u.tail[small];
        join[cand[k].rel] = 1; gs->joined[cand[k].cls]++; if (decision) decision[cand[k].rel] = 1;
    }
    Arena_restore(arena, cert_mark);
    for (size_t c = 0; c < nc; c++) if (mask[c]) { uint8_t p; root_of[c] = ala_find(&u, c, &p); mirror[c] = p; }
}

static void ala_group(Arena_T arena, const AsmRun *run, const uint8_t *mask, const uint8_t *allowed,
                      const int64_t *extra, size_t n_extra, uint8_t *join, uint8_t *mirror,
                      size_t *root_of, AlaGroupStats *gs, uint8_t *decision, const AsmWinding *w, uint8_t *eject, int eject_mode,
                      int workers)
{
    ala_group_mode(arena,run,mask,allowed,extra,n_extra,join,mirror,root_of,gs,decision,w,eject,eject_mode,
                   workers,getenv("VESUVIUS_LAYER_SIDE_CACHE"));
}

/* ---- the joint solve -------------------------------------------------------- */

typedef struct AlaRow { int32_t v[4]; double c[4]; double w; } AlaRow;   /* one directional witness row */

typedef struct AlaSystem {
    size_t nv, nf, rows;
    const int32_t *faces; const AsmMetricFace *metric;
    AlaRow *row;
    int *colptr, *rowind; double *values, *b, *x;
    size_t *pair_u, *pair_v; uint64_t *key; size_t n_pairs;
    size_t *face_pair;   /* [nf*6]: (0,0),(1,1),(2,2),(0,1),(0,2),(1,2) */
    size_t *row_pair;    /* [rows*10]: (k,l) k<=l over the row's four vertices */
    double seam_weight;
    const double *weight;  /* [nf] multiplies each face's area in the energy (NULL = 1) */
    const double *pin_w, *pin_uv;   /* [nv], [2 nv]: a spring of weight pin_w toward pin_uv per vertex (NULL = none;
                                     * the grow-join's held nodes, asm_grow_join.inc) */
    const double *fib_dir, *fib_w;  /* (v11) [2 nf], [nf]: a face's fibre axis in its rest frame (unit) and its alignment
                                     * term's weight lambda c_f (NULL, or 0 on a face: no term; the SOLID pass) */
    const double *lev_w, *lev_to; double lev_up[2];   /* (2026-12-25, LEVEL) [nv], [nv]: a spring of weight lev_w toward the height lev_to along lev_up (NULL = none; asm_layer_level.inc) */
    int preserve_source_metric;   /* original source triangles, not a coarse grow proxy: enforce every face's band */
    double source_metric_barrier; /* steer toward the band interior before the hard face guard limits a step */
    const double *source_metric_bounds; /* solve-start singular values, set only by ala_slim */
    const int32_t *source_face_chart; /* source-order chart labels for the unchanged 90%-within-10% certificate */
    const uint8_t *barrier_outer; /* (2026-11-16, lqa4) [nf] or NULL: 1 = the face's barrier is the audit's 25% band even when
                                   * it starts inside the 10% band (a chart the certificate refuses, in a qualification solve:
                                   * ala_source_barrier_radius); the chart guard keeps the audit's 90%-within-10% rule */
    int (*source_qualified)(void *context); /* optional assembly stop certificate; never a grow proxy predicate */
    void *source_qualification_context;
    int no_progressive_embedding;  /* (2026-10-29) 1: never repair a longer step (the A/B control; selftests) */
    /* (2026-11-02, hybrid re-flatten; docs/hybrid-bottom-up-reflatten-2026-11-02.md) deterministic work accounting into
     * the bottom-up's allowance counter: every energy evaluation adds nf, every factorization with its solve 3 nv; the
     * solve ends as expired once *work_used reaches work_limit (NULL / 0 = off, the layer assembly's own path).
     * violation(context): the caller's seam violation after an accepted step, for the restoration's measured-pace rule
     * (ars_progress_record): after pace_min_steps accepted steps, the violation carried at the pace of the last
     * pace_window steps through the remaining iterations must fall under pace_vox, else the solve ends as hopeless. */
    double work_limit, *work_used;
    double (*violation)(void *context); void *violation_context;
    int pace_window, pace_min_steps; double pace_vox;





    int converged_blocks, extend_budget;
    int layer_group_solve;   /* 1 on the layer assembly's group solves: the env switches above apply to them only */
    /* (2026-11-04, the tolerance study) the settled test's other two parts, 0 = off: the accepted step's largest vertex
     * move (layout units) and the proxy's predicted full-step decrease relative to the energy above the isometric floor */
    double move_tol, predicted_tol;
    /* (2026-11-21, lqa27) the free solves' acceleration and convergence stop (ala_free_solve sets them; every other solve
     * keeps 0, the lqa26 rules): Anderson history length (0 = off) and the predicted-decrease plateau (0 = off) */
    int anderson_m; double plateau_tol;
    const int32_t *work_chart;
} AlaSystem;

#define ALA_HALF_PI 1.5707963267948966

static int ala_key_order(const void *x, const void *y)
{ uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y; return (a > b)-(a < b); }
static uint64_t ala_key(int32_t i, int32_t j)
{ uint32_t lo = (uint32_t)(i < j ? i : j), hi = (uint32_t)(i < j ? j : i); return (uint64_t)lo << 32 | hi; }
static size_t ala_pair(const AlaSystem *s, int32_t i, int32_t j)
{
    uint64_t k = ala_key(i, j); size_t lo = 0, hi = s->n_pairs;
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
    /* Each lower 2-by-2 block has four stored values except the
     * three-value diagonal. Undo that prefix sum for just this vertex. */
    if(s->layer_group_solve) {
        size_t v=(size_t)(k>>32);
        if(v>=s->nv)return SIZE_MAX;
        lo=((size_t)s->colptr[2*v]+v)/4;
        hi=((size_t)s->colptr[2*v+2]+v+1)/4;
        if(i==j) return lo<hi && s->key[lo]==k?lo:SIZE_MAX;
    }
#endif
    while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (s->key[mid] < k) lo = mid+1; else hi = mid; }
    return lo < s->n_pairs && s->key[lo] == k ? lo : SIZE_MAX;
}

/* The lower-triangle CCS over interleaved (u,v) unknowns, from every vertex
 * pair a face or a witness row couples, with each pair's value positions. */
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
/* Structural columns contain a diagonal pair followed by the higher
 * vertex numbers. Bucket in those columns to avoid sorting unrelated
 * edges together. The result remains the exact original uint64_t order. */
static void ala_key_push(int *at,uint64_t *key,int32_t a,int32_t b)
{
    int32_t lo=a<b?a:b;
    key[at[lo]++]=ala_key(a,b);
}
static size_t ala_row_keys(const AlaSystem *s,uint64_t *key,int *at)
{
    size_t nv=s->nv;
    for(size_t j=0;j<nv;++j) at[j]=1;
    for(size_t t=0;t<s->nf;++t) {
        const int32_t *f=s->faces+3*t;
        if((size_t)f[0]>=nv || (size_t)f[1]>=nv || (size_t)f[2]>=nv) return SIZE_MAX;
        ++at[f[0]<f[1]?f[0]:f[1]];
        ++at[f[0]<f[2]?f[0]:f[2]];
        ++at[f[1]<f[2]?f[1]:f[2]];
    }
    for(size_t r=0;r<s->rows;++r) {
        const int32_t *v=s->row[r].v;
        for(int a=0;a<4;++a) if((size_t)v[a]>=nv) return SIZE_MAX;
        for(int a=0;a<4;++a) for(int b=a+1;b<4;++b)
            if(v[a]!=v[b]) ++at[v[a]<v[b]?v[a]:v[b]];
    }
    int n=0;
    for(size_t j=0;j<nv;++j) {
        int count=at[j];
        key[n]=ala_key((int32_t)j,(int32_t)j);
        at[j]=n+1;
        n+=count;
    }
    for(size_t t=0;t<s->nf;++t) {
        const int32_t *f=s->faces+3*t;
        ala_key_push(at,key,f[0],f[1]);
        ala_key_push(at,key,f[0],f[2]);
        ala_key_push(at,key,f[1],f[2]);
    }
    for(size_t r=0;r<s->rows;++r) {
        const int32_t *v=s->row[r].v;
        for(int a=0;a<4;++a) for(int b=a+1;b<4;++b)
            if(v[a]!=v[b]) ala_key_push(at,key,v[a],v[b]);
    }
    int first=0;
    for(size_t j=0;j<nv;++j) {
        int end=at[j];
        if(end<=first || end>n)return SIZE_MAX;
        if(end-first>36) {
            qsort(key+first,(size_t)(end-first),sizeof *key,ala_key_order);
        } else {
            /* The first entry is the minimum diagonal. */
            for(int k=first+1;k<end;++k) {
                uint64_t x=key[k];
                int p=k;
                while(p>first && key[p-1]>x) {key[p]=key[p-1];--p;}
                key[p]=x;
            }
        }
        first=end;
    }
    return first==n?(size_t)n:SIZE_MAX;
}
#endif

static int ala_system_new(Arena_T arena, AlaSystem *s)
{
    size_t keys = s->nv+3*s->nf+6*s->rows;
    if (2*s->nv > (size_t)INT32_MAX/4) return -1;
    uint64_t *key = ARENA_ALLOC(arena, (keys ? keys : 1)*sizeof *key); size_t n = 0;
    int *columns=ARENA_ALLOC(arena,(2*s->nv+1)*sizeof *columns);
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
    if(s->layer_group_solve && keys<=(size_t)INT32_MAX) {
        n=ala_row_keys(s,key,columns);
        if(n==SIZE_MAX)return -1;
    } else
#endif
    {
        for (size_t v = 0; v < s->nv; v++) key[n++] = ala_key((int32_t)v, (int32_t)v);
        for (size_t t = 0; t < s->nf; t++) {
            const int32_t *f = s->faces+3*t;
            key[n++] = ala_key(f[0], f[1]); key[n++] = ala_key(f[0], f[2]); key[n++] = ala_key(f[1], f[2]);
        }
        for (size_t r = 0; r < s->rows; r++) {
            const int32_t *v = s->row[r].v;
            for (int a = 0; a < 4; a++) for (int b = a+1; b < 4; b++) if (v[a] != v[b]) key[n++] = ala_key(v[a], v[b]);
        }
        qsort(key, n, sizeof *key, ala_key_order);
    }
    size_t u = 0; for (size_t k = 0; k < n; k++) if (!u || key[k] != key[u-1]) key[u++] = key[k];
    s->key = key; s->n_pairs = u;
    size_t nnz = 0;
    for (size_t k = 0; k < u; k++) nnz += (key[k] >> 32) == (key[k] & 0xffffffffu) ? 3 : 4;
    if (nnz > (size_t)INT32_MAX) return -1;
    size_t nu = 2*s->nv;
    s->colptr = columns; s->rowind = ARENA_ALLOC(arena, nnz*sizeof *s->rowind);
    s->values = ARENA_ALLOC(arena, nnz*sizeof *s->values);
    s->pair_u = ARENA_ALLOC(arena, u*sizeof *s->pair_u); s->pair_v = ARENA_ALLOC(arena, u*sizeof *s->pair_v);
    s->b = ARENA_ALLOC(arena, nu*sizeof *s->b); s->x = ARENA_ALLOC(arena, nu*sizeof *s->x);
    size_t at = 0, k = 0;
    for (size_t j = 0; j < s->nv; j++) {
        size_t first = k, last = k;
        while (last < u && (key[last] >> 32) == j) last++;
        if (first == last || (key[first] & 0xffffffffu) != j) return -1;   /* the diagonal leads its group */
        s->colptr[2*j] = (int)at;
        for (size_t p = first; p < last; p++) {
            size_t i = (size_t)(key[p] & 0xffffffffu); s->pair_u[p] = at;
            s->rowind[at++] = (int)(2*i); s->rowind[at++] = (int)(2*i+1);
        }
        s->colptr[2*j+1] = (int)at;
        for (size_t p = first; p < last; p++) {
            size_t i = (size_t)(key[p] & 0xffffffffu);
            if (i == j) { s->pair_v[p] = at; s->rowind[at++] = (int)(2*j+1); }
            else { s->pair_v[p] = at; s->rowind[at++] = (int)(2*i); s->rowind[at++] = (int)(2*i+1); }
        }
        k = last;
    }
    s->colptr[nu] = (int)at; if (at != nnz || k != u) return -1;
    s->face_pair = ARENA_ALLOC(arena, (s->nf ? 6*s->nf : 1)*sizeof *s->face_pair);
    for (size_t t = 0; t < s->nf; t++) {
        const int32_t *f = s->faces+3*t; size_t *p = s->face_pair+6*t;
        p[0] = ala_pair(s, f[0], f[0]); p[1] = ala_pair(s, f[1], f[1]); p[2] = ala_pair(s, f[2], f[2]);
        p[3] = ala_pair(s, f[0], f[1]); p[4] = ala_pair(s, f[0], f[2]); p[5] = ala_pair(s, f[1], f[2]);
        for (int q = 0; q < 6; q++) if (p[q] == SIZE_MAX) return -1;
    }
    s->row_pair = ARENA_ALLOC(arena, (s->rows ? 10*s->rows : 1)*sizeof *s->row_pair);
    for (size_t r = 0; r < s->rows; r++) {
        const int32_t *v = s->row[r].v; int q = 0;
        for (int a = 0; a < 4; a++) for (int b = a; b < 4; b++) {
            size_t p = ala_pair(s, v[a], v[b]); if (p == SIZE_MAX) return -1;
            s->row_pair[10*r+(size_t)q++] = p;
        }
    }
    return 0;
}

/* H[(i,d),(j,e)] += m[d][e] for the vertex pair p = (i,j); the lower storage
 * keeps the block of the larger vertex's rows.  Symmetric m only, except on
 * the diagonal pair where m[1][0] is the stored off-diagonal. */
static void ala_add(AlaSystem *s, size_t p, int32_t i, int32_t j, const double m[2][2])
{
    if (i == j) {
        s->values[s->pair_u[p]] += m[0][0]; s->values[s->pair_u[p]+1] += m[1][0];
        s->values[s->pair_v[p]] += m[1][1]; return;
    }
    /* m is symmetric, so the block of (i,j) and of (j,i) store alike */
    s->values[s->pair_u[p]] += m[0][0]; s->values[s->pair_u[p]+1] += m[1][0];
    s->values[s->pair_v[p]] += m[0][1]; s->values[s->pair_v[p]+1] += m[1][1];
}

static void ala_gradients(const AsmMetricFace *r, double gx[3], double gy[3])
{
    gx[0] = -1/r->length; gx[1] = 1/r->length; gx[2] = 0;
    gy[0] = (r->along/r->length-1)/r->height; gy[1] = -r->along/(r->length*r->height); gy[2] = 1/r->height;
}

static void ala_jacobian_absolute_control(const double *uv, const int32_t *f, const double gx[3], const double gy[3], double j[4])
{
    j[0] = j[1] = j[2] = j[3] = 0;
    for (int k = 0; k < 3; k++) {
        double u = uv[2*(size_t)f[k]], v = uv[2*(size_t)f[k]+1];
        j[0] += gx[k]*u; j[1] += gy[k]*u; j[2] += gx[k]*v; j[3] += gy[k]*v;
    }
}

/* Translations must not be multiplied by large inverse altitudes and then
 * cancelled on a thin triangle. Use the same local edge differences as the
 * canonical source metric, with the solver's existing gradient coefficients. */
static void ala_jacobian_edges(const double *uv, const int32_t *f, const double gx[3], const double gy[3], double j[4])
{
    double ox=uv[2*(size_t)f[0]],oy=uv[2*(size_t)f[0]+1];
    j[0]=j[1]=j[2]=j[3]=0;
    for(int k=1;k<3;k++) {
        double u=uv[2*(size_t)f[k]]-ox,v=uv[2*(size_t)f[k]+1]-oy;
        j[0]+=gx[k]*u;j[1]+=gy[k]*u;j[2]+=gx[k]*v;j[3]+=gy[k]*v;
    }
}

static void ala_jacobian(const double *uv, const int32_t *f, const double gx[3], const double gy[3], double j[4])
{ ala_jacobian_edges(uv,f,gx,gy,j); }

/* A symmetric logarithmic barrier centred on the isometry. Its SLIM local
 * coefficient is B'(sigma)/(2*(sigma-1)), including its finite limit at 1.
 * The hard source guard remains authoritative; the barrier steers the solve
 * away from a face bound instead of freezing unrelated motion there. */
static double ala_source_barrier_radius(const AlaSystem *s, size_t t)
{
    double radius=ASM_LAYER_SOURCE_BARRIER_OUTER_RADIUS;
    if(s->source_metric_bounds) {
        double lo=s->source_metric_bounds[2*t],hi=s->source_metric_bounds[2*t+1];
        /* Preserve an initially qualified chart's good-area cohort smoothly.
         * Its few initially outside-10% faces still use the 25% barrier, and
         * the independent chart guard remains the final area certificate.
         * (2026-11-16, lqa4) Not in a chart the audit refuses, in a qualification solve (barrier_outer): there the inner
         * radius held every face inside the 10% band, so a face outside the 25% band could not hand its distortion to its
         * neighbours and the solve stood still (PHerc1545 10^3: three certified leaves with faces at sigma 0.61-1.43 kept
         * their singular values to 8 digits through every glue, polish and qualification solve).  The audit asks for every
         * face inside 25% and 90% of the chart's area inside 10%: the 25% barrier and the chart guard are exactly that. */
        if(AsmMetric_within10(lo,hi) && !(s->barrier_outer && s->barrier_outer[t]))radius=ASM_LAYER_SOURCE_BARRIER_INNER_RADIUS;
        radius=fmax(radius,fmax(fabs(lo-1),fabs(hi-1)));
    }
    return radius+ASM_LAYER_SOURCE_BARRIER_ROUNDOFF_MULTIPLIER*ASM_METRIC_ROUNDOFF;
}

static double ala_source_barrier(double radius, double sigma, double *coefficient)
{
    double d=sigma-1, slack=radius*radius-d*d;
    if(!(slack>0) || !isfinite(slack)) { *coefficient=INFINITY;return INFINITY; }
    *coefficient=1/slack;
    return -log1p(-d*d/(radius*radius));
}

/* (2026-12-25, LEVEL) */
static double ala_level_springs(const AlaSystem *s, const double *uv)
{
    double e = 0; for (size_t v = 0; v < s->nv; v++) { double r = s->lev_up[0]*uv[2*v]+s->lev_up[1]*uv[2*v+1]-s->lev_to[v]; e += s->lev_w[v]*r*r; }
    return e;
}
/* Symmetric Dirichlet + seam energy; +inf on a flipped or collapsed face. */
static double ala_energy(const AlaSystem *s, const double *uv)
{
    double e = 0;
    for (size_t t = 0; t < s->nf; t++) {
        double gx[3], gy[3], j[4]; ala_gradients(s->metric+t, gx, gy); ala_jacobian(uv, s->faces+3*t, gx, gy, j);
        double det = j[0]*j[3]-j[1]*j[2]; if (!(det > 0)) return INFINITY;
        double fro = j[0]*j[0]+j[1]*j[1]+j[2]*j[2]+j[3]*j[3];
        double A = s->metric[t].area*(s->weight ? s->weight[t] : 1);
        e += A*fro*(1+1/(det*det));
        if(s->preserve_source_metric && s->source_metric_barrier>0) {
            double hi=.5*(hypot(j[0]+j[3],j[2]-j[1])+hypot(j[0]-j[3],j[2]+j[1]));
            double lo=det/hi, coefficient, radius=ala_source_barrier_radius(s,t);
            e+=A*s->source_metric_barrier*(ala_source_barrier(radius,lo,&coefficient)+ala_source_barrier(radius,hi,&coefficient));
        }
        if (s->fib_w && s->fib_w[t] > 0) {      /* (v11) the fibre term A lambda c_f sin^2(2 phi), phi of J d in the layout */
            double c = s->fib_dir[2*t], sn = s->fib_dir[2*t+1], mx = j[0]*c+j[1]*sn, my = j[2]*c+j[3]*sn, q = mx*mx+my*my;
            if (q > 0) e += A*s->fib_w[t]*4*mx*mx*my*my/(q*q);
        }
    }
    for (size_t r = 0; r < s->rows; r++) {
        const AlaRow *w = s->row+r; double ru = 0, rv = 0;
        for (int k = 0; k < 4; k++) { ru += w->c[k]*uv[2*(size_t)w->v[k]]; rv += w->c[k]*uv[2*(size_t)w->v[k]+1]; }
        e += s->seam_weight*w->w*(ru*ru+rv*rv);
    }
    if (s->pin_w) for (size_t v = 0; v < s->nv; v++) if (s->pin_w[v] > 0) {
        double du = uv[2*v]-s->pin_uv[2*v], dv = uv[2*v+1]-s->pin_uv[2*v+1];
        e += s->pin_w[v]*(du*du+dv*dv);
    }
    if (s->lev_w) e += ala_level_springs(s, uv);
    return isfinite(e) ? e : INFINITY;
}

/* Use the same translated original-triangle Jacobian as AsmField_face. An
 * area-weighted energy decrease cannot certify a tiny face beside a large one.
 * Bounds are fixed for the entire solve: repeated accepted steps cannot spend
 * another face's area budget or progressively widen an already bad face. */
static int ala_source_metric(const AlaSystem *s, const double *uv, size_t t, double *lo, double *hi)
{
    const int32_t *v = s->faces+3*t; const AsmMetricFace *r = s->metric+t;
    double x = uv[2*(size_t)v[0]], y = uv[2*(size_t)v[0]+1];
    double a = (uv[2*(size_t)v[1]]-x)/r->length;
    double c = (uv[2*(size_t)v[1]+1]-y)/r->length;
    double b = (uv[2*(size_t)v[2]]-x-r->along*a)/r->height;
    double d = (uv[2*(size_t)v[2]+1]-y-r->along*c)/r->height;
    double det = a*d-b*c;
    *hi = .5*(hypot(a+d,c-b)+hypot(a-d,c+b));
    *lo = *hi > 0 ? fabs(det)/ *hi : 0;
    return UvGuard_positive(uv,v) && det > 0 && *lo > 0 && isfinite(*lo) && isfinite(*hi);
}

static int ala_source_preserved(const AlaSystem *s, const double *bounds, const double *uv)
{
    double area=0,before_good=0,after_good=0;int32_t chart=-1;
    for (size_t t = 0; t < s->nf; t++) {
        if(s->source_face_chart && s->source_face_chart[t]!=chart) {
            if(chart>=0 && after_good<fmin(ASM_CHART_WITHIN10_MIN_FRACTION*area,before_good)-32*DBL_EPSILON*area)return 0;
            if(s->source_face_chart[t]<0 || s->source_face_chart[t]<chart)return 0;
            chart=s->source_face_chart[t];area=before_good=after_good=0;
        }
        double lo,hi;
        if (!ala_source_metric(s,uv,t,&lo,&hi)) return 0;
        double before_lo=bounds[2*t], before_hi=bounds[2*t+1];
        if (AsmMetric_within25(before_lo,before_hi)) {
            if (!AsmMetric_within25(lo,hi)) return 0; /* roundoff is not a cumulative allowance */
        } else if (!AsmMetric_face_preserved(before_lo,before_hi,lo,hi)) return 0;
        if(s->source_face_chart) {
            double a=s->metric[t].area;area+=a;
            if(AsmMetric_within10(before_lo,before_hi))before_good+=a;
            if(AsmMetric_within10(lo,hi))after_good+=a;
        }
    }
    if(chart>=0 && after_good<fmin(ASM_CHART_WITHIN10_MIN_FRACTION*area,before_good)-32*DBL_EPSILON*area)return 0;
    return 1;
}

/* Largest step in [0, 1] along d that no face's determinant reaches zero on,
 * times 0.8 (the flip-avoiding line search of SLIM). */
static double ala_step_range(const AlaSystem *s, const double *uv, const double *d,size_t b0,size_t e0)
{
    double best = 1.25;
    for (size_t t=b0; t<e0; t++) {
        double gx[3], gy[3], j[4], dj[4]; ala_gradients(s->metric+t, gx, gy);
        ala_jacobian(uv, s->faces+3*t, gx, gy, j); ala_jacobian(d, s->faces+3*t, gx, gy, dj);
        double c = j[0]*j[3]-j[1]*j[2], a = dj[0]*dj[3]-dj[1]*dj[2];
        double b = j[0]*dj[3]+dj[0]*j[3]-j[1]*dj[2]-dj[1]*j[2], root = INFINITY;
        if (fabs(a) < 1e-300) { if (b < 0) root = -c/b; }
        else {
            double disc = b*b-4*a*c;
            if (disc >= 0) {
                double q = -.5*(b+(b >= 0 ? 1 : -1)*sqrt(disc)), r1 = q/a, r2 = q != 0 ? c/q : INFINITY;
                if (r1 > 0) root = fmin(root, r1);
                if (r2 > 0) root = fmin(root, r2);
            }
        }
        if (root < best) best = root;
    }
    return best;
}

static double ala_max_step(const AlaSystem *s, const double *uv, const double *d)
{ return fmin(1,.8*ala_step_range(s,uv,d,0,s->nf)); }

typedef struct AlaSlimStats {
    int iterations, converged; double energy_before, energy_after, seconds; size_t unknowns, nonzeros;
    double setup_s, assemble_s, first_factor_s, factor_s, solve_s, search_s, alpha_sum;   /* where an iteration's time goes */
    size_t source_metric_backtracks;
    size_t source_qualification_checks; int source_qualified_stop;
    int source_ordinary_tried, source_ordinary_accepted;
    int factor_released;          /* owned factor cleared on normal or exceptional exit */
    /* (2026-10-29) what limits a step: iterations whose flip bound is under a full step, the progressive-embedding
     * repairs that let a longer step stand, the band and energy rejections, and the proxy's predicted decrease relative
     * to the energy above the isometric floor (first and last iteration) */
    int flip_limited, pe_tries, pe_accepted, source_warm_start;
    size_t pe_patches, pe_collapses, pe_failed, pe_tlc, band_rejects, energy_rejects;
    double alpha_flip_sum, pe_seconds, predicted_first, predicted_last, isometric;
    /* (2026-11-02, hybrid re-flatten) ended by the work allowance / the pace rule; the caller's violation at the start
     * and after the last accepted step; energy evaluations and factorizations counted */
    int work_expired, pace_stopped; double violation_before, violation_after; size_t evaluations, factorizations;
    /* (2026-11-04) iterations past the budget; ended by the extension ceiling; ended converged with a refused
     * certificate; refused certificate checks on a converged energy */
    int extended, cap_stopped, converged_unqualified, certificate_blocks;
    /* (2026-11-04, the tolerance study) the last accepted step's largest vertex move, and whether the solve ended settled
     * (energy drop, vertex move and predicted decrease all under their tolerances) */
    double max_move_last; int settled;
    /* (2026-11-21, lqa27) Anderson steps tried and taken, history resets, and an end by the predicted-decrease plateau */
    int aa_tried, aa_taken, aa_resets, plateau_stopped;
} AlaSlimStats;

/* A private resume directory belongs to a single assembly invocation at
 * a time. The driver pins the executable, ABI, policies, inventory, ledgers
 * and source manifests in VES_LAYER_RESUME_SCOPE. The native key also binds
 * the actual charts, placement, active incidence and solve controls.
 *
 * A reader authenticates a complete record before exposing its first byte.
 * Replacing the last good record takes one rename in its own directory.
 * All floating point payloads keep their original double representation.
 * This is a local, build-specific format, never an exchange format. */
#include <errno.h>
#include <sys/stat.h>
#include <fcntl.h>
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif
#define ARC_PATH 1400
typedef struct ArcBatch {
    char base[1024],scope[65],stage[48];
    size_t index,total,done,restored,committed,miss;
    double begun,last;
    int enabled,fault;
    int indexed;
    size_t fields,relations,poses,visits,baseline;
    size_t min_step;
} ArcBatch;
typedef struct ArcJob {
    char key[65],stem[ARC_PATH];
    size_t rank,calls;
    const size_t *qualification;
    size_t charts;
    int report_phases;
    size_t fields,relations,poses,visits,baseline;
    double began,last;
} ArcJob;
typedef struct ArcWrite {
    char tmp[ARC_PATH],path[ARC_PATH];
    FILE *file;
    VesSha256 h;
    int bad;
} ArcWrite;
typedef struct ArcBytes {
    unsigned char *allocation;
    const unsigned char *at;
    size_t n;
} ArcBytes;
static ArcBatch arc_batch;
static VES_THREAD_LOCAL ArcJob *arc_active;
static int arc_setup(void)
{
    memset(&arc_batch,0,sizeof arc_batch);
    const char *choice=getenv("VES_LAYER_GROUP_INDEX");
    arc_batch.indexed=!(choice && !strcmp(choice,"0")) && !getenv("VESUVIUS_LAYER_DUMP_CHART") &&
                      !getenv("VESUVIUS_LAYER_DUMP_UNMEASURED") && !getenv("VES_ASSEMBLY_SLIM_TRACE");
    const char *base=getenv("VES_LAYER_RESUME_DIR"),*scope=getenv("VES_LAYER_RESUME_SCOPE");
    if(!base && !scope)return 0;
    if(!base || !*base || strlen(base)>=sizeof arc_batch.base || !scope || strlen(scope)!=64 ||
       strspn(scope,"0123456789abcdef")!=64)return -1;
    strcpy(arc_batch.base,base);
    strcpy(arc_batch.scope,scope);
    arc_batch.min_step=500000;
    const char *limit=getenv("VES_LAYER_SAVE_FROM_VERTICES");
    if(limit && *limit){
        char *end=NULL;
        unsigned long n=strtoul(limit,&end,10);
        if(*end || !n || n>500000)return -1;
        arc_batch.min_step=n;
    }
    if(ves_mkdir(base)!=0 && errno!=EEXIST)return -1;
    for(unsigned i=0;i<256;++i){
        char part[ARC_PATH];
        int n=snprintf(part,sizeof part,"%s/%02x",base,i);
        if(n<0 || n>=ARC_PATH || (ves_mkdir(part)!=0 && errno!=EEXIST))return -1;
    }
    arc_batch.enabled=1;
    fprintf(stderr,"[layer recovery] scope=%s step_vertices=%zu\n",scope,arc_batch.min_step);
    return 0;
}
static void arc_fault(const char *what,const char *where)
{
#pragma omp critical(arc_tally)
    {
        if(!arc_batch.fault)fprintf(stderr,"[layer recovery FAILED] %s %s\n",what,where);
        arc_batch.fault=1;
    }
}
static void arc_begin(const char *name,size_t count)
{
    ArcBatch *s=&arc_batch;
    s->index++;s->total=count;
    s->done=s->committed=s->restored=s->miss=0;
    s->fields=s->relations=s->poses=s->visits=s->baseline=0;
    s->last=s->begun=ves_clock_sec();
    snprintf(s->stage,sizeof s->stage,"%s",name);
    fprintf(stderr,"[layer batch] index=%zu stage=%s count=%zu resume=%d\n",s->index,name,count,s->enabled);
}
static void arc_tally(int kind,const ArcJob *job)
{
    ArcBatch *s=&arc_batch;
#pragma omp critical(arc_tally)
    {
        s->done++;
        if(kind==1)s->restored++;
        if(kind==2)s->committed++;
        if(kind==3)s->miss++;
        s->fields+=job->fields;s->relations+=job->relations;
        s->poses+=job->poses;s->visits+=job->visits;s->baseline+=job->baseline;
        if(s->total==s->done)fprintf(stderr,"[layer visits] batch=%zu fields=%zu relations=%zu pose_calls=%zu seam_visits=%zu full_scans=%zu\n",
               s->index,s->fields,s->relations,s->poses,s->visits,s->baseline);
        double now=ves_clock_sec();
        if(s->total==s->done || now-s->last>=30){
            fprintf(stderr,"[layer batch] index=%zu stage=%s done=%zu/%zu loaded=%zu saved=%zu uncached=%zu elapsed=%.3f\n",
                    s->index,s->stage,s->done,s->total,s->restored,s->committed,s->miss,now-s->begun);
            fflush(stderr);s->last=now;
        }
    }
}
static void arc_mark_at(const char *part,int step,int limit)
{
    ArcJob *a=arc_active;
    if(!a)return;
    double now=ves_clock_sec();
    if(step<=0 && now-a->last<15)return;
    fprintf(stderr,"[layer phase] batch=%zu rank=%zu call=%zu step=%d/%d part=%s elapsed=%.3f\n",
        arc_batch.index,a->rank,a->calls,step,limit,part,now-a->began);
    fflush(stderr);
    a->last=now;
}

static void arc_medium_tick(size_t nv,int step,int limit)
{
    ArcJob *a=arc_active;
    if(!a || !arc_batch.enabled || nv>=500000 || !nv || step<=0)return;
    double now=ves_clock_sec();
    if(now-a->last<30.)return;
    fprintf(stderr,"[layer phase] batch=%zu rank=%zu vertices=%zu call=%zu step=%d/%d part=iterations elapsed=%.3f\n",
            arc_batch.index,a->rank,nv,a->calls,step,limit,now-a->began);
    fflush(stderr);
    a->report_phases=1;
    a->last=now;
}
static int arc_sync(FILE *f)
{
    if(fflush(f))return -1;
#ifdef _WIN32
    return _commit(_fileno(f));
#else
    return fsync(fileno(f));
#endif
}
static int arc_publish(const char *src,const char *dst)
{
#ifdef _WIN32
    return MoveFileExA(src,dst,MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)?0:-1;
#else
    if(rename(src,dst))return -1;
    char parent[ARC_PATH];strcpy(parent,dst);
    char *sep=strrchr(parent,'/');
    if(!sep)return -1;
    *sep=0;
    int dir=open(parent,O_RDONLY|O_DIRECTORY);
    if(dir<0)return -1;
    int bad=fsync(dir);close(dir);return bad;
#endif
}
static int arc_start(ArcWrite *w,const char *path,const char *key)
{
    memset(w,0,sizeof *w);
    if(strlen(path)>=sizeof w->path)return -1;
    strcpy(w->path,path);
    for(unsigned variant=0;variant<256;++variant){
        int n=snprintf(w->tmp,sizeof w->tmp,"%s.%ld.%u.part",path,(long)ves_getpid(),variant);
        if(n<=0 || n>=ARC_PATH)return -1;
        w->file=fopen(w->tmp,"wbx");
        if(w->file || errno!=EEXIST)break;
    }
    if(!w->file)return -1;
    VesSha256_init(&w->h);
    VesSha256_update(&w->h,key,64);
    return 0;
}
static void arc_put(ArcWrite *w,const void *data,size_t n)
{
    if(!n || w->bad)return;
    if(!data || fwrite(data,1,n,w->file)!=n){w->bad=1;return;}
    VesSha256_update(&w->h,data,n);
}
static int arc_finish(ArcWrite *w)
{
    char end[65];VesSha256_hex(&w->h,end);
    int bad=w->bad || fwrite(end,1,64,w->file)!=64 || arc_sync(w->file);
    if(fclose(w->file))bad=1;
    if(bad || arc_publish(w->tmp,w->path)){ves_unlink(w->tmp);return -1;}
    return 0;
}
static int arc_read(const char *path,const char *key,ArcBytes *b)
{
    memset(b,0,sizeof *b);
    FILE *f=fopen(path,"rb");
    if(!f){
        if(errno!=ENOENT)arc_fault("open",path);
        return 0;
    }
#ifdef _WIN32
    __int64 length=_fseeki64(f,0,SEEK_END)?-1:_ftelli64(f);
#else
    int64_t length=fseeko(f,0,SEEK_END)?-1:ftello(f);
#endif
    if(length>64 && (uint64_t)length<=((uint64_t)8<<30) && (uint64_t)length<=SIZE_MAX){
        rewind(f);
        size_t n=(size_t)length;
        b->allocation=malloc(n);
        if(b->allocation && fread(b->allocation,1,n,f)==n && fgetc(f)==EOF && !ferror(f)){
            VesSha256 h;char expected[65];
            VesSha256_init(&h);VesSha256_update(&h,key,64);VesSha256_update(&h,b->allocation,n-64);
            VesSha256_hex(&h,expected);
            if(!memcmp(b->allocation+n-64,expected,64)){
                b->at=b->allocation;b->n=n-64;
                fclose(f);return 1;
            }
        }
    }
    free(b->allocation);b->allocation=NULL;
    fclose(f);
    fprintf(stderr,"[layer recovery] rejected incomplete or changed record %s\n",path);
    return 0;
}
static int arc_take(ArcBytes *b,void *dst,size_t n)
{
    if(n>b->n)return -1;
    if(n)memcpy(dst,b->at,n);
    b->at+=n;b->n-=n;
    return 0;
}

/* Terminate a save only after all tests for a step (including block
 * qualification, convergence and any budget extension) have run. A restart
 * rebuilds numeric factors using the current system. No factor pointers,
 * triangular workspaces, callback addresses or solver stacks are persisted. */
typedef struct ArcIteration {
    AlaSlimStats stats;
    double energy;
    size_t aa_n,aa_head;
    int aa_rejects,plateau,limit,check,complete;
} ArcIteration;
typedef struct ArcSolve {
    char path[ARC_PATH],key[65];
    size_t nu,m;
    double *uv,*df,*dg,*f,*g;
    int on,qualified,timed,retained;
    double last;
} ArcSolve;
/* The caller has verified a sorted, disjoint chart partition. Only the
 * qualifications between the polish and the free solves use these keys.
 * A partial iteration always belongs to one original group. Sharing only
 * a successful finish means a failed solve cannot advance another job. */
static int arc_qualification(const ArcJob *a,const AlaSystem *s,size_t m,int shared)
{
    if(!a->qualification || a->charts<2 || a->calls!=1 || !arc_batch.indexed ||
       strcmp(arc_batch.stage,"qualification") || shared || m || s->anderson_m ||
       !s->layer_group_solve || !s->preserve_source_metric || s->no_progressive_embedding ||
       !s->faces || !s->metric || !s->source_metric_bounds || !s->weight ||
       !s->source_face_chart || s->work_chart!=s->source_face_chart ||
       (s->rows && !s->row) || s->pin_w || s->pin_uv || s->lev_w || s->fib_dir || s->fib_w ||
       s->source_qualified || s->source_qualification_context ||
       s->violation || s->violation_context || s->work_used || s->work_limit ||
       s->pace_window || s->pace_min_steps || s->pace_vox || s->plateau_tol)return 0;
    if(s->nv<16384 || sizeof(AlaRow)!=4*sizeof(int32_t)+5*sizeof(double) ||
       sizeof(AsmMetricFace)!=4*sizeof(double))return 0;
    return !getenv("VES_LAYER_PANEL_VERIFY") && !getenv("VES_ASSEMBLY_SLIM_TRACE") &&
           !getenv("VESUVIUS_LAYER_PE") && !getenv("VESUVIUS_LAYER_PE_ORDER") &&
           !getenv("VES_ASSEMBLY_SLIM_CONVERGED_STOP") && !getenv("VES_ASSEMBLY_SLIM_EXTEND") &&
           !getenv("VES_ASSEMBLY_SLIM_MOVE_TOL") && !getenv("VES_ASSEMBLY_SLIM_PREDICTED_TOL");
}

static int arc_free_stage(void)
{
    return !strcmp(arc_batch.stage,"free") || !strcmp(arc_batch.stage,"reseed") ||
           !strcmp(arc_batch.stage,"refine") || !strcmp(arc_batch.stage,"last-cut") ||
           !strcmp(arc_batch.stage,"rejoin");
}

static int arc_reweighted(const ArcJob *a,const AlaSystem *s,size_t m,int shared)
{
    if(!a->qualification || a->charts<2 || !a->calls || !arc_batch.indexed ||
       !arc_free_stage() || !shared || m!=ASM_LAYER_FREE_ANDERSON || !m ||
       s->anderson_m!=(int)m || s->plateau_tol!=ASM_LAYER_FREE_PLATEAU_TOL ||
       !s->layer_group_solve || s->preserve_source_metric || s->no_progressive_embedding ||
       !s->faces || !s->metric || !s->weight || s->barrier_outer || s->source_metric_bounds ||
       s->source_metric_barrier!=0 || !s->source_face_chart || s->work_chart!=s->source_face_chart ||
       !s->rows || !s->row || s->pin_w || s->pin_uv || s->lev_w || s->fib_dir || s->fib_w ||
       s->source_qualified || s->source_qualification_context || s->violation ||
       s->violation_context || s->work_used || s->work_limit || s->pace_window ||
       s->pace_min_steps || s->pace_vox || arc_batch.min_step!=500000 || s->nv<131072 ||
       sizeof(AlaRow)!=4*sizeof(int32_t)+5*sizeof(double) ||
       sizeof(AsmMetricFace)!=4*sizeof(double))return 0;
    return !getenv("VES_LAYER_PANEL_VERIFY") && !getenv("VES_ASSEMBLY_SLIM_TRACE") &&
           !getenv("VESUVIUS_LAYER_PE") && !getenv("VESUVIUS_LAYER_PE_ORDER") &&
           !getenv("VES_ASSEMBLY_SLIM_CONVERGED_STOP") && !getenv("VES_ASSEMBLY_SLIM_EXTEND") &&
           !getenv("VES_ASSEMBLY_SLIM_MOVE_TOL") && !getenv("VES_ASSEMBLY_SLIM_PREDICTED_TOL") &&
           !getenv("VES_ASSEMBLY_FREE_ANDERSON") && !getenv("VES_ASSEMBLY_FREE_PLATEAU_TOL") &&
           !getenv("VESUVIUS_LAYER_REFINE_TRACE");
}
static void arc_qualification_key(VesSha256 *h,const ArcJob *a,const AlaSystem *s)
{
    /* Session scope pins the binary and source volume. Hash every numerical
       input in solver order. No addresses, uninitialized padding, times,
       group rank, batch ordinal or CSV summaries enter this key. */
    static const char label[]="afgw8b-qualification-solver-v1";
    static const char free_label[]="afgw8b-free-fit-v1";
    if(s->source_metric_bounds)VesSha256_update(h,label,sizeof label);
    else VesSha256_update(h,free_label,sizeof free_label);
    VesSha256_update(h,arc_batch.scope,64);
    uint64_t desc[]={a->charts,s->nv,s->nf,s->rows,s->barrier_outer!=NULL};
    VesSha256_update(h,desc,sizeof desc);
    VesSha256_update(h,a->qualification,a->charts*sizeof *a->qualification);
    VesSha256_update(h,s->faces,3*s->nf*sizeof *s->faces);
    VesSha256_update(h,s->metric,s->nf*sizeof *s->metric);
    if(s->source_metric_bounds)VesSha256_update(h,s->source_metric_bounds,2*s->nf*sizeof *s->source_metric_bounds);
    VesSha256_update(h,s->source_face_chart,s->nf*sizeof *s->source_face_chart);
    if(s->barrier_outer)VesSha256_update(h,s->barrier_outer,s->nf*sizeof *s->barrier_outer);
    if(s->rows)VesSha256_update(h,s->row,s->rows*sizeof *s->row);
}

static void arc_prepare(ArcSolve *z,const AlaSystem *s,double *uv,int iterations,
                        int ceiling,double tolerance,size_t m,double *df,double *dg,double *f,double *g,int shared)
{
    ArcJob *a=arc_active;
    if(!a || !s->layer_group_solve)return;
    ++a->calls;
    if(!arc_batch.enabled || !a->key[0] || s->violation || s->work_used ||
       s->work_limit>0 || m>64 || !s->nf || !s->nv)return;
    z->qualified=arc_qualification(a,s,m,shared);
    if(!z->qualified && s->nv<arc_batch.min_step){
        if(s->nv<131072 || arc_batch.min_step!=500000)return;
        /* An optimized source solve reuses a symbolic factor between
           the ordinary and guarded fits. The factor handle is never
           persisted or a key for another group's numerical solution. */
        int seed=!strcmp(arc_batch.stage,"initial") || !strcmp(arc_batch.stage,"regroup");
        int sequence=!strcmp(arc_batch.stage,"free") || !strcmp(arc_batch.stage,"reseed") ||
                     !strcmp(arc_batch.stage,"refine") || !strcmp(arc_batch.stage,"last-cut") ||
                     !strcmp(arc_batch.stage,"rejoin");
        if(!seed && !sequence)return;
        if(m && (!sequence || m>ASM_LAYER_FREE_ANDERSON || s->anderson_m!=(int)m ||
                 !df || !dg || !f || !g))return;
        /* Saving the end of each call bounds replay of multi-call groups.
           Partial records still use the time cadence to bound I/O. */
        z->timed=sequence || shared ? 2 : 1;
    }
    /* Keep the same per-call heartbeat, partial cadence and full AA
       restore. Type 2 gives the completed value a separate namespace. */
    if(!z->qualified && df && dg && f && g && arc_reweighted(a,s,m,shared))z->qualified=2;
    int n=snprintf(z->path,sizeof z->path,"%s.s%zu",a->stem,a->calls);
    if(n<0 || n>=ARC_PATH){arc_fault("step path",a->key);return;}
    VesSha256 h;
    VesSha256_init(&h);
    if(z->qualified)arc_qualification_key(&h,a,s);
    else VesSha256_update(&h,a->key,64);
    uint64_t shape[]={a->calls,s->nv,s->nf,s->rows,iterations,ceiling,m,s->preserve_source_metric,
                      s->anderson_m,s->converged_blocks,s->extend_budget,s->weight!=NULL,
                      s->source_qualified!=NULL,sizeof(ArcIteration)};
    double values[]={tolerance,s->seam_weight,s->source_metric_barrier,s->move_tol,s->predicted_tol,s->plateau_tol};
    VesSha256_update(&h,shape,sizeof shape);VesSha256_update(&h,values,sizeof values);
    VesSha256_update(&h,uv,2*s->nv*sizeof *uv);
    if(s->weight)VesSha256_update(&h,s->weight,s->nf*sizeof *s->weight);
    VesSha256_hex(&h,z->key);
    if(z->qualified){
        n=snprintf(z->path,sizeof z->path,"%s/%.2s/%s.%s",arc_batch.base,z->key,z->key,
                   z->qualified==2?"f1":"q1");
        if(n<0 || n>=ARC_PATH-36){arc_fault("qualification path",a->key);return;}
    }
    z->on=1;z->nu=2*s->nv;z->m=m;z->uv=uv;
    z->df=df;z->dg=dg;z->f=f;z->g=g;
    z->last=ves_clock_sec();
}
static int arc_steps_read(ArcSolve *z,ArcIteration *v,int ceiling,const AlaSlimStats *initial)
{
    if(!z->on)return 0;
    ArcBytes b;
    if(!arc_read(z->path,z->key,&b))return 0;
    ArcIteration t;
    const size_t bytes=z->nu*sizeof(double);
    char origin[65]={0};
    int ok=(!z->qualified || !arc_take(&b,origin,64)) && !arc_take(&b,&t,sizeof t) &&
           (!z->qualified || t.complete==1 || !memcmp(origin,arc_active->key,64)) &&
           t.stats.unknowns==initial->unknowns &&
           t.stats.nonzeros==initial->nonzeros && t.stats.energy_before==initial->energy_before &&
           t.stats.isometric==initial->isometric && isfinite(t.energy) && t.limit<=ceiling && t.limit>0 &&
           t.stats.iterations>=1 && t.stats.iterations<=t.limit && (t.complete==1 ||
           (!t.complete && t.stats.iterations<t.limit && t.aa_n<=z->m &&
           (z->m ? t.aa_head<z->m : !t.aa_head))) && t.check>=0 &&
           b.n==bytes*((!t.complete && z->m)?3+2*t.aa_n:1);
    if(ok){
        arc_take(&b,z->uv,bytes);
        if(!t.complete && z->m){
            arc_take(&b,z->df,t.aa_n*bytes);arc_take(&b,z->dg,t.aa_n*bytes);
            arc_take(&b,z->f,bytes);arc_take(&b,z->g,bytes);
        }
        if(z->timed){
            arc_active->report_phases=1;
            z->retained=1;
        }
        if(z->qualified && !t.complete)arc_active->report_phases=1;
        if(z->qualified && memcmp(origin,arc_active->key,64)){
            /* Report time actually used in the current round. Preserve all
               non-clock solve diagnostics, including the convergence tests. */
            fprintf(stderr,"[layer reuse] batch=%zu rank=%zu origin=%.16s solver=%.16s vertices=%zu iterations=%d prior_work_s=%.3f\n",
                arc_batch.index,arc_active->rank,origin,z->key,z->nu/2,t.stats.iterations,
                t.stats.assemble_s+t.stats.first_factor_s+t.stats.factor_s+t.stats.solve_s+t.stats.search_s);
            t.stats.setup_s=initial->setup_s;
            t.stats.assemble_s=t.stats.first_factor_s=t.stats.factor_s=0;
            t.stats.solve_s=t.stats.search_s=t.stats.pe_seconds=0;
        }
        *v=t;
        if(!z->qualified || arc_active->report_phases)fprintf(stderr,"[layer recovery] resumed batch=%zu rank=%zu call=%zu step=%d/%d complete=%d\n",
                arc_batch.index,arc_active->rank,arc_active->calls,t.stats.iterations,t.limit,t.complete);
        fflush(stderr);
    }
    free(b.allocation);return ok;
}
static void arc_steps_write(ArcSolve *z,const AlaSlimStats *stats,double energy,int limit,int check,
                            size_t n,size_t head,int rejects,int plateau,int complete)
{
    if(!z->on || stats->iterations<1)return;
    double now=ves_clock_sec();
    if(z->timed){
        /* A short independent solve needs no separate journal. Close
           any earlier partial record even after a quick restart. */
        if((!complete || (z->timed==1 && !z->retained)) && now-z->last<120.)return;
        arc_active->report_phases=1;
    }
    /* Never use the eight-iteration cadence on smaller groups. A timed
       partial must still match the originating group in arc_steps_read. */
    if(z->qualified && !complete && z->nu/2<arc_batch.min_step){
        if(arc_batch.min_step!=500000 || now-z->last<120.)return;
        arc_active->report_phases=1;
    }
    if(!complete && now-z->last<120 && z->nu<10000000 && arc_batch.min_step==500000 &&
       stats->iterations%8)return;
    if(!complete && z->m && (n>z->m || head>=z->m))return;
    size_t bytes=z->nu*sizeof(double);
    if(!complete && z->m && bytes>((size_t)7<<30)/(3+2*n))return;
    ArcWrite w;
    if(arc_start(&w,z->path,z->key)){arc_fault("step open",z->path);return;}
    ArcIteration t={0};
    t.stats=*stats;t.energy=energy;t.limit=limit;t.check=check;t.complete=complete;
    if(!complete){t.aa_n=n;t.aa_head=head;t.aa_rejects=rejects;t.plateau=plateau;}
    if(z->qualified)arc_put(&w,arc_active->key,64);
    arc_put(&w,&t,sizeof t);arc_put(&w,z->uv,bytes);
    if(!complete && z->m){
        arc_put(&w,z->df,n*bytes);arc_put(&w,z->dg,n*bytes);arc_put(&w,z->f,bytes);arc_put(&w,z->g,bytes);
    }
    if(arc_finish(&w))arc_fault("step commit",z->path);
    else{
        z->last=ves_clock_sec();
        if(z->timed)z->retained=1;
        if(!z->qualified || arc_active->report_phases)fprintf(stderr,"[layer recovery] checkpoint batch=%zu rank=%zu call=%zu step=%d/%d complete=%d io=%.3f\n",
                arc_batch.index,arc_active->rank,arc_active->calls,t.stats.iterations,limit,complete,z->last-now);
        fflush(stderr);
    }
}

/* 1/2 x^T H x for the system's assembled lower-triangle CCS */
static double ala_quadratic(const AlaSystem *s, const double *x)
{
    double q = 0; size_t nu = 2*s->nv;
    for (size_t j = 0; j < nu; j++) for (int p = s->colptr[j]; p < s->colptr[j+1]; p++) {
        size_t i = (size_t)s->rowind[p]; double v = s->values[p]*x[i]*x[j];
        q += i == j ? v : 2*v;
    }
    return .5*q;
}

static int ala_pe_enabled(const AlaSystem *s)
{
    const char *e = getenv("VESUVIUS_LAYER_PE");   /* experiment-only: "0" is the A/B control arm */
    return ASM_LAYER_PE && !s->no_progressive_embedding && !(e && e[0] == '0');
}

/* (2026-11-21, lqa27) Cholesky solve of the m x m symmetric system g x = r in place (g row-major, its lower triangle
 * overwritten); -1 when g is not positive definite (the Anderson step is then skipped) */
static int ala_small_spd_solve(size_t m, double *g, double *r)
{
    for (size_t i = 0; i < m; i++) for (size_t j = 0; j <= i; j++) {
        double v = g[i*m+j];
        for (size_t k = 0; k < j; k++) v -= g[i*m+k]*g[j*m+k];
        if (i == j) { if (!(v > 0) || !isfinite(v)) return -1; g[i*m+i] = sqrt(v); }
        else g[i*m+j] = v/g[j*m+j];
    }
    for (size_t i = 0; i < m; i++) { double v = r[i]; for (size_t k = 0; k < i; k++) v -= g[i*m+k]*r[k]; r[i] = v/g[i*m+i]; }
    for (size_t i = m; i-- > 0;) { double v = r[i]; for (size_t k = i+1; k < m; k++) v -= g[k*m+i]*r[k]; r[i] = v/g[i*m+i]; }
    for (size_t i = 0; i < m; i++) if (!isfinite(r[i])) return -1;
    return 0;
}

/* Joint SLIM of a group's local field over its active witness rows. */
/* Inserted after ala_pe_enabled in the frozen afgw8b layer implementation.
   Parallelise only operations on disjoint vertices or exact minima. No
   reassociation of the energy or the matrix entries at a shared vertex. */
typedef ProgEmbedSpan AlaSpan;

typedef struct {
    AlaSpan *chart;
    size_t n, hint[ASM_LAYER_PE_HALVINGS], saves, hits, singles;
    int observe, peak;
    size_t pe_batches, pe_passed, energy_batches, area_batches;
    size_t bad_face, bad_first, bad_end, area_avoided, scalar_bad;
} AlaPanel;

#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
#define ALA_ASSEMBLY_LEND 1
#else
#define ALA_ASSEMBLY_LEND 0
#endif

static int ala_lend_now(void)
{
#if ALA_ASSEMBLY_LEND
    int available=VesPool_share();
    return available>11 ? 11 : available;
#else
    return 0;
#endif
}

/* AsmField builds the vertex and triangle arrays in chart order. Prove
   the partition here too. Geometry from any other producer can still use
   the entire original solve. A hole inside an index interval is harmless. */
static int ala_partition(Arena_T arena, const AlaSystem *s, AlaPanel *p)
{
    p->n=0; p->chart=NULL;
    const int32_t *label=s->work_chart;
    if (!label || !s->nf || !s->nv || s->nf>INT32_MAX || s->nv>INT32_MAX || label[0]<0) return 0;
    size_t n=1;
    for (size_t t=1;t<s->nf;++t) {
        if (label[t]<label[t-1]) return 0;
        if (label[t]!=label[t-1] && ++n>1048576) return 0;
    }
    AlaSpan *spans=ARENA_ALLOC(arena,n*sizeof *spans);
    size_t t=0, last=0;
    for (size_t i=0;i<n;++i) {
        size_t first=t, lo=s->nv, hi=0;
        do {
            for (int k=0;k<3;++k) {
                size_t v=(size_t)s->faces[3*t+(size_t)k];
                if (v>=s->nv || v<last) return 0;
                if (v<lo) lo=v;
                if (v>=hi) hi=v+1;
            }
        } while (++t<s->nf && label[t]==label[first]);
        spans[i].first=(uint32_t)first;spans[i].end=(uint32_t)t;
        spans[i].vfirst=(uint32_t)lo;spans[i].vend=(uint32_t)hi;
        last=hi;
    }
    p->chart=spans; p->n=n;
    return 1;
}

static void ala_make_trial(double *out,const double *uv,const double *dir,double step,size_t b,size_t e)
{
    for (size_t j=b;j<e;++j) out[j]=uv[j]+step*dir[j];
}

/* Exact fast refusal for a disposable PE attempt. A patch starts on a
   pe_valid failure and follows vertex incidence only. The seam penalties
   never add PE edges. A chart with no such seed and no shared vertex must
   remain unchanged, including after repairs in OTHER charts. An infinite
   log barrier on that chart makes the full energy infinite. This is a
   one-sided certificate. Every unproved attempt takes the old path. */
static int ala_blocked_face(const AlaSystem *s,const double *uv,size_t t)
{
    double gx[3],gy[3],j[4];
    ala_gradients(s->metric+t,gx,gy);
    ala_jacobian(uv,s->faces+3*t,gx,gy,j);
    double det=j[0]*j[3]-j[1]*j[2];
    if (!(det>0)) return 1;
    double hi=.5*(hypot(j[0]+j[3],j[2]-j[1])+hypot(j[0]-j[3],j[2]+j[1]));
    double lo=det/hi,radius=ala_source_barrier_radius(s,t),coefficient;
    double a=ala_source_barrier(radius,lo,&coefficient);
    double b=ala_source_barrier(radius,hi,&coefficient);
    return !isfinite(a) || !isfinite(b);
}

static int ala_before_pe(AlaPanel *p,const AlaSystem *s,double *out,const double *uv,
                         const double *dir,double step,const double *rest,double floor,int h)
{
#if ALA_ASSEMBLY_LEND
    if (!p->n || !s->preserve_source_metric || !s->source_metric_bounds ||
        !(s->source_metric_barrier>0) || s->work_used || !rest ||
        h<0 || h>=ASM_LAYER_PE_HALVINGS) return 0;
    size_t first=p->hint[h], work=0;
    for (size_t j=0;j<p->n && j<512 && work<131072;++j) {
        size_t idx=first+j;
        if (idx>=p->n) idx-=p->n;
        const AlaSpan *a=p->chart+idx;
        if (a->end-a->first>65536 || a->vend-a->vfirst>131072) continue;
        work+=a->end-a->first;
        ala_make_trial(out,uv,dir,step,2*(size_t)a->vfirst,2*(size_t)a->vend);
        if (!ProgEmbed_no_seeds(s->faces,rest,out,floor,a->first,a->end)) continue;
        for (size_t t=a->first;t<a->end;++t) if (ala_blocked_face(s,out,t)) {
            p->hint[h]=idx;
            ++p->saves;
            if (j==0) ++p->hits;
            return 1;
        }
    }
#else
    (void)p;(void)s;(void)out;(void)uv;(void)dir;(void)step;(void)rest;(void)floor;(void)h;
#endif
    return 0;
}

/* The ordinary backtrack has no PE pass. A single barrier violation
   suffices. Reuse only the face index and recompute the current trial. */
static int ala_before_energy(AlaPanel *p,const AlaSystem *s,double *out,const double *uv,
                             const double *dir,double step,size_t *hint)
{
    if (!p->n || !s->preserve_source_metric || !s->source_metric_bounds ||
        !(s->source_metric_barrier>0) || s->work_used) return 0;
    for (size_t k=0;k<2;++k) {
        size_t b=k?0:*hint, e=k?(s->nf<1024?s->nf:1024):b+1;
        for (size_t t=b;t<e;++t) {
            const int32_t *f=s->faces+3*t;
            for (int i=0;i<3;++i) {
                size_t a=2*(size_t)f[i];
                ala_make_trial(out,uv,dir,step,a,a+2);
            }
            if (ala_blocked_face(s,out,t)) {
                *hint=t;
                ++p->singles;
                return 1;
            }
        }
    }
    return 0;
}

/* The body comes from the qualified SLIM implementation. The matrix
   uses the same lower-triangle offsets and every face visits its original
   entries in the same order. Rows that span charts are applied afterwards. */
static int ala_scatter_range(AlaSystem *s,const double *uv,const double *source_bounds,
                             size_t begin,size_t end)
{
        for (size_t t=begin; t<end; t++) {
            const int32_t *f = s->faces+3*t; double gx[3], gy[3], j[4];
            ala_gradients(s->metric+t, gx, gy); ala_jacobian(uv, f, gx, gy, j);
            double E = .5*(j[0]+j[3]), F = .5*(j[0]-j[3]), G = .5*(j[2]+j[1]), H = .5*(j[2]-j[1]);
            double Q = hypot(E, H), R = hypot(F, G), s1 = Q+R, s2 = Q-R;
            if (!(s2 > 0)) return 1;   /* the line search keeps every face oriented */
            double a1 = atan2(G, F), a2 = atan2(H, E), phi = .5*(a2+a1);
            double cp = cos(phi), sp = sin(phi), ct = cos(a2), sn = sin(a2);
            double m1 = (s1+1)*(s1*s1+1)/(s1*s1*s1), m2 = (s2+1)*(s2*s2+1)/(s2*s2*s2);
            if(source_bounds && s->source_metric_barrier>0) {
                double b1,b2,radius=ala_source_barrier_radius(s,t);
                ala_source_barrier(radius,s1,&b1);ala_source_barrier(radius,s2,&b2);
                if(!isfinite(b1) || !isfinite(b2))return 1;
                m1+=s->source_metric_barrier*b1;m2+=s->source_metric_barrier*b2;
            }
            double M[2][2] = {{cp*cp*m1+sp*sp*m2, cp*sp*(m1-m2)}, {cp*sp*(m1-m2), sp*sp*m1+cp*cp*m2}};
            double T[2][2] = {{ct, -sn}, {sn, ct}};                    /* the closest rotation */
            double MT[2][2] = {{M[0][0]*T[0][0]+M[0][1]*T[1][0], M[0][0]*T[0][1]+M[0][1]*T[1][1]},
                               {M[1][0]*T[0][0]+M[1][1]*T[1][0], M[1][0]*T[0][1]+M[1][1]*T[1][1]}};
            double A = s->metric[t].area*(s->weight ? s->weight[t] : 1);
            const int kk[6][2] = {{0,0},{1,1},{2,2},{0,1},{0,2},{1,2}};
            for (int q = 0; q < 6; q++) {
                int k = kk[q][0], l = kk[q][1];
                double S = A*(gx[k]*gx[l]+gy[k]*gy[l]);
                double m[2][2] = {{S*M[0][0], S*M[0][1]}, {S*M[1][0], S*M[1][1]}};
                ala_add(s, s->face_pair[6*t+(size_t)q], f[k], f[l], m);
            }
            for (int k = 0; k < 3; k++) for (int d = 0; d < 2; d++)
                s->b[2*(size_t)f[k]+(size_t)d] += A*(gx[k]*MT[d][0]+gy[k]*MT[d][1]);
            if (s->fib_w && s->fib_w[t] > 0) {
                /* (v11) the fibre term's majorizer kappa |J - T_f|^2: T_f turns the axis onto the nearest arm of the cross
                 * (the u or v axis, the one the current J maps it closest to; a 45 deg tie rounds up), and kappa matches
                 * the term's gradient in the turn delta from that arm -- sin(4 delta) / (2 sin delta): 2 lambda c_f at
                 * delta 0, 0 at the tie, where the term is flat.  Its blocks are kappa I, so the pattern is unchanged
                 * and the system stays positive definite. */
                double fc = s->fib_dir[2*t], fsn = s->fib_dir[2*t+1], mx = j[0]*fc+j[1]*fsn, my = j[2]*fc+j[3]*fsn;
                double fphi = atan2(my, mx), arm = ALA_HALF_PI*floor(fphi/ALA_HALF_PI+0.5), delta = fphi-arm;
                double kappa = s->fib_w[t]*(fabs(delta) < 1e-6 ? 2.0 : sin(4*delta)/(2*sin(delta)));
                if (kappa > 0) {
                    double al = arm-atan2(fsn, fc), ca = cos(al), sa = sin(al);
                    double Tf[2][2] = {{ca, -sa}, {sa, ca}};
                    for (int q = 0; q < 6; q++) {
                        int k = kk[q][0], l = kk[q][1];
                        double S = A*kappa*(gx[k]*gx[l]+gy[k]*gy[l]);
                        double m[2][2] = {{S, 0}, {0, S}};
                        ala_add(s, s->face_pair[6*t+(size_t)q], f[k], f[l], m);
                    }
                    for (int k = 0; k < 3; k++) for (int d = 0; d < 2; d++)
                        s->b[2*(size_t)f[k]+(size_t)d] += A*kappa*(gx[k]*Tf[d][0]+gy[k]*Tf[d][1]);
                }
            }
        }
    return 0;
}

typedef struct {
    const AlaPanel *p;
    AlaSystem *s;
    const double *uv,*bounds;
    int failed[12];
} AlaScatter;

#if ALA_ASSEMBLY_LEND
static void ala_scatter_chunk(void *context,size_t b,size_t e,int slot)
{
    AlaScatter *x=context;
    const AlaSpan *q=x->p->chart;
    if (ala_scatter_range(x->s,x->uv,x->bounds,q[b].first,q[e-1].end)) x->failed[slot]=1;
}
#endif

static int ala_scatter(AlaPanel *p,AlaSystem *s,const double *uv,const double *source_bounds)
{
#if ALA_ASSEMBLY_LEND
    int helpers=ala_lend_now();
    if (helpers && p->n>=4 && s->nf>=32768) {
        AlaScatter x={p,s,uv,source_bounds,{0}};
        int slots=VesPool_run(p->n,2,ala_scatter_chunk,&x,helpers);
        if (slots>p->peak) p->peak=slots;
        for (int i=0;i<slots;++i) if (x.failed[i]) return 1;
        return 0;
    }
#else
    (void)p;
#endif
    return ala_scatter_range(s,uv,source_bounds,0,s->nf);
}

#if ALA_ASSEMBLY_LEND
typedef struct {
    const AlaSystem *s;
    const double *uv,*dir;
    double best[12];
} AlaRoots;

static void ala_root_chunk(void *context,size_t b,size_t e,int slot)
{
    AlaRoots *x=context;
    double v=ala_step_range(x->s,x->uv,x->dir,b,e);
    if (v<x->best[slot]) x->best[slot]=v;
}
#endif

static double ala_group_step(AlaPanel *p,const AlaSystem *s,const double *uv,const double *dir)
{
#if ALA_ASSEMBLY_LEND
    int helpers=ala_lend_now();
    if (helpers && p->n && s->nf>=32768) {
        AlaRoots x={s,uv,dir,{0}};
        for (int i=0;i<12;++i) x.best[i]=1.25;
        int slots=VesPool_run(s->nf,8192,ala_root_chunk,&x,helpers);
        if (slots>p->peak) p->peak=slots;
        double best=x.best[0];
        for (int i=1;i<slots;++i) if (x.best[i]<best) best=x.best[i];
        return fmin(1,.8*best);
    }
#else
    (void)p;
#endif
    return ala_max_step(s,uv,dir);
}

/* The per-face functions are expensive, in particular hypot and log1p.
 * Write the original terms in order and keep the additions on one thread.
 * No worker contributes a partial sum. One tile costs at most 8 MiB.
 * The chart threshold test restarts at a chart boundary in the original,
 * so whole ordered spans can be evaluated independently. */
#if ALA_ASSEMBLY_LEND
typedef struct {
    const AlaSystem *s;
    const double *uv;
    size_t base,width;
    double *term;
} AlaTerms;

static void ala_compute_terms(void *ctx,size_t b,size_t end,int slot)
{
    const AlaTerms *x=ctx;
    const AlaSystem *s=x->s;
    const double *uv=x->uv;
    (void)slot;
    for (size_t i=b;i<end;++i) {
        size_t t=x->base+i;
        double *dst=x->term+i*x->width;
        double gx[3], gy[3], j[4]; ala_gradients(s->metric+t, gx, gy); ala_jacobian(uv, s->faces+3*t, gx, gy, j);
        double det = j[0]*j[3]-j[1]*j[2]; if (!(det > 0)) { dst[0]=INFINITY; if (x->width==2) dst[1]=0; continue; }
        double fro = j[0]*j[0]+j[1]*j[1]+j[2]*j[2]+j[3]*j[3];
        double A = s->metric[t].area*(s->weight ? s->weight[t] : 1);
        dst[0] = A*fro*(1+1/(det*det));
        if(s->preserve_source_metric && s->source_metric_barrier>0) {
            double hi=.5*(hypot(j[0]+j[3],j[2]-j[1])+hypot(j[0]-j[3],j[2]+j[1]));
            double lo=det/hi, coefficient, radius=ala_source_barrier_radius(s,t);
            dst[1]=A*s->source_metric_barrier*(ala_source_barrier(radius,lo,&coefficient)+ala_source_barrier(radius,hi,&coefficient));
        }
    }
}

static double ala_ordered_sum(AlaPanel *p,const AlaSystem *s,const double *uv,int helpers)
{
    size_t cap=s->nf<524288?s->nf:524288;
    size_t width=s->preserve_source_metric && s->source_metric_barrier>0 ? 2 : 1;
    double *tmp=malloc(cap*width*sizeof *tmp);
    if (!tmp) return ala_energy(s,uv);
    double e=0;
    for (size_t offset=0;offset<s->nf;offset+=cap) {
        size_t n=s->nf-offset;
        if (n>cap) n=cap;
        AlaTerms x={s,uv,offset,width,tmp};
        int team=VesPool_run(n,2048,ala_compute_terms,&x,helpers);
        if (team>p->peak) p->peak=team;
        for (size_t t=0;t<n*width;++t) e+=tmp[t];
        if (!isfinite(e)) {
            if (width==2) for (size_t k=0;k<n*width;++k) if (!isfinite(tmp[k])) {
                p->bad_face=offset+k/width;
                break;
            }
            free(tmp);
            return INFINITY;
        }
    }
    free(tmp);
    for (size_t r = 0; r < s->rows; r++) {
        const AlaRow *w = s->row+r; double ru = 0, rv = 0;
        for (int k = 0; k < 4; k++) { ru += w->c[k]*uv[2*(size_t)w->v[k]]; rv += w->c[k]*uv[2*(size_t)w->v[k]+1]; }
        e += s->seam_weight*w->w*(ru*ru+rv*rv);
    }
    if (s->pin_w) for (size_t v = 0; v < s->nv; v++) if (s->pin_w[v] > 0) {
        double du = uv[2*v]-s->pin_uv[2*v], dv = uv[2*v+1]-s->pin_uv[2*v+1];
        e += s->pin_w[v]*(du*du+dv*dv);
    }
    if (s->lev_w) e += ala_level_springs(s, uv);
    return isfinite(e) ? e : INFINITY;
}

static int ala_area_range(const AlaSystem *s, const double *bounds, const double *uv,size_t begin,size_t end)
{
    double area=0,before_good=0,after_good=0;int32_t chart=-1;
    for (size_t t=begin; t<end; t++) {
        if(s->source_face_chart && s->source_face_chart[t]!=chart) {
            if(chart>=0 && after_good<fmin(ASM_CHART_WITHIN10_MIN_FRACTION*area,before_good)-32*DBL_EPSILON*area)return 0;
            if(s->source_face_chart[t]<0 || s->source_face_chart[t]<chart)return 0;
            chart=s->source_face_chart[t];area=before_good=after_good=0;
        }
        double lo,hi;
        if (!ala_source_metric(s,uv,t,&lo,&hi)) return 0;
        double before_lo=bounds[2*t], before_hi=bounds[2*t+1];
        if (AsmMetric_within25(before_lo,before_hi)) {
            if (!AsmMetric_within25(lo,hi)) return 0; /* roundoff is not a cumulative allowance */
        } else if (!AsmMetric_face_preserved(before_lo,before_hi,lo,hi)) return 0;
        if(s->source_face_chart) {
            double a=s->metric[t].area;area+=a;
            if(AsmMetric_within10(before_lo,before_hi))before_good+=a;
            if(AsmMetric_within10(lo,hi))after_good+=a;
        }
    }
    if(chart>=0 && after_good<fmin(ASM_CHART_WITHIN10_MIN_FRACTION*area,before_good)-32*DBL_EPSILON*area)return 0;
    return 1;
}

typedef struct {
    const AlaPanel *p;
    const AlaSystem *s;
    const double *uv,*bounds;
    int failed[12];
    size_t first[12], end[12];
} AlaAreas;

static void ala_area_chunk(void *ctx,size_t b,size_t e,int slot)
{
    AlaAreas *x=ctx;
    const AlaSpan *a=x->p->chart;
    if (!x->failed[slot] && !ala_area_range(x->s,x->bounds,x->uv,a[b].first,a[e-1].end)) {
        x->failed[slot]=1;
        x->first[slot]=b;
        x->end[slot]=e;
    }
}
#endif

static double ala_scalar_trial(const AlaSystem *s,const double *uv,size_t *last,size_t *checked)
{
    /* Re-evaluate the suspected face on this exact trial. Do not reuse
       a result or change the hint for ordinary backtracking. */
    if(*last && *last<=s->nf && ala_blocked_face(s,uv,*last-1)){
        *checked=0;
        return INFINITY;
    }
    *checked=s->nf;
    double e = 0;
    for (size_t t = 0; t < s->nf; t++) {
        double gx[3], gy[3], j[4]; ala_gradients(s->metric+t, gx, gy); ala_jacobian(uv, s->faces+3*t, gx, gy, j);
        double det = j[0]*j[3]-j[1]*j[2]; if (!(det > 0)){
            *last=t+1;*checked=t+1;
            return INFINITY;
        }
        double fro = j[0]*j[0]+j[1]*j[1]+j[2]*j[2]+j[3]*j[3];
        double A = s->metric[t].area*(s->weight ? s->weight[t] : 1);
        e += A*fro*(1+1/(det*det));
        if(s->preserve_source_metric && s->source_metric_barrier>0) {
            double hi=.5*(hypot(j[0]+j[3],j[2]-j[1])+hypot(j[0]-j[3],j[2]+j[1]));
            double lo=det/hi, coefficient, radius=ala_source_barrier_radius(s,t);
            e+=A*s->source_metric_barrier*(ala_source_barrier(radius,lo,&coefficient)+ala_source_barrier(radius,hi,&coefficient));
            /* No later floating point addition can turn a nonfinite
               sum into a finite one. The reference returns +inf. */
            if(!isfinite(e)){
                *last=t+1;*checked=t+1;
                return INFINITY;
            }
        }
        if (s->fib_w && s->fib_w[t] > 0) {      /* (v11) the fibre term A lambda c_f sin^2(2 phi), phi of J d in the layout */
            double c = s->fib_dir[2*t], sn = s->fib_dir[2*t+1], mx = j[0]*c+j[1]*sn, my = j[2]*c+j[3]*sn, q = mx*mx+my*my;
            if (q > 0) e += A*s->fib_w[t]*4*mx*mx*my*my/(q*q);
        }
    }
    for (size_t r = 0; r < s->rows; r++) {
        const AlaRow *w = s->row+r; double ru = 0, rv = 0;
        for (int k = 0; k < 4; k++) { ru += w->c[k]*uv[2*(size_t)w->v[k]]; rv += w->c[k]*uv[2*(size_t)w->v[k]+1]; }
        e += s->seam_weight*w->w*(ru*ru+rv*rv);
    }
    if (s->pin_w) for (size_t v = 0; v < s->nv; v++) if (s->pin_w[v] > 0) {
        double du = uv[2*v]-s->pin_uv[2*v], dv = uv[2*v+1]-s->pin_uv[2*v+1];
        e += s->pin_w[v]*(du*du+dv*dv);
    }
    if (s->lev_w) e += ala_level_springs(s, uv);
    return isfinite(e) ? e : INFINITY;
}

static double ala_swept_energy(AlaPanel *p,const AlaSystem *s,const double *uv)
{
#if ALA_ASSEMBLY_LEND
    int helpers=ala_lend_now();
    if (helpers && p->n && s->nf>=32768 && !s->fib_w) {
        double e=ala_ordered_sum(p,s,uv,helpers);
        ++p->energy_batches;
        if (p->observe) {
            double ref=ala_energy(s,uv);
            if (memcmp(&e,&ref,sizeof e)) {
                fprintf(stderr,"[layer audit FAILED] energy sum\n");
                abort();
            }
        }
        return e;
    }
#else
    (void)p;
#endif
    if(s->layer_group_solve && !s->work_used && s->nf>=4096 &&
       s->preserve_source_metric && s->source_metric_bounds &&
       s->source_metric_barrier>0 && !s->fib_w){
        size_t done=0;
        return ala_scalar_trial(s,uv,&p->scalar_bad,&done);
    }
    return ala_energy(s,uv);
}

static int ala_swept_area(AlaPanel *p,const AlaSystem *s,const double *bounds,const double *uv)
{
#if ALA_ASSEMBLY_LEND
    int helpers=ala_lend_now();
    if (helpers && p->n>=4 && s->nf>=32768 && s->source_face_chart==s->work_chart) {
        AlaAreas x={p,s,uv,bounds,{0},{0},{0}};
        int team=VesPool_run(p->n,2,ala_area_chunk,&x,helpers);
        if (team>p->peak) p->peak=team;
        int valid=1;
        for (int i=0;i<team;++i) if (x.failed[i]) {
            if (valid || x.first[i]<p->bad_first) {
                p->bad_first=x.first[i];
                p->bad_end=x.end[i];
            }
            valid=0;
        }
        ++p->area_batches;
        if (p->observe && valid!=ala_source_preserved(s,bounds,uv)) {
            fprintf(stderr,"[layer audit FAILED] chart area\n");
            abort();
        }
        return valid;
    }
#else
    (void)p;
#endif
    return ala_source_preserved(s,bounds,uv);
}

#if ALA_ASSEMBLY_LEND
static int ala_swept_pe(AlaPanel *p,const AlaSystem *s,Arena_T arena,ProgEmbedMesh m,
                        const double *rest,double *uv,const ProgEmbedParams *params,ProgEmbedStats *st)
{
    int helpers=ala_lend_now();
    if (helpers && p->n>=4 && s->nf>=32768 && !s->work_used) {
        int used=0;
        int rc=ProgEmbed_closed_step(arena,m,rest,uv,params,st,p->chart,p->n,helpers,p->observe,&used);
        if (used>p->peak) p->peak=used;
        if (used) {
            ++p->pe_batches;
            if (!rc) ++p->pe_passed;
        }
        return rc;
    }
    return ProgEmbed_try_step(arena,m,rest,uv,params,st);
}
#endif

/* An unsuccessful step supplies a location, never a verdict. A source
 * guard compares a whole chart to the solve-start bounds. The loop ranges
 * saved by ala_area_chunk contain one or two complete charts. Reconstruct
 * the current direct trial only on those disjoint vertices. If it fails
 * the same test there, the full trial fails for every value of the energy.
 * Do not apply this to a patch repair, which can still move the chart. */
static int ala_area_again(AlaPanel *p,const AlaSystem *s,const double *bounds,
                          double *out,const double *uv,const double *dir,double alpha)
{
#if ALA_ASSEMBLY_LEND
    if (!p->n || !p->bad_end || p->bad_end>p->n || p->bad_first>=p->bad_end ||
        !s->preserve_source_metric || !bounds || s->work_used ||
        !s->work_chart || s->source_face_chart!=s->work_chart) return 0;
    const AlaSpan *a=p->chart+p->bad_first, *z=p->chart+(p->bad_end-1);
    if (z->end-a->first>32768 || z->vend-a->vfirst>65536) return 0;
    ala_make_trial(out,uv,dir,alpha,2*(size_t)a->vfirst,2*(size_t)z->vend);
    return !ala_area_range(s,bounds,out,a->first,z->end);
#else
    (void)p;(void)s;(void)bounds;(void)out;(void)uv;(void)dir;(void)alpha;
    return 0;
#endif
}

static int ala_slim_work(Arena_T arena, AlaSystem *s, double *uv, int iterations, double tolerance, AlaSlimStats *st, SparseFactor_T *shared)
{
    double started = ves_clock_sec(); memset(st, 0, sizeof *st);
    size_t nu = 2*s->nv; st->unknowns = nu;
    if (!s->nf || !s->nv) return 0;
    double *source_bounds = NULL;
    s->source_metric_bounds = NULL;
    if (s->preserve_source_metric) {
        source_bounds = ARENA_ALLOC(arena, 2*s->nf*sizeof *source_bounds);
        for (size_t t = 0; t < s->nf; t++)
            if (!ala_source_metric(s,uv,t,source_bounds+2*t,source_bounds+2*t+1)) return -1;
        s->source_metric_bounds = source_bounds;
    }
    if (!shared && ala_system_new(arena, s)) return -1;
    st->nonzeros = (size_t)s->colptr[nu]; st->setup_s = ves_clock_sec()-started;
    double *trial = ARENA_ALLOC(arena, nu*sizeof *trial), *dir = ARENA_ALLOC(arena, nu*sizeof *dir);
    double energy = ala_energy(s, uv); st->energy_before = energy;
    if (s->work_used) *s->work_used += (double)s->nf;
    st->evaluations++;
    if (!isfinite(energy)) return -1;
    /* (2026-11-02, hybrid re-flatten) the caller's violation series for the measured-pace rule */
    enum { ALA_PACE_RING = 32 }; double pace_ring[ALA_PACE_RING]; size_t pace_n = 0;
    if (s->violation) { st->violation_before = st->violation_after = s->violation(s->violation_context); pace_ring[pace_n++] = st->violation_before; }
    /* symmetric Dirichlet is 4 per unit area at an isometry: progress is
     * judged on the energy above that floor, not on the floor itself */
    double isometric = 0; for (size_t t = 0; t < s->nf; t++) isometric += 4*s->metric[t].area*(s->weight ? s->weight[t] : 1);
    st->isometric = isometric;
    /* (2026-10-29) progressive embedding (src/flatten/progressive_embedding.h): the mesh's connectivity and rest
     * triangles once per solve, for repairing a step's inverted faces */
    ProgEmbedMesh pe_mesh = NULL; double *pe_rest = NULL; ProgEmbedParams pe_params; ProgEmbed_default_params(&pe_params);
    {
        const char *order = getenv("VESUVIUS_LAYER_PE_ORDER");   /* experiment-only: "tlc" tries TLC before PE */
        if (order && !strcmp(order, "tlc")) pe_params.tlc_first = 1;
    }
    if (ala_pe_enabled(s)) {
        pe_rest = ARENA_ALLOC(arena, 3*s->nf*sizeof *pe_rest);
        for (size_t t = 0; t < s->nf; t++) {
            pe_rest[3*t] = s->metric[t].length; pe_rest[3*t+1] = s->metric[t].along; pe_rest[3*t+2] = s->metric[t].height;
        }
        pe_mesh = ProgEmbed_mesh_new(arena, s->faces, s->nf, s->nv);
    }
    /* The owner pointer is stable across longjmp; the pointee records later
     * construction. A qualification callback can allocate and raise after
     * the numeric factor already exists. */
    SparseFactor_T *factor=shared ? shared : ARENA_CALLOC(arena,1,sizeof *factor);int rc=-1,next_qualification_check=0;
    /* (2026-11-04) the stopping rules; VES_ASSEMBLY_SLIM_CONVERGED_STOP=0 and VES_ASSEMBLY_SLIM_EXTEND=0 restore the
     * old rules (the A/B controls).  limit grows a budget at a time up to the ceiling while the energy still falls. */
    int converged_blocks=s->converged_blocks,extend_budget=s->extend_budget,limit=iterations,ceiling=iterations;
    {
        const char *e1=getenv("VES_ASSEMBLY_SLIM_CONVERGED_STOP"),*e2=getenv("VES_ASSEMBLY_SLIM_EXTEND");
        /* a bare integer: 0 = off, n > 0 = n certificate blocks / n budgets; only the layer assembly's group solves
         * (those that set the fields) take the switches, so other callers' solves keep their own rules */
        if(e1 && e1[0] && s->layer_group_solve) {char *end=NULL;long v=strtol(e1,&end,10);if(end && !*end && v>=0 && v<1000)converged_blocks=(int)v;}
        if(e2 && e2[0] && s->layer_group_solve) {char *end=NULL;long v=strtol(e2,&end,10);if(end && !*end && v>=0 && v<100)extend_budget=(int)v;}
    }
    if(extend_budget>0 && iterations>0 && iterations<100000)ceiling=iterations*(extend_budget+1);
    /* (2026-11-04, the tolerance study) the settled test's tolerances; VES_ASSEMBLY_SLIM_MOVE_TOL=<layout units> and
     * VES_ASSEMBLY_SLIM_PREDICTED_TOL=<fraction of the excess> for the layer assembly's group solves (0 = that part off) */
    double move_tol=s->move_tol>0?s->move_tol:0,predicted_tol=s->predicted_tol>0?s->predicted_tol:0;
    {
        const char *e3=getenv("VES_ASSEMBLY_SLIM_MOVE_TOL"),*e4=getenv("VES_ASSEMBLY_SLIM_PREDICTED_TOL");
        if(e3 && e3[0] && s->layer_group_solve) {char *end=NULL;double v=strtod(e3,&end);if(end && !*end && v>=0 && isfinite(v))move_tol=v;}
        if(e4 && e4[0] && s->layer_group_solve) {char *end=NULL;double v=strtod(e4,&end);if(end && !*end && v>=0 && isfinite(v))predicted_tol=v;}
    }
    /* (2026-11-04, the tolerance study; analysis only) VES_ASSEMBLY_SLIM_TRACE=<dir>: one CSV per group solve with every
     * iteration's energy, step and movement, the certificate checks, and the layout's distance at the certificate
     * blocks from the solve's end (snapshots within 256 MB, spaced to span the ceiling) */
    FILE *trace=NULL;double **snaps=NULL;int *snap_at=NULL,nsnap=0,snap_cap=0,snap_every=1;
    {
        const char *td=getenv("VES_ASSEMBLY_SLIM_TRACE");
        if(td && td[0] && s->layer_group_solve) {
            static long ala_trace_seq=0;long seq=0;
#pragma omp critical(ala_trace_seq)
            seq=++ala_trace_seq;
            char path[1024];snprintf(path,sizeof path,"%s/slim_%ld_%06ld.csv",td,(long)ves_getpid(),seq);
            trace=fopen(path,"w");
        }
        if(trace) {
            fprintf(trace,"# nv %zu nf %zu rows %zu energy_before %.17g isometric %.17g budget %d ceiling %d tolerance %g move_tol %g predicted_tol %g converged_blocks %d certificate %d\n",
                    s->nv,s->nf,s->rows,energy,isometric,iterations,ceiling,tolerance,move_tol,predicted_tol,converged_blocks,s->source_qualified?1:0);
            fprintf(trace,"it,energy,excess,drop,predicted_rel,alpha_flip,alpha,max_step,max_move,rms_move,small_drop,settled,pe_taken,seconds\n");
            int blocks=ceiling/ASM_LAYER_SOURCE_CERTIFICATE_BLOCK+1;
            snap_cap=blocks<128?blocks:128;
            while(snap_cap>0 && (double)snap_cap*(double)nu*(double)sizeof(double)>256e6)snap_cap--;
            if(snap_cap>0) {
                snap_every=(blocks+snap_cap-1)/snap_cap;
                snaps=ARENA_ALLOC(arena,(size_t)snap_cap*sizeof *snaps);snap_at=ARENA_ALLOC(arena,(size_t)snap_cap*sizeof *snap_at);
            }
        }
    }
    /* (2026-11-21, lqa27) Anderson acceleration of the free solves: a ring of the last aa_m differences of the SLIM map's
     * residual f = x(u) - u and value g = x(u), in an arena of its own released when the solve ends (normally or not),
     * so the rounds of a free solve do not pile it up.  Assigned once before TRY: stable across a longjmp. */
    size_t aa_m = s->anderson_m > 0 ? (size_t)s->anderson_m : 0, aa_n = 0, aa_head = 0; int aa_rejects = 0, plateau_run = 0;
    Arena_T aa_arena = aa_m ? Arena_new() : NULL;
    double *aa_df = NULL, *aa_dg = NULL, *aa_f = NULL, *aa_g = NULL, *aa_trial = NULL, *aa_gram = NULL, *aa_theta = NULL;
    if (aa_arena) {
        aa_df = ARENA_ALLOC(aa_arena, aa_m*nu*sizeof *aa_df); aa_dg = ARENA_ALLOC(aa_arena, aa_m*nu*sizeof *aa_dg);
        aa_f = ARENA_ALLOC(aa_arena, nu*sizeof *aa_f); aa_g = ARENA_ALLOC(aa_arena, nu*sizeof *aa_g);
        aa_trial = ARENA_ALLOC(aa_arena, nu*sizeof *aa_trial);
        aa_gram = ARENA_ALLOC(aa_arena, aa_m*aa_m*sizeof *aa_gram); aa_theta = ARENA_ALLOC(aa_arena, aa_m*sizeof *aa_theta);
    }

    AlaPanel panel={0};
    size_t solve_id=0;
    if (s->layer_group_solve && s->nf>=4096) {
        const char *audit_mode=getenv("VES_LAYER_PANEL_VERIFY");
        panel.observe=audit_mode && !strcmp(audit_mode,"1");
        panel.peak=1;
        if (!(audit_mode && !strcmp(audit_mode,"reference"))) ala_partition(arena,s,&panel);
        if (s->nv>=ASM_LAYER_SLIM_LOG_VERTICES || panel.observe) {
            static size_t sequence=0;
#pragma omp critical(ala_layer_panel_seq)
            { solve_id=++sequence; }
            fprintf(stderr,"[layer work] id=%zu start vertices=%zu faces=%zu charts=%zu guarded=%d budget=%d ceiling=%d audit=%d\n",
                    solve_id,s->nv,s->nf,panel.n,s->preserve_source_metric,iterations,ceiling,panel.observe);
        }
    }
    ArcSolve journal={0};ArcIteration saved={0};int begin_step=0,solved_before=0;
    if(!trace && !panel.observe)arc_prepare(&journal,s,uv,iterations,ceiling,tolerance,aa_m,aa_df,aa_dg,aa_f,aa_g,shared!=NULL);
    if(arc_steps_read(&journal,&saved,ceiling,st)){
        *st=saved.stats;energy=saved.energy;limit=saved.limit;next_qualification_check=saved.check;
        aa_n=saved.aa_n;aa_head=saved.aa_head;aa_rejects=saved.aa_rejects;plateau_run=saved.plateau;
        solved_before=saved.complete;begin_step=solved_before?limit:st->iterations;
    }
    TRY
    for (int it = begin_step; it < limit; it++) {
        double clock = ves_clock_sec(), clock_it = clock;
        if(s->nv>=500000)arc_mark_at("assemble",it+1,limit);
        else if(s->layer_group_solve)arc_medium_tick(s->nv,it+1,limit);
        if (s->work_limit > 0 && s->work_used && *s->work_used >= s->work_limit) { st->work_expired = 1; break; }
        memset(s->values, 0, (size_t)s->colptr[nu]*sizeof *s->values); memset(s->b, 0, nu*sizeof *s->b);
        if (ala_scatter(&panel,s,uv,source_bounds)) goto done;
        for (size_t r = 0; r < s->rows; r++) {
            const AlaRow *w = s->row+r; int q = 0;
            for (int a = 0; a < 4; a++) for (int b = a; b < 4; b++) {
                double h = s->seam_weight*w->w*w->c[a]*w->c[b]*(a == b || w->v[a] != w->v[b] ? 1 : 2);
                double m[2][2] = {{h, 0}, {0, h}};
                size_t p = s->row_pair[10*r+(size_t)q++];
                if (a != b && w->v[a] == w->v[b]) ala_add(s, p, w->v[a], w->v[a], m);
                else ala_add(s, p, w->v[a], w->v[b], m);
            }
        }
        double mean = 0;
        for (size_t j = 0; j < nu; j++) mean += s->values[s->colptr[j]];
        double mu = ASM_LAYER_PROXIMAL*mean/(double)nu; if (!(mu > 0)) mu = 1e-12;
        for (size_t j = 0; j < nu; j++) { s->values[s->colptr[j]] += mu; s->b[j] += mu*uv[j]; }
        /* the springs after the proximal, whose scale is the energy's own */
        if (s->pin_w) for (size_t v = 0; v < s->nv; v++) if (s->pin_w[v] > 0) for (size_t d = 0; d < 2; d++) {
            s->values[s->colptr[2*v+d]] += s->pin_w[v]; s->b[2*v+d] += s->pin_w[v]*s->pin_uv[2*v+d];
        }
        if (s->lev_w) for (size_t v = 0; v < s->nv; v++) {   /* (2026-12-25, LEVEL) a column starts with its diagonal; in the even ones the other coordinate comes next (as the pattern is built) */
            double w = s->lev_w[v], x = s->lev_up[0], y = s->lev_up[1]; int p = s->colptr[2*v];
            s->values[p] += w*x*x; s->values[p+1] += w*x*y; s->values[s->colptr[2*v+1]] += w*y*y; s->b[2*v] += w*s->lev_to[v]*x; s->b[2*v+1] += w*s->lev_to[v]*y;
        }
        double now = ves_clock_sec(); st->assemble_s += now-clock; clock = now;
        if(s->nv>=500000)arc_mark_at(*factor?"refactor":"first-factor",it+1,limit);
        if (!*factor) {
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
            if (s->layer_group_solve) {
                if (Sparse_layer_spd_ccs((int)nu, s->colptr, s->rowind, s->values, factor)) goto done;
            } else
#endif
            if (Sparse_factor_spd_ccs((int)nu, s->colptr, s->rowind, s->values, factor)) goto done;
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
            if (s->layer_group_solve) Sparse_factor_layer_group(*factor);
#endif
            now = ves_clock_sec(); st->first_factor_s += now-clock;
        } else {
            if (Sparse_factor_refactor_ccs(*factor, s->values)) goto done;
            now = ves_clock_sec(); st->factor_s += now-clock;
        }
        clock = now;
        if(s->nv>=500000)arc_mark_at("substitution",it+1,limit);
        if (Sparse_factor_solve(*factor, s->b, s->x)) goto done;
        now = ves_clock_sec(); st->solve_s += now-clock; clock = now;
        if (s->work_used) *s->work_used += 3.0*(double)s->nv;
        st->factorizations++;
        for (size_t j = 0; j < nu; j++) dir[j] = s->x[j]-uv[j];
        double max_step=0;
        if(trace) {for(size_t v=0;v<s->nv;v++){double q=dir[2*v]*dir[2*v]+dir[2*v+1]*dir[2*v+1];if(q>max_step)max_step=q;}max_step=sqrt(max_step);}
        {   /* the proxy's predicted decrease of the full step, against the energy above the isometric floor */
            double predicted = ala_quadratic(s, dir)/fmax(energy-isometric, 1e-300);
            if (!it) st->predicted_first = predicted;
            st->predicted_last = predicted;
        }
        if (s->plateau_tol > 0) {   /* (2026-11-21, lqa27) the free solves' convergence test (ASM_LAYER_FREE_PLATEAU_TOL) */
            plateau_run = st->predicted_last < s->plateau_tol ? plateau_run+1 : 0;
            if (plateau_run >= ASM_LAYER_FREE_PLATEAU_RUN) { st->converged = 1; st->plateau_stopped = 1; break; }
        }
        double alpha_flip = ala_group_step(&panel,s,uv,dir), alpha = alpha_flip, next = INFINITY;
        st->alpha_flip_sum += alpha_flip; st->flip_limited += alpha_flip < 1;
        int pe_taken = 0;
        if (pe_mesh && alpha_flip < 1) {




            for (int halving = 0; halving < ASM_LAYER_PE_HALVINGS; halving++) {
                if(s->nv>=500000 && !halving)arc_mark_at("repair-search",it+1,limit);
                double a = ldexp(1.0, -halving);
                if (!(a > alpha_flip)) break;
                ProgEmbedStats ps; st->pe_tries++;
                int blocked=ala_before_pe(&panel,s,trial,uv,dir,a,pe_rest,pe_params.det_floor,halving);
                if (blocked && !panel.observe) continue;
                ala_make_trial(trial,uv,dir,a,0,nu);
                int repaired =
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
                    s->layer_group_solve ? ala_swept_pe(&panel,s,arena, pe_mesh, pe_rest, trial, &pe_params, &ps) :
#endif
                    ProgEmbed_repair(arena, pe_mesh, pe_rest, trial, NULL, NULL, &pe_params, &ps);
                st->pe_patches += ps.patches; st->pe_collapses += ps.collapses; st->pe_failed += ps.patches_failed;
                st->pe_tlc += ps.tlc_repaired; st->pe_seconds += ps.seconds;
                if (repaired != 0) continue;
                double e2 = ala_swept_energy(&panel,s,trial);
                if (blocked && isfinite(e2)) {
                    fprintf(stderr,"[layer audit FAILED] PE endpoint with finite energy\n");
                    goto done;
                }
                if (s->work_used) *s->work_used += (double)s->nf;
                st->evaluations++;
                if (e2 < energy && source_bounds && !ala_swept_area(&panel,s, source_bounds, trial)) {
                    st->source_metric_backtracks++; st->band_rejects++; continue;
                }
                if (!(e2 < energy)) { st->energy_rejects++; continue; }
                next = e2; alpha = a; pe_taken = 1; st->pe_accepted++; break;
            }
        }
        if (!pe_taken) for (int halving = 0; halving < 30; halving++, alpha *= .5) {
            if(s->nv>=500000 && !halving)arc_mark_at("direct-search",it+1,limit);
            int blocked_energy=ala_before_energy(&panel,s,trial,uv,dir,alpha,&panel.bad_face);
            /* Evaluate the last step normally even when a finite but
               nondecreasing energy would have stopped the search. */
            int blocked_area=!blocked_energy && halving<29 &&
                             ala_area_again(&panel,s,source_bounds,trial,uv,dir,alpha);
            if (blocked_area) {
                ++panel.area_avoided;
                if (!panel.observe) {
                    st->evaluations++;
                    next=INFINITY;
                    continue;
                }
            }
            if (blocked_energy && !panel.observe) next=INFINITY;
            else {
                ala_make_trial(trial,uv,dir,alpha,0,nu);
                next = ala_swept_energy(&panel,s,trial);
                if (blocked_area && ala_source_preserved(s,source_bounds,trial)) {
                    fprintf(stderr,"[layer audit FAILED] direct source trial succeeded\n");
                    goto done;
                }
                if (blocked_energy && isfinite(next)) {
                    fprintf(stderr,"[layer audit FAILED] finite simple endpoint\n");
                    goto done;
                }
            }
            if (s->work_used) *s->work_used += (double)s->nf;
            st->evaluations++;
            if (next < energy && source_bounds && !ala_swept_area(&panel,s,source_bounds,trial)) {
                st->source_metric_backtracks++; st->band_rejects++; next = INFINITY;
            } else if (!(next < energy)) st->energy_rejects++;
            if (next < energy) break;
        }
        st->search_s += ves_clock_sec()-clock; st->alpha_sum += next < energy ? alpha : 0;

        if (solve_id && (it==0 || s->nv>=500000 || ((it+1)%8)==0 || (it+1)==limit))
            fprintf(stderr,"[layer work] id=%zu step=%d/%d elapsed=%.3f assemble=%.3f factor=%.3f solve=%.3f search=%.3f pe=%.3f filtered=%zu/%d simple=%zu team=%d\n",
                    solve_id,it+1,limit,ves_clock_sec()-started,st->assemble_s,st->first_factor_s+st->factor_s,
                    st->solve_s,st->search_s,st->pe_seconds,panel.saves,st->pe_tries,panel.singles,panel.peak);
        st->iterations = it+1;
        if (!(next < energy)) { st->converged = 1; break; }
        if (aa_m) {
            /* (2026-11-21, lqa27) Anderson (type II) on the map u -> x(u): the newest differences of f = dir and g = x enter
             * the ring; theta minimises |f - DF theta| (regularised normal equations); u_AA = x - DG theta.  u_AA - u is a
             * search direction under the same flip bound, halved at most 4 times, and it stands only below the plain
             * step's energy (next); AA_RESET rejections in a row clear the history. */
            if (it) {
                double *df = aa_df+aa_head*nu, *dg = aa_dg+aa_head*nu;
                for (size_t j = 0; j < nu; j++) { df[j] = dir[j]-aa_f[j]; dg[j] = s->x[j]-aa_g[j]; }
                aa_head = (aa_head+1)%aa_m; if (aa_n < aa_m) aa_n++;
            }
            memcpy(aa_f, dir, nu*sizeof *dir); memcpy(aa_g, s->x, nu*sizeof *aa_g);
            if (aa_n) {
                st->aa_tried++;
                double trace_g = 0;
                for (size_t a = 0; a < aa_n; a++) {
                    const double *fa = aa_df+a*nu; double r = 0;
                    for (size_t j = 0; j < nu; j++) r += fa[j]*dir[j];
                    aa_theta[a] = r;
                    for (size_t b = 0; b <= a; b++) {
                        const double *fb = aa_df+b*nu; double q = 0;
                        for (size_t j = 0; j < nu; j++) q += fa[j]*fb[j];
                        aa_gram[a*aa_n+b] = aa_gram[b*aa_n+a] = q;
                    }
                    trace_g += aa_gram[a*aa_n+a];
                }
                for (size_t a = 0; a < aa_n; a++) aa_gram[a*aa_n+a] += ASM_LAYER_FREE_ANDERSON_REG*trace_g/(double)aa_n+1e-300;
                int taken = 0;
                if (trace_g > 0 && !ala_small_spd_solve(aa_n, aa_gram, aa_theta)) {
                    /* aa_trial = u_AA - u = x - u - DG theta = dir - DG theta */
                    memcpy(aa_trial, dir, nu*sizeof *dir);
                    for (size_t a = 0; a < aa_n; a++) { const double *ga = aa_dg+a*nu; double th = aa_theta[a]; for (size_t j = 0; j < nu; j++) aa_trial[j] -= th*ga[j]; }
                    double t = ala_max_step(s, uv, aa_trial);
                    for (int halving = 0; halving < 5 && !taken && t > 0; halving++, t *= .5) {
                        for (size_t j = 0; j < nu; j++) aa_g[j] = uv[j]+t*aa_trial[j];   /* aa_g as scratch: restored below */
                        double e2 = ala_swept_energy(&panel,s,aa_g);
                        if (s->work_used) *s->work_used += (double)s->nf;
                        st->evaluations++;
                        if (e2 < next && source_bounds && !ala_swept_area(&panel,s, source_bounds, aa_g)) continue;
                        if (e2 < next) { memcpy(trial, aa_g, nu*sizeof *trial); next = e2; taken = 1; }
                    }
                    memcpy(aa_g, s->x, nu*sizeof *aa_g);
                }
                if (taken) { st->aa_taken++; aa_rejects = 0; }
                else if (++aa_rejects >= ASM_LAYER_FREE_ANDERSON_RESET) { aa_n = 0; aa_head = 0; aa_rejects = 0; st->aa_resets++; }
            }
        }
        /* (2026-11-04, the tolerance study) how far the accepted step moved the layout */
        double max_move=0,rms_move=0;
        for(size_t v=0;v<s->nv;v++){double du=trial[2*v]-uv[2*v],dv=trial[2*v+1]-uv[2*v+1],q=du*du+dv*dv;if(q>max_move)max_move=q;rms_move+=q;}
        max_move=sqrt(max_move);rms_move=sqrt(rms_move/(double)s->nv);st->max_move_last=max_move;
        memcpy(uv, trial, nu*sizeof *uv);
        double drop = energy-next; energy = next;
        if (s->violation) {
            /* (2026-11-02, hybrid re-flatten) the measured-pace rule of the restoration's closure ladder
             * (ars_progress_record) on the caller's violation series */
            double after = s->violation(s->violation_context); st->violation_after = after;
            pace_ring[pace_n % ALA_PACE_RING] = after; pace_n++;
            size_t steps = pace_n-1, least = (size_t)(s->pace_min_steps > 1 ? s->pace_min_steps : 1);
            if (s->pace_window > 0 && steps >= least && after > 1e-6) {
                size_t window = (size_t)s->pace_window;
                if (window > steps) window = steps;
                if (window > ALA_PACE_RING-1) window = ALA_PACE_RING-1;
                double then = pace_ring[(pace_n-1-window) % ALA_PACE_RING]; long remaining = (long)(limit-(it+1));
                if (then > 0 && isfinite(then) && isfinite(after) && remaining > 0) {
                    double pace = pow(after/then, 1.0/(double)window);
                    if (after*pow(pace, (double)remaining) > s->pace_vox) { st->pace_stopped = 1; break; }
                }
            }
        }
        int small_drop = drop < tolerance*fmax(energy-isometric, 0);
        /* (2026-11-04, the tolerance study) the settled test: a small energy drop alone is a stall as often as a minimum
         * (the record's guarded solves grind against the metric barrier at mean step 0.2 with the energy flat); the
         * solve is settled only when the step also moved no vertex past move_tol and the proxy predicts under
         * predicted_tol of the excess for a full step.  With both tolerances 0 this is the energy test alone. */
        int settled = small_drop && (move_tol<=0 || max_move<move_tol) && (predicted_tol<=0 || st->predicted_last<predicted_tol);
        st->settled=settled;
        if(trace) {
            fprintf(trace,"%d,%.17g,%.17g,%.17g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d,%d,%.4f\n",it+1,energy,energy-isometric,drop,st->predicted_last,
                    alpha_flip,alpha,max_step,max_move,rms_move,small_drop,settled,pe_taken,ves_clock_sec()-clock_it);
            if(snaps && (it+1)%ASM_LAYER_SOURCE_CERTIFICATE_BLOCK==0 && ((it+1)/ASM_LAYER_SOURCE_CERTIFICATE_BLOCK)%snap_every==0 && nsnap<snap_cap) {
                snaps[nsnap]=ARENA_ALLOC(arena,nu*sizeof **snaps);memcpy(snaps[nsnap],uv,nu*sizeof *uv);snap_at[nsnap]=it+1;nsnap++;
            }
        }
        if(s->source_qualified) {
            /* Check at a real stopping decision, then allow a bounded block
             * of further steps before repeating a refused certificate. This
             * avoids a full contact walk on every small energy decrease. */
            if(it+1==limit || (it+1>=next_qualification_check && (settled || it+1>=ASM_LAYER_SLIM_ITERS))) {
                st->source_qualification_checks++;
                if(s->nv>=500000)arc_mark_at("qualification",it+1,limit);
                int qualified=s->source_qualified(s->source_qualification_context)?1:0;
                if(trace)fprintf(trace,"cert,%d,%d\n",it+1,qualified);
                if(qualified) {st->source_qualified_stop=1;break;}
                /* (2026-11-04) a refusal on a converged energy is a property of the minimum, not of unconvergence:
                 * after converged_blocks more blocks the solve ends converged-unqualified instead of filling its budget */
                if(settled) {
                    st->certificate_blocks++;
                    if(converged_blocks>0 && st->certificate_blocks>converged_blocks) {st->converged=1;st->converged_unqualified=1;break;}
                }
                next_qualification_check=it+1+ASM_LAYER_SOURCE_CERTIFICATE_BLOCK;
                if(next_qualification_check<ASM_LAYER_SLIM_ITERS)next_qualification_check=ASM_LAYER_SLIM_ITERS;
            }
        } else if(settled) {st->converged=1;break;}
        if (drop < 1e-15*energy) { st->converged = 1; break; }
        /* (2026-11-04) the budget is not a convergence condition: still decreasing above the tolerance at its budget,
         * the solve continues one budget at a time up to the ceiling */
        if(it+1==limit && !settled && limit<ceiling)limit=limit+iterations<ceiling?limit+iterations:ceiling;
        if(it+1<limit)arc_steps_write(&journal,st,energy,limit,next_qualification_check,aa_n,aa_head,aa_rejects,plateau_run,0);
    }
    if(!solved_before)arc_steps_write(&journal,st,energy,limit,next_qualification_check,0,0,0,0,1);
    st->extended=st->iterations>iterations?st->iterations-iterations:0;
    if(st->iterations>=limit && !st->converged && !st->source_qualified_stop && !st->work_expired && !st->pace_stopped)st->cap_stopped=1;
    rc = 0;
done:
        ;
    FINALLY
        if(!shared && *factor) {Sparse_factor_free(factor);st->factor_released=!*factor;}
        if(aa_arena)Arena_dispose(&aa_arena);   /* (lqa27) the Anderson ring, on every exit */
    END_TRY;
    if(trace) {
        /* each snapshot against the solve's end and against the snapshot at the budget (the capped layout of record) */
        int kb=-1;for(int k=0;k<nsnap;k++)if(snap_at[k]==iterations)kb=k;
        for(int k=0;k<nsnap;k++) {
            double mx=0,rs=0,mb=0;const double *q=snaps[k],*b=kb>=0?snaps[kb]:NULL;
            for(size_t v=0;v<s->nv;v++){
                double du=q[2*v]-uv[2*v],dv=q[2*v+1]-uv[2*v+1],d=du*du+dv*dv;if(d>mx)mx=d;rs+=d;
                if(b){double eu=q[2*v]-b[2*v],ev=q[2*v+1]-b[2*v+1],e=eu*eu+ev*ev;if(e>mb)mb=e;}
            }
            fprintf(trace,"snap,%d,%.6g,%.6g,%.6g\n",snap_at[k],sqrt(mx),sqrt(rs/(double)s->nv),b?sqrt(mb):-1.0);
        }
        fprintf(trace,"end,%d,%d,%d,%d,%d,%d,%d,%.17g,%.3f\n",st->iterations,st->converged,st->cap_stopped,st->source_qualified_stop,
                st->converged_unqualified,st->extended,st->settled,energy,ves_clock_sec()-started);
        fclose(trace);
    }
    st->energy_after = energy; st->seconds = ves_clock_sec()-started;

    if (solve_id && panel.area_avoided)
        fprintf(stderr,"[layer source trials] id=%zu ruled_out=%zu audit=%d\n",
                solve_id,panel.area_avoided,panel.observe);
    if (solve_id && (panel.energy_batches || panel.area_batches || panel.pe_batches))
        fprintf(stderr,"[layer sweeps] id=%zu energy=%zu area=%zu patches=%zu/%zu audit=%d\n",
                solve_id,panel.energy_batches,panel.area_batches,panel.pe_passed,panel.pe_batches,panel.observe);
    if (solve_id)
        fprintf(stderr,"[layer work] id=%zu finish status=%d steps=%d elapsed=%.3f guarded=%d filtered=%zu/%d reused=%zu simple=%zu peak=%d audit=%d\n",
                solve_id,rc,st->iterations,st->seconds,s->preserve_source_metric,panel.saves,st->pe_tries,
                panel.hits,panel.singles,panel.peak,panel.observe);
    if (s->nv >= ASM_LAYER_SLIM_LOG_VERTICES && st->iterations)
        fprintf(stderr, "[layer slim] %zu vertices, %zu faces: %d iterations (converged %d), %d flip-limited (mean flip bound %.4f), "
                "mean step %.4f; progressive embedding %s: %d of %d tries taken, %zu patches (%zu by TLC), %zu collapses, %zu failed, "
                "%.1f s; rejections band %zu, energy %zu; E/E_iso %.4f -> %.4f; predicted decrease %.3g -> %.3g; last step max move %.3g (settled %d); %.1f s\n",
                s->nv, s->nf, st->iterations, st->converged, st->flip_limited, st->alpha_flip_sum/st->iterations,
                st->alpha_sum/st->iterations, pe_mesh ? (pe_params.tlc_first ? "on (TLC first)" : "on") : "off", st->pe_accepted,
                st->pe_tries, st->pe_patches, st->pe_tlc, st->pe_collapses, st->pe_failed, st->pe_seconds, st->band_rejects, st->energy_rejects,
                st->energy_before/fmax(isometric, 1e-300), st->energy_after/fmax(isometric, 1e-300), st->predicted_first,
                st->predicted_last, st->max_move_last, st->settled, st->seconds);
    /* (2026-11-21, lqa27) the free solves' own line (the [layer slim] line keeps its format for its parsers); E/E_iso to six
     * decimals: at 1.0001 x the floor, four decimals cannot show the excess move */
    if ((s->anderson_m > 0 || s->plateau_tol > 0) && s->nv >= ASM_LAYER_SLIM_LOG_VERTICES && st->iterations)
        fprintf(stderr, "[layer slim free] %zu vertices: %d iterations (converged %d, plateau stop %d), Anderson %d of %d taken, %d resets; "
                "predicted decrease %.3g -> %.3g; E/E_iso %.6f -> %.6f; %.1f s\n", s->nv, st->iterations, st->converged,
                st->plateau_stopped, st->aa_taken, st->aa_tried, st->aa_resets, st->predicted_first, st->predicted_last,
                st->energy_before/fmax(isometric, 1e-300), st->energy_after/fmax(isometric, 1e-300), st->seconds);
    return rc;
}

static int ala_slim(Arena_T arena, AlaSystem *s, double *uv, int iterations, double tolerance, AlaSlimStats *st)
{
    return ala_slim_work(arena,s,uv,iterations,tolerance,st,NULL);
}

/* ---- (2026-11-16, lqa5, vesuvius-c-16) the qualification's feasible local step ------------------------------------------
 * A qualification solve can end with a face the audit refuses held where it is.  The solve-start guards
 * (ala_source_preserved: an in-band face stays inside the 25% band, a face outside it gets no worse on either side, a chart
 * keeps min(90%, its start) of its area inside the 10% band) are active at the start -- earlier solves left the layout on
 * them -- and the global SLIM direction crosses one of them at first order, so its line search refuses every step.
 * PHerc1545 10^3: "101 charts: 97 trial steps refused by source metric bounds", mean step 0, and three certified leaves'
 * faces at sigma 0.61-1.43 kept their singular values to 8 digits through every glue, polish and qualification solve.
 * ala_fix_relax moves one vertex at a time -- each vertex of a face outside the 25% band and every vertex of the faces
 * around those -- by a compass search over ALA_RELAX_DIRS directions and halving steps on the solve's own weighted energy
 * (the faces around the vertex with their weights and source barriers, and the witness rows through it), and accepts only a
 * move that lowers that energy and keeps every guard above on the faces it changes.  Each accepted move is feasible by
 * construction, so the layout keeps the solve's certificate; sweeps repeat while a move is taken, at most `sweeps`.  The
 * user, 2026-11-16: "Make the layer assembly pass" -- with no cut and no tear.  Returns the moves; out[0] / out[1] = faces
 * outside the 25% band before / after, out[2] = the sweeps run. */
enum { ALA_RELAX_DIRS = 16, ALA_RELAX_STEPS = 64 };

/* one face's term of ala_energy */
static double ala_face_energy(const AlaSystem *s, const double *uv, size_t t)
{
    double gx[3], gy[3], j[4]; ala_gradients(s->metric+t, gx, gy); ala_jacobian(uv, s->faces+3*t, gx, gy, j);
    double det = j[0]*j[3]-j[1]*j[2]; if (!(det > 0)) return INFINITY;
    double fro = j[0]*j[0]+j[1]*j[1]+j[2]*j[2]+j[3]*j[3];
    double A = s->metric[t].area*(s->weight ? s->weight[t] : 1);
    double e = A*fro*(1+1/(det*det));
    if (s->preserve_source_metric && s->source_metric_barrier > 0) {
        double hi = .5*(hypot(j[0]+j[3], j[2]-j[1])+hypot(j[0]-j[3], j[2]+j[1]));
        double lo = det/hi, coefficient, radius = ala_source_barrier_radius(s, t);
        e += A*s->source_metric_barrier*(ala_source_barrier(radius, lo, &coefficient)+ala_source_barrier(radius, hi, &coefficient));
    }
    if (s->fib_w && s->fib_w[t] > 0) {
        double c = s->fib_dir[2*t], sn = s->fib_dir[2*t+1], mx = j[0]*c+j[1]*sn, my = j[2]*c+j[3]*sn, q = mx*mx+my*my;
        if (q > 0) e += A*s->fib_w[t]*4*mx*mx*my*my/(q*q);
    }
    return isfinite(e) ? e : INFINITY;
}

/* one witness row's term of ala_energy */
static double ala_row_energy(const AlaSystem *s, const double *uv, size_t r)
{
    const AlaRow *w = s->row+r; double ru = 0, rv = 0;
    for (int k = 0; k < 4; k++) { ru += w->c[k]*uv[2*(size_t)w->v[k]]; rv += w->c[k]*uv[2*(size_t)w->v[k]+1]; }
    return s->seam_weight*w->w*(ru*ru+rv*rv);
}

/* ala_source_preserved's face rule against the solve-start bounds; *good = inside the 10% band now */
static int ala_face_guard(const AlaSystem *s, const double *uv, size_t t, int *good)
{
    double lo, hi; *good = 0;
    if (!ala_source_metric(s, uv, t, &lo, &hi)) return 0;
    const double *b = s->source_metric_bounds+2*t;
    if (AsmMetric_within25(b[0], b[1])) { if (!AsmMetric_within25(lo, hi)) return 0; }
    else if (!AsmMetric_face_preserved(b[0], b[1], lo, hi)) return 0;
    *good = AsmMetric_within10(lo, hi);
    return 1;
}

/* the vertex k of row r, unless an earlier term of the row names the same vertex (each row counted once per vertex) */
static int ala_row_term_first(const AlaRow *w, int k)
{
    if (w->c[k] == 0) return 0;
    for (int q = 0; q < k; q++) if (w->c[q] != 0 && w->v[q] == w->v[k]) return 0;
    return 1;
}

static size_t ala_fix_relax(Arena_T arena, const AlaSystem *s, double *uv, int sweeps, size_t out[3])
{
    out[0] = out[1] = out[2] = 0;
    if (!s->source_metric_bounds || !s->nf || !s->nv) return 0;
    Arena_Mark mark = Arena_save(arena);
    size_t nv = s->nv, nf = s->nf, moves = 0;
    /* vertex -> faces, vertex -> rows (CSR) */
    size_t *vf_first = ARENA_CALLOC(arena, nv+1, sizeof *vf_first), *vr_first = ARENA_CALLOC(arena, nv+1, sizeof *vr_first);
    for (size_t t = 0; t < nf; t++) for (int k = 0; k < 3; k++) vf_first[(size_t)s->faces[3*t+(size_t)k]+1]++;
    for (size_t r = 0; r < s->rows; r++) for (int k = 0; k < 4; k++) if (ala_row_term_first(s->row+r, k)) vr_first[(size_t)s->row[r].v[k]+1]++;
    for (size_t v = 0; v < nv; v++) { vf_first[v+1] += vf_first[v]; vr_first[v+1] += vr_first[v]; }
    size_t *vf = ARENA_ALLOC(arena, (vf_first[nv] ? vf_first[nv] : 1)*sizeof *vf);
    size_t *vr = ARENA_ALLOC(arena, (vr_first[nv] ? vr_first[nv] : 1)*sizeof *vr);
    size_t *fill = ARENA_ALLOC(arena, nv*sizeof *fill);
    memcpy(fill, vf_first, nv*sizeof *fill);
    for (size_t t = 0; t < nf; t++) for (int k = 0; k < 3; k++) vf[fill[(size_t)s->faces[3*t+(size_t)k]]++] = t;
    memcpy(fill, vr_first, nv*sizeof *fill);
    for (size_t r = 0; r < s->rows; r++) for (int k = 0; k < 4; k++) if (ala_row_term_first(s->row+r, k)) vr[fill[(size_t)s->row[r].v[k]]++] = r;
    /* the chart rule's bookkeeping, in ala_source_preserved's label order: per chart its area, start-good and good area */
    const int32_t *lab = s->source_face_chart;
    size_t nlab = 0, *face_lab = NULL; double *c_area = NULL, *c_before = NULL, *c_now = NULL;
    uint8_t *face_good = ARENA_CALLOC(arena, nf, 1);
    for (size_t t = 0; t < nf; t++) { double lo, hi; face_good[t] = (uint8_t)(ala_source_metric(s, uv, t, &lo, &hi) && AsmMetric_within10(lo, hi)); }
    if (lab) {
        face_lab = ARENA_ALLOC(arena, nf*sizeof *face_lab);
        for (size_t t = 0; t < nf; t++) { if (!t || lab[t] != lab[t-1]) nlab++; face_lab[t] = nlab-1; }
        c_area = ARENA_CALLOC(arena, nlab, sizeof *c_area); c_before = ARENA_CALLOC(arena, nlab, sizeof *c_before);
        c_now = ARENA_CALLOC(arena, nlab, sizeof *c_now);
        for (size_t t = 0; t < nf; t++) {
            double a = s->metric[t].area; size_t l = face_lab[t]; c_area[l] += a;
            if (AsmMetric_within10(s->source_metric_bounds[2*t], s->source_metric_bounds[2*t+1])) c_before[l] += a;
            if (face_good[t]) c_now[l] += a;
        }
    }
    /* the vertices to move: those of each face outside the 25% band -- and (lqa6) of each face outside the 10% band in a chart
     * under 90% of its area inside it, the audit's other refusal -- and of every face around them */
    uint8_t *target = ARENA_CALLOC(arena, nv, 1);
    size_t aimed = 0;
    for (size_t t = 0; t < nf; t++) {
        double lo, hi;
        int in25 = ala_source_metric(s, uv, t, &lo, &hi) && AsmMetric_within25(lo, hi), ten = 0;
        if (in25 && lab && ASM_LAYER_FIX_RELAX_BAND10) {
            size_t l = face_lab[t];
            ten = c_area[l] > 0 && c_now[l] < ASM_CHART_WITHIN10_MIN_FRACTION*c_area[l]-32*DBL_EPSILON*c_area[l] && !AsmMetric_within10(lo, hi);
        }
        if (in25 && !ten) continue;
        if (!in25) out[0]++;
        aimed++;
        for (int k = 0; k < 3; k++) {
            size_t v = (size_t)s->faces[3*t+(size_t)k];
            for (size_t q = vf_first[v]; q < vf_first[v+1]; q++) for (int k2 = 0; k2 < 3; k2++) target[(size_t)s->faces[3*vf[q]+(size_t)k2]] = 1;
        }
    }
    if (!aimed) { Arena_restore(arena, mark); return 0; }
    double dirs[2*ALA_RELAX_DIRS];
    for (int k = 0; k < ALA_RELAX_DIRS; k++) {
        double a = 2*3.14159265358979323846*k/ALA_RELAX_DIRS; dirs[2*k] = cos(a); dirs[2*k+1] = sin(a);
    }
    int *good_new = ARENA_ALLOC(arena, (vf_first[nv] ? vf_first[nv] : 1)*sizeof *good_new);
    for (int sweep = 0; sweep < sweeps; sweep++) {
        size_t moved = 0; out[2] = (size_t)sweep+1;
        for (size_t v = 0; v < nv; v++) {
            if (!target[v] || vf_first[v] == vf_first[v+1]) continue;
            double scale = 0;
            for (size_t q = vf_first[v]; q < vf_first[v+1]; q++) scale += s->metric[vf[q]].length;
            scale /= (double)(vf_first[v+1]-vf_first[v]);
            if (!(scale > 0) || !isfinite(scale)) continue;
            double x0 = uv[2*v], y0 = uv[2*v+1], e0 = 0;
            for (size_t q = vf_first[v]; q < vf_first[v+1]; q++) e0 += ala_face_energy(s, uv, vf[q]);
            for (size_t q = vr_first[v]; q < vr_first[v+1]; q++) e0 += ala_row_energy(s, uv, vr[q]);
            if (!isfinite(e0)) continue;
            double step = .25*scale;
            for (int it = 0; it < ALA_RELAX_STEPS && step > 1e-7*scale; it++) {
                double best_e = e0, bx = x0, by = y0; int found = 0;
                for (int k = 0; k < ALA_RELAX_DIRS; k++) {
                    uv[2*v] = x0+step*dirs[2*k]; uv[2*v+1] = y0+step*dirs[2*k+1];
                    double e = 0;
                    for (size_t q = vf_first[v]; q < vf_first[v+1] && isfinite(e); q++) e += ala_face_energy(s, uv, vf[q]);
                    if (!(e < best_e)) continue;
                    for (size_t q = vr_first[v]; q < vr_first[v+1]; q++) e += ala_row_energy(s, uv, vr[q]);
                    if (!(e < best_e-1e-12*fabs(best_e))) continue;
                    int ok = 1;
                    for (size_t q = vf_first[v]; q < vf_first[v+1] && ok; q++) ok = ala_face_guard(s, uv, vf[q], good_new+(q-vf_first[v]));
                    for (size_t q = vf_first[v]; q < vf_first[v+1] && ok && lab; q++) {   /* the chart rule, per chart touched */
                        size_t l = face_lab[vf[q]]; double now = c_now[l];
                        for (size_t q2 = vf_first[v]; q2 < vf_first[v+1]; q2++) if (face_lab[vf[q2]] == l)
                            now += ((double)good_new[q2-vf_first[v]]-(double)face_good[vf[q2]])*s->metric[vf[q2]].area;
                        ok = !(now < fmin(ASM_CHART_WITHIN10_MIN_FRACTION*c_area[l], c_before[l])-32*DBL_EPSILON*c_area[l]);
                    }
                    if (!ok) continue;
                    best_e = e; bx = uv[2*v]; by = uv[2*v+1]; found = 1;
                }
                uv[2*v] = bx; uv[2*v+1] = by;
                if (!found) { step *= .5; continue; }
                for (size_t q = vf_first[v]; q < vf_first[v+1]; q++) {   /* commit the chart rule's bookkeeping */
                    int g = 0; ala_face_guard(s, uv, vf[q], &g);
                    if (lab && g != face_good[vf[q]]) c_now[face_lab[vf[q]]] += ((double)g-(double)face_good[vf[q]])*s->metric[vf[q]].area;
                    face_good[vf[q]] = (uint8_t)g;
                }
                x0 = bx; y0 = by; e0 = best_e; moves++; moved++;
            }
        }
        if (!moved) break;
    }
    for (size_t t = 0; t < nf; t++) { double lo, hi; if (!(ala_source_metric(s, uv, t, &lo, &hi) && AsmMetric_within25(lo, hi))) out[1]++; }
    Arena_restore(arena, mark);
    return moves;
}

/* ---- one group ---------------------------------------------------------------- */

/* (2026-11-17, lqa13) a joined seam at a chart the re-seed fitted from its leaf: the relation, its two charts, which ends
 * were fitted, and the witness RMS after the fits (vox) -- how hard the seam pulls the leaf away from its flat shape */
typedef struct AlaFitSeam { size_t rel; int32_t a, b; uint8_t fitted_a, fitted_b; double rms; } AlaFitSeam;

/* (2026-11-18, lqa19) a joined seam between two charts in the layout a free piece job ends on: its relation, charts, witness
 * RMS (vox) and whether it passes the audit's witness test */
typedef struct AlaEndSeam { size_t rel; int32_t a, b; double rms; uint8_t pass; } AlaEndSeam;

/* (lqa13) one join the free piece pass cut, for layer_free_piece_cuts.csv: kind 0 = an overlap separation (minimum cut),
 * 1 = the last resort; the attempt (level) or round; the piece (its index and charts); the chart outside the band and the
 * seam's witness RMS after the fit (last resort); kept 1 = the piece was kept, 0 = joined again */
typedef struct AlaCutRecord { size_t rel, piece, piece_charts; double rms; int32_t out_chart; int kind, when, kept; } AlaCutRecord;

/* (lqa17) one cone slit, for layer_cone_slits.csv: the chart, its slit number, the cone (chart vertex and source vertex), its
 * angle defect (rad), the path's edges and 3-D length, kept (the chart came inside with it) or put back */
typedef struct AlaConeSlit { size_t chart, vertex, edges; int slit, vid, kept, child; double defect, length; } AlaConeSlit;

static int ala_cut_record_add(AlaCutRecord **v, size_t *n, size_t *cap, AlaCutRecord r)
{
    if (*n == *cap) {
        size_t grow = *cap ? 2**cap : 64; AlaCutRecord *p = realloc(*v, grow*sizeof *p);
        if (!p) return -1;
        *v = p; *cap = grow;
    }
    (*v)[(*n)++] = r;
    return 0;
}

typedef struct AlaJob {
    size_t first, count;          /* charts: order[first .. first+count) */
    int polish;                   /* 1 = the follow-up pass on a glued group: no seed, converge, evict */
    int solo;                     /* 1 = a lone chart outside the metric certificate: SLIM alone, its intra-chart cuts its seams */
    int fix;                      /* with polish: the qualification pass's solve, which only measures (the case cuts out) */
    int band10;                   /* (2026-11-16, lqa3) fix: weigh the 10% band too in charts refused for it (ala_fix_chart_weights) */
    int barrier_audit;            /* (2026-11-16, lqa4) fix: a refused chart's faces get the audit's 25% barrier (AlaSystem.barrier_outer) */
    int relax;                    /* (2026-11-16, lqa5) fix: the feasible local step after the solve (ala_fix_relax) */
    size_t relax_moves, relax_bad_before, relax_bad_after;   /* its moves; faces outside the 25% band before / after it */
    int free_solve;               /* (2026-11-16, lqa10) FIX_REFINE: no source-metric guard or barrier, reweighted rounds (ala_free_solve) */
    size_t free_rounds;           /* its solves */
    int reseed;                   /* (2026-11-17, lqa12) charts AlaShared.reseed marks are fitted rigidly to the rest first (FIX_RESEED) */
    size_t reseeded, reseed_unfit, reseed_flipped;   /* charts fitted; left unfitted (no seam to a fitted chart); faces flipped after */
    double reseed_rms;            /* the largest RMS of a fitted chart's witness residuals after its fit (layout units = vox) */
    size_t reseed_worst_rel;      /* (2026-11-17, lqa13) the joined seam a fitted leaf fits worst (its relation; SIZE_MAX = none) */
    double reseed_worst_rms;      /* and that seam's witness RMS after the fit (vox), for the log */
    struct AlaFitSeam *fit_seams; /* (lqa13) the joined seams at a fitted leaf, their witness RMS after the fits (malloc'd; */
    size_t n_fit_seams;           /*  freed with contact): FIX_LAST_CUT cuts among those of a chart still outside */
    struct AlaEndSeam *end_seams; /* (lqa18/19) free solves: every joined seam between two charts in the job's final layout, its */
    size_t n_end_seams;           /*  witness RMS and whether it passes (malloc'd; freed with contact) */
    size_t released_rows;         /* fix: witness rows released at faces outside the margin band */
    /* results */
    size_t band10_charts;         /* fix: charts whose faces outside the 10% band were weighed */
    size_t barrier_charts;        /* fix: refused charts whose faces had the 25% barrier */
    int ok, solved, failed_solve, reverted;
    size_t rows, seams, failing_seams, unseated, bad_charts, contact_pairs, split_pairs, deferred_pairs, self_pairs, evicted;
    size_t unmeasured;            /* triangle pairs whose material test could not finish: contacts a lower bound */
    double area, split_area, deferred_area, self_area, seconds; AlaSlimStats slim;
    /* malloc'd by the worker, released by the case after the round: the chart
     * pairs in material contact (key a << 32 | b; triangle pairs; area; split)
     * and the charts outside the metric certificate (chart, lowest and highest
     * singular value, area share within 10% and within 25%) */
    int64_t *contact; double *contact_area; uint8_t *contact_split; size_t *contact_count; size_t n_contact;
    double *bad; size_t n_bad;
} AlaJob;

typedef struct AlaShared {
    AsmRun *run; const size_t *order; const uint8_t *join;
    uint8_t *drop_rel;            /* [n_rels]: joined seams the solve could not close */
    uint8_t *detach;              /* [n_charts]: charts no active seam reaches */
    const AlaTouch *touch;        /* (2026-10-27) every relation per chart, for the evictions; NULL = built per call */
    const uint8_t *reseed;        /* (2026-11-17, lqa12) [n_charts]: a chart whose layout is fresh (its certified leaf), fitted rigidly
                                   * to the job's other charts along the active seams before the solve; NULL = none */
} AlaShared;

/* (2026-11-16, lqa3, vesuvius-c-16) The qualification solve's face weights for one chart, on the audit's own rejection rule
 * (asm_audit.c and the chart certificate apa_chart_metric: a face outside the 25% band refuses the chart, and so does a
 * chart under 90% of its area inside the 10% band).  out[t] = FIX_FACE_WEIGHT for a face outside the margin band
 * (1 +- FIX_FACE_BAND, inside the 25% band), and -- when band10 and the chart is under 90% of its area inside the 10% band,
 * with no connection ratio (that certificate has no 10% rule) -- for a face outside the 10% band too; 1 otherwise.  The
 * user, 2026-11-16: "obviously the band we fix on should be the same as the band we reject on".  lo / hi / area: the
 * chart's n faces' singular values and areas.  Returns 1 when the 10% band weighed the chart. */
static int ala_fix_chart_weights(const double *lo, const double *hi, const double *area, size_t n, double ratio, int band10,
                                 double *out)
{
    double total = 0, good = 0;
    for (size_t t = 0; t < n; t++) { total += area[t]; if (AsmMetric_within10(lo[t], hi[t])) good += area[t]; }
    int ten = band10 && !(ratio > 1) && total > 0 && good < ASM_CHART_WITHIN10_MIN_FRACTION*total-32*DBL_EPSILON*total;
    for (size_t t = 0; t < n; t++) {
        int outside = !(lo[t] >= 1-ASM_LAYER_FIX_FACE_BAND && hi[t] <= 1+ASM_LAYER_FIX_FACE_BAND) ||
                      (ten && !AsmMetric_within10(lo[t], hi[t]));
        out[t] = outside ? ASM_LAYER_FIX_FACE_WEIGHT : 1;
    }
    return ten;
}





static int ala_dump_group(AsmField *f, size_t charts, const size_t *unmeasured, size_t n_unmeasured, const char *path)
{
    int32_t *material = NULL;
    if (AsmField_contact_material(f, &material)) material = NULL;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint64_t head[5] = {(uint64_t)f->nv, (uint64_t)f->nf, (uint64_t)charts, material ? 1u : 0u, (uint64_t)n_unmeasured};
    int io = fwrite("ALAGRP02", 1, 8, fp) == 8;
    io &= fwrite(head, sizeof head, 1, fp) == 1;
    io &= fwrite(f->uv, sizeof *f->uv, 2*f->nv, fp) == 2*f->nv;
    io &= fwrite(f->xyz, sizeof *f->xyz, 3*f->nv, fp) == 3*f->nv;
    io &= fwrite(f->faces, sizeof *f->faces, 3*f->nf, fp) == 3*f->nf;
    io &= fwrite(f->face_chart, sizeof *f->face_chart, f->nf, fp) == f->nf;
    if (material) io &= fwrite(material, sizeof *material, f->nv, fp) == f->nv;
    for (size_t i = 0; i < 2*n_unmeasured; i++) { uint64_t v = (uint64_t)unmeasured[i]; io &= fwrite(&v, sizeof v, 1, fp) == 1; }
    if (fclose(fp)) io = 0;
    return io ? 0 : -1;
}

extern int AsmContacts_measure_layer(AsmContacts *,const double *,AsmContactVisit,void *,
                                     AsmContactStats *,void (*)(size_t,size_t));
/* A final solver step is followed by several potentially long checks.
 * These markers are on the owner thread, outside the worker kernels. */
static void arc_stage(const char *part)
{
    ArcJob *a=arc_active;
    if(!a || !a->report_phases)return;
    a->last=ves_clock_sec();
    fprintf(stderr,"[layer phase] batch=%zu rank=%zu call=%zu part=%s elapsed=%.3f\n",
            arc_batch.index,a->rank,a->calls,part,a->last-a->began);
    fflush(stderr);
}
static void ala_overlap_tick(size_t done,size_t total)
{
    ArcJob *a=arc_active;
    if(!a || !a->report_phases)return;
    a->last=ves_clock_sec();
    fprintf(stderr,"[layer phase] batch=%zu rank=%zu call=%zu part=contact-walk leaves=%zu/%zu elapsed=%.3f\n",
            arc_batch.index,a->rank,a->calls,done,total,a->last-a->began);
    fflush(stderr);
}
/* For the worker's stable equal-key order, add to each chart pair as its
 * triangles arrive. Rehashing only moves complete doubles. Equal-key
 * terms are never sorted, distributed, combined or reassociated.
 * The final qsort orders distinct integer keys only. */
typedef struct {int64_t key;double area;size_t count;} AlaPairSum;
typedef struct {
    const AsmField *f;
    AlaPairSum *slots;
    size_t n,cap,hits,last;
    int failed;
} AlaPairSums;
static int ala_reserve_pairs(AlaPairSums *s)
{
    if(s->cap>SIZE_MAX/2/sizeof(AlaPairSum)) return 0;
    size_t cap=s->cap?2*s->cap:1024;
    AlaPairSum *next=calloc(cap,sizeof *next);
    if(!next)return 0;
    for(size_t i=0;i<s->cap;i++)if(s->slots[i].count){
        size_t j=ala_pair_slot((uint64_t)s->slots[i].key)&(cap-1);
        while(next[j].count) j=(j+1)&(cap-1);
        next[j]=s->slots[i];
    }
    free(s->slots);s->slots=next;s->cap=cap;s->last=0;
    return 1;
}
static void ala_sum_contact(void *context,size_t a,size_t b,double area)
{
    AlaPairSums *s=context;
    if(s->failed) return;
    const int32_t *chart=s->f->face_chart;
    int64_t key=ala_pair_key((size_t)chart[a],(size_t)chart[b]);
    if(!s->cap || s->n>=s->cap-s->cap/4){
        if(!ala_reserve_pairs(s)){s->failed=1;return;}
    }
    size_t j=s->last;
    if(!s->slots[j].count || s->slots[j].key!=key){
        j=ala_pair_slot((uint64_t)key)&(s->cap-1);
        while(s->slots[j].count && s->slots[j].key!=key) j=(j+1)&(s->cap-1);
        if(!s->slots[j].count){s->slots[j].key=key;s->n++;}
        s->last=j;
    }
    s->slots[j].area+=isfinite(area)?area:0.;
    s->slots[j].count++;s->hits++;
}
static int ala_pair_sum_order(const void *a,const void *b)
{
    int64_t x=((const AlaPairSum*)a)->key,y=((const AlaPairSum*)b)->key;
    return (x>y)-(x<y);
}
static int ala_order_sums(AlaPairSums *s,size_t expected)
{
    size_t n=0,hits=0;
    if(s->failed || s->hits!=expected)return 0;
    for(size_t k=0;k<s->cap;k++){
        const AlaPairSum r=s->slots[k];
        if(!r.count)continue;
        hits+=r.count;
        s->slots[n++]=r;
    }
    if(n!=s->n || hits!=expected)return 0;
    if(n>1)qsort(s->slots,n,sizeof *s->slots,ala_pair_sum_order);
    return 1;
}
typedef struct AlaContactCtx { const AsmField *f; size_t pairs; int64_t *keys; double *area; size_t n, cap; } AlaContactCtx;
static void ala_contact(void *context, size_t a, size_t b, double area)
{
    AlaContactCtx *c = context; c->pairs++;
    if (c->n == c->cap) {
        size_t cap = c->cap ? 2*c->cap : 256;
        int64_t *k = realloc(c->keys, cap*sizeof *k); if (k) c->keys = k;
        double *w = realloc(c->area, cap*sizeof *w); if (w) c->area = w;
        if (k && w) c->cap = cap;
    }
    if (c->n < c->cap) {
        c->keys[c->n] = ala_pair_key((size_t)c->f->face_chart[a], (size_t)c->f->face_chart[b]);
        c->area[c->n++] = isfinite(area) ? area : 0;
    }
}
typedef struct AlaKeyArea { int64_t key; double area; } AlaKeyArea;
static int ala_key_area_order(const void *x, const void *y)
{ int64_t a = ((const AlaKeyArea *)x)->key, b = ((const AlaKeyArea *)y)->key; return (a > b)-(a < b); }

typedef struct AlaQualification {
    AsmField *field; const uint8_t *active; const size_t *charts; size_t count;
    double connection_metric_ratio;
} AlaQualification;

static int ala_group_source_qualified(const AlaQualification *q)
{
    AsmField *f=q->field;
    for(size_t k=0;k<q->count;k++){
        size_t c=q->charts[k];
        if(!(q->connection_metric_ratio>1)){if(!apa_chart_metric(f,c))return 0;continue;}
        size_t first=f->face_offset[c];if(first==SIZE_MAX)return 0;
        for(size_t i=0;i<f->run->charts[c].nf;i++){
            size_t t=first+i;double j[4],lo,hi,det;AsmField_face(f,t,f->uv,j,&lo,&hi,&det);
            if(!UvGuard_positive(f->uv,f->faces+3*t) || !AsmMetric_connection_bound(lo,hi,q->connection_metric_ratio))return 0;
        }
    }
    for(size_t s=0;s<f->n_seams;s++)if(q->active[s]) {
        AsmSeamMeasure measured;AsmField_seam(f,s,f->uv,&measured);
        if(!measured.pass)return 0;
    }
    return 1;
}

/* (2026-10-29) an ordinary proposal that CLOSED the group's seams: at least one active seam, at most
 * ASM_LAYER_SOURCE_WARM_SEAM_FAIL of them failing, every face oriented -- a better start for the guarded solve than the
 * glued layout, however distorted (the guarded solve never makes a face worse than its start, and the overlaps of wraps
 * joined through some path are then measured on a converged layout).  Measured on the full PHerc0306B 32^3 first pass:
 * the refused proposals of the largest groups (up to 4,672 charts) failed 0-28 of their thousands of seams, with 0.002% to
 * 22.8% of the area outside the 25% band; the cold restarts dropped their seams by the thousand. */
static double ala_warm_fail = ASM_LAYER_SOURCE_WARM_SEAM_FAIL;   /* (2026-12-25, vesuvius-c-a0) VESUVIUS_LAYER_WARM_FAIL, read once per case */
static int ala_source_steps[2] = {ASM_LAYER_SLIM_ITERS, ASM_LAYER_SOURCE_SLIM_ITERS};   /* VESUVIUS_LAYER_STEPS="ordinary,guarded" */
static void ala_steps_read(const char *env, int steps[2])
{
    int a = 0, b = 0, end = 0; steps[0] = ASM_LAYER_SLIM_ITERS; steps[1] = ASM_LAYER_SOURCE_SLIM_ITERS;
    if (env && sscanf(env, "%d,%d%n", &a, &b, &end) == 2 && !env[end] && a > 0 && b > 0 && a <= 1000 && b <= 1000) { steps[0] = a; steps[1] = b; }
}
static int ala_group_source_near(const AlaQualification *q)
{
    AsmField *f=q->field; size_t seams=0,failing=0;
    for(size_t k=0;k<q->count;k++){
        size_t c=q->charts[k],first=f->face_offset[c];if(first==SIZE_MAX)return 0;
        for(size_t i=0;i<f->run->charts[c].nf;i++)if(!UvGuard_positive(f->uv,f->faces+3*(first+i)))return 0;
    }
    for(size_t s=0;s<f->n_seams;s++)if(q->active && q->active[s]) {
        AsmSeamMeasure measured;AsmField_seam(f,s,f->uv,&measured);
        seams++;failing+=!measured.pass;
    }
    return seams>0 && (double)failing<=ala_warm_fail*(double)seams;
}

static int ala_group_contacts_qualified(AsmField *f,int (*build_contacts)(AsmField *))
{
    /* A temporary field borrows immutable sources and current UVs. Its tree
     * and material aliases die with this scratch arena after each decision;
     * the worker's final contact report is built independently as before. */
    Arena_T scratch=Arena_new();AsmField trial=*f;trial.arena=scratch;trial.contacts=NULL;int ok=0;
    TRY
        AsmContactStats measured={0};ok=!build_contacts(&trial) &&
            !AsmContacts_measure(trial.contacts,trial.uv,NULL,NULL,NULL,&measured) && measured.complete && !measured.pairs;
    FINALLY
        /* Construction and measurement can both raise. The saved owner is
         * unchanged across setjmp; the partially constructed trial is not. */
        Arena_dispose(&scratch);
    END_TRY;
    return ok;
}

static int ala_group_qualified(void *context)
{
    AlaQualification *q=context;
    return ala_group_source_qualified(q) && ala_group_contacts_qualified(q->field,AsmField_build_contacts);
}

/* An ordinary proposal remains entirely in the private field. It may enter
 * the existing contact-resolution path only after every original face,
 * chart certificate and active canonical seam passes. This is not final
 * geometry qualification: contacts are measured/resolved by the caller and
 * the final packed layout is independently audited before continuation. */
static int ala_double_order(const void *x, const void *y)
{ double a = *(const double *)x, b = *(const double *)y; return (a > b)-(a < b); }

/* (2026-10-29) what the source certificate refused in an ordinary proposal: the charts that fail (a face outside the 25%
 * band, or under 90% of the area within 10%), the out-of-band faces' 3-D shape (smallest altitude of the rest triangle)
 * and whether they touch a chart boundary, and the failing seams -- measured before the proposal is discarded */
static void ala_refusal_report(const AlaQualification *q)
{
    const AsmField *f = q->field; const AsmRun *run = f->run;
    size_t charts_bad = 0, charts_w10 = 0, out = 0, out_boundary = 0, out_sliver = 0, seams = 0, seams_bad = 0, n_alt = 0, cap = 1 << 16;
    double out_area = 0, total_area = 0, *alt = malloc(cap*sizeof *alt);
    for (size_t k = 0; k < q->count; k++) {
        size_t c = q->charts[k], first = f->face_offset[c]; if (first == SIZE_MAX) continue;
        const AsmChart *ch = run->charts+c; double area = 0, good = 0; size_t bad = 0;
        for (size_t i = 0; i < ch->nf; i++) {
            size_t t = first+i; double j[4], lo, hi, det; AsmField_face(f, t, f->uv, j, &lo, &hi, &det);
            const AsmMetricFace *m = f->metric+t; area += m->area;
            if (AsmMetric_within10(lo, hi)) good += m->area;
            if (UvGuard_positive(f->uv, f->faces+3*t) && AsmMetric_within25(lo, hi)) continue;
            bad++; out++; out_area += m->area;
            double l2 = hypot(m->along, m->height), l3 = hypot(m->length-m->along, m->height);
            double lmax = fmax(m->length, fmax(l2, l3)), h = lmax > 0 ? m->length*m->height/lmax : 0;
            if (alt && n_alt < cap) alt[n_alt++] = h;
            out_sliver += h < .25;
            int touches = 0;
            for (int q2 = 0; q2 < 3 && ch->boundary; q2++) {
                size_t v = (size_t)f->faces[3*t+(size_t)q2]-f->vertex_offset[c];
                if (v < ch->nv && ch->boundary[v]) touches = 1;
            }
            out_boundary += (size_t)touches;
        }
        total_area += area;
        if (bad || good < ASM_CHART_WITHIN10_MIN_FRACTION*area) charts_bad++;
        if (!bad && good < ASM_CHART_WITHIN10_MIN_FRACTION*area) charts_w10++;
    }
    for (size_t s = 0; s < f->n_seams; s++) if (q->active[s]) {
        AsmSeamMeasure measured; AsmField_seam((AsmField *)f, s, f->uv, &measured);
        seams++; seams_bad += !measured.pass;
    }
    double p10 = 0, p50 = 0, p90 = 0;
    if (alt && n_alt) {
        qsort(alt, n_alt, sizeof *alt, ala_double_order);
        p10 = alt[n_alt/10]; p50 = alt[n_alt/2]; p90 = alt[(9*n_alt)/10];
    }
    free(alt);
    fprintf(stderr, "[layer source refusal] %zu charts, %zu vertices: %zu charts fail (%zu only on the 90%%-within-10%% rule); %zu faces "
            "outside the 25%% band (%.4f%% of the area; %zu touch a chart boundary, %zu have a 3-D altitude under 0.25 vox; altitude "
            "p10/p50/p90 %.3f/%.3f/%.3f vox); %zu of %zu active seams fail\n", q->count, f->nv, charts_bad, charts_w10, out,
            100*out_area/fmax(total_area, 1e-300), out_boundary, out_sliver, p10, p50, p90, seams_bad, seams);
}

#include "asm_layer_firm.inc"

static int ala_source_solve_work(Arena_T arena,AlaSystem *system,double *uv,int iterations,double tolerance,
                            const AlaQualification *qualification,AlaSlimStats *stats, SparseFactor_T *shared)
{
    double *before=ARENA_ALLOC(arena,2*system->nv*sizeof *before);memcpy(before,uv,2*system->nv*sizeof *before);
    Arena_Mark mark=Arena_save(arena);AlaSystem ordinary=*system;AlaSlimStats proposed;
    ordinary.preserve_source_metric=0;ordinary.source_metric_barrier=0;ordinary.source_metric_bounds=NULL;
    ordinary.source_face_chart=NULL;ordinary.source_qualified=NULL;ordinary.source_qualification_context=NULL;
    int result=ala_slim_work(arena,&ordinary,uv,ala_source_steps[0],tolerance,&proposed,shared);
    arc_stage("ordinary-certificate");
    int accepted=!result && ala_group_source_qualified(qualification);
    if(!result && !accepted && system->nv>=ASM_LAYER_SLIM_LOG_VERTICES)ala_refusal_report(qualification);
    if(!result && !accepted && ala_firm_rounds && !(qualification->connection_metric_ratio>1))   /* (2026-12-25, FIRM) */
        accepted=ala_firm_solve(arena,&ordinary,uv,qualification,tolerance,&proposed,shared);
    /* Only scratch storage postdates the mark. The original and
     * guarded phases have the same faces and active witness rows. */
    Arena_restore(arena,mark);
    if(result && shared && *shared) Sparse_factor_free(shared);
    if(accepted) {*stats=proposed;stats->source_ordinary_tried=stats->source_ordinary_accepted=1;return 0;}
    /* (2026-10-29, measured on PHerc0306B 32^3: the refused ordinary proposals of the large groups had EVERY active seam
     * passing and 1-113 faces -- 0.0000-0.02% of the area, nearly all on a chart boundary -- outside the 25% band; the
     * guarded solve restarted from the glued layout then stopped unconverged at its cap with the seams open, and the
     * open seams were dropped as tears.  The user's rule: an iterative method starts from a good point and reuses a
     * validated prior solution.)  ASM_LAYER_SOURCE_WARM_START: the guarded solve starts from the ordinary proposal; its
     * per-face bounds are taken there (no face may get worse than the proposal left it). */
    const char *warm_env=getenv("VESUVIUS_LAYER_WARM");   /* experiment-only: "0" restarts from the glued layout */
    arc_stage("guarded-start");
    int warm=ASM_LAYER_SOURCE_WARM_START && !result && !(warm_env && warm_env[0]=='0') && ala_group_source_near(qualification);
    if(!warm)memcpy(uv,before,2*system->nv*sizeof *before);
    else if(system->nv>=ASM_LAYER_SLIM_LOG_VERTICES)
        fprintf(stderr,"[layer source warm start] %zu charts, %zu vertices: the guarded solve starts from the ordinary proposal\n",
                qualification->count,system->nv);
    result=ala_slim_work(arena,system,uv,iterations,tolerance,stats,shared);
    stats->source_warm_start=warm;
    stats->source_ordinary_tried=1;return result;
}

static int ala_source_solve(Arena_T arena,AlaSystem *system,double *uv,int iterations,double tolerance,
                            const AlaQualification *qualification,AlaSlimStats *stats)
{
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
    if (system->layer_group_solve && system->nv && system->nf) {
        double begin=ves_clock_sec();
        if (ala_system_new(arena,system)) return -1;
        SparseFactor_T *owner=ARENA_CALLOC(arena,1,sizeof *owner);
        double setup=ves_clock_sec()-begin;
        int status=-1;
        TRY
            status=ala_source_solve_work(arena,system,uv,iterations,tolerance,qualification,stats,owner);
        FINALLY
            if (*owner) {
                Sparse_factor_free(owner);
                stats->factor_released=!*owner;
            }
        END_TRY;
        if (!status) stats->setup_s+=setup;
        return status;
    }
#endif
    return ala_source_solve_work(arena,system,uv,iterations,tolerance,qualification,stats,NULL);
}

/* Rigid motion of chart c's field vertices fitted to target points: pairs of
 * (source in c's current frame, target in the placed frame). */
static void ala_fit_apply(AsmField *f, size_t c, const double *src, const double *dst, size_t n)
{
    if (!n) return;
    double sc[2] = {0, 0}, tc[2] = {0, 0};
    for (size_t k = 0; k < n; k++) for (int d = 0; d < 2; d++) { sc[d] += src[2*k+(size_t)d]; tc[d] += dst[2*k+(size_t)d]; }
    for (int d = 0; d < 2; d++) { sc[d] /= (double)n; tc[d] /= (double)n; }
    double dot = 0, cross = 0;
    for (size_t k = 0; k < n; k++) {
        double sx = src[2*k]-sc[0], sy = src[2*k+1]-sc[1], tx = dst[2*k]-tc[0], ty = dst[2*k+1]-tc[1];
        dot += sx*tx+sy*ty; cross += sx*ty-sy*tx;
    }
    double th = atan2(cross, dot), co = cos(th), si = sin(th);
    size_t v0 = f->vertex_offset[c], nv = f->run->charts[c].nv;
    for (size_t v = v0; v < v0+nv; v++) {
        double x = f->uv[2*v]-sc[0], y = f->uv[2*v+1]-sc[1];
        f->uv[2*v] = co*x-si*y+tc[0]; f->uv[2*v+1] = si*x+co*y+tc[1];
    }
}

/* Gather (source in chart c, target in placed neighbours) from the active
 * witness rows: each row predicts one endpoint from the other chart's face. */
/* Ordered chart adjacency for the rigid seed and the follow-up sweeps.
 * Every selected seam appears once at each of its ends. The row order
 * inside each chart is exactly the original forward scan order. */
typedef struct ArcSeams {
    size_t *first,*id;
    size_t calls,old_visits,visits;
} ArcSeams;

static int arc_seams(Arena_T mem,const AsmField *f,const uint8_t *active,ArcSeams *s)
{
    size_t charts=f->run->n_charts;
    if(!charts || f->n_seams>SIZE_MAX/(2*sizeof(size_t)))return -1;
    s->first=ARENA_CALLOC(mem,charts+1,sizeof(size_t));
    for(size_t k=0;k<f->n_seams;++k)if(active[k]){
        const AsmFieldSeam *q=f->seams+k;
        if(q->a<0 || q->b<0 || (size_t)q->a>=charts || (size_t)q->b>=charts)return -1;
        if(q->a!=q->b){s->first[(size_t)q->a+1]++;s->first[(size_t)q->b+1]++;}
    }
    for(size_t c=0;c<charts;++c)s->first[c+1]+=s->first[c];
    size_t n=s->first[charts];
    s->id=ARENA_ALLOC(mem,(n?n:1)*sizeof(size_t));
    /* Fill in reverse order with the end cursors. Shift the starts back
       to their ordinary CSR positions. No additional chart table needed. */
    for(size_t k=f->n_seams;k>0;){
        --k;
        const AsmFieldSeam *q=f->seams+k;
        if(active[k] && q->a!=q->b){
            s->id[--s->first[(size_t)q->a+1]]=k;
            s->id[--s->first[(size_t)q->b+1]]=k;
        }
    }
    for(size_t c=0;c<charts;++c)s->first[c]=s->first[c+1];
    s->first[charts]=n;
    return 0;
}

/* Visiting a chart which has not gained a placed neighbour cannot change
 * either its count of available pairs or the failure n<3. Wake a pending
 * chart as soon as a new neighbour is placed, in the old sweep order. */
static void arc_wake(const AsmField *f,const ArcSeams *s,size_t c,uint8_t *ready)
{
    for(size_t p=s->first[c];p<s->first[c+1];++p){
        const AsmFieldSeam *q=f->seams+s->id[p];
        size_t other=(size_t)q->a==c?(size_t)q->b:(size_t)q->a;
        ready[other]=1;
    }
}
static size_t arc_fit_points(ArcSeams *index,const AsmField *f, const uint8_t *active, const uint8_t *placed, size_t c, double *src, double *dst)
{
    size_t n = 0;
    size_t head=index?index->first[c]:0,tail=index?index->first[c+1]:f->n_seams;
    if(arc_active){
        arc_active->poses++;arc_active->visits+=tail-head;arc_active->baseline+=f->n_seams;
    }
    for(size_t at=head;at<tail;at++){
        size_t s=index?index->id[at]:at;
        const AsmFieldSeam *seam = f->seams+s; if (!active[s]) continue;
        if (seam->a != (int32_t)c && seam->b != (int32_t)c) continue;
        int32_t other = seam->a == (int32_t)c ? seam->b : seam->a; if (other == (int32_t)c || !placed[other]) continue;
        for (size_t k = 0; k < seam->count; k++) {
            const AsmWitness *w = f->witness+seam->first+k; if (!w->valid) continue;
            /* direction 0: chart a's face predicts b's vertex; direction 1: b's face predicts a's vertex */
            for (int dir = 0; dir < 2; dir++) {
                int face_side_is_c = (dir == 0) == (seam->a == (int32_t)c);
                double face_pt[2] = {0, 0};
                for (int q = 0; q < 3; q++) for (int d = 0; d < 2; d++)
                    face_pt[d] += w->coefficient[dir][q]*f->uv[2*(size_t)w->vertex[dir][q]+(size_t)d];
                const double *vert = f->uv+2*(size_t)w->vertex[dir][3];
                if (face_side_is_c) { src[2*n] = face_pt[0]; src[2*n+1] = face_pt[1]; dst[2*n] = vert[0]; dst[2*n+1] = vert[1]; }
                else { src[2*n] = vert[0]; src[2*n+1] = vert[1]; dst[2*n] = face_pt[0]; dst[2*n+1] = face_pt[1]; }
                n++;
            }
        }
    }
    return n;
}


/* The old initial seating loop visited all group members on every sweep
 * even if only one new chart could be fitted. A placement wakes its
 * neighbours at the first position in the old (sweep,chart) order that
 * has yet to be reached. A ready chart cannot be enqueued twice. A failed
 * attempt is eligible again only when another neighbour becomes seated.
 * The ordinary fixed count relaxation sweeps still visit all seated charts.
 */
typedef struct ArcReady {
    uint64_t *heap;
    size_t n;
} ArcReady;

static void arc_push(ArcReady *q,uint64_t key)
{
    size_t i=q->n++;
    while(i){
        size_t parent=(i-1)/2;
        if(q->heap[parent]<=key)break;
        q->heap[i]=q->heap[parent];
        i=parent;
    }
    q->heap[i]=key;
}

static uint64_t arc_pop(ArcReady *q)
{
    uint64_t key=q->heap[0],last=q->heap[--q->n];
    if(q->n){
        size_t i=0;
        while(i<q->n/2){
            size_t child=2*i+1;
            if(child+1<q->n && q->heap[child+1]<q->heap[child])child++;
            if(last<=q->heap[child])break;
            q->heap[i]=q->heap[child];
            i=child;
        }
        q->heap[i]=last;
    }
    return key;
}

static void arc_notify(const AsmField *f,const ArcSeams *index,const uint8_t *member,
                       const uint8_t *placed,uint8_t *ready,ArcReady *q,
                       size_t c,size_t pass,int first)
{
    for(size_t k=index->first[c];k<index->first[c+1];k++){
        const AsmFieldSeam *s=f->seams+index->id[k];
        size_t other=(size_t)s->a==c?(size_t)s->b:(size_t)s->a;
        if(!member[other] || placed[other] || ready[other])continue;
        size_t sweep=pass+(!first && other<c);
        arc_push(q,((uint64_t)sweep<<32)|(uint64_t)other);
        ready[other]=1;
    }
}

static int arc_seat(Arena_T arena,AsmField *f,const size_t *order,size_t count,
                    size_t root,const uint8_t *member,const uint8_t *active,ArcSeams *index,
                    uint8_t *placed,uint8_t *ready,double *src,double *dst)
{
    if(!index || !ready || count<1024 || count>INT32_MAX ||
       count>SIZE_MAX/sizeof(uint64_t))return 0;
    for(size_t k=0;k<count;k++)
        if(order[k]>INT32_MAX || (k && order[k-1]>=order[k]))return 0;
    ArcReady q={0};
    q.heap=ARENA_ALLOC(arena,count*sizeof *q.heap);
    arc_notify(f,index,member,placed,ready,&q,root,0,1);
    while(q.n){
        uint64_t key=arc_pop(&q);
        size_t pass=(size_t)(key>>32),c=(size_t)(uint32_t)key;
        if(pass>=count)break;
        ready[c]=0;
        size_t n=arc_fit_points(index,f,active,placed,c,src,dst);
        if(n<3)continue;
        ala_fit_apply(f,c,src,dst,n);
        placed[c]=1;
        arc_notify(f,index,member,placed,ready,&q,c,pass,0);
    }
    return 1;
}

/* (2026-11-17, lqa13) The RMS of one seam's witness residuals in the field's layout: each valid row's face point on one
 * side against the vertex it predicts on the other, both directions (ala_fit_points' pairs) -- how far apart the two
 * sides of the seam lie, in layout units (vox).  0 for a seam without a valid row. */
static size_t ala_fit_points(const AsmField *f,const uint8_t *active,
                             const uint8_t *placed,size_t c,double *src,double *dst)
{
    return arc_fit_points(NULL,f,active,placed,c,src,dst);
}

static double ala_seam_rms(const AsmField *f, size_t s)
{
    const AsmFieldSeam *seam = f->seams+s;
    double ss = 0; size_t n = 0;
    for (size_t k = 0; k < seam->count; k++) {
        const AsmWitness *w = f->witness+seam->first+k; if (!w->valid) continue;
        for (int dir = 0; dir < 2; dir++) {
            double fp[2] = {0, 0};
            for (int q = 0; q < 3; q++) for (int d = 0; d < 2; d++) fp[d] += w->coefficient[dir][q]*f->uv[2*(size_t)w->vertex[dir][q]+(size_t)d];
            const double *v = f->uv+2*(size_t)w->vertex[dir][3];
            ss += (fp[0]-v[0])*(fp[0]-v[0])+(fp[1]-v[1])*(fp[1]-v[1]); n++;
        }
    }
    return n ? sqrt(ss/(double)n) : 0;
}

/* 1 when the group stays in one piece without chart c along its joins, apart
 * from parts smaller than ASM_LAYER_EVICT_AREA (an eviction must not split a
 * large group: OptCuts cuts to relieve distortion, never to lose the sheet). */
static size_t ala_group_slot(const size_t *group, size_t count, size_t c)   /* group[] ascending; SIZE_MAX if absent */
{
    size_t lo = 0, hi = count;
    while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (group[mid] < c) lo = mid+1; else hi = mid; }
    return lo < count && group[lo] == c ? lo : SIZE_MAX;
}
static int ala_evictable(Arena_T arena, const AsmRun *run, const uint8_t *join, const uint8_t *member, const size_t *group,
                         size_t count, size_t c, const AlaTouch *touch)
{
    /* (2026-10-27, vesuvius-c-22) the group's own work: group[] = its charts ascending (member[] marks the same set), and
     * each chart's joins walked from touch in relation order -- the scan's adjacency order, so the walk, its area sum
     * and the verdict are the scan's (ala_selftest_evictable_local).  Seen is per call: polish jobs run in parallel. */
    size_t nc = run->n_charts; Arena_Mark mark = Arena_save(arena);
    AlaTouch own;
    if (!touch || touch->n_charts != nc || touch->n_rels != run->n_rels) { ala_touch_build(arena, run, &own); touch = &own; }
    size_t seed = SIZE_MAX; double total = 0;
    for (size_t q = 0; q < count; q++) {
        size_t k = group[q]; if (k == c || !member[k]) continue;   /* an earlier eviction left member[] 0 */
        total += run->charts[k].area3d; if (seed == SIZE_MAX || run->charts[k].area3d > run->charts[seed].area3d) seed = k;
    }
    int ok = 1;
    if (seed != SIZE_MAX) {
        uint8_t *seen = ARENA_CALLOC(arena, count ? count : 1, 1);
        size_t *queue = ARENA_ALLOC(arena, (count ? count : 1)*sizeof *queue), head = 0, tail = 0;
        double reached = 0; seen[ala_group_slot(group, count, seed)] = 1; queue[tail++] = seed;
        while (head < tail) {
            size_t u = queue[head++]; reached += run->charts[u].area3d;
            for (size_t j = touch->first[u]; j < touch->first[u+1]; j++) {
                size_t i = touch->list[j]; const AsmRelation *r = run->rels+i;
                if (!join[i] || r->a < 0 || r->b < 0 || (size_t)r->a >= nc || (size_t)r->b >= nc || !member[r->a] || !member[r->b]) continue;
                for (int e = 0; e < 2; e++) {   /* the scan's order: r->b on a's list, then r->a on b's */
                    size_t v;
                    if (!e) { if ((size_t)r->a != u) continue; v = (size_t)r->b; }
                    else { if ((size_t)r->b != u) continue; v = (size_t)r->a; }
                    size_t sv = ala_group_slot(group, count, v);
                    if (v != c && sv != SIZE_MAX && !seen[sv] && tail < count) { seen[sv] = 1; queue[tail++] = v; }
                }
            }
        }
        ok = total-reached < ASM_LAYER_EVICT_AREA;
    }
    Arena_restore(arena, mark); return ok;
}

/* (2026-11-16, lqa10, vesuvius-c-16) FIX_REFINE's solve of a piece outside the chart certificate: SLIM to convergence
 * WITHOUT the source-metric guard and barrier -- they refuse every step that passes a face through the band on its way,
 * and a piece outside the certificate has nothing to protect: the certificate after the solve decides (slab a, lqa8:
 * chart 168929 stayed at sigma 0.34-2.18 under the guard; unguarded SLIM from that layout reached 0.92-1.02) -- in
 * rounds: each face starts at weight 1 and doubles after every solve that leaves it outside the margin band
 * (1 +- FIX_FACE_BAND), at most REFINE_WEIGHT_CAP: the audit judges every face, and a plain SLIM energy piles a cone's
 * distortion into the faces at its point.  REFINE_ROUNDS solves at most; stops at the first layout the certificate
 * takes, or when no face is outside the margin band (more rounds would solve the same). */
static int ala_free_solve_work(Arena_T arena, AlaSystem *sys, AsmField *f, const AsmRun *run, const size_t *charts, size_t count,
                          int iterations, double tolerance, AlaSlimStats *st, size_t *rounds, SparseFactor_T *shared)
{
    sys->preserve_source_metric = 0; sys->source_metric_barrier = 0; sys->barrier_outer = NULL; sys->source_metric_bounds = NULL;
    size_t nf = f->nf; (void)run;
    /* (2026-11-21, lqa27) Anderson acceleration and the predicted-decrease convergence stop for these solves only
     * (ASM_LAYER_FREE_*); VES_ASSEMBLY_FREE_ANDERSON=<m> / VES_ASSEMBLY_FREE_PLATEAU_TOL=<fraction> for an A/B (0 = off:
     * lqa26's budget-ended solves).  Cleared on return: no later solve on this system inherits them. */
    {
        int aa = ASM_LAYER_FREE_ANDERSON; double plateau = ASM_LAYER_FREE_PLATEAU_TOL;
        const char *e1 = getenv("VES_ASSEMBLY_FREE_ANDERSON"), *e2 = getenv("VES_ASSEMBLY_FREE_PLATEAU_TOL");
        if (e1 && e1[0]) { char *end = NULL; long v = strtol(e1, &end, 10); if (end && !*end && v >= 0 && v <= 64) aa = (int)v; }
        if (e2 && e2[0]) { char *end = NULL; double v = strtod(e2, &end); if (end && !*end && v >= 0 && isfinite(v)) plateau = v; }
        sys->anderson_m = aa; sys->plateau_tol = plateau;
    }
    /* the weights only grow: a face outside the margin band after a solve weighs twice as much in the next (a weight that
     * a face loses again when it comes inside makes the solves swing between two sets of faces: measured on slab a's
     * ring 632568, 48-85% of the area inside the 10% band round to round) */
    double *w = ARENA_ALLOC(arena, (nf ? nf : 1)*sizeof *w);
    for (size_t t = 0; t < nf; t++) w[t] = 1;
    sys->weight = w;
    size_t fewest = SIZE_MAX; int stall = 0; double mean_area = -1;
    for (int r = 0; r < ASM_LAYER_REFINE_ROUNDS; r++) {
        if (ala_slim_work(arena, sys, f->uv, iterations, tolerance, st,shared)) { sys->anderson_m = 0; sys->plateau_tol = 0; return -1; }
        (*rounds)++;
        int pass = 1;
        for (size_t k = 0; k < count; k++) pass &= apa_chart_metric(f, charts[k]);
        if (getenv("VESUVIUS_LAYER_REFINE_TRACE")) {   /* experiment-only: each round's measurement */
            double lo = INFINITY, hi = 0, area = 0, w10 = 0; size_t out25 = 0, flipped = 0;
            for (size_t t = 0; t < nf; t++) {
                double jj[4], l, h, det; AsmField_face(f, t, f->uv, jj, &l, &h, &det); double a = f->metric[t].area;
                lo = fmin(lo, l); hi = fmax(hi, h); area += a; if (AsmMetric_within10(l, h)) w10 += a; out25 += !AsmMetric_within25(l, h);
                flipped += !UvGuard_positive(f->uv, f->faces+3*t);
            }
            fprintf(stderr, "[layer refine trace] %zu faces, round %d: %d iterations (converged %d), sigma %.3f..%.3f, %zu outside 25%%, "
                    "%.1f%% inside 10%%, %zu flipped, certificate %s\n", nf, r, st->iterations, st->converged, lo, hi, out25,
                    area > 0 ? 100*w10/area : 0, flipped, pass ? "yes" : "no");
        }
        if (pass) break;
        size_t out = 0;
        if (mean_area < 0) { double s = 0; for (size_t t = 0; t < nf; t++) s += f->metric[t].area; mean_area = nf ? s/(double)nf : 0; }
        for (size_t t = 0; t < nf; t++) {
            double jj[4], l, h, det; AsmField_face(f, t, f->uv, jj, &l, &h, &det);
            if (l >= 1-ASM_LAYER_FIX_FACE_BAND && h <= 1+ASM_LAYER_FIX_FACE_BAND) continue;
            /* (2026-11-16, lqa11) the area floor: SLIM weighs a face by its area, so on a near-zero-area face (slab a
             * 168905: 5e-5 vox^2 at the seam) a doubled weight still weighs nothing.  An out-of-band face weighs at least
             * as much as a face of the mean area, and the cap scales with the same ratio. */
            double ratio = mean_area > 0 ? fmax(1, mean_area/fmax(f->metric[t].area, 1e-12)) : 1;
            w[t] = fmin(2*fmax(w[t], ratio), ASM_LAYER_REFINE_WEIGHT_CAP*ratio); out++;
        }
        if (!out) break;   /* every face inside the margin band, still refused (its 10% area): the same weights solve the same */
        /* measured progress: the faces outside the margin band have not fallen below their fewest for two solves */
        if (out < fewest) { fewest = out; stall = 0; } else if (++stall >= 2) break;
    }
    sys->anderson_m = 0; sys->plateau_tol = 0;
    return 0;
}

static int ala_free_solve(Arena_T arena, AlaSystem *sys, AsmField *f, const AsmRun *run, const size_t *charts, size_t count,
                          int iterations, double tolerance, AlaSlimStats *st, size_t *rounds)
{
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
    if (sys->layer_group_solve && sys->nv && sys->nf) {
        double begin=ves_clock_sec();
        if (ala_system_new(arena,sys)) return -1;
        SparseFactor_T *owner=ARENA_CALLOC(arena,1,sizeof *owner);
        double setup=ves_clock_sec()-begin;
        int status=-1;
        TRY
            status=ala_free_solve_work(arena,sys,f,run,charts,count,iterations,tolerance,st,rounds,owner);
        FINALLY
            if (*owner) {
                Sparse_factor_free(owner);
                st->factor_released=!*owner;
            }
        END_TRY;
        if (!status) st->setup_s+=setup;
        return status;
    }
#endif
    return ala_free_solve_work(arena,sys,f,run,charts,count,iterations,tolerance,st,rounds,NULL);
}

static int ala_blocks_use(size_t vertices);
#include "asm_layer_level.inc"
#include "asm_layer_pose.inc"
#include "asm_layer_blocks.inc"

/* (2026-12-25, vesuvius-c-a0; EXPERIMENT, off) VESUVIUS_LAYER_TRIM_SHARE=x (ASM_LAYER_FIX_TRIM_MAX_FRACTION, .25, to .9), read once
 * per case: an overlap under x of the smaller chart waits for the qualification's face-level trim, in the rounds as well, and a
 * trim may leave 1-x of its chart.  At the engine's .25 the rounds put a chart out of its group whole. */
static double ala_overlap_share = ASM_LAYER_OVERLAP_FRACTION, ala_trim_share = ASM_LAYER_FIX_TRIM_MAX_FRACTION, ala_trim_rest = ASM_LAYER_FIX_TRIM_KEEP;
static void ala_trim_share_read(const char *env)
{
    char *end = NULL; double x = env && *env ? strtod(env, &end) : 0; int set = end && end != env && !*end && x >= .25 && x <= .9;
    ala_overlap_share = set ? x : ASM_LAYER_OVERLAP_FRACTION; ala_trim_share = set ? x : ASM_LAYER_FIX_TRIM_MAX_FRACTION; ala_trim_rest = set ? 1-x : ASM_LAYER_FIX_TRIM_KEEP;
}

static void ala_job(AlaShared *sh, AlaJob *job)
{
    double started = ves_clock_sec(); AsmRun *run = sh->run; size_t nc = run->n_charts;
    Arena_T arena = Arena_new(); job->ok = 0; job->solved = 0; job->failed_solve = 0;
    job->reseed_worst_rel = SIZE_MAX; job->reseed_worst_rms = 0;   /* (lqa13) none until a re-seed fits a leaf */
    job->fit_seams = NULL; job->n_fit_seams = 0; job->end_seams = NULL; job->n_end_seams = 0;
    uint8_t *member = ARENA_CALLOC(arena, nc, 1); job->area = 0;
    for (size_t k = 0; k < job->count; k++) { size_t c = sh->order[job->first+k]; member[c] = 1; job->area += run->charts[c].area3d; }
    AsmField *f = AsmField_new_local(arena, run, member, NULL);
    if (!f) { job->failed_solve = 1; goto done; }
    uint8_t *active = ARENA_CALLOC(arena, f->n_seams ? f->n_seams : 1, 1); size_t rows = 0;
    for (size_t s = 0; s < f->n_seams; s++) {
        const AsmFieldSeam *seam = f->seams+s;
        if (!seam->complete || !seam->parity || f->vertex_offset[seam->a] == SIZE_MAX || f->vertex_offset[seam->b] == SIZE_MAX) continue;
        if (!(sh->join[seam->relation] || (seam->original_cut && seam->a == seam->b))) continue;
        active[s] = 1; job->seams++;
        for (size_t k = 0; k < seam->count; k++) if (f->witness[seam->first+k].valid) rows += 2;
    }
    job->rows = rows;
    ArcSeams adjacency={0},*index=NULL;
    if(arc_batch.indexed && (job->reseed || !job->polish) && job->count>1 && f->n_seams>4 &&
       !arc_seams(arena,f,active,&adjacency))index=&adjacency;
    if (job->reseed && sh->reseed) {
        /* (2026-11-17, lqa12) FIX_RESEED: the marked charts carry a fresh layout (their certified leaf).  Each is fitted
         * rigidly -- a proper rotation and a translation, as the glue's seed does -- to the job's unmarked charts along the
         * active seams, chains of marked charts outward from them; with every chart marked, the largest stays.  Its
         * witness residual after the fit is the seam's verdict on the leaf (a large one: the seam itself forces the
         * twist); a flipped face after it refuses the solve. */
        /* (2026-11-17, lqa13) a marked chart no active seam reaches keeps its leaf where it is (its seams were cut: the
         * last resort); a component of marked charts only keeps its largest one where it is, the rest fitted to it (with
         * every chart marked, as lqa12) */
        uint8_t *placed = ARENA_CALLOC(arena, nc, 1), *seamed = ARENA_CALLOC(arena, nc, 1), *fitted = ARENA_CALLOC(arena, nc, 1);
        size_t pending = 0;
        for (size_t s = 0; s < f->n_seams; s++)
            if (active[s] && f->seams[s].a != f->seams[s].b) { seamed[f->seams[s].a] = 1; seamed[f->seams[s].b] = 1; }
        for (size_t k = 0; k < job->count; k++) {
            size_t c = sh->order[job->first+k];
            if (sh->reseed[c] && seamed[c]) pending++;
            else placed[c] = 1;
        }
        job->reseed_worst_rel = SIZE_MAX; job->reseed_worst_rms = 0;
        size_t cap = 4*rows+8; double *src = ARENA_ALLOC(arena, cap*sizeof *src), *dst = ARENA_ALLOC(arena, cap*sizeof *dst);
        while (pending) {
            for (int grew = 1; grew && pending; ) {
                grew = 0;
                for (size_t k = 0; k < job->count; k++) {
                    size_t c = sh->order[job->first+k]; if (placed[c] || !sh->reseed[c]) continue;
                    size_t n = arc_fit_points(index,f, active, placed, c, src, dst); if (n < 3) continue;
                    ala_fit_apply(f, c, src, dst, n); placed[c] = 1; fitted[c] = 1; grew = 1; pending--; job->reseeded++;
                    n = arc_fit_points(index,f, active, placed, c, src, dst);
                    double ss = 0; for (size_t q = 0; q < n; q++) ss += (src[2*q]-dst[2*q])*(src[2*q]-dst[2*q])+(src[2*q+1]-dst[2*q+1])*(src[2*q+1]-dst[2*q+1]);
                    if (n) job->reseed_rms = fmax(job->reseed_rms, sqrt(ss/(double)n));
                }
            }
            if (!pending) break;
            size_t anchor = SIZE_MAX;   /* no marked chart left meets a placed one: the largest left stays */
            for (size_t k = 0; k < job->count; k++) {
                size_t c = sh->order[job->first+k];
                if (!placed[c] && (anchor == SIZE_MAX || run->charts[c].area3d > run->charts[anchor].area3d)) anchor = c;
            }
            if (anchor == SIZE_MAX) break;
            placed[anchor] = 1; pending--;
        }
        job->reseed_unfit = pending;
        size_t nfs = 0;   /* (lqa13) the joined seams at a fitted leaf and how well the leaf fits each */
        for (size_t s = 0; s < f->n_seams; s++)
            nfs += active[s] && f->seams[s].a != f->seams[s].b && (fitted[f->seams[s].a] || fitted[f->seams[s].b]);
        if (nfs && !(job->fit_seams = malloc(nfs*sizeof *job->fit_seams))) { job->failed_solve = 1; goto done; }
        for (size_t s = 0; s < f->n_seams; s++) {
            const AsmFieldSeam *seam = f->seams+s;
            if (!active[s] || seam->a == seam->b || !(fitted[seam->a] || fitted[seam->b])) continue;
            double rms = ala_seam_rms(f, s);
            AlaFitSeam *e = job->fit_seams+job->n_fit_seams++;
            e->rel = seam->relation; e->a = (int32_t)seam->a; e->b = (int32_t)seam->b; e->rms = rms;
            e->fitted_a = fitted[seam->a]; e->fitted_b = fitted[seam->b];
            if (rms > job->reseed_worst_rms) { job->reseed_worst_rms = rms; job->reseed_worst_rel = seam->relation; }
        }
        for (size_t k = 0; k < job->count; k++) {
            size_t c = sh->order[job->first+k], t0 = f->face_offset[c]; if (!sh->reseed[c] || t0 == SIZE_MAX) continue;
            for (size_t t = t0; t < t0+run->charts[c].nf; t++) job->reseed_flipped += !UvGuard_positive(f->uv, f->faces+3*t);
        }
        if (job->reseed_unfit || job->reseed_flipped) { job->failed_solve = 1; goto done; }
    }
    uint8_t *pose_out = NULL;   /* (2026-12-25, POSE_APART) the seams that take no part in the flattening */
    if (!job->polish) {   /* rigid seed: the largest chart stays; Procrustes along the active seams, then sweeps.
         * After an earlier round the charts already share a layout and every fit is ~identity. */
        uint8_t *placed = ARENA_CALLOC(arena, nc, 1); size_t root = sh->order[job->first];
        for (size_t k = 1; k < job->count; k++) { size_t c = sh->order[job->first+k]; if (run->charts[c].area3d > run->charts[root].area3d) root = c; }
        placed[root] = 1;
        uint8_t *ready=index?ARENA_CALLOC(arena,nc,1):NULL;
        size_t cap = 4*rows+8; double *src = ARENA_ALLOC(arena, cap*sizeof *src), *dst = ARENA_ALLOC(arena, cap*sizeof *dst);
        if(!arc_seat(arena,f,sh->order+job->first,job->count,root,
                     member,active,index,placed,ready,src,dst)){
            if(ready)arc_wake(f,index,root,ready);
            for (int pass = 0, grew = 1; grew && pass < (int)job->count; pass++) {
                grew = 0;
                for (size_t k = 0; k < job->count; k++) {
                    size_t c = sh->order[job->first+k]; if (placed[c]) continue;
                    if(ready){if(!ready[c])continue;ready[c]=0;}
                    size_t n = arc_fit_points(index,f, active, placed, c, src, dst); if (n < 3) continue;
                    ala_fit_apply(f, c, src, dst, n); placed[c] = 1; grew = 1;
                    if(ready)arc_wake(f,index,c,ready);
                }
            }
        }
        for (int sweep = 0; sweep < ASM_LAYER_POSE_SWEEPS; sweep++)
            for (size_t k = 0; k < job->count; k++) {
                size_t c = sh->order[job->first+k]; if (c == root || !placed[c]) continue;
                size_t n = arc_fit_points(index,f, active, placed, c, src, dst); if (n >= 3) ala_fit_apply(f, c, src, dst, n);
            }
        if (ala_pose_on) pose_out = ala_pose_job(arena, f, sh->order+job->first, job->count, root, active, placed);   /* (2026-12-25) */
        /* a chart no active seam reaches (its joins' witnesses are incomplete in
         * this field) cannot share the frame: it leaves the group */
        for (size_t k = 0; k < job->count; k++) { size_t c = sh->order[job->first+k]; if (!placed[c]) { sh->detach[c] = 1; job->unseated++; } }
    }
    if (rows || job->solo) {
        AlaSystem sys; memset(&sys, 0, sizeof sys);
        sys.nv = f->nv; sys.nf = f->nf; sys.faces = f->faces; sys.metric = f->metric; sys.seam_weight = ASM_LAYER_SEAM_WEIGHT;
        sys.preserve_source_metric = 1;
        sys.source_metric_barrier = ASM_LAYER_SOURCE_BARRIER_WEIGHT;
        sys.work_chart = sys.source_face_chart = f->face_chart;
        AlaQualification qualification={f,active,sh->order+job->first,job->count};
        if(!job->polish && !job->solo) {
            sys.source_qualified=ala_group_qualified;sys.source_qualification_context=&qualification;
        }
        sys.row = ARENA_ALLOC(arena, (rows ? rows : 1)*sizeof *sys.row);
        /* the qualification solve: a witness row that pins a vertex of a face outside the margin band is released (a
         * slit of the seam only there; the audit's seam test keeps its 90% supported mass) */
        uint8_t *pinned_bad = NULL;
        if (job->fix) {
            pinned_bad = ARENA_CALLOC(arena, f->nv ? f->nv : 1, 1);
            for (size_t t = 0; t < f->nf; t++) {
                double jj[4], l, h, det; AsmField_face(f, t, f->uv, jj, &l, &h, &det);
                if (!(l >= 1-ASM_LAYER_FIX_FACE_BAND && h <= 1+ASM_LAYER_FIX_FACE_BAND))
                    for (int q = 0; q < 3; q++) pinned_bad[f->faces[3*t+(size_t)q]] = 1;
            }
        }
        for (size_t s = 0; s < f->n_seams; s++) if (active[s]) {
            const AsmFieldSeam *seam = f->seams+s;
            for (size_t k = 0; k < seam->count; k++) {
                const AsmWitness *w = f->witness+seam->first+k; if (!w->valid) continue;
                for (int dir = 0; dir < 2; dir++) {
                    if (pinned_bad) {
                        int touches = 0; for (int q = 0; q < 4; q++) touches |= pinned_bad[w->vertex[dir][q]];
                        if (touches) { job->released_rows++; continue; }
                    }
                    AlaRow *row = sys.row+sys.rows++;
                    for (int q = 0; q < 4; q++) { row->v[q] = w->vertex[dir][q]; row->c[q] = w->coefficient[dir][q]; }
                    row->w = .5*w->weight;
                }
            }
        }
        double *before = NULL;
        if (job->polish) { before = ARENA_ALLOC(arena, 2*f->nv*sizeof *before); memcpy(before, f->uv, 2*f->nv*sizeof *before); }
        if (job->fix) {   /* the qualification solve: faces outside the margin band -- and, with band10, in a chart refused
                           * for its 10%-band area, outside the 10% band (ala_fix_chart_weights) -- weigh FIX_FACE_WEIGHT times
                           * their area */
            double *w = ARENA_ALLOC(arena, (f->nf ? f->nf : 1)*sizeof *w);
            for (size_t t = 0; t < f->nf; t++) {
                double jj[4], l, h, det; AsmField_face(f, t, f->uv, jj, &l, &h, &det);
                w[t] = l >= 1-ASM_LAYER_FIX_FACE_BAND && h <= 1+ASM_LAYER_FIX_FACE_BAND ? 1 : ASM_LAYER_FIX_FACE_WEIGHT;
            }
            if (job->band10) for (size_t k = 0; k < job->count; k++) {
                size_t c = sh->order[job->first+k], t0 = f->face_offset[c], n = run->charts[c].nf;
                if (t0 == SIZE_MAX || !n) continue;
                Arena_Mark wm = Arena_save(arena);
                double *lo = ARENA_ALLOC(arena, 3*n*sizeof *lo), *hi = lo+n, *ar = hi+n;
                for (size_t q = 0; q < n; q++) {
                    double jj[4], det; AsmField_face(f, t0+q, f->uv, jj, lo+q, hi+q, &det); ar[q] = f->metric[t0+q].area;
                }
                double ratio = fmax(f->connection_metric_ratio, AsmMetric_chart_connection_ratio(run->charts+c));
                job->band10_charts += (size_t)ala_fix_chart_weights(lo, hi, ar, n, ratio, 1, w+t0);
                Arena_restore(arena, wm);
            }
            sys.weight = w;
            if (job->barrier_audit) {   /* (lqa4) a chart the certificate refuses: the audit's 25% barrier on all its faces */
                uint8_t *outer = ARENA_CALLOC(arena, f->nf ? f->nf : 1, 1);
                for (size_t k = 0; k < job->count; k++) {
                    size_t c = sh->order[job->first+k], t0 = f->face_offset[c], n = run->charts[c].nf;
                    if (t0 == SIZE_MAX || !n || apa_chart_metric(f, c)) continue;
                    memset(outer+t0, 1, n); job->barrier_charts++;
                }
                sys.barrier_outer = outer;
            }
        }
        /* Bounded source solves can need shorter steps near their initial
         * metric limits. Let them converge before treating residual seams or
         * overlaps as evidence to split; the factor pattern is reused.
         * (2026-11-16, lqa3) the qualification solves (fix) have FIX_ITERS: 39 of lqa2's 81 that left a refused chart on
         * PHerc1545 10^3 stopped at the polish's cap. */
        int iterations=job->polish?(job->fix?ASM_LAYER_FIX_ITERS:ASM_LAYER_POLISH_ITERS):job->solo?(job->fix?ASM_LAYER_FIX_ITERS:ASM_LAYER_SOLO_ITERS):ala_source_steps[1];   /* (lqa8) a qualification solo solve too */
        sys.converged_blocks=ASM_LAYER_SOURCE_CONVERGED_BLOCKS;sys.extend_budget=ASM_LAYER_SLIM_EXTEND;sys.move_tol=ASM_LAYER_SLIM_MOVE_TOL;sys.predicted_tol=ASM_LAYER_SLIM_PREDICTED_TOL;sys.layer_group_solve=1;   /* (2026-11-04) the stopping rules */
        double tolerance=job->polish?ASM_LAYER_POLISH_TOLERANCE:job->solo?(job->fix?ASM_LAYER_POLISH_TOLERANCE:ASM_LAYER_SOLO_TOLERANCE):ASM_LAYER_SLIM_TOLERANCE;
        int solve_result;
        if (job->free_solve && job->count > 1 && ala_blocks_free_use(f->nv)) {   /* (2026-12-25, BLOCKS) only around the charts that are outside */
            solve_result = ala_blocks_free(arena, &sys, f, active, sh->order+job->first, job->count, job->reseed ? sh->reseed : NULL, &job->slim); job->free_rounds += (size_t)job->slim.iterations;
        } else if (job->free_solve) {   /* (2026-11-16, lqa10) FIX_REFINE: unguarded, reweighted rounds */
            size_t *charts = ARENA_ALLOC(arena, (job->count ? job->count : 1)*sizeof *charts);
            for (size_t k = 0; k < job->count; k++) charts[k] = sh->order[job->first+k];
            solve_result = ala_free_solve(arena, &sys, f, run, charts, job->count, job->polish ? ASM_LAYER_FIX_ITERS : ASM_LAYER_REFINE_ITERS, ASM_LAYER_REFINE_TOLERANCE,
                                          &job->slim, &job->free_rounds);
        } else if (job->count > 1 && ala_blocks_use(f->nv)) {   /* (2026-12-25, BLOCKS) asm_layer_blocks.inc */
            double *bounds = job->fix && job->relax ? ala_blocks_bounds(arena, &sys, f->uv) : NULL;   /* the faces' limits for the local step below */
            solve_result = ala_blocks_solve(arena, &sys, f, sh->order+job->first, job->count, job->polish, &job->slim);
            sys.source_metric_bounds = bounds;
        } else solve_result=job->polish || job->solo?ala_slim(arena,&sys,f->uv,iterations,tolerance,&job->slim):
            ala_source_solve(arena,&sys,f->uv,iterations,tolerance,&qualification,&job->slim);
        if (solve_result) {
            if (!job->polish) { job->failed_solve = 1; goto done; }
            memcpy(f->uv, before, 2*f->nv*sizeof *before); job->reverted = 1;   /* the glued layout stands */
        } else job->solved = 1;
        if (job->fix && job->relax && !job->reverted && sys.source_metric_bounds) {   /* (lqa5) the feasible local step */
            size_t rs[3];
            job->relax_moves += ala_fix_relax(arena, &sys, f->uv, ASM_LAYER_FIX_RELAX_SWEEPS, rs);
            job->relax_bad_before += rs[0]; job->relax_bad_after += rs[1];
        }
        if (job->polish && !job->reverted) {   /* the polish never opens a seam the glue closed */
            for (size_t s = 0; s < f->n_seams && !job->reverted; s++) if (active[s]) {
                AsmSeamMeasure m; AsmField_seam(f, s, f->uv, &m);
                if (!m.pass) { memcpy(f->uv, before, 2*f->nv*sizeof *before); job->reverted = 1; }
            }
        }
    }
    arc_stage("seam-checks");
    if (pose_out) ala_pose_back(f, pose_out, active);   /* (2026-12-25) */
    /* the glue: every joined seam the audit's own witness test passes */
    for (size_t s = 0; s < f->n_seams; s++) if (active[s]) {
        AsmSeamMeasure m; AsmField_seam(f, s, f->uv, &m);
        if (!m.pass) { job->failing_seams++; if (!job->polish && f->seams[s].a != f->seams[s].b) sh->drop_rel[f->seams[s].relation] = 1; }
        if (job->free_solve && f->seams[s].a != f->seams[s].b) {   /* (lqa18/19) each joined seam's fit: the last resort's choices */
            AlaEndSeam *grown = realloc(job->end_seams, (job->n_end_seams+1)*sizeof *grown);
            if (grown) {
                job->end_seams = grown; AlaEndSeam *e = grown+job->n_end_seams++;
                e->rel = f->seams[s].relation; e->a = (int32_t)f->seams[s].a; e->b = (int32_t)f->seams[s].b;
                e->rms = isfinite(m.rms) ? m.rms : 0; e->pass = (uint8_t)(m.pass != 0);
            }
        }
    }
    arc_stage("metric-checks");
    /* the polish, recorded for the follow-up pass: charts outside the metric certificate */
    for (size_t k = 0; k < job->count; k++) {
        size_t c = sh->order[job->first+k];
        if (apa_chart_metric(f, c)) continue;
        job->bad_charts++;
        double lo = INFINITY, hi = 0, area = 0, w10 = 0, w25 = 0; size_t t0 = f->face_offset[c];
        for (size_t t = t0; t < t0+run->charts[c].nf; t++) {
            double j[4], l, h, det; AsmField_face(f, t, f->uv, j, &l, &h, &det); double a = f->metric[t].area; area += a;
            lo = fmin(lo, l); hi = fmax(hi, h); if (AsmMetric_within10(l, h)) w10 += a; if (AsmMetric_within25(l, h)) w25 += a;
        }
        double *grown = realloc(job->bad, 5*(job->n_bad+1)*sizeof *grown);
        if (grown) {
            job->bad = grown; double *row = grown+5*job->n_bad++;
            row[0] = (double)c; row[1] = lo; row[2] = hi; row[3] = area > 0 ? w10/area : 0; row[4] = area > 0 ? w25/area : 0;
        }
    }
    {   /* (2026-10-29) experiment-only: the solved layout of every group holding chart VESUVIUS_LAYER_DUMP_CHART, written
         * to VESUVIUS_LAYER_DUMP_DIR/layer_group_<chart>_<n>.bin before its contacts are measured (ala_dump_group) */
        const char *dump_chart = getenv("VESUVIUS_LAYER_DUMP_CHART"), *dump_dir = getenv("VESUVIUS_LAYER_DUMP_DIR");
        long want = dump_chart ? strtol(dump_chart, NULL, 10) : -1; int in = 0;
        for (size_t k = 0; k < job->count && want >= 0 && dump_dir; k++) in |= sh->order[job->first+k] == (size_t)want;
        if (in && f->xyz) {
            static int dumps = 0; int n_dump = 0;
#pragma omp critical(ala_layer_dump)
            { n_dump = dumps++; }
            char path[2048]; snprintf(path, sizeof path, "%s/layer_group_%ld_%d.bin", dump_dir, want, n_dump);
            int io = !ala_dump_group(f, job->count, NULL, 0, path);
            fprintf(stderr, "[layer dump] group of %zu charts holding chart %ld (%zu faces, polish %d): %s%s\n", job->count, want, f->nf,
                    job->polish, path, io ? "" : " (WRITE FAILED)");
        }
    }
    arc_stage("contact-build");
    /* material contacts: two charts on top of each other are stacked material and
     * split the group; self-contacts and small overlaps wait for the follow-up pass */
    if (!AsmField_build_contacts(f)) {
        /* Linux builds have stable original equal-key order on the
         * production host. Keep the CRT sort for all other platforms. */
#if defined(__linux__) && defined(__GLIBC__)
        int packed=f->nf>=500000;
#else
        int packed=0;
#endif
        AlaContactCtx ctx={0};ctx.f=f;
        AlaPairSums sums={0};sums.f=f;
        AsmContactStats cs={0};
        arc_stage("contact-refit");
        int crc=AsmContacts_measure_layer(f->contacts,f->uv,
                packed?ala_sum_contact:ala_contact,packed?(void*)&sums:(void*)&ctx,&cs,ala_overlap_tick);
        job->contact_pairs=packed?sums.hits:ctx.pairs;
        arc_stage("contact-sort");
        if(packed && !ala_order_sums(&sums,cs.pairs))sums.failed=1;
        if(sums.failed || ctx.n!=ctx.pairs)job->failed_solve=1;
        /* (2026-10-29) crc 0 with an incomplete walk = triangle pairs whose material test could not finish: the measured
         * contacts are a lower bound missing only those pairs.  Counted and left to the audit, never a failed solve --
         * PHerc0306B 32^3 detached whole groups (3,639 and 5,075 charts) for one such pair. */
        if (crc) job->failed_solve = 1;
        else if (!cs.complete) {
            job->unmeasured += cs.unmeasured;
            const char *um_dir = getenv("VESUVIUS_LAYER_DUMP_UNMEASURED");   /* experiment-only: the group, for an exact replay */
            if (um_dir && f->xyz) {
                size_t um_ab[16], um_n = AsmContacts_unmeasured_sample(f->contacts, um_ab, 8);
                static int um_dumps = 0; int um_k = 0;
#pragma omp critical(ala_layer_dump)
                { um_k = um_dumps++; }
                char um_path[2048]; snprintf(um_path, sizeof um_path, "%s/layer_unmeasured_%d.bin", um_dir, um_k);
                int um_io = !ala_dump_group(f, job->count, um_ab, um_n, um_path);
                int ca = um_n && um_ab[0] < f->nf ? f->face_chart[um_ab[0]] : -1, cb = um_n && um_ab[1] < f->nf ? f->face_chart[um_ab[1]] : -1;
                fprintf(stderr, "[layer dump] group of %zu charts with %zu unmeasured contact pair(s) (first: faces %zu, %zu of charts %d, %d): %s%s\n",
                        job->count, cs.unmeasured, um_n ? um_ab[0] : 0, um_n ? um_ab[1] : 0, ca, cb, um_path, um_io ? "" : " (WRITE FAILED)");
            }
        }
        size_t entries=packed?sums.n:ctx.n;
        if(entries && !sums.failed){
            AlaKeyArea *ka=packed?NULL:malloc(entries*sizeof *ka);
            if(packed || ka){
                size_t pairs=entries;
                if(!packed){
                    for(size_t i=0;i<entries;i++){ka[i].key=ctx.keys[i];ka[i].area=ctx.area[i];}
                    qsort(ka,entries,sizeof *ka,ala_key_area_order);
                    pairs=0;
                    for(size_t i=0;i<entries;i++)pairs+=!i || ka[i].key!=ka[i-1].key;
                }
                arc_stage("contact-decisions");
                job->contact = malloc(pairs*sizeof *job->contact); job->contact_area = malloc(pairs*sizeof *job->contact_area);
                job->contact_split = malloc(pairs); job->contact_count = malloc(pairs*sizeof *job->contact_count);
                if (job->contact && job->contact_area && job->contact_split && job->contact_count) {
                    for(size_t i=0;i<entries;){
                        int64_t key;
                        size_t e=i,count;
                        double area=0.;
                        if(packed){
                            key=sums.slots[i].key;area=sums.slots[i].area;
                            count=sums.slots[i].count;e++;
                        }else{
                            key=ka[i].key;
                            while(e<entries && key==ka[e].key)area+=ka[e++].area;
                            count=e-i;
                        }
                        size_t a = (size_t)(key >> 32), b = (size_t)(key & 0xffffffff), q = job->n_contact++;
                        double small = fmin(run->charts[a].area3d, run->charts[b].area3d);
                        uint8_t split = a != b && area >= fmax(ASM_LAYER_OVERLAP_VOX, ala_overlap_share*small);
                        job->contact[q] = key; job->contact_area[q] = area; job->contact_split[q] = split; job->contact_count[q] = count;
                        if (a == b) { job->self_pairs++; job->self_area += area; }
                        else if (split) { job->split_pairs++; job->split_area += area; }
                        else { job->deferred_pairs++; job->deferred_area += area; }
                        i = e;
                    }
                } else job->failed_solve = 1;
                free(ka);
            } else job->failed_solve = 1;
        }
        free(sums.slots);
        free(ctx.keys); free(ctx.area);
    } else job->failed_solve = 1;
    if (job->polish && job->fix) job->ok = !job->failed_solve;
    else if (job->polish) {
        /* eviction: a small chart still on top of a neighbour, or still outside the metric band
         * after convergence, leaves the group when the group stays in one piece without it */
        uint8_t *candidate = ARENA_CALLOC(arena, nc, 1);
        ala_follow_candidates(run, job->contact, job->n_contact, job->bad, job->n_bad, !ala_follow_trim_on, candidate);   /* (2026-12-25) */
        for (size_t k = 0; k < job->count; k++) {
            size_t c = sh->order[job->first+k];
            if (!candidate[c] || run->charts[c].area3d > ASM_LAYER_EVICT_AREA) continue;
            if (ala_evictable(arena, run, sh->join, member, sh->order+job->first, job->count, c, sh->touch)) { sh->detach[c] = 1; job->evicted++; }
        }
        job->ok = !job->failed_solve;
    } else
    job->ok = !job->failed_solve && !job->failing_seams && !job->unseated && !job->split_pairs;
    arc_stage("scatter");
    /* the group's coordinates go back to its own charts' buffers either way:
     * a regrouped part restarts from this layout (every face oriented) */
    for (size_t k = 0; k < job->count; k++) {
        size_t c = sh->order[job->first+k];
        memcpy(run->charts[c].placed_uv, f->uv+2*f->vertex_offset[c], 2*run->charts[c].nv*sizeof(double));
    }
done:
    if(job->slim.source_ordinary_tried)
        fprintf(stderr,"[layer source proposal] %zu charts: ordinary source/seam certificate %s\n",
                job->count,job->slim.source_ordinary_accepted?"accepted; contact resolution pending":"refused; guarded retry");
    if (job->slim.source_metric_backtracks)
        fprintf(stderr,"[layer source metric] %zu charts: %zu trial steps refused by source metric bounds\n",
                job->count,job->slim.source_metric_backtracks);
    if(job->slim.source_qualification_checks)
        fprintf(stderr,"[layer source qualification] %zu charts: %zu checks, %d qualified stop, %d iterations\n",
                job->count,job->slim.source_qualification_checks,job->slim.source_qualified_stop,job->slim.iterations);
    arc_stage("release");
    job->seconds = ves_clock_sec()-started; Arena_dispose(&arena);
}

/* (2026-11-16, lqa10) FIX_REFINE on one piece made of chart c alone: the free solve (ala_free_solve) on its own faces,
 * then on its exact refinements (asm_refine.h) of 1..REFINE_LEVELS levels, each from the free solve's layout on its own
 * faces (interpolated at the midpoints; injective as that layout is).  The first layout the certificate takes with no
 * self-overlap stays; with none, the chart and its layout are put back as they were (the prior artifact).  The refined
 * arrays come from `arena`.  Returns the level kept (0 = its own faces), -1 = none, -2 = no refinement could be built.
 * *added: faces the kept refinement added; *rounds: the free solves run, summed over the levels.  (lqa17) max_level: the
 * last refinement level tried (ASM_LAYER_REFINE_LEVELS; 0 = its own faces only -- a cone slit's chart, whose slit the
 * audit's refinement regeneration would not know). */
/* Cache a completed, independent job before the join barrier. Replaying the
 * barrier itself in its original deterministic order is intentional. No
 * partially aggregated global layout or unverified geometry is published. */
typedef struct ArcShape {
    size_t nv,internal;
} ArcShape;
static int arc_group_key(ArcJob *a,ArcShape *d,const AlaShared *sh,const AlaJob *j)
{
    const AsmRun *r=sh->run;
    const AlaTouch *x=sh->touch;
    const size_t *group=sh->order+j->first;
    if(!x || x->n_charts!=r->n_charts || x->n_rels!=r->n_rels || !j->count ||
       !sh->join || !sh->drop_rel || !sh->detach)return 0;
    /* Jobs with child charts which have no adjacency yet use the ordinary
       path. The parent barriers all expose a sorted, disjoint partition. */
    for(size_t k=0;k<j->count;k++)
        if(group[k]>=r->n_charts || (k && group[k]<=group[k-1]))return 0;
    VesSha256 h;VesSha256_init(&h);
    VesSha256_update(&h,arc_batch.scope,64);
    VesSha256_update(&h,arc_batch.stage,strlen(arc_batch.stage)+1);
    uint64_t tag[]={4,sizeof *j,sizeof(AlaSlimStats),arc_batch.index,arc_batch.total,
        a->rank,r->n_charts,r->n_rels,r->n_corr,j->first,j->count,j->solo,j->polish,j->fix,
        j->band10,j->barrier_audit,j->relax,j->free_solve,j->reseed,sh->reseed!=NULL};
    VesSha256_update(&h,tag,sizeof tag);
    for(size_t k=0;k<j->count;k++){
        size_t i=group[k];const AsmChart *c=r->charts+i;
        if(!c->placed_uv || !c->nv || !c->nf || !c->faces || !c->xyz || c->nv>INT32_MAX-d->nv)return 0;
        d->nv+=c->nv;
        uint64_t shape[]={i,c->nv,c->nf,c->flags,AsmChart_registered(c),c->cube,c->comp,c->parent,
                         c->vid!=NULL,c->nrm!=NULL,c->uv!=NULL,c->boundary!=NULL,c->repaired!=NULL,
                         sh->reseed?sh->reseed[i]:0,x->first[i+1]-x->first[i]};
        VesSha256_update(&h,shape,sizeof shape);
        VesSha256_update(&h,&c->area3d,sizeof c->area3d);
#define ARC_CHART(field,n) do{if(c->field)VesSha256_update(&h,c->field,(n)*sizeof *c->field);}while(0)
        ARC_CHART(faces,3*c->nf);ARC_CHART(xyz,3*c->nv);ARC_CHART(vid,c->nv);
        ARC_CHART(uv,2*c->nv);ARC_CHART(nrm,3*c->nv);ARC_CHART(boundary,c->nv);
        ARC_CHART(repaired,c->nv);ARC_CHART(placed_uv,2*c->nv);
#undef ARC_CHART
        /* The run manifest pins all immutable relation and witness bytes.
           A solve also depends on the current selection of joined seams. */
        for(size_t u=x->first[i];u<x->first[i+1];++u){
            size_t id=x->list[u];const AsmRelation *e=r->rels+id;
            VesSha256_update(&h,&id,sizeof id);
            VesSha256_update(&h,&sh->join[id],1);
            if(sh->join[id] && (size_t)e->a==i && e->b!=e->a &&
               ala_group_slot(group,j->count,(size_t)e->b)!=SIZE_MAX)++d->internal;
        }
    }
    VesSha256_hex(&h,a->key);
    if(j->polish && j->fix && !j->solo && !j->free_solve && !j->reseed && !sh->reseed &&
       !strcmp(arc_batch.stage,"qualification")){
        a->qualification=group;
        a->charts=j->count;
    }else if(j->polish && j->fix && !j->solo && j->free_solve && arc_free_stage()){
        a->qualification=group;
        a->charts=j->count;
    }
    int n=snprintf(a->stem,sizeof a->stem,"%s/%.2s/%s",arc_batch.base,a->key,a->key);
    if(n<=0 || n>=ARC_PATH-40){a->key[0]=0;arc_fault("group path",arc_batch.base);return 0;}
    return 1;
}
static int arc_job_arrays(const AlaJob *j)
{
    return !j->fit_seams && !j->end_seams && !j->contact && !j->contact_area &&
           !j->contact_split && !j->contact_count && !j->bad;
}
static void arc_job_mask(AlaShared *sh,const AlaJob *j,ArcWrite *w,ArcBytes *b)
{
    const size_t *group=sh->order+j->first;
    const AlaTouch *x=sh->touch;
    for(size_t k=0;k<j->count;++k){
        size_t i=group[k];
        if(w)arc_put(w,sh->detach+i,1);
        else arc_take(b,sh->detach+i,1);
        for(size_t u=x->first[i];u<x->first[i+1];++u){
            size_t id=x->list[u];const AsmRelation *e=sh->run->rels+id;
            if(sh->join[id] && (size_t)e->a==i && e->b!=e->a &&
               ala_group_slot(group,j->count,(size_t)e->b)!=SIZE_MAX){
                if(w)arc_put(w,sh->drop_rel+id,1);
                else arc_take(b,sh->drop_rel+id,1);
            }
        }
    }
}
static int arc_job_store(const ArcJob *a,AlaShared *sh,const AlaJob *j)
{
    ArcWrite w;
    if(arc_start(&w,a->stem,a->key))return -1;
    AlaJob t=*j;
    t.fit_seams=NULL;t.end_seams=NULL;t.contact=NULL;t.contact_area=NULL;
    t.contact_split=NULL;t.contact_count=NULL;t.bad=NULL;
    arc_put(&w,&t,sizeof t);
#define ARC_OUTPUT(field,n) arc_put(&w,j->field,(n)*sizeof *j->field)
    ARC_OUTPUT(fit_seams,j->n_fit_seams);ARC_OUTPUT(end_seams,j->n_end_seams);
    ARC_OUTPUT(contact,j->n_contact);ARC_OUTPUT(contact_area,j->n_contact);
    ARC_OUTPUT(contact_split,j->n_contact);ARC_OUTPUT(contact_count,j->n_contact);
    ARC_OUTPUT(bad,j->n_bad*5);
#undef ARC_OUTPUT
    arc_job_mask(sh,j,&w,NULL);
    for(size_t k=0;k<j->count;++k){
        AsmChart *c=sh->run->charts+sh->order[j->first+k];
        arc_put(&w,c->placed_uv,2*c->nv*sizeof(double));
    }
    return arc_finish(&w);
}
static int arc_copy(ArcBytes *b,size_t count,size_t width,void **result)
{
    *result=NULL;
    if(!count)return 0;
    if(count>b->n/width)return -1;
    void *p=malloc(count*width);if(!p)return -1;
    *result=p;return arc_take(b,p,count*width);
}
static int arc_job_load(const ArcJob *a,const ArcShape *d,AlaShared *sh,AlaJob *j)
{
    ArcBytes b;
    if(!arc_read(a->stem,a->key,&b))return 0;
    AlaJob t;
    int ok=0;
    if(arc_take(&b,&t,sizeof t) || !arc_job_arrays(&t) || t.failed_solve ||
       j->first!=t.first || j->count!=t.count || j->polish!=t.polish || j->solo!=t.solo ||
       j->fix!=t.fix || j->free_solve!=t.free_solve || t.n_bad>t.count ||
       t.n_end_seams>sh->run->n_rels || t.n_fit_seams>sh->run->n_rels)goto done;
#define ARC_GET(field,n) do{void *ptr=NULL;if(arc_copy(&b,(n),sizeof *t.field,&ptr))goto fail;t.field=ptr;}while(0)
    ARC_GET(fit_seams,t.n_fit_seams);ARC_GET(end_seams,t.n_end_seams);
    ARC_GET(contact,t.n_contact);ARC_GET(contact_area,t.n_contact);
    ARC_GET(contact_split,t.n_contact);ARC_GET(contact_count,t.n_contact);
    ARC_GET(bad,t.n_bad*5);
#undef ARC_GET
    if(b.n!=t.count+d->internal+2*d->nv*sizeof(double))goto fail;
    /* All structural checks and allocations precede every shared write. */
    *j=t;
    arc_job_mask(sh,j,NULL,&b);
    for(size_t k=0;k<j->count;k++){
        AsmChart *c=sh->run->charts+sh->order[j->first+k];
        arc_take(&b,c->placed_uv,2*c->nv*sizeof(double));
    }
    ok=1;goto done;
fail:
    free(t.fit_seams);free(t.end_seams);free(t.contact);free(t.contact_area);
    free(t.contact_split);free(t.contact_count);free(t.bad);
done:
    free(b.allocation);return ok;
}
/* A local field may read every seam with either end in the group. Give
 * the original solver that exact subgraph, not just its joined edges.
 * Number the members AND their external neighbours in the original order.
 * External neighbours stay outside the local selection. The order of
 * witnesses, members, relations, vertices, contact keys and ties is fixed.
 * The original charts keep ownership of the coordinates throughout. */
static int arc_size_order(const void *p,const void *q)
{
    size_t a=*(const size_t*)p,b=*(const size_t*)q;
    return a==b?0:a<b?-1:1;
}
static size_t arc_distinct(size_t *v,size_t n)
{
    if(n>1)qsort(v,n,sizeof *v,arc_size_order);
    size_t out=0;
    for(size_t k=0;k<n;k++)if(!out || v[k]!=v[out-1])v[out++]=v[k];
    return out;
}
/* Local recheck after trimming. The full field builds offsets for every
 * chart and visits the whole relation table three times. For one member
 * only its incident relations can survive AFF_LOCAL_DROP. Keep those in
 * source order with the original correspondence ranges. Include both
 * endpoints in the small run, marking just the selected chart as present.
 * A negative result requests the existing whole-run path. */
static int arc_lone_check(Arena_T arena, const AsmRun *run, const AlaTouch *links, size_t c)
{
    if (!links || !links->valid || links->n_charts!=run->n_charts ||
        links->n_rels!=run->n_rels || c>=run->n_charts ||
        run->n_charts>INT32_MAX || run->charts[c].id!=(int32_t)c ||
        !AsmChart_registered(run->charts+c)) return -1;
    size_t start=links->first[c], end=links->first[c+1];
    if (end<start || end-start>65536 || end-start>run->n_rels) return -1;
    size_t n=end-start;
    size_t *list=ARENA_ALLOC(arena,(n+1)*sizeof *list);
    list[0]=c;
    for (size_t i=0;i<n;i++) {
        size_t t=links->list[start+i];
        if (t>=run->n_rels || (i && t<=links->list[start+i-1])) return -1;
        const AsmRelation *r=run->rels+t;
        if ((size_t)r->a>=run->n_charts || (size_t)r->b>=run->n_charts ||
            ((size_t)r->a!=c && (size_t)r->b!=c)) return -1;
        list[i+1]=(size_t)r->a==c ? (size_t)r->b : (size_t)r->a;
    }
    size_t m=arc_distinct(list,n+1), slot=ala_group_slot(list,m,c);
    if (slot==SIZE_MAX) return -1;
    AsmRun part=*run;
    part.n_charts=m;
    part.charts=ARENA_ALLOC(arena,m*sizeof *part.charts);
    for (size_t i=0;i<m;i++) {
        part.charts[i]=run->charts[list[i]];
        part.charts[i].id=(int32_t)i;
    }
    part.n_rels=n;
    part.rels=ARENA_ALLOC(arena,(n?n:1)*sizeof *part.rels);
    for (size_t i=0;i<n;i++) {
        AsmRelation *r=part.rels+i;
        *r=run->rels[links->list[start+i]];
        size_t a=ala_group_slot(list,m,(size_t)r->a), b=ala_group_slot(list,m,(size_t)r->b);
        if (a==SIZE_MAX || b==SIZE_MAX) return -1;
        r->a=(int32_t)a;
        r->b=(int32_t)b;
    }
    uint8_t *member=ARENA_CALLOC(arena,m,1);
    member[slot]=1;
    AsmField *lf=AsmField_new_local(arena,&part,member,NULL);
    return lf ? !!apa_chart_metric(lf,slot) : 0;
}

static int arc_compact(Arena_T mem,AlaShared *sh,AlaJob *job)
{
    const AsmRun *run=sh->run;
    const AlaTouch *touch=sh->touch;
    const size_t n=job->count,*list=sh->order+job->first;
    if(!touch || !touch->valid || touch->n_charts!=run->n_charts || touch->n_rels!=run->n_rels ||
       !n || n>run->n_charts/2 || run->n_charts>INT32_MAX || run->n_rels>INT32_MAX ||
       !sh->join || !sh->detach || !sh->drop_rel || !arc_job_arrays(job))return 0;
    size_t cap=0;
    for(size_t i=0;i<n;++i){
        size_t c=list[i];
        if(c>=run->n_charts || (i && list[i-1]>=c) || run->charts[c].id!=(int32_t)c ||
           !run->charts[c].placed_uv || !AsmChart_registered(run->charts+c))return 0;
        cap+=touch->first[c+1]-touch->first[c];
    }
    if(cap>SIZE_MAX/sizeof(size_t)-n || cap>1500000)return 0;
    size_t *ri=ARENA_ALLOC(mem,(cap?cap:1)*sizeof *ri);
    size_t *ci=ARENA_ALLOC(mem,(n+cap)*sizeof *ci);
    memcpy(ci,list,n*sizeof *ci);
    size_t off=0;
    for(size_t k=0;k<n;++k){
        size_t c=list[k];
        for(size_t l=touch->first[c];l<touch->first[c+1];++l){
            size_t id=touch->list[l];
            const AsmRelation *e=run->rels+id;
            ri[off]=id;
            ci[n+off]=(size_t)e->a==c?(size_t)e->b:(size_t)e->a;
            ++off;
        }
    }
    size_t nr=arc_distinct(ri,cap),nc=arc_distinct(ci,n+cap);
    if(nc>run->n_charts*3/4 || nr>run->n_rels*3/4)return 0;
    AsmRun local=*run;
    local.n_charts=nc;local.n_rels=nr;
    local.charts=ARENA_ALLOC(mem,nc*sizeof *local.charts);
    local.rels=ARENA_ALLOC(mem,(nr?nr:1)*sizeof *local.rels);
    size_t *order=ARENA_ALLOC(mem,n*sizeof *order);
    uint8_t *detach=ARENA_CALLOC(mem,nc,1),*drop=ARENA_CALLOC(mem,nr?nr:1,1);
    uint8_t *join=ARENA_ALLOC(mem,nr?nr:1);
    uint8_t *mark=sh->reseed?ARENA_CALLOC(mem,nc,1):NULL;
    size_t used=0;
    for(size_t i=0;i<nc;++i){
        size_t c=ci[i];
        local.charts[i]=run->charts[c];local.charts[i].id=(int32_t)i;
        if(used<n && c==list[used]){
            order[used++]=i;
            if(mark)mark[i]=sh->reseed[c];
        }
    }
    if(used!=n)return 0;
    for(size_t i=0;i<nr;++i){
        size_t j=ri[i];
        AsmRelation *e=local.rels+i;*e=run->rels[j];
        size_t a=ala_group_slot(ci,nc,(size_t)e->a),b=ala_group_slot(ci,nc,(size_t)e->b);
        if(a==SIZE_MAX || b==SIZE_MAX)return 0;
        e->a=(int32_t)a;e->b=(int32_t)b;
        join[i]=sh->join[j];
    }
    AlaTouch sub={0};
    ala_touch_build(mem,&local,&sub);
    AlaShared view={&local,order,join,drop,detach,&sub,mark};
    AlaJob result=*job;
    result.first=0;
    ala_job(&view,&result);
    /* The remaining state belongs to global reduction, so every external
     * id in the job must return to the original numbering. */
    for(size_t k=0;k<n;k++)if(detach[order[k]])sh->detach[list[k]]=1;
    for(size_t i=0;i<nr;i++)if(drop[i])sh->drop_rel[ri[i]]=1;
    result.first=job->first;
    if(result.reseed_worst_rel!=SIZE_MAX)result.reseed_worst_rel=ri[result.reseed_worst_rel];
    for(size_t i=0;i<result.n_fit_seams;++i){
        AlaFitSeam *e=result.fit_seams+i;
        e->a=(int32_t)ci[e->a];e->b=(int32_t)ci[e->b];e->rel=ri[e->rel];
    }
    for(size_t i=0;i<result.n_end_seams;++i){
        AlaEndSeam *e=result.end_seams+i;
        e->a=(int32_t)ci[e->a];e->b=(int32_t)ci[e->b];e->rel=ri[e->rel];
    }
    for(size_t i=0;i<result.n_bad;++i)result.bad[5*i]=(double)ci[(size_t)result.bad[5*i]];
    for(size_t i=0;i<result.n_contact;++i){
        uint64_t key=(uint64_t)result.contact[i];
        result.contact[i]=ala_pair_key(ci[key>>32],ci[(uint32_t)key]);
    }
    if(arc_active){arc_active->fields=nc;arc_active->relations=nr;}
    *job=result;
    return 1;
}

static void arc_dispatch(AlaShared *sh,AlaJob *j)
{
    int hit=0;
    if(arc_batch.indexed){
        Arena_T temp=Arena_new_sized((size_t)1<<16);
        TRY
            hit=arc_compact(temp,sh,j);
        FINALLY
            Arena_dispose(&temp);
        END_TRY;
    }
    if(!hit){
        if(arc_active){arc_active->fields=sh->run->n_charts;arc_active->relations=sh->run->n_rels;}
        ala_job(sh,j);
    }
}
static void arc_job(AlaShared *sh,AlaJob *j,size_t rank)
{
    ArcJob a={0};ArcShape shape={0};
    a.rank=rank;a.began=a.last=ves_clock_sec();
    int cache=arc_batch.enabled && arc_job_arrays(j) && arc_group_key(&a,&shape,sh,j);
    int report=j->count>=256 || shape.nv>=500000;
    if(cache && arc_job_load(&a,&shape,sh,j)){
        if(report)fprintf(stderr,"[layer recovery] loaded batch=%zu rank=%zu charts=%zu vertices=%zu\n",
                arc_batch.index,rank,j->count,shape.nv);
        arc_tally(1,&a);return;
    }
    if(report)fprintf(stderr,"[layer phase] batch=%zu rank=%zu charts=%zu vertices=%zu part=prepare\n",
            arc_batch.index,rank,j->count,shape.nv);
    a.report_phases=report;
    arc_active=&a;
    arc_dispatch(sh,j);
    arc_stage("commit");
    arc_active=NULL;
    int kind=0;
    if(cache && !j->failed_solve){
        if(arc_job_store(&a,sh,j)){arc_fault("group commit",a.stem);kind=3;}
        else kind=2;
    }else if(arc_batch.enabled)kind=3;
    if(report || a.report_phases)fprintf(stderr,"[layer recovery] finished batch=%zu rank=%zu save=%d charts=%zu elapsed=%.3f\n",
            arc_batch.index,rank,kind==2,j->count,ves_clock_sec()-a.began);
    arc_tally(kind,&a);
}

static int ala_refine_one(Arena_T arena, AsmRun *run, size_t c, const uint8_t *join, uint8_t *drop, uint8_t *detach,
                          size_t *added, size_t *rounds, int max_level)
{
    AsmChart original = run->charts[c];
    if (added) *added = 0;
    if (!original.placed_uv || !original.faces || !original.nf || AsmRefine_level(&original)) return -1;
    double *start = ARENA_ALLOC(arena, 2*original.nv*sizeof *start), *seed = ARENA_ALLOC(arena, 2*original.nv*sizeof *seed);
    memcpy(start, original.placed_uv, 2*original.nv*sizeof *start);
    memcpy(seed, start, 2*original.nv*sizeof *seed);
    size_t order[1] = {c};
    AlaShared sh = {run, order, join, drop, detach, NULL};
    for (int level = 0; level <= max_level && level <= ASM_LAYER_REFINE_LEVELS; level++) {
        if (level) {
            AsmChart from = original, refined; from.placed_uv = seed;
            if (AsmRefine_chart(arena, &from, level, &refined)) { run->charts[c] = original; memcpy(original.placed_uv, start, 2*original.nv*sizeof *start); return -2; }
            run->charts[c] = refined;
        }
        AlaJob job; memset(&job, 0, sizeof job);
        job.first = 0; job.count = 1; job.solo = 1; job.fix = 1; job.band10 = 1; job.free_solve = 1; job.area = original.area3d;
        ala_job(&sh, &job);
        int kept = job.ok && !job.n_bad && !job.self_pairs && !job.failed_solve;
        if (rounds) *rounds += job.free_rounds;
        free(job.contact); free(job.contact_area); free(job.contact_split); free(job.contact_count); free(job.bad); free(job.fit_seams); free(job.end_seams);
        if (kept) { if (added) *added = run->charts[c].nf-original.nf; return level; }
        if (!level) {   /* the unkept solve's layout seeds the refinements, and leaves the chart */
            if (job.ok && !job.failed_solve) memcpy(seed, original.placed_uv, 2*original.nv*sizeof *seed);
            memcpy(original.placed_uv, start, 2*original.nv*sizeof *start);
        }
    }
    run->charts[c] = original;
    memcpy(original.placed_uv, start, 2*original.nv*sizeof *start);
    return -1;
}

/* ---- the case ---------------------------------------------------------------- */

static int ala_audit_allows_continuation(const AsmAuditStats *audit,int proposal_only)
{ return audit && (proposal_only || audit->geometry_qualified); }

/* A leaf for the glue: the chart alone in its own field with its intra-chart
 * cuts, turned to the canonical frame of ahb_leaf_certify_relations.  A map
 * with the chart metric certificate is a certified leaf.  Under the user's
 * relaxed bounds (2026-10-20: "our distortion bounds were definitely too
 * tight") a map that is merely VALID -- every face oriented, every intra-chart
 * cut closed, no self-contact -- is an uncertified leaf: it joins the glue and
 * its distortion is the follow-up pass's.  No metric recovery runs here; the
 * joint SLIM is the metric optimizer. */
static int ala_leaf(const AsmRun *run, Arena_T scratch, size_t c, const size_t *cut_rel, size_t cuts, double *uv,
                    const char **reason, uint8_t *certified)
{
    AsmChart candidate = run->charts[c]; *certified = 0;
    if (!AsmChart_in_layout(&candidate)) { *reason = "excluded_source_chart"; return 0; }
    candidate.id = 0; candidate.placed = 1; candidate.placement_state = ASM_PLACE_ROOT; candidate.placed_uv = NULL;
    candidate.pose_x = candidate.pose_y = candidate.pose_theta = 0;
    AsmRun one = {0}; one.arena = scratch; one.charts = &candidate; one.n_charts = 1; one.corr = run->corr; one.n_corr = run->n_corr;
    if (cuts) {
        one.rels = ARENA_ALLOC(scratch, cuts*sizeof *one.rels); one.n_rels = cuts;
        for (size_t k = 0; k < cuts; k++) { one.rels[k] = run->rels[cut_rel[k]]; one.rels[k].a = one.rels[k].b = 0; }
    }
    AsmField *f = AsmField_new_local(scratch, &one, NULL, NULL);
    *reason = "leaf_field_failed"; if (!f || !f->nv || !f->nf) return 0;
    size_t a = (size_t)f->faces[0], b = (size_t)f->faces[1];
    double ox = f->uv[2*a], oy = f->uv[2*a+1], dx = f->uv[2*b]-ox, dy = f->uv[2*b+1]-oy, length = hypot(dx, dy);
    *reason = "leaf_degenerate_frame"; if (!(length > 0) || !isfinite(length)) return 0;
    double cosine = dx/length, sine = -dy/length;
    for (size_t v = 0; v < f->nv; v++) {
        double x = f->uv[2*v]-ox, y = f->uv[2*v+1]-oy;
        f->uv[2*v] = cosine*x-sine*y; f->uv[2*v+1] = sine*x+cosine*y;
    }
    *reason = "leaf_flipped_face";
    for (size_t t = 0; t < f->nf; t++) {
        double j[4], lo, hi, det; AsmField_face(f, t, f->uv, j, &lo, &hi, &det);
        if (!UvGuard_positive(f->uv, f->faces+3*t) || !(det > 0) || !(lo > 0) || !isfinite(hi)) return 0;
    }
    *reason = "leaf_cut_seam";
    for (size_t i = 0; i < f->n_seams; i++) if (f->seams[i].required) {
        AsmSeamMeasure m; AsmField_seam(f, i, f->uv, &m); if (!m.pass) return 0;
    }
    *reason = "leaf_contact_tree"; if (AsmField_build_contacts(f)) return 0;
    AsmContactStats contacts = {0}; *reason = "leaf_self_contact";
    if (AsmContacts_measure(f->contacts, f->uv, NULL, NULL, NULL, &contacts) || !contacts.complete || contacts.pairs) return 0;
    memcpy(uv, f->uv, 2*run->charts[c].nv*sizeof(double));
    *certified = (uint8_t)apa_chart_metric(f, 0);
    *reason = *certified ? "certified_local_leaf" : "uncertified_leaf_deferred";
    return 1;
}

/* A join's price in an overlap's minimum cut: the grouping's own evidence score (ala_group: witnesses / (1 + rms))
 * times its class's trust (ASM_LAYER_MINCUT_W_*), in ASM_LAYER_MINCUT_SCALE integer units, at least 1. */
static int64_t ala_mincut_weight(const AsmRun *run, const AsmRelation *r, const uint8_t *mask)
{
    static const double trust[6] = {ASM_LAYER_MINCUT_W_CUT, ASM_LAYER_MINCUT_W_JOIN, ASM_LAYER_MINCUT_W_SHORT, ASM_LAYER_MINCUT_W_WEAK,
                                    ASM_LAYER_MINCUT_W_LAYER_CUT, ASM_LAYER_MINCUT_W_CROSSWRAP};
    int cls = ala_class(run, r, mask);
    double score = (double)r->corr_count/(1.0+(isfinite(r->rms) ? r->rms : 1e9));
    if (ala_odds_on) return (int64_t)llround(ASM_LAYER_MINCUT_SCALE*ala_odds(run, r, cls));   /* (2026-12-24, VESUVIUS_LAYER_PRICE) */
    double w = ASM_LAYER_MINCUT_SCALE*trust[cls >= 0 && cls < 6 ? cls : 1]*score;
    return w >= 1 && w < 1e15 ? (int64_t)llround(w) : w >= 1e15 ? (int64_t)1e15 : 1;
}

static int ala_mincut_key_order(const void *x, const void *y)
{ uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y; return (a > b)-(a < b); }

/* Join hops from the charts src[0..n) along allowed[] joins between charts in play (a multi-source BFS): dist[] of every
 * reached chart (dist[] holds SIZE_MAX elsewhere, on entry and for the charts not reached), queue[] the reached charts in
 * BFS order; returns how many. */
static size_t ala_hops(const AsmRun *run, const AlaTouch *touch, const uint8_t *in_play, const uint8_t *allowed,
                       const size_t *src, size_t n, size_t *dist, size_t *queue)
{
    size_t nc = run->n_charts, head = 0, tail = 0;
    for (size_t q = 0; q < n; q++) if (dist[src[q]] == SIZE_MAX) { dist[src[q]] = 0; queue[tail++] = src[q]; }
    while (head < tail) {
        size_t c = queue[head++];
        for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
            const AsmRelation *r = run->rels+touch->list[j];
            if (!allowed[touch->list[j]] || r->a < 0 || r->b < 0 || r->a == r->b) continue;
            size_t o = (size_t)(r->a == (int32_t)c ? r->b : r->a);
            if (o >= nc || !in_play[o] || dist[o] != SIZE_MAX) continue;
            dist[o] = dist[c]+1; queue[tail++] = o;
        }
    }
    return tail;
}

/* One minimum cut over the component of `seed` along allowed[] joins between charts in play: every reached chart with
 * role 1 is tied to the source, with role 2 to the sink (common/maxflow.h), each join priced by ala_mincut_weight;
 * allowed[] loses the cut joins.  local[] (all -1) and queue[] are chart-sized scratch, restored.  1 when a cut was
 * made (some source and some sink reached), else 0. */
static int ala_mincut_component(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *in_play, uint8_t *allowed,
                                const uint8_t *role, size_t seed, int32_t *local, size_t *queue, size_t *rels_cut, double *capacity, size_t *labels, size_t *sequence)
{
    size_t nc = run->n_charts, head = 0, tail = 0; int sources = 0, sinks = 0, made = 0;
    queue[tail++] = seed; local[seed] = 0;
    while (head < tail) {
        size_t c = queue[head++]; sources |= role[c] == 1; sinks |= role[c] == 2;
        for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
            const AsmRelation *r = run->rels+touch->list[j];
            if (!allowed[touch->list[j]] || r->a < 0 || r->b < 0 || r->a == r->b) continue;
            size_t o = (size_t)(r->a == (int32_t)c ? r->b : r->a);
            if (o >= nc || !in_play[o] || local[o] >= 0) continue;
            local[o] = (int32_t)tail; queue[tail++] = o;
        }
    }
    if (sources && sinks) {
        Arena_Mark inner = Arena_save(arena);
        Maxflow_T mf = Maxflow_new(arena, (int32_t)tail, 2*tail);
        int64_t total = 1;
        for (size_t q = 0; q < tail; q++) {   /* each join once, from its a side */
            size_t c = queue[q];
            for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
                const AsmRelation *r = run->rels+touch->list[j];
                if (!allowed[touch->list[j]] || r->a != (int32_t)c || r->b < 0 || r->a == r->b || (size_t)r->b >= nc || local[r->b] < 0) continue;
                int64_t w = ala_mincut_weight(run, r, in_play);
                Maxflow_add_edge(mf, local[c], local[r->b], w, w); total += w;
            }
        }
        for (size_t q = 0; q < tail; q++) {
            size_t c = queue[q];
            if (role[c] == 1) Maxflow_add_terminal(mf, local[c], total, 0);
            else if (role[c] == 2) Maxflow_add_terminal(mf, local[c], 0, total);
        }
        Maxflow_solve(mf);
        /* Once all crossing joins are removed, a new label on the
         * source side cannot alias a chart on the other side, nor any
         * chart outside the reached component. No cut decision reads it. */
        if(*sequence<SIZE_MAX) {
            size_t tag=(*sequence)++;
            for(size_t q=0;q<tail;q++)
                if(Maxflow_in_source_side(mf,local[queue[q]]))labels[queue[q]]=tag;
        }
        for (size_t q = 0; q < tail; q++) {
            size_t c = queue[q];
            for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
                size_t i = touch->list[j]; const AsmRelation *r = run->rels+i;
                if (!allowed[i] || r->a != (int32_t)c || r->b < 0 || r->a == r->b || (size_t)r->b >= nc || local[r->b] < 0) continue;
                if (Maxflow_in_source_side(mf, local[c]) == Maxflow_in_source_side(mf, local[r->b])) continue;
                *capacity += (double)ala_mincut_weight(run, r, in_play)/ASM_LAYER_MINCUT_SCALE;
                allowed[i] = 0; (*rels_cut)++;
            }
        }
        Arena_restore(arena, inner); made = 1;
    }
    /* A previous cut may have left two disconnected islands with
     * the same label. This BFS has proved which one contains the seed. */
    if(!made && *sequence<SIZE_MAX) {
        size_t tag=(*sequence)++;
        for(size_t q=0;q<tail;q++)labels[queue[q]]=tag;
    }
    for (size_t q = 0; q < tail; q++) local[queue[q]] = -1;
    return made;
}













static void ala_cut_cannot_links(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *in_play, uint8_t *allowed,
                                 const int64_t *extra, size_t n_extra, int joint, size_t *pairs_cut, size_t *rels_cut, double *capacity)
{
    size_t nc = run->n_charts, joint_cuts = 0;
    if (!nc || !n_extra) return;
    Arena_Mark mark = Arena_save(arena);
    int32_t *local = ARENA_ALLOC(arena, nc*sizeof *local);
    size_t *queue = ARENA_ALLOC(arena, nc*sizeof *queue), *comp = ARENA_ALLOC(arena, nc*sizeof *comp);
    uint8_t *role = ARENA_CALLOC(arena, nc, 1), *live = ARENA_CALLOC(arena, n_extra, 1);
    for (size_t c = 0; c < nc; c++) { local[c] = -1; comp[c] = SIZE_MAX; }
    /* the join components at entry: a pair is live when its two charts share one */
    for (size_t c0 = 0, id = 0; c0 < nc; c0++) {
        if (!in_play[c0] || comp[c0] != SIZE_MAX) continue;
        size_t head = 0, tail = 0; queue[tail++] = c0; comp[c0] = id;
        while (head < tail) {
            size_t c = queue[head++];
            for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
                const AsmRelation *r = run->rels+touch->list[j];
                if (!allowed[touch->list[j]] || r->a < 0 || r->b < 0 || r->a == r->b) continue;
                size_t o = (size_t)(r->a == (int32_t)c ? r->b : r->a);
                if (o >= nc || !in_play[o] || comp[o] != SIZE_MAX) continue;
                comp[o] = id; queue[tail++] = o;
            }
        }
        id++;
    }
    size_t sequence=nc;
    size_t n_live = 0;
    for (size_t k = 0; k < n_extra; k++) {
        size_t s = (size_t)(extra[k] >> 32), t = (size_t)(extra[k] & 0xffffffff);
        live[k] = s < nc && t < nc && s != t && in_play[s] && in_play[t] && comp[s] == comp[t];
        n_live += live[k];
    }
    if (n_live && joint) {
        /* the overlap graph on the live pairs' charts (CSR), 2-coloured by BFS; color 0/1, 2 = unvisited */
        size_t *first = ARENA_CALLOC(arena, nc+1, sizeof *first), *other = ARENA_ALLOC(arena, 2*n_live*sizeof *other);
        uint8_t *color = ARENA_ALLOC(arena, nc); memset(color, 2, nc);
        for (size_t k = 0; k < n_extra; k++) if (live[k]) { first[(size_t)(extra[k] >> 32)+1]++; first[(size_t)(extra[k] & 0xffffffff)+1]++; }
        for (size_t c = 0; c < nc; c++) first[c+1] += first[c];
        {
            size_t *fill = ARENA_ALLOC(arena, nc*sizeof *fill); memcpy(fill, first, nc*sizeof *fill);
            for (size_t k = 0; k < n_extra; k++) if (live[k]) {
                size_t s = (size_t)(extra[k] >> 32), t = (size_t)(extra[k] & 0xffffffff);
                other[fill[s]++] = t; other[fill[t]++] = s;
            }
        }
        /* each component of the overlap graph 2-coloured by BFS, its charts listed together (members[kstart[k]..]); an odd
         * edge keeps its pair for the pairwise cut */
        size_t *members = ARENA_ALLOC(arena, nc*sizeof *members), *kstart = ARENA_ALLOC(arena, (nc+1)*sizeof *kstart), nk = 0, nm = 0;
        for (size_t c0 = 0; c0 < nc; c0++) {
            if (first[c0] == first[c0+1] || color[c0] != 2) continue;
            size_t head = nm; kstart[nk++] = nm; members[nm++] = c0; color[c0] = 0;
            while (head < nm) {
                size_t c = members[head++];
                for (size_t j = first[c]; j < first[c+1]; j++) {
                    size_t o = other[j];
                    if (color[o] == 2) { color[o] = (uint8_t)(1-color[c]); members[nm++] = o; }
                }
            }
        }
        kstart[nk] = nm;
        /* the components of one join component are oriented together: each in turn takes the orientation whose colours
         * lie nearer (in join hops) the source and sink charts already placed, then one cut separates them all */
        uint64_t *key = ARENA_ALLOC(arena, (nk ? nk : 1)*sizeof *key);
        for (size_t k = 0; k < nk; k++) key[k] = (uint64_t)comp[members[kstart[k]]] << 32 | (uint64_t)k;
        qsort(key, nk, sizeof *key, ala_mincut_key_order);
        size_t *dist_s = ARENA_ALLOC(arena, nc*sizeof *dist_s), *dist_t = ARENA_ALLOC(arena, nc*sizeof *dist_t);
        size_t *term_s = ARENA_ALLOC(arena, nc*sizeof *term_s), *term_t = ARENA_ALLOC(arena, nc*sizeof *term_t);
        size_t *queue2 = ARENA_ALLOC(arena, nc*sizeof *queue2);
        for (size_t c = 0; c < nc; c++) dist_s[c] = dist_t[c] = SIZE_MAX;
        for (size_t g = 0, h; g < nk; g = h) {
            size_t label = (size_t)(key[g] >> 32), ns = 0, nt = 0;
            for (h = g; h < nk && (size_t)(key[h] >> 32) == label; h++) {
                size_t k = (size_t)(key[h] & 0xffffffffu); int flip = 0;
                if (h > g && (ns || nt)) {
                    size_t vs = ala_hops(run, touch, in_play, allowed, term_s, ns, dist_s, queue);
                    size_t vt = ala_hops(run, touch, in_play, allowed, term_t, nt, dist_t, queue2);
                    double keep = 0, swap = 0;
                    for (size_t q = kstart[k]; q < kstart[k+1]; q++) {
                        size_t c = members[q];
                        double ds = dist_s[c] == SIZE_MAX ? (double)nc : (double)dist_s[c], dt = dist_t[c] == SIZE_MAX ? (double)nc : (double)dist_t[c];
                        keep += color[c] ? dt : ds; swap += color[c] ? ds : dt;
                    }
                    flip = swap < keep;
                    for (size_t q = 0; q < vs; q++) dist_s[queue[q]] = SIZE_MAX;
                    for (size_t q = 0; q < vt; q++) dist_t[queue2[q]] = SIZE_MAX;
                }
                for (size_t q = kstart[k]; q < kstart[k+1]; q++) {
                    size_t c = members[q]; int odd_only = 1;
                    for (size_t j = first[c]; j < first[c+1] && odd_only; j++) odd_only = color[other[j]] == color[c];
                    if (odd_only) continue;
                    role[c] = (uint8_t)(1+(color[c] ^ flip));
                    if (role[c] == 1) term_s[ns++] = c; else term_t[nt++] = c;
                }
            }
            if (ns && nt) joint_cuts += (size_t)ala_mincut_component(arena, run, touch, in_play, allowed, role, term_s[0], local, queue,
                                                                     rels_cut, capacity, comp, &sequence);
            for (size_t q = 0; q < ns; q++) role[term_s[q]] = 0;
            for (size_t q = 0; q < nt; q++) role[term_t[q]] = 0;
        }
    }
    /* Among live pairs, skip only endpoints certified apart. */
    size_t checked=0, apart=0;
    double began=0.,last=0.;
    if(n_live>=4096){
        began=last=ves_clock_sec();
        fprintf(stderr,"[layer assembly] mincut checked=0/%zu joint=%zu\n",n_live,joint_cuts);
        fflush(stderr);
    }
    for (size_t k = 0; k < n_extra; k++) {
        if (!live[k]) continue;
        size_t s = (size_t)(extra[k] >> 32), t = (size_t)(extra[k] & 0xffffffff);
        if(comp[s]!=comp[t])apart++;
        else {
            role[s] = 1; role[t] = 2;
            ala_mincut_component(arena, run, touch, in_play, allowed, role, s, local, queue, rels_cut, capacity, comp, &sequence);
            role[s] = role[t] = 0;
        }
        checked++;
        if(n_live>=4096 && (!(checked&63) || checked==n_live)){
            double now=ves_clock_sec();
            if(now-last>=20. || checked==n_live){
                fprintf(stderr,"[layer assembly] mincut checked=%zu/%zu already_apart=%zu elapsed=%.3f\n",
                        checked,n_live,apart,now-began);
                fflush(stderr);
                last=now;
            }
        }
    }
    /* the pairs joined at entry and apart now */
    for (size_t c = 0; c < nc; c++) comp[c] = SIZE_MAX;
    for (size_t c0 = 0, id = 0; c0 < nc; c0++) {
        if (!in_play[c0] || comp[c0] != SIZE_MAX) continue;
        size_t head = 0, tail = 0; queue[tail++] = c0; comp[c0] = id;
        while (head < tail) {
            size_t c = queue[head++];
            for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
                const AsmRelation *r = run->rels+touch->list[j];
                if (!allowed[touch->list[j]] || r->a < 0 || r->b < 0 || r->a == r->b) continue;
                size_t o = (size_t)(r->a == (int32_t)c ? r->b : r->a);
                if (o >= nc || !in_play[o] || comp[o] != SIZE_MAX) continue;
                comp[o] = id; queue[tail++] = o;
            }
        }
        id++;
    }
    for (size_t k = 0; k < n_extra; k++)
        if (live[k] && comp[(size_t)(extra[k] >> 32)] != comp[(size_t)(extra[k] & 0xffffffff)]) (*pairs_cut)++;
    if (joint_cuts) fprintf(stderr, "[layer assembly] overlap cuts: %zu joint cuts over 2-coloured overlap layers, then pairwise\n", joint_cuts);
    Arena_restore(arena, mark);
}

/* (2026-11-16, FIX_SEPARATE) The qualification's overlap pairs that the face-level trim left inside one glued piece
 * (unresolved[k]: kept for a seam, nothing removed, a partner trim rolled back) become cannot-links, separated by the
 * glue rounds' minimum cut over join[] (ala_cut_cannot_links, ASM_LAYER_MINCUT_JOINT): the cheapest joins between the
 * two charts go, crosswrap and weak joins first.  A self-overlap (the trim's rule cuts its chart whole), a pair with a
 * chart cut out (cut[] nonzero) or out of play, and a pair already in two pieces make no cannot-link.  join[] loses the
 * cut joins.  Returns the cannot-links made; *pairs += the pairs separated, *rels += the joins cut, *price += their
 * summed price (score units). */
static size_t ala_fix_separate(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *in_play, uint8_t *join,
                               const int64_t *ov_key, const uint8_t *unresolved, size_t n_ov, const uint8_t *cut,
                               size_t *pairs, size_t *rels, double *price)
{
    size_t nr = run->n_rels, nc = run->n_charts, links = 0;
    if (!n_ov || !nc) return 0;
    Arena_Mark mark = Arena_save(arena);
    int64_t *extra = ARENA_ALLOC(arena, n_ov*sizeof *extra);
    for (size_t k = 0; k < n_ov; k++) {
        size_t a = (size_t)(ov_key[k] >> 32), b = (size_t)(ov_key[k] & 0xffffffff);
        if (!unresolved[k] || a == b || a >= nc || b >= nc || cut[a] || cut[b] || !in_play[a] || !in_play[b]) continue;
        extra[links++] = ala_pair_key(a, b);
    }
    if (links) {
        uint8_t *allowed = ARENA_ALLOC(arena, nr ? nr : 1);
        memcpy(allowed, join, nr ? nr : 1);
        ala_cut_cannot_links(arena, run, touch, in_play, allowed, extra, links, ASM_LAYER_MINCUT_JOINT, pairs, rels, price);
        for (size_t i = 0; i < nr; i++) if (join[i] && !allowed[i]) join[i] = 0;
    }
    Arena_restore(arena, mark);
    return links;
}

/* (2026-11-17, lqa13) FIX_FREE_SEPARATE: a free piece solve whose every chart is inside the certificate and every joined
 * seam passes, refused only for contact pairs it made, has those pairs separated as the qualification separates the
 * pairs the trim kept (ala_fix_separate: the minimum cut, the user's 11-16 amendment).  Kept -- returns 1, join[] keeps
 * the cuts, *pairs / *rels add them -- only when every pair ends in two pieces (a union over the piece's charts on join[]);
 * else join[] is put back as it was and it returns 0.  charts[] = the piece's charts. */
static int ala_free_separate(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *in_play, uint8_t *join,
                             const int64_t *contact, size_t n_contact, const size_t *charts, size_t count,
                             size_t *pairs, size_t *rels)
{
    size_t nr = run->n_rels, nc = run->n_charts;
    if (!n_contact || !count) return 0;
    for (size_t k = 0; k < n_contact; k++)   /* a chart on itself: no join between two charts separates it */
        if ((contact[k] >> 32) == (contact[k] & 0xffffffff)) return 0;
    Arena_Mark mark = Arena_save(arena);
    uint8_t *before = ARENA_ALLOC(arena, nr ? nr : 1); memcpy(before, join, nr ? nr : 1);
    uint8_t *unres = ARENA_ALLOC(arena, n_contact); memset(unres, 1, n_contact);
    uint8_t *nocut = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    size_t sp = 0, sr = 0; double price = 0;
    ala_fix_separate(arena, run, touch, in_play, join, contact, unres, n_contact, nocut, &sp, &sr, &price);
    int32_t *local = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *local);
    size_t *up = ARENA_ALLOC(arena, count*sizeof *up);
    for (size_t q = 0; q < count; q++) up[q] = q;
    for (size_t c = 0; c < nc; c++) local[c] = -1;
    for (size_t q = 0; q < count; q++) local[charts[q]] = (int32_t)q;
    for (size_t q = 0; q < count; q++) {
        size_t c = charts[q];
        for (size_t tj = touch->first[c]; tj < touch->first[c+1]; tj++) {
            size_t i = touch->list[tj]; const AsmRelation *r = run->rels+i;
            if (!join[i] || r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= nc || (size_t)r->b >= nc) continue;
            if (local[r->a] < 0 || local[r->b] < 0) continue;
            size_t x = (size_t)local[r->a], y = (size_t)local[r->b];
            while (up[x] != x) x = up[x] = up[up[x]];
            while (up[y] != y) y = up[y] = up[up[y]];
            if (x != y) up[x > y ? x : y] = x < y ? x : y;
        }
    }
    int apart = 1;   /* pairs already in two parts (after a last-resort cut) need no cut */
    for (size_t k = 0; k < n_contact && apart; k++) {
        size_t a = (size_t)(contact[k] >> 32), b = (size_t)(contact[k] & 0xffffffff);
        if (a >= nc || b >= nc || local[a] < 0 || local[b] < 0) continue;
        size_t x = (size_t)local[a], y = (size_t)local[b];
        while (up[x] != x) x = up[x];
        while (up[y] != y) y = up[y];
        if (x == y) apart = 0;
    }
    if (apart) { *pairs += sp; *rels += sr; }
    else memcpy(join, before, nr ? nr : 1);
    Arena_restore(arena, mark);
    return apart;
}

/* (2026-11-17, lqa13) FIX_LAST_CUT's choice -- "the seam that forces the distortion": among the joined seams of the charts
 * still outside the band (bad[0..n_bad), chart ids) at an end the re-seed fitted from its leaf, the one the leaf fits worst
 * (the largest witness RMS after the fits).  SIZE_MAX when none: no outside chart was fitted this round (a chart new to the
 * candidates, fitted next round) or its seams are cut already. */
static size_t ala_last_cut_pick(const AlaFitSeam *fs, size_t n_fs, const size_t *bad, size_t n_bad, const uint8_t *join, size_t nr,
                                double *rms_out, int32_t *chart_out)
{
    size_t best = SIZE_MAX; double best_rms = -1; int32_t best_chart = -1;
    for (size_t q = 0; q < n_fs; q++) {
        const AlaFitSeam *e = fs+q;
        if (e->rel >= nr || !join[e->rel]) continue;
        int32_t out = -1;
        for (size_t k = 0; k < n_bad && out < 0; k++) {
            if (e->fitted_a && (size_t)e->a == bad[k]) out = e->a;
            else if (e->fitted_b && (size_t)e->b == bad[k]) out = e->b;
        }
        if (out >= 0 && e->rms > best_rms) { best_rms = e->rms; best = e->rel; best_chart = out; }
    }
    if (rms_out) *rms_out = best == SIZE_MAX ? 0 : best_rms;
    if (chart_out) *chart_out = best_chart;
    return best;
}

static size_t ala_uf_root(size_t *up, size_t x) { while (up[x] != x) x = up[x] = up[up[x]]; return x; }

/* (2026-11-18, lqa18) A free piece job's layout passes as it stands, solved or not: a solve that opens a joined seam is
 * reverted to the layout before it (the re-seeded leaves, fitted rigidly), and that layout is measured like any other --
 * every chart inside the certificate, every joined seam passing, no contact.  lqa10..17 refused every reverted job: a
 * re-seeded piece whose solve opened a seam had no chart outside, so no later attempt ran and the last resort stopped. */
static int ala_job_clean(const AlaJob *j)
{ return j->ok && !j->failed_solve && !j->n_bad && !j->n_contact && !j->failing_seams; }

/* 1 when chart c still has a joined relation to another chart */
static int ala_chart_joined(const AsmRun *run, const AlaTouch *touch, const uint8_t *join, size_t c)
{
    for (size_t tj = touch->first[c]; tj < touch->first[c+1]; tj++) {
        size_t i = touch->list[tj]; const AsmRelation *r = run->rels+i;
        if (join[i] && r->a != r->b && (r->a == (int32_t)c || r->b == (int32_t)c)) return 1;
    }
    return 0;
}

/* (lqa18) The charts a free piece job fails on: outside the certificate, or folded on themselves (a self contact), and still
 * joined to another chart.  A chart that stands alone is the lone stage's (its leaf restored, measured, solved alone, slit):
 * *lone counts those outside.  out[] has room for n_bad + n_contact entries; each chart once. */
static size_t ala_job_fails_on(const AsmRun *run, const AlaTouch *touch, const uint8_t *join, const AlaJob *j, size_t *out, size_t *lone)
{
    size_t n = 0, nc = run->n_charts; if (lone) *lone = 0;
    for (size_t q = 0; q < j->n_bad; q++) {
        size_t c = (size_t)j->bad[5*q]; if (c >= nc) continue;
        if (!ala_chart_joined(run, touch, join, c)) { if (lone) (*lone)++; continue; }
        out[n++] = c;
    }
    for (size_t q = 0; q < j->n_contact; q++) {
        size_t a = (size_t)(j->contact[q] >> 32), b = (size_t)(j->contact[q] & 0xffffffff);
        if (a != b || a >= nc || !ala_chart_joined(run, touch, join, a)) continue;
        int dup = 0; for (size_t k = 0; k < n; k++) dup |= out[k] == a;
        if (!dup) out[n++] = a;
    }
    return n;
}

/* (lqa18) 1 when no contact pair of a job needs a cut: its two charts are in two parts of the piece along join[] (or one is
 * outside the piece), and a chart on itself stands alone.  charts[] = the piece's charts. */
static int ala_contacts_apart(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *join, const size_t *charts,
                              size_t count, const int64_t *contact, size_t n_contact)
{
    size_t nc = run->n_charts; if (!n_contact) return 1;
    Arena_Mark mark = Arena_save(arena);
    int32_t *local = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *local);
    size_t *up = ARENA_ALLOC(arena, (count ? count : 1)*sizeof *up);
    for (size_t q = 0; q < count; q++) up[q] = q;
    for (size_t c = 0; c < nc; c++) local[c] = -1;
    for (size_t q = 0; q < count; q++) local[charts[q]] = (int32_t)q;
    for (size_t q = 0; q < count; q++) {
        size_t c = charts[q];
        for (size_t tj = touch->first[c]; tj < touch->first[c+1]; tj++) {
            size_t i = touch->list[tj]; const AsmRelation *r = run->rels+i;
            if (!join[i] || r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= nc || (size_t)r->b >= nc) continue;
            if (local[r->a] < 0 || local[r->b] < 0) continue;
            size_t x = ala_uf_root(up, (size_t)local[r->a]), y = ala_uf_root(up, (size_t)local[r->b]);
            if (x != y) up[x > y ? x : y] = x < y ? x : y;
        }
    }
    int apart = 1;
    for (size_t k = 0; k < n_contact && apart; k++) {
        size_t a = (size_t)(contact[k] >> 32), b = (size_t)(contact[k] & 0xffffffff);
        if (a >= nc || b >= nc) continue;
        if (a == b) { if (ala_chart_joined(run, touch, join, a)) apart = 0; continue; }
        if (local[a] < 0 || local[b] < 0) continue;
        if (ala_uf_root(up, (size_t)local[a]) == ala_uf_root(up, (size_t)local[b])) apart = 0;
    }
    Arena_restore(arena, mark);
    return apart;
}

/* (2026-11-18, lqa18/19) FIX_LAST_CUT's plan for one piece after a round that did not pass: ONE seam at a time for each chart
 * it fails on, the worst-fitting first, the piece solved again between (the plan the user approved: "cut the one seam ...
 * then re-solve; repeat only while the chart is still out").  kind:
 *   1  the joined seam a chart's certified leaf fits worst after the rigid fit (lqa13/15);
 *   5  for a chart with no certified leaf to fit: the joined seam the solved layout fits worst (its witness RMS there);
 *   4  with every joined chart inside: the one joined seam that fails the witness test worst -- the leaves do not meet
 *      there inside the band, the same conflict seen from the seam's side;
 *   3  a chart freed outright (every joined relation it has): only when none of its joined relations carries a seam to
 *      measure, or as the run-time bound (free_all: the round budget is nearly spent).  Reported apart; it goes to the user
 *      before the run is used. */
typedef struct AlaPlannedCut { size_t rel; double rms; int32_t chart; int kind; } AlaPlannedCut;

/* out[0..n_out) = the charts the piece fails on (ala_job_fails_on); fs = the leaf fits of the charts fitted this round
 * (marked); es = every joined seam's fit in the layout the job ended on.  A chart not fitted this round that can be
 * (can_fit: a certified leaf) is fitted first: no cut for it (*refit set).  A seam two charts share is cut once.
 * join[] = the joins at the round's start, not modified.  Returns the cuts written (at most cap), each relation once. */
static size_t ala_last_cut_plan(const AsmRun *run, const AlaTouch *touch, const uint8_t *join, const size_t *out, size_t n_out,
                                const AlaFitSeam *fs, size_t n_fs, const AlaEndSeam *es, size_t n_es, const uint8_t *marked,
                                const uint8_t *can_fit, int free_all, AlaPlannedCut *cuts, size_t cap, int *refit)
{
    size_t n = 0, nr = run->n_rels; *refit = 0;
    for (size_t k = 0; k < n_out; k++) {
        size_t c = out[k]; int free_it = free_all;
        if (!free_it) {
            size_t rel = SIZE_MAX; double rms = 0; int kind = 0;
            if (marked[c]) {
                int32_t oc = -1;
                rel = ala_last_cut_pick(fs, n_fs, &c, 1, join, nr, &rms, &oc); kind = 1;
            } else if (can_fit[c]) { *refit = 1; continue; }
            else {
                double best = -1;
                for (size_t q = 0; q < n_es; q++) {
                    if (es[q].rel >= nr || !join[es[q].rel] || ((size_t)es[q].a != c && (size_t)es[q].b != c)) continue;
                    if (es[q].rms > best) { best = es[q].rms; rel = es[q].rel; }
                }
                rms = rel == SIZE_MAX ? 0 : best; kind = 5;
            }
            if (rel == SIZE_MAX) free_it = 1;   /* joined, but by no seam that can be measured */
            else {
                int dup = 0; for (size_t q = 0; q < n; q++) dup |= cuts[q].rel == rel;
                if (!dup && n < cap) { cuts[n].rel = rel; cuts[n].rms = rms; cuts[n].chart = (int32_t)c; cuts[n].kind = kind; n++; }
            }
        }
        if (free_it) for (size_t tj = touch->first[c]; tj < touch->first[c+1]; tj++) {
            size_t i = touch->list[tj]; const AsmRelation *r = run->rels+i;
            if (i >= nr || !join[i] || r->a == r->b || (r->a != (int32_t)c && r->b != (int32_t)c)) continue;
            int dup = 0; for (size_t q = 0; q < n; q++) dup |= cuts[q].rel == i;
            if (dup || n >= cap) continue;
            double rms = 0; for (size_t q = 0; q < n_fs; q++) if (fs[q].rel == i) rms = fs[q].rms;
            cuts[n].rel = i; cuts[n].rms = rms; cuts[n].chart = (int32_t)c; cuts[n].kind = 3; n++;
        }
    }
    if (!n_out) {   /* every joined chart inside: the one failing seam that fits worst */
        size_t rel = SIZE_MAX; double best = -1;
        for (size_t q = 0; q < n_es; q++) {
            if (es[q].pass || es[q].rel >= nr || !join[es[q].rel]) continue;
            if (es[q].rms > best) { best = es[q].rms; rel = es[q].rel; }
        }
        if (rel != SIZE_MAX && n < cap) { cuts[n].rel = rel; cuts[n].rms = best; cuts[n].chart = -1; cuts[n].kind = 4; n++; }
    }
    return n;
}

/* (2026-11-17, lqa16) FIX_LAST_CUT_REJOIN's plan for one kept piece: its last-resort cuts that stayed (kind 1, kept 1), the
 * best-fitting first (ascending witness RMS), without the worst-fitting one -- the cut a one-at-a-time sequence makes first,
 * never re-joined.  Writes the record indices to idx (n_rec entries at most); returns how many to try (0 below two cuts). */
static size_t ala_rejoin_plan(const AlaCutRecord *rec, size_t n_rec, size_t piece, size_t *idx)
{
    size_t n = 0;
    for (size_t k = 0; k < n_rec; k++)
        if ((rec[k].kind == 1 || rec[k].kind == 3 || rec[k].kind == 4 || rec[k].kind == 5) && rec[k].kept == 1 && rec[k].piece == piece) idx[n++] = k;
    for (size_t a = 1; a < n; a++) {   /* insertion sort: a piece has few cuts */
        size_t v = idx[a], b = a;
        while (b > 0 && rec[idx[b-1]].rms > rec[v].rms) { idx[b] = idx[b-1]; b--; }
        idx[b] = v;
    }
    return n >= 2 ? n-1 : 0;
}

/* (2026-11-17, lqa17) FIX_CONE_SLIT's geometry.  An interior vertex whose 3-D angle sum differs from 2 pi by more than min_rad
 * is a cone singularity (the flatten module's convention: AsmFlatten_crumple_faces' cone_rad 0.3).  The chart's strongest
 * cone is joined to the boundary along its shortest 3-D edge path, and the path is slit: every path vertex but the cone is
 * copied (same source vertex id, position, normal, layout), and the faces on the path's left take the copies -- the faces,
 * their order and their source vertex ids are unchanged (the audit's source ledger sees the same faces), the copies are
 * appended (existing vertex indices stay valid), and the slit's two sides become boundary.  out: the slit chart, its arrays
 * from arena.  Returns 0; 1 when no interior vertex reaches min_rad (no cone: no tear); -1 when the chart's surface is not a
 * manifold the path splits in two. */
#define ALA_PI 3.14159265358979323846
typedef struct { int32_t u, v; uint32_t f; } AlaEdgeUse;
static int ala_edge_use_order(const void *a, const void *b)
{
    const AlaEdgeUse *x = a, *y = b;
    return x->u != y->u ? (x->u < y->u ? -1 : 1) : x->v != y->v ? (x->v < y->v ? -1 : 1) : 0;
}

static int ala_cone_slit(Arena_T arena, const AsmChart *C, double min_rad, AsmChart *out, size_t *cone_out, double *defect_out,
                         size_t *edges_out, double *length_out)
{
    size_t nv = C->nv, nf = C->nf;
    if (!nv || !nf || !C->faces || !C->xyz || !C->vid || nf > UINT32_MAX/4) return -1;
    Arena_T s = Arena_new(); int rc = -1;
    AlaEdgeUse *eu = ARENA_ALLOC(s, 3*nf*sizeof *eu);
    for (size_t t = 0; t < nf; t++) for (int k = 0; k < 3; k++) {
        int32_t a = C->faces[3*t+(size_t)k], b = C->faces[3*t+(size_t)((k+1)%3)];
        if (a < 0 || b < 0 || (size_t)a >= nv || (size_t)b >= nv || a == b) goto end;
        AlaEdgeUse *e = eu+3*t+(size_t)k; e->u = a < b ? a : b; e->v = a < b ? b : a; e->f = (uint32_t)t;
    }
    qsort(eu, 3*nf, sizeof *eu, ala_edge_use_order);
    uint8_t *bnd = ARENA_CALLOC(s, nv, 1), *used = ARENA_CALLOC(s, nv, 1);
    size_t *deg = ARENA_CALLOC(s, nv+1, sizeof *deg);
    for (size_t i = 0; i < 3*nf;) {
        size_t e = i; while (e < 3*nf && eu[e].u == eu[i].u && eu[e].v == eu[i].v) e++;
        if (e-i > 2) goto end;   /* a non-manifold edge */
        if (e-i == 1) { bnd[eu[i].u] = 1; bnd[eu[i].v] = 1; }
        deg[eu[i].u]++; deg[eu[i].v]++; used[eu[i].u] = 1; used[eu[i].v] = 1;
        i = e;
    }
    /* the edge graph (CSR) with 3-D lengths, and each vertex's 3-D angle sum */
    size_t *first = ARENA_CALLOC(s, nv+1, sizeof *first);
    for (size_t v = 0; v < nv; v++) first[v+1] = first[v]+deg[v];
    int32_t *nb = ARENA_ALLOC(s, (first[nv] ? first[nv] : 1)*sizeof *nb); size_t *fill = ARENA_CALLOC(s, nv, sizeof *fill);
    for (size_t i = 0; i < 3*nf;) {
        size_t e = i; while (e < 3*nf && eu[e].u == eu[i].u && eu[e].v == eu[i].v) e++;
        nb[first[eu[i].u]+fill[eu[i].u]++] = eu[i].v; nb[first[eu[i].v]+fill[eu[i].v]++] = eu[i].u;
        i = e;
    }
    double *asum = ARENA_CALLOC(s, nv, sizeof *asum);
    for (size_t t = 0; t < nf; t++) for (int k = 0; k < 3; k++) {
        const float *o = C->xyz+3*(size_t)C->faces[3*t+(size_t)k], *p = C->xyz+3*(size_t)C->faces[3*t+(size_t)((k+1)%3)],
                    *q = C->xyz+3*(size_t)C->faces[3*t+(size_t)((k+2)%3)];
        double e1[3], e2[3], l1 = 0, l2 = 0, d = 0;
        for (int x = 0; x < 3; x++) { e1[x] = (double)p[x]-o[x]; e2[x] = (double)q[x]-o[x]; l1 += e1[x]*e1[x]; l2 += e2[x]*e2[x]; d += e1[x]*e2[x]; }
        if (!(l1 > 0) || !(l2 > 0)) goto end;
        double cs = d/sqrt(l1*l2); asum[C->faces[3*t+(size_t)k]] += acos(cs > 1 ? 1 : cs < -1 ? -1 : cs);
    }
    size_t cone = SIZE_MAX; double best = 0;
    for (size_t v = 0; v < nv; v++) {
        if (!used[v] || bnd[v]) continue;
        double defect = 2*ALA_PI-asum[v];
        if (fabs(defect) > fabs(best)) { best = defect; cone = v; }
    }
    if (cone == SIZE_MAX || !(fabs(best) > min_rad)) { rc = 1; goto end; }
    /* Dijkstra from the cone to the nearest boundary vertex (a simple O(n^2) scan: the charts this runs on are lone charts
     * still outside after every refinement, small) */
    double *dist = ARENA_ALLOC(s, nv*sizeof *dist); int32_t *prev = ARENA_ALLOC(s, nv*sizeof *prev); uint8_t *done_v = ARENA_CALLOC(s, nv, 1);
    for (size_t v = 0; v < nv; v++) { dist[v] = INFINITY; prev[v] = -1; }
    dist[cone] = 0; size_t end_v = SIZE_MAX;
    for (;;) {
        size_t u = SIZE_MAX;
        for (size_t v = 0; v < nv; v++) if (!done_v[v] && isfinite(dist[v]) && (u == SIZE_MAX || dist[v] < dist[u])) u = v;
        if (u == SIZE_MAX) break;
        done_v[u] = 1;
        if (bnd[u]) { end_v = u; break; }
        for (size_t j = first[u]; j < first[u+1]; j++) {
            size_t w = (size_t)nb[j]; if (done_v[w]) continue;
            double l = 0; for (int x = 0; x < 3; x++) { double d = (double)C->xyz[3*w+(size_t)x]-C->xyz[3*u+(size_t)x]; l += d*d; }
            if (dist[u]+sqrt(l) < dist[w]) { dist[w] = dist[u]+sqrt(l); prev[w] = (int32_t)u; }
        }
    }
    if (end_v == SIZE_MAX) goto end;
    size_t k = 0; for (size_t v = end_v; v != cone; v = (size_t)prev[v]) k++;
    size_t *path = ARENA_ALLOC(s, (k+1)*sizeof *path);   /* path[0] = the cone .. path[k] = the boundary vertex */
    { size_t i = k; for (size_t v = end_v;; v = (size_t)prev[v]) { path[i] = v; if (v == cone) break; i--; } }
    /* faces around each vertex (CSR) */
    size_t *ffirst = ARENA_CALLOC(s, nv+1, sizeof *ffirst);
    for (size_t t = 0; t < nf; t++) for (int x = 0; x < 3; x++) ffirst[(size_t)C->faces[3*t+(size_t)x]+1]++;
    for (size_t v = 0; v < nv; v++) ffirst[v+1] += ffirst[v];
    size_t *flist = ARENA_ALLOC(s, (3*nf)*sizeof *flist), *ffill = ARENA_CALLOC(s, nv, sizeof *ffill);
    for (size_t t = 0; t < nf; t++) for (int x = 0; x < 3; x++) { size_t v = (size_t)C->faces[3*t+(size_t)x]; flist[ffirst[v]+ffill[v]++] = t; }
    int32_t *faces = ARENA_ALLOC(arena, 3*nf*sizeof *faces); memcpy(faces, C->faces, 3*nf*sizeof *faces);
    size_t *up = ARENA_ALLOC(s, (3*nf ? 3*nf : 1)*sizeof *up);
    for (size_t i = 1; i <= k; i++) {
        size_t p = path[i], a = path[i-1], b = i < k ? path[i+1] : SIZE_MAX, n = ffirst[p+1]-ffirst[p];
        const size_t *fp = flist+ffirst[p];
        for (size_t x = 0; x < n; x++) up[x] = x;
        /* faces around p that share an edge (p, w) other than a path edge are on the same side */
        for (size_t x = 0; x < n; x++) for (size_t y = x+1; y < n; y++) {
            const int32_t *fx = C->faces+3*fp[x], *fy = C->faces+3*fp[y];
            for (int i1 = 0; i1 < 3; i1++) {
                size_t w = (size_t)fx[i1]; if (w == p || w == a || w == b) continue;
                if ((size_t)fy[0] == w || (size_t)fy[1] == w || (size_t)fy[2] == w) {
                    size_t rx = ala_uf_root(up, x), ry = ala_uf_root(up, y); if (rx != ry) up[rx > ry ? rx : ry] = rx < ry ? rx : ry;
                }
            }
        }
        size_t groups = 0, left = SIZE_MAX;
        for (size_t x = 0; x < n; x++) {
            if (ala_uf_root(up, x) == x) groups++;
            const int32_t *fx = C->faces+3*fp[x];
            for (int i1 = 0; i1 < 3; i1++) if ((size_t)fx[i1] == a && (size_t)fx[(i1+1)%3] == p) left = x;   /* a -> p in its winding */
        }
        if (groups != 2 || left == SIZE_MAX) goto end;
        size_t lroot = ala_uf_root(up, left);
        for (size_t x = 0; x < n; x++) if (ala_uf_root(up, x) == lroot)
            for (int i1 = 0; i1 < 3; i1++) if ((size_t)faces[3*fp[x]+(size_t)i1] == p) faces[3*fp[x]+(size_t)i1] = (int32_t)(nv+i-1);
    }
    /* the slit chart: the copies appended */
    size_t nv2 = nv+k;
    *out = *C; out->nv = nv2; out->faces = faces;
    out->vid = ARENA_ALLOC(arena, nv2*sizeof *out->vid); memcpy(out->vid, C->vid, nv*sizeof *out->vid);
    out->xyz = ARENA_ALLOC(arena, 3*nv2*sizeof *out->xyz); memcpy(out->xyz, C->xyz, 3*nv*sizeof *out->xyz);
    out->boundary = ARENA_ALLOC(arena, nv2); if (C->boundary) memcpy(out->boundary, C->boundary, nv); else memset(out->boundary, 0, nv);
    if (C->nrm) { out->nrm = ARENA_ALLOC(arena, 3*nv2*sizeof *out->nrm); memcpy(out->nrm, C->nrm, 3*nv*sizeof *out->nrm); }
    if (C->uv) { out->uv = ARENA_ALLOC(arena, 2*nv2*sizeof *out->uv); memcpy(out->uv, C->uv, 2*nv*sizeof *out->uv); }
    if (C->placed_uv) { out->placed_uv = ARENA_ALLOC(arena, 2*nv2*sizeof *out->placed_uv); memcpy(out->placed_uv, C->placed_uv, 2*nv*sizeof *out->placed_uv); }
    if (C->repaired) { out->repaired = ARENA_ALLOC(arena, nv2); memcpy(out->repaired, C->repaired, nv); }
    double length = 0;
    for (size_t i = 1; i <= k; i++) {
        size_t p = path[i], d = nv+i-1;
        out->vid[d] = C->vid[p]; memcpy(out->xyz+3*d, C->xyz+3*p, 3*sizeof *out->xyz);
        if (out->nrm) memcpy(out->nrm+3*d, C->nrm+3*p, 3*sizeof *out->nrm);
        if (out->uv) memcpy(out->uv+2*d, C->uv+2*p, 2*sizeof *out->uv);
        if (out->placed_uv) memcpy(out->placed_uv+2*d, C->placed_uv+2*p, 2*sizeof *out->placed_uv);
        if (out->repaired) out->repaired[d] = C->repaired[p];
        out->boundary[d] = 1; out->boundary[p] = 1;
        double l = 0; for (int x = 0; x < 3; x++) { double e = (double)C->xyz[3*p+(size_t)x]-C->xyz[3*path[i-1]+(size_t)x]; l += e*e; }
        length += sqrt(l);
    }
    out->boundary[cone] = 1;
    *cone_out = cone; *defect_out = best; *edges_out = k; *length_out = length; rc = 0;
end:
    Arena_dispose(&s);
    return rc;
}

/* (2026-11-17, lqa13/15) FIX_LAST_CUT's bookkeeping, from the pass's cut records (kind 1 = a last-resort cut): a piece the
 * last resort did not bring inside (done[piece] 0) gets every seam it cut joined again -- a cut that fixes nothing is no
 * tear to keep, and its layout went back to the glued one, which those seams hold.  Marks each record kept or not; returns
 * the seams joined again. */
static size_t ala_last_cut_undo(uint8_t *join, size_t nr, AlaCutRecord *rec, size_t n_rec, const uint8_t *done, size_t np)
{
    size_t undone = 0;
    for (size_t k = 0; k < n_rec; k++) {
        AlaCutRecord *r = rec+k;
        if ((r->kind != 1 && r->kind != 3 && r->kind != 4 && r->kind != 5) || r->piece >= np) continue;   /* (lqa18/19) every last-resort kind */
        r->kept = done[r->piece] ? 1 : 0;
        if (!r->kept && r->rel < nr && !join[r->rel]) { join[r->rel] = 1; undone++; }
    }
    return undone;
}

typedef struct AlaReport {
    size_t charts, leaves, uncertified_leaves, leaf_failed, groups, singles, rounds, solves, failed_solves, dropped_rels, detached, split_links;
    size_t joins_required, torn, metric_charts, deferred_pairs, self_pairs, polished, polish_reverted, evicted;
    size_t solo_solved, solo_kept, solo_metric;   /* lone charts outside the metric certificate, solved alone */
    size_t fix_rounds, fix_cut, fix_solved, fix_reverted, fix_left_metric, fix_left_pairs, fix_released_rows;   /* the qualification pass */
    double fix_cut_area, fix_left_overlap, fix_seconds;
    /* (2026-11-16) FIX_SLIVERS / FIX_SEPARATE: the switches; sliver charts re-solved (summed over rounds); kept overlap
     * pairs made cannot-links, pairs separated, joins cut and their price (ala_fix_separate) */
    int fix_slivers_on, fix_separate_on;
    int fix_band10_on; size_t fix_band10_charts;   /* (2026-11-16, lqa3) FIX_BAND10: charts weighed on the 10% band (summed) */
    int fix_barrier_on; size_t fix_barrier_charts; /* (2026-11-16, lqa4) FIX_BARRIER_AUDIT: refused charts given the 25% barrier */
    int fix_relax_on; size_t fix_relax_moves, fix_relax_bad_before, fix_relax_bad_after;   /* (lqa5) FIX_RELAX (summed over solves) */
    int fix_child_on; size_t fix_child_solved, fix_child_inside, fix_child_kept;   /* (lqa7) FIX_CHILD_SOLVE: contact children solved alone */
    size_t fix_child_retried, fix_child_retry_inside;   /* (lqa8) FIX_CHILD_RETRY: refused children solved again with the 25% barrier */
    /* (lqa9) FOLLOW_MEASURE: listed pairs the follow-up's measurement replaced, pairs it listed, metric shares it set (summed
     * over its rounds); FIX_PROGRESS: the culprits measured at the start of each qualification round */
    int follow_measure_on; size_t follow_dropped, follow_listed, follow_shares;
    int fix_progress_on; size_t fix_culprits[ASM_LAYER_FIX_ROUNDS_MAX], fix_culprit_rounds;
    /* (lqa10) FIX_REFINE: single-chart pieces outside the certificate after their solve; kept at each level (0 = their
     * own faces, unguarded); none kept; refinements that could not be built; faces the kept refinements added; free solves */
    int fix_refine_on;
    size_t refine_candidates, refine_levels[ASM_LAYER_REFINE_LEVELS+1], refine_none, refine_errors, refine_added, refine_rounds;
    double refine_seconds;
    /* (lqa10) FIX_FREE_PIECES: glued pieces left with a chart outside the certificate, solved unguarded; kept; charts
     * brought inside; free solves */
    int fix_free_pieces_on; size_t free_pieces, free_pieces_kept, free_charts_fixed, free_rounds; double free_seconds;
    /* (lqa11) FIX_GLUED_REFINE: pieces kept with their failing charts refined in place, per level; charts kept refined; the
     * faces they added; refinements that could not be built */
    int fix_glued_refine_on; size_t glued_kept[ASM_LAYER_REFINE_LEVELS+1], glued_charts, glued_added, glued_errors;
    /* (lqa12) FIX_RESEED: pieces kept with their failing charts re-seeded from the certified leaf (unrefined); charts fitted
     * in all attempts; re-seeds refused before the solve for a flipped face or a chart left unfitted; the largest witness
     * RMS of a fitted chart after its rigid fit, over the pieces put back and over the pieces kept (vox) */
    int fix_reseed_on; size_t reseed_kept, reseed_charts, reseed_refused; double reseed_rms_back, reseed_rms_kept;
    /* (lqa13) FIX_FREE_SEPARATE: free pieces kept once the contact pairs they made were separated (the minimum cut), those
     * pairs, the joins cut; FIX_LAST_CUT: pieces kept after the last resort, the seams it cut, its rounds */
    int fix_free_separate_on, fix_last_cut_on;
    /* (lqa15) FIX_TARGETED_REFINE: attempts a piece skipped (none of its charts went up a level), candidates kept at a
     * lower level than the attempt's; the last resort's rounds that cut for more than one chart outside */
    int fix_targeted_refine_on; size_t targeted_skipped, targeted_kept_level, last_cut_multi_rounds;
    /* (lqa16) FIX_LAST_CUT_REJOIN: re-join trials of kept pieces' last-resort cuts, and the cuts joined again */
    int fix_last_cut_rejoin_on; size_t last_cut_rejoin_trials, last_cut_rejoined;
    /* (lqa18) FIX_KEEP_REVERTED: pieces kept on the layout before a reverted solve; the last resort: seams cut to free a chart
     * outright, joined seams cut for failing the witness test, charts outside left standing alone for the lone stage, re-join
     * trials not run (the cap) */
    int fix_keep_reverted_on; size_t free_kept_reverted, last_cut_freed_seams, last_cut_fail_seams, last_cut_lone_bad,
    last_cut_rejoin_skipped, last_cut_unfitted_seams;
    /* (lqa17) FIX_LONE_RECHECK: lone certified leaves measured as they now stand, and those outside; FIX_CONE_SLIT: lone charts
     * brought inside by cone slits, the slits kept (edges, 3-D length) and those put back */
    int fix_lone_recheck_on, fix_cone_slit_on; size_t lone_rechecked, lone_recheck_bad, cone_slit_charts, cone_slits, cone_slit_edges,
    cone_slits_undone; double cone_slit_length;
    /* (lqa20) FIX_CHILD_SEED: contact children whose inherited layout held a face with no valid map, and how they were seeded
     * (the parent's leaf, their own source map, left as inherited; forced: an experiment); FIX_CHILD_SLIT: contact children
     * brought inside by cone slits; FIX_PACK_VALID: charts left out of the layout (those the pack itself refused among
     * them: pack_drops), their area and the joins cut for them */
    int fix_child_seed_on, fix_child_slit_on, fix_pack_valid_on; size_t child_seed_invalid, child_seed_leaf, child_seed_source,
    child_seed_left, child_seed_forced, cone_slit_children, charts_unplaced, unplaced_joins_cut, pack_drops; double unplaced_area;
    int fix_unplace_outside_on; size_t outside_unplaced;   /* (lqa20) one-chart pieces left out: outside after every attempt */
    size_t free_sep_pieces, free_sep_pairs, free_sep_rels, last_cut_kept, last_cut_rels, last_cut_rounds, last_cut_undone;
    size_t fix_sliver_charts, fix_sep_links, fix_sep_pairs, fix_sep_rels; double fix_sep_price;
    size_t mincut_pairs, mincut_rels, shed_children, shed_faces;   /* overlap min cuts (ala_cut_cannot_links); trim children */
    size_t lone_restored;   /* lone certified leaves given their leaf layout back */
    size_t winding_groups, winding_cut;   /* groups ringed around the axis, joins cut to open them (ala_cut_windings) */
    size_t unmeasured_pairs;   /* group solves' triangle pairs whose material test could not finish (lower-bound contacts) */
    size_t guard_fused, guard_dependent, guard_cut;   /* (pe20y) the child-rejoin guard: fused walls, rejoin-dependent, rejoins cut */
    size_t fused_cut_walls, fused_cut_pairs, fused_cut_rels; double fused_cut_price;   /* (pe20z) the fused-wall cut */
    size_t final_judged, final_walls, final_audit_walls, final_pairs, final_rels; double final_price; int final_on, final_passes;   /* (pe23) */
    double mincut_capacity, shed_area, winding_price;
    double deferred_area, self_area, polish_seconds, solo_self_area, solo_seconds;
    double prepare_seconds, group_seconds, solve_seconds, finalize_seconds, wall_seconds, largest_group_seconds;
} AlaReport;

/* Components of the in-play charts along join relations, as runs of order[]. */
static size_t ala_components(Arena_T arena, const AsmRun *run, const uint8_t *join, const uint8_t *in_play,
                             size_t *order, size_t *starts, size_t *counts)
{
    size_t nc = run->n_charts, *parent = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *parent);
    for (size_t c = 0; c < nc; c++) parent[c] = c;
    for (size_t i = 0; i < run->n_rels; i++) {
        const AsmRelation *r = run->rels+i; if (!join[i]) continue;
        if (!in_play[r->a] || !in_play[r->b]) continue;
        size_t a = apr_root(parent, (size_t)r->a), b = apr_root(parent, (size_t)r->b); if (a != b) parent[a > b ? a : b] = a < b ? a : b;
    }
    size_t *count = ARENA_CALLOC(arena, nc ? nc : 1, sizeof *count), *slot = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *slot);
    for (size_t c = 0; c < nc; c++) if (in_play[c]) count[apr_root(parent, c)]++;
    size_t groups = 0, at = 0;
    for (size_t c = 0; c < nc; c++) if (in_play[c] && apr_root(parent, c) == c) { slot[c] = groups; starts[groups] = at; counts[groups] = 0; at += count[c]; groups++; }
    for (size_t c = 0; c < nc; c++) if (in_play[c]) { size_t g = slot[apr_root(parent, c)]; order[starts[g]+counts[g]++] = c; }
    return groups;
}

static int ala_job_order(const void *x, const void *y)
{
    const AlaJob *a = x, *b = y;
    if (a->count != b->count) return a->count > b->count ? -1 : 1;
    return a->first < b->first ? -1 : a->first > b->first;
}
static int ala_job_area_order(const void *x, const void *y)
{
    const AlaJob *a = x, *b = y;
    if (a->area != b->area) return a->area > b->area ? -1 : 1;
    return a->first < b->first ? -1 : a->first > b->first;
}

/* (2026-10-29) two triangles of one layout overlap: no separating axis among their six edge normals with a penetration
 * above eps */
static int ala_tri_overlap(const double *p, const double *q, double eps)
{
    const double *t[2] = {p, q};
    for (int s = 0; s < 2; s++) for (int e = 0; e < 3; e++) {
        const double *a = t[s]+2*e, *b = t[s]+2*((e+1)%3);
        double nx = a[1]-b[1], ny = b[0]-a[0], len = hypot(nx, ny);
        if (!(len > 0)) continue;
        nx /= len; ny /= len;
        double lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY};
        for (int u = 0; u < 2; u++) for (int k = 0; k < 3; k++) {
            double d = nx*t[u][2*k]+ny*t[u][2*k+1]; lo[u] = fmin(lo[u], d); hi[u] = fmax(hi[u], d);
        }
        if (hi[0] <= lo[1]+eps || hi[1] <= lo[0]+eps) return 0;
    }
    return 1;
}

static int ala_u64_order(const void *x, const void *y)
{ uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y; return (a > b)-(a < b); }

/* (2026-10-29, the user on the trimmed faces: "Split them off") the faces one trim took from its chart, as the chart's
 * own vertex ids (a trim keeps every vertex), for the contact child that receives them (ala_shed_children) */
typedef struct AlaShed { size_t chart, nf, order; int32_t *faces; } AlaShed;

/* (2026-10-29, pe12) a chart as it was before its first trim of a qualification round, to come back whole */
typedef struct AlaTrimSave { size_t chart, nf; double area3d; int32_t *faces; uint8_t *boundary; } AlaTrimSave;

/* 1 when a JOINED seam of chart c is no longer measurable as the audit measures it: a witness without both sides'
 * trims (valid != 3), or the boundary runs that weigh the witnesses not matching (AsmBoundary_weights).  The audit
 * counts such a seam as an unresolved repair seam, which the take-in never waives. */
static int ala_trim_breaks_seams(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *join, size_t c)
{
    for (size_t tj = touch->first[c]; tj < touch->first[c+1]; tj++) {
        size_t i = touch->list[tj]; const AsmRelation *R = run->rels+i;
        if (!join[i] || R->a == R->b || R->a < 0 || R->b < 0 || R->corr_first < 0 || R->corr_count <= 0) continue;
        if ((size_t)R->corr_first+(size_t)R->corr_count > run->n_corr) return 1;
        const AsmCorr *corr = run->corr+R->corr_first;
        for (int32_t k = 0; k < R->corr_count; k++) if (corr[k].valid != 3) return 1;
        Arena_Mark m = Arena_save(arena);
        double *w = ARENA_ALLOC(arena, (size_t)R->corr_count*sizeof *w);
        int bad = AsmBoundary_weights(arena, run->charts+R->a, run->charts+R->b, corr, (size_t)R->corr_count, w) != 0;
        Arena_restore(arena, m);
        if (bad) return 1;
    }
    return 0;
}

/* (pe12, pe14) The joined seams of the charts `which` marks (trimmed in this pass; cut charts skipped), re-checked in
 * parallel as the audit measures them (ala_trim_breaks_seams).  A chart that fails gets back its faces from its save
 * (saves[] hold each chart as it was before its first trim of the round), its correspondences rebuilt from them, and
 * its sheds from index first_shed on are dropped.  revert[] (chart-sized) marks the charts restored.  Returns how many
 * (the faces and area given back in *faces_back, *area_back), or -1. */
static long ala_trim_verify(Arena_T scratch, AsmRun *run, const AlaTouch *touch, const uint8_t *join, const uint8_t *which,
                            const uint8_t *cut, const AlaTrimSave *saves, size_t n_saves, AlaShed *sheds, size_t *n_sheds,
                            size_t first_shed, int workers, uint8_t *revert, size_t *faces_back, double *area_back)
{
    size_t nc = run->n_charts, back = 0;
    *faces_back = 0; *area_back = 0;
    memset(revert, 0, nc ? nc : 1);
    int total = (int)n_saves, si = 0;
#pragma omp parallel num_threads(workers)
    {
        Arena_T ta = Arena_new();
#pragma omp for schedule(dynamic,16)
        for (si = 0; si < total; si++) {
            size_t c = saves[si].chart;
            if (!which[c] || cut[c]) continue;
            Arena_Mark tm = Arena_save(ta);
            revert[c] = (uint8_t)ala_trim_breaks_seams(ta, run, touch, join, c);
            Arena_restore(ta, tm);
        }
        Arena_dispose(&ta);
    }
    for (size_t s = 0; s < n_saves; s++) {
        const AlaTrimSave *sv = saves+s; AsmChart *C = run->charts+sv->chart;
        if (!revert[sv->chart]) continue;
        back++; *faces_back += sv->nf-C->nf; *area_back += sv->area3d-C->area3d;
        memcpy(C->faces, sv->faces, 3*sv->nf*sizeof *C->faces); C->nf = sv->nf; C->area3d = sv->area3d;
        if (sv->boundary && C->boundary) memcpy(C->boundary, sv->boundary, C->nv);
    }
    if (back) {
        size_t retrims = 0, w = first_shed;
        if (AsmContinuity_retrim(scratch, run, revert, &retrims)) return -1;   /* their trims from their whole faces */
        for (size_t s = first_shed; s < *n_sheds; s++) if (!revert[sheds[s].chart]) sheds[w++] = sheds[s];
        *n_sheds = w;
    }
    return (long)back;
}











static int ala_trim_overlap(Arena_T arena, AsmRun *run, const AlaTouch *touch, const uint8_t *join, size_t c, size_t o,
                            size_t *faces_removed, double *area_removed, Arena_T shed_arena, AlaShed *shed, size_t *protected_left)
{
    AsmChart *C = run->charts+c; const AsmChart *O = run->charts+o;
    *faces_removed = 0; *area_removed = 0;
    if (shed) memset(shed, 0, sizeof *shed);
    if (protected_left) *protected_left = 0;
    if (!C->placed_uv || !O->placed_uv || C->nf < 2 || !O->nf) return 1;
    Arena_Mark mark = Arena_save(arena);
    uint8_t *keep = ARENA_CALLOC(arena, C->nv ? C->nv : 1, 1);
    for (size_t tj = touch->first[c]; tj < touch->first[c+1]; tj++) {
        size_t i = touch->list[tj]; const AsmRelation *R = run->rels+i;
        if (!join[i] || R->corr_first < 0 || R->a == R->b) continue;
        int side = R->a == (int32_t)c ? 0 : R->b == (int32_t)c ? 1 : -1; if (side < 0) continue;
        for (int32_t k = 0; k < R->corr_count; k++) {
            const AsmCorr *cr = run->corr+(size_t)R->corr_first+(size_t)k; int32_t v = side ? cr->vb : cr->va;
            if (v >= 0 && (size_t)v < C->nv) keep[v] = 1;
        }
    }
    /* (2026-10-29, pe12c) and the boundary runs between them: the audit weighs a seam's witnesses along the chart boundary
     * between consecutive witnesses up to ASM_CONT_RUN_MAX_STEP of arc (AsmBoundary_weights_loops), so every vertex of a
     * boundary path from one joined-seam witness to the next within that arc keeps its faces (pe10: 7,596 joined seams of
     * trimmed charts became unmeasurable; pe12's two face rings around the witnesses kept 9x the overlaps) */
    if (C->nf && C->xyz) {
        uint8_t *witness = ARENA_ALLOC(arena, C->nv ? C->nv : 1); memcpy(witness, keep, C->nv ? C->nv : 1);
        uint64_t *ek = ARENA_ALLOC(arena, 3*C->nf*sizeof *ek);
        for (size_t t = 0; t < C->nf; t++) for (int k = 0; k < 3; k++) {
            uint32_t x = (uint32_t)C->faces[3*t+(size_t)k], y = (uint32_t)C->faces[3*t+(size_t)((k+1)%3)];
            ek[3*t+(size_t)k] = (uint64_t)(x < y ? x : y) << 32 | (x < y ? y : x);
        }
        qsort(ek, 3*C->nf, sizeof *ek, ala_u64_order);
        size_t *bfirst = ARENA_CALLOC(arena, C->nv+1, sizeof *bfirst), nb = 0;
        for (size_t i = 0, j; i < 3*C->nf; i = j) {   /* the boundary edges: used by one face */
            for (j = i+1; j < 3*C->nf && ek[j] == ek[i]; j++) {}
            if (j-i == 1) { bfirst[(ek[i] >> 32)+1]++; bfirst[(ek[i] & 0xffffffffu)+1]++; ek[nb++] = ek[i]; }
        }
        for (size_t v = 0; v < C->nv; v++) bfirst[v+1] += bfirst[v];
        int32_t *bnext = ARENA_ALLOC(arena, (bfirst[C->nv] ? bfirst[C->nv] : 1)*sizeof *bnext);
        size_t *bfill = ARENA_ALLOC(arena, (C->nv ? C->nv : 1)*sizeof *bfill); memcpy(bfill, bfirst, C->nv*sizeof *bfill);
        for (size_t e = 0; e < nb; e++) {
            int32_t x = (int32_t)(ek[e] >> 32), y = (int32_t)(ek[e] & 0xffffffffu);
            bnext[bfill[x]++] = y; bnext[bfill[y]++] = x;
        }
        int32_t *path = ARENA_ALLOC(arena, (C->nv ? C->nv : 1)*sizeof *path);
        for (size_t w = 0; w < C->nv; w++) {
            if (!witness[w]) continue;
            for (size_t d = bfirst[w]; d < bfirst[w+1]; d++) {   /* each way along the boundary */
                int32_t prev = (int32_t)w, cur = bnext[d]; size_t n = 0; double arc = 0; int reached = 0;
                for (;;) {
                    const float *p = C->xyz+3*(size_t)prev, *q = C->xyz+3*(size_t)cur;
                    arc += sqrt((double)(q[0]-p[0])*(q[0]-p[0])+(double)(q[1]-p[1])*(q[1]-p[1])+(double)(q[2]-p[2])*(q[2]-p[2]));
                    if (arc > ASM_CONT_RUN_MAX_STEP || (size_t)cur == w) break;
                    if (witness[cur]) { reached = 1; break; }
                    path[n++] = cur;
                    if (bfirst[cur+1]-bfirst[cur] != 2 || n >= C->nv) break;   /* a non-manifold boundary vertex ends the walk */
                    int32_t next = bnext[bfirst[cur]] == prev ? bnext[bfirst[cur]+1] : bnext[bfirst[cur]];
                    prev = cur; cur = next;
                }
                if (reached) for (size_t q = 0; q < n; q++) keep[path[q]] = 1;
            }
        }
    }
    /* the grid over o's faces */
    double lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY}, edge = 0;
    for (size_t t = 0; t < O->nf; t++) for (int k = 0; k < 3; k++) {
        const double *p = O->placed_uv+2*(size_t)O->faces[3*t+(size_t)k], *q = O->placed_uv+2*(size_t)O->faces[3*t+(size_t)((k+1)%3)];
        for (int d = 0; d < 2; d++) { lo[d] = fmin(lo[d], p[d]); hi[d] = fmax(hi[d], p[d]); }
        edge += hypot(q[0]-p[0], q[1]-p[1]);
    }
    double h = fmax(2*edge/(3.0*(double)O->nf), 1e-6);
    size_t gx = (size_t)fmin(4096, floor((hi[0]-lo[0])/h)+1), gy = (size_t)fmin(4096, floor((hi[1]-lo[1])/h)+1);
    if (!(gx >= 1 && gy >= 1)) { Arena_restore(arena, mark); return 1; }
    size_t *first = ARENA_CALLOC(arena, gx*gy+1, sizeof *first);
    for (size_t t = 0; t < O->nf; t++) {   /* the CSR's counts, then its fill below */
        double a[2] = {INFINITY, INFINITY}, b[2] = {-INFINITY, -INFINITY};
        for (int k = 0; k < 3; k++) for (int d = 0; d < 2; d++) {
            double x = O->placed_uv[2*(size_t)O->faces[3*t+(size_t)k]+(size_t)d]; a[d] = fmin(a[d], x); b[d] = fmax(b[d], x);
        }
        size_t i0 = (size_t)fmax(0, floor((a[0]-lo[0])/h)), i1 = (size_t)fmin((double)gx-1, floor((b[0]-lo[0])/h));
        size_t j0 = (size_t)fmax(0, floor((a[1]-lo[1])/h)), j1 = (size_t)fmin((double)gy-1, floor((b[1]-lo[1])/h));
        for (size_t j = j0; j <= j1; j++) for (size_t i = i0; i <= i1; i++) first[j*gx+i+1]++;
    }
    for (size_t g = 0; g < gx*gy; g++) first[g+1] += first[g];
    int32_t *cell = ARENA_ALLOC(arena, (first[gx*gy] ? first[gx*gy] : 1)*sizeof *cell);
    {
        size_t *fill = ARENA_CALLOC(arena, gx*gy, sizeof *fill);
        for (size_t t = 0; t < O->nf; t++) {
            double a[2] = {INFINITY, INFINITY}, b[2] = {-INFINITY, -INFINITY};
            for (int k = 0; k < 3; k++) for (int d = 0; d < 2; d++) {
                double x = O->placed_uv[2*(size_t)O->faces[3*t+(size_t)k]+(size_t)d]; a[d] = fmin(a[d], x); b[d] = fmax(b[d], x);
            }
            size_t i0 = (size_t)fmax(0, floor((a[0]-lo[0])/h)), i1 = (size_t)fmin((double)gx-1, floor((b[0]-lo[0])/h));
            size_t j0 = (size_t)fmax(0, floor((a[1]-lo[1])/h)), j1 = (size_t)fmin((double)gy-1, floor((b[1]-lo[1])/h));
            for (size_t j = j0; j <= j1; j++) for (size_t i = i0; i <= i1; i++) cell[first[j*gx+i]+fill[j*gx+i]++] = (int32_t)t;
        }
    }
    /* c's faces over o */
    uint8_t *drop = ARENA_CALLOC(arena, C->nf, 1); size_t n_drop = 0;
    for (size_t t = 0; t < C->nf; t++) {
        const int32_t *f = C->faces+3*t; double p[6], a[2] = {INFINITY, INFINITY}, b[2] = {-INFINITY, -INFINITY};
        int prot = keep[f[0]] || keep[f[1]] || keep[f[2]], hit = 0;
        if (prot && !protected_left) continue;
        for (int k = 0; k < 3; k++) for (int d = 0; d < 2; d++) {
            p[2*k+d] = C->placed_uv[2*(size_t)f[k]+(size_t)d]; a[d] = fmin(a[d], p[2*k+d]); b[d] = fmax(b[d], p[2*k+d]);
        }
        if (b[0] < lo[0] || a[0] > hi[0] || b[1] < lo[1] || a[1] > hi[1]) continue;
        size_t i0 = (size_t)fmax(0, floor((a[0]-lo[0])/h)), i1 = (size_t)fmin((double)gx-1, floor((b[0]-lo[0])/h));
        size_t j0 = (size_t)fmax(0, floor((a[1]-lo[1])/h)), j1 = (size_t)fmin((double)gy-1, floor((b[1]-lo[1])/h));
        for (size_t j = j0; j <= j1 && !hit; j++) for (size_t i = i0; i <= i1 && !hit; i++)
            for (size_t q = first[j*gx+i]; q < first[j*gx+i+1]; q++) {
                const int32_t *g = O->faces+3*(size_t)cell[q]; double r[6];
                for (int k = 0; k < 3; k++) { r[2*k] = O->placed_uv[2*(size_t)g[k]]; r[2*k+1] = O->placed_uv[2*(size_t)g[k]+1]; }
                if (ala_tri_overlap(p, r, 1e-3)) { hit = 1; break; }
            }
        if (!hit) continue;
        if (prot) (*protected_left)++;   /* a protected face on o: only o can lose this overlap */
        else { drop[t] = 1; n_drop++; }
    }
    if (!n_drop) { Arena_restore(arena, mark); return 0; }
    /* the largest connected part of what remains */
    int32_t *parent = ARENA_ALLOC(arena, C->nv*sizeof *parent);
    for (size_t v = 0; v < C->nv; v++) parent[v] = (int32_t)v;
    for (size_t t = 0; t < C->nf; t++) if (!drop[t]) for (int k = 1; k < 3; k++) {
        int32_t x = C->faces[3*t], y = C->faces[3*t+(size_t)k];
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        while (parent[y] != y) y = parent[y] = parent[parent[y]];
        if (x != y) parent[x > y ? x : y] = x < y ? x : y;
    }
    double *part = ARENA_CALLOC(arena, C->nv, sizeof *part), total = 0, *farea = ARENA_ALLOC(arena, C->nf*sizeof *farea);
    for (size_t t = 0; t < C->nf; t++) {
        const int32_t *f = C->faces+3*t; double e[3], g[3], x[3];
        for (int q = 0; q < 3; q++) {
            e[q] = (double)C->xyz[3*(size_t)f[1]+(size_t)q]-C->xyz[3*(size_t)f[0]+(size_t)q];
            g[q] = (double)C->xyz[3*(size_t)f[2]+(size_t)q]-C->xyz[3*(size_t)f[0]+(size_t)q];
        }
        for (int q = 0; q < 3; q++) x[q] = e[(q+1)%3]*g[(q+2)%3]-e[(q+2)%3]*g[(q+1)%3];
        farea[t] = .5*sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]); total += farea[t];
        if (!drop[t]) { int32_t r = f[0]; while (parent[r] != r) r = parent[r]; part[r] += farea[t]; }
    }
    int32_t best = -1; for (size_t v = 0; v < C->nv; v++) if (part[v] > 0 && (best < 0 || part[v] > part[best])) best = (int32_t)v;
    if (best < 0 || part[best] < ala_trim_rest*total) { Arena_restore(arena, mark); return 1; }
    for (size_t t = 0; t < C->nf; t++) {   /* (pe12) a protected face never leaves with a smaller part: refused instead */
        const int32_t *f = C->faces+3*t; int32_t r = f[0]; while (parent[r] != r) r = parent[r];
        if (!drop[t] && r != best && (keep[f[0]] || keep[f[1]] || keep[f[2]])) { Arena_restore(arena, mark); return 2; }
    }
    size_t m = 0, n_shed = 0; double removed = 0;
    int32_t *gone = shed_arena && shed ? ARENA_ALLOC(arena, 3*C->nf*sizeof *gone) : NULL;   /* slot t is intact at step t */
    for (size_t t = 0; t < C->nf; t++) {
        int32_t r = C->faces[3*t]; while (parent[r] != r) r = parent[r];
        if (drop[t] || r != best) {
            removed += farea[t];
            if (gone) memcpy(gone+3*n_shed++, C->faces+3*t, 3*sizeof *gone);
            continue;
        }
        if (m != t) memcpy(C->faces+3*m, C->faces+3*t, 3*sizeof *C->faces);
        m++;
    }
    if (gone && n_shed) {
        shed->chart = c; shed->nf = n_shed; shed->faces = ARENA_ALLOC(shed_arena, 3*n_shed*sizeof *shed->faces);
        memcpy(shed->faces, gone, 3*n_shed*sizeof *gone);
    }
    *faces_removed = C->nf-m; *area_removed = removed; C->nf = m; C->area3d = total-removed;
    if (C->boundary) {   /* the boundary of what remains: edges of one face */
        uint64_t *key = ARENA_ALLOC(arena, (3*m ? 3*m : 1)*sizeof *key);
        for (size_t t = 0; t < m; t++) for (int k = 0; k < 3; k++) {
            uint32_t x = (uint32_t)C->faces[3*t+(size_t)k], y = (uint32_t)C->faces[3*t+(size_t)((k+1)%3)];
            key[3*t+(size_t)k] = (uint64_t)(x < y ? x : y) << 32 | (x < y ? y : x);
        }
        qsort(key, 3*m, sizeof *key, ala_u64_order);
        memset(C->boundary, 0, C->nv);
        for (size_t i = 0; i < 3*m;) {
            size_t j = i; while (j < 3*m && key[j] == key[i]) j++;
            if (j-i == 1) { C->boundary[key[i] >> 32] = 1; C->boundary[key[i] & 0xffffffffu] = 1; }
            i = j;
        }
    }
    Arena_restore(arena, mark);
    return 0;
}

static int ala_shed_order(const void *x, const void *y)
{
    const AlaShed *a = x, *b = y;
    if (a->chart != b->chart) return a->chart < b->chart ? -1 : 1;
    return (a->order > b->order)-(a->order < b->order);
}

/* (2026-11-18, lqa20) The faces of `chart` that the layout uv leaves without a valid map under the chart's parity --
 * flipped, collapsed or not finite: am_measure's `invalid`, the faces the region pack refuses a whole layout for
 * (AsmMetric_preserved).  SIZE_MAX when the chart's 3-D metric cannot be prepared (a degenerate source face: the pack's
 * source_metric_failed). */
static size_t ala_layout_invalid(Arena_T scratch, const AsmChart *chart, const double *uv)
{
    if (!chart->nf || !uv) return 0;
    Arena_Mark mark = Arena_save(scratch);
    AsmMetricFace *metric = ARENA_ALLOC(scratch, chart->nf*sizeof *metric); AsmMetricStats st; memset(&st, 0, sizeof st);
    size_t bad = SIZE_MAX;
    if (!AsmMetric_prepare(chart, metric)) { AsmMetric_measure_encoded_uv64(chart, metric, uv, &st); bad = st.invalid; }
    Arena_restore(scratch, mark);
    return bad;
}

/* (lqa20) VESUVIUS_LAYER_DUMP_CHARTS: a comma-separated list of chart ids whose stages are dumped (ala_dump_chart) */
static int ala_dump_wanted(size_t c)
{
    const char *e = getenv("VESUVIUS_LAYER_DUMP_CHARTS");
    while (e && *e) {
        char *end = NULL; unsigned long long v = strtoull(e, &end, 10);
        if (end == e) break;
        if ((size_t)v == c) return 1;
        e = *end == ',' ? end+1 : end;
    }
    return 0;
}

/* (lqa20) A diagnostic text dump of one chart for analysis outside the engine: <dir>/layer_chart_<id>_<tag>.txt -- a
 * header, then per vertex "v x y z u v source_vertex shared" (shared: nullable, 1 where a face of the chart's parent as
 * it now stands uses the vertex too, else -1) and per face "f a b c".  uv: the layout to write (nullable: the chart's
 * own).  Charts over ASM_LAYER_CHART_DUMP_FACES faces are skipped; a failed write is not an error of the run. */
static void ala_dump_chart(const char *dir, const AsmChart *chart, size_t id, const char *tag, const double *uv, const uint8_t *shared)
{
    if (!dir || !chart->nf || chart->nf > ASM_LAYER_CHART_DUMP_FACES || !chart->xyz || !chart->faces) return;
    if (!uv) uv = chart->placed_uv;
    char path[2048]; snprintf(path, sizeof path, "%s/layer_chart_%zu_%s.txt", dir, id, tag);
    FILE *f = fopen(path, "wb"); if (!f) return;
    fprintf(f, "chart %zu parent %d flags %u cube %d nv %zu nf %zu area %.17g layout %d\n", id, (int)chart->parent, (unsigned)chart->flags,
            (int)chart->cube, chart->nv, chart->nf, chart->area3d, uv != NULL);
    for (size_t v = 0; v < chart->nv; v++)
        fprintf(f, "v %.9g %.9g %.9g %.17g %.17g %d %d\n", (double)chart->xyz[3*v], (double)chart->xyz[3*v+1], (double)chart->xyz[3*v+2],
                uv ? uv[2*v] : 0.0, uv ? uv[2*v+1] : 0.0, chart->vid ? (int)chart->vid[v] : -1, shared ? (int)shared[v] : -1);
    for (size_t t = 0; t < chart->nf; t++) fprintf(f, "f %d %d %d\n", (int)chart->faces[3*t], (int)chart->faces[3*t+1], (int)chart->faces[3*t+2]);
    fclose(f);
}

/* (lqa20) FIX_CHILD_SEED's counts: children whose inherited layout held a face with no valid map, those faces, the
 * children seeded from the parent's leaf, from their own source map, and left as inherited (no valid seed); forced:
 * children with a valid inherited layout re-seeded from the leaf all the same (VESUVIUS_LAYER_CHILD_SEED_FORCE=1, an
 * experiment) */
typedef struct AlaChildSeed { size_t invalid, invalid_faces, from_leaf, from_source, left, forced; } AlaChildSeed;

/* (lqa20) One candidate seed for a child: the layout src64 (per PARENT vertex, through map) or src32 (per child vertex),
 * written as it stands and then mirrored in u (a parity the chart's flag no longer matches).  Returns the faces the
 * better of the two leaves without a valid map; 0: that layout stays in child->placed_uv. */
static size_t ala_child_seed_try(Arena_T scratch, AsmChart *child, const int32_t *map, size_t parent_nv, const double *src64,
                                 const float *src32)
{
    size_t best = SIZE_MAX;
    for (int pass = 0; pass < 2; pass++) {
        double sign = pass ? -1 : 1;
        if (src64) {
            for (size_t v = 0; v < parent_nv; v++) if (map[v] >= 0) {
                child->placed_uv[2*(size_t)map[v]] = sign*src64[2*v]; child->placed_uv[2*(size_t)map[v]+1] = src64[2*v+1];
            }
        } else
            for (size_t w = 0; w < child->nv; w++) { child->placed_uv[2*w] = sign*(double)src32[2*w]; child->placed_uv[2*w+1] = (double)src32[2*w+1]; }
        size_t left = ala_layout_invalid(scratch, child, child->placed_uv);
        if (!left) return 0;
        if (left < best) best = left;
    }
    return best;
}

/* The trims' shed faces become contact children (asm_contact_split.h): one child per trimmed chart holding every face
 * its trims took, at the layout the glue gave them, with no relation -- its own piece.  No source face leaves the
 * assembly; the parent keeps the rest (a contact child leaves its parent a leaf: the audit's face ownership).  The
 * children are appended after every chart of the run, in chart order.  (pe12) A child of a certified leaf (leaf_uv,
 * certified: nullable) takes that leaf's layout -- in the band by its certificate -- not the glue's, which can be out of
 * it; the child is alone either way.  0, or -1 when a child cannot be built.
 * (2026-11-18, lqa20) FIX_CHILD_SEED (seed: nullable = off): the layout a child inherits from a parent that is not a
 * certified leaf is the parent's as it stands NOW.  The shed faces' vertices stayed in the parent, used by no face of it,
 * and every solve since the trim moved only the vertices its remaining faces use -- a shed face can straddle moved and
 * unmoved vertices and come out flipped (slab a's second pass: child 687693, 38 faces, 69% of its area without a valid
 * map; SLIM cannot start there and the region pack refused the whole layout for it).  A child whose inherited layout
 * holds such a face is seeded from its parent's leaf layout (every face oriented by the leaf's own check), else from its
 * own source map, each as it stands or mirrored; with no valid seed it keeps the inherited layout (FIX_PACK_VALID then
 * leaves it out).  dump_dir (nullable): where a child with an invalid inherited layout is dumped. */
static int ala_shed_children(Arena_T arena, AsmRun *run, AlaShed *shed, size_t n, double *const *leaf_uv, const uint8_t *certified,
                             size_t *children, size_t *faces, double *area, const char *dump_dir, int force_seed, AlaChildSeed *seed)
{
    *children = 0; *faces = 0; *area = 0;
    if (!n) return 0;
    qsort(shed, n, sizeof *shed, ala_shed_order);
    size_t n0 = run->n_charts;
    for (size_t s = 0, e; s < n; s = e) {
        size_t c = shed[s].chart, nf = 0;
        for (e = s; e < n && shed[e].chart == c; e++) nf += shed[e].nf;
        if (!nf) continue;
        if (c >= n0 || !run->charts[c].placed_uv) return -1;
        AsmChart view = run->charts[c];   /* the parent's vertices, the shed faces */
        int32_t *f = ARENA_ALLOC(arena, 3*nf*sizeof *f); size_t at = 0;
        for (size_t k = s; k < e; k++) { memcpy(f+3*at, shed[k].faces, 3*shed[k].nf*sizeof *f); at += shed[k].nf; }
        for (size_t t = 0; t < 3*nf; t++) if (f[t] < 0 || (size_t)f[t] >= view.nv) return -1;
        view.faces = f; view.nf = nf;
        uint8_t *take = ARENA_ALLOC(arena, nf); memset(take, 1, nf);
        AsmChart child;
        if (AsmContactSplit_subset(arena, &view, take, 1, &child)) return -1;
        /* the subset numbers its vertices in order of first use by its faces: the same walk carries the layout */
        int32_t *map = ARENA_ALLOC(arena, view.nv*sizeof *map), next = 0;
        for (size_t v = 0; v < view.nv; v++) map[v] = -1;
        for (size_t t = 0; t < 3*nf; t++) if (map[f[t]] < 0) map[f[t]] = next++;
        if ((size_t)next != child.nv) return -1;
        child.placed_uv = ARENA_ALLOC(arena, 2*child.nv*sizeof *child.placed_uv);
        const double *from = leaf_uv && certified && certified[c] && leaf_uv[c] ? leaf_uv[c] : view.placed_uv;
        for (size_t v = 0; v < view.nv; v++)
            if (map[v] >= 0) memcpy(child.placed_uv+2*(size_t)map[v], from+2*v, 2*sizeof *child.placed_uv);
        child.parent = (int32_t)c; child.flags |= ASM_CHART_CONTACT_CHILD; child.id = (int32_t)run->n_charts;
        /* (2026-11-18, lqa21) the child holds the parent's SOURCE faces on its original vertices, whatever level the free
         * piece pass refined the parent to since the trim: it is not a refined chart.  With the parent's level it could not
         * be refined itself (ala_refine_one), and the audit's refinement proof (AsmRefine_verify) would refuse its faces as
         * foreign -- the whole slab's source ledger.  Unconditional: a wrong flag, not a policy. */
        child.flags &= ~(uint32_t)ASM_CHART_REFINED_MASK;
        child.flags |= ASM_CHART_TRIM_CHILD;   /* (2026-11-18, lqa23) the audit counts the trims on their own line */
        if (seed) {   /* (lqa20) FIX_CHILD_SEED */
            int stale = from == view.placed_uv;   /* the parent's layout as it now stands, not its certified leaf */
            size_t id = run->n_charts, invalid = ala_layout_invalid(arena, &child, child.placed_uv);
            int has_leaf = leaf_uv && leaf_uv[c], forced = !invalid && stale && force_seed && has_leaf, wanted = ala_dump_wanted(id);
            if (invalid || wanted) {
                Arena_Mark mk = Arena_save(arena);
                uint8_t *shared = ARENA_CALLOC(arena, child.nv ? child.nv : 1, 1);   /* vertices the parent's faces still use */
                for (size_t t = 0; t < 3*run->charts[c].nf; t++) {
                    int32_t pv = run->charts[c].faces[t]; if (pv >= 0 && (size_t)pv < view.nv && map[pv] >= 0) shared[map[pv]] = 1;
                }
                ala_dump_chart(dump_dir, &child, id, "inherited", NULL, shared);
                Arena_restore(arena, mk);
            }
            if (invalid || forced) {
                int how = 0; size_t left = invalid;
                Arena_Mark mk = Arena_save(arena);
                double *first = ARENA_ALLOC(arena, 2*child.nv*sizeof *first); memcpy(first, child.placed_uv, 2*child.nv*sizeof *first);
                if (stale && has_leaf) { left = ala_child_seed_try(arena, &child, map, view.nv, leaf_uv[c], NULL); if (!left) how = 1; }
                if (!how && !forced && child.uv) { left = ala_child_seed_try(arena, &child, NULL, 0, NULL, child.uv); if (!left) how = 2; }
                if (!how) memcpy(child.placed_uv, first, 2*child.nv*sizeof *first);
                Arena_restore(arena, mk);
                if (invalid) {
                    size_t n_invalid = invalid == SIZE_MAX ? child.nf : invalid;
                    seed->invalid++; seed->invalid_faces += n_invalid;
                    if (how == 1) seed->from_leaf++; else if (how == 2) seed->from_source++; else seed->left++;
                    fprintf(stderr, "[layer assembly] contact child seed (lqa20): child %zu of chart %zu (%zu faces, %.1f vox^2; the parent, %s, "
                            "keeps %zu faces): %zu faces with no valid map in the layout inherited from %s; %s\n", id, c, child.nf, child.area3d,
                            certified && certified[c] ? "a certified leaf" : has_leaf ? "an uncertified leaf" : "without a leaf",
                            run->charts[c].nf, n_invalid, stale ? "the parent as it now stands" : "the parent's certified leaf",
                            how == 1 ? "seeded from the parent's leaf layout" : how == 2 ? "seeded from its own source map" :
                            "no valid seed: left as inherited");
                } else if (how == 1) seed->forced++;
                if (how && (invalid || wanted)) ala_dump_chart(dump_dir, &child, id, "seed", NULL, NULL);
            }
        }
        AsmRun_push_chart(run, &child);
        (*children)++; *faces += nf; *area += child.area3d;
    }
    return 0;
}

/* (2026-11-18, lqa20) a chart left out of the layout -- where: 0 the pack check before the obligations and the tables (a
 * face with no valid map), 1 a one-chart piece the region pack refused, 2 a one-chart piece outside the chart certificate
 * after every attempt (FIX_UNPLACE_OUTSIDE) */
typedef struct AlaUnplaced { size_t chart, faces, invalid, joins; double area; int32_t parent; int where; } AlaUnplaced;

/* (lqa20) Chart c leaves the layout: every relation of it stops being joined (the obligations then record its required
 * ones as tears), and it is no longer placed.  The chart keeps its faces in the run: the audit's source ledger counts
 * them as unplaced source, never absent.  Returns the joins to other charts that were cut. */
static size_t ala_unplace(AsmRun *run, size_t c, uint8_t *join, size_t nr)
{
    size_t cut = 0;
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        if (!join[i] || (r->a != (int32_t)c && r->b != (int32_t)c)) continue;
        join[i] = 0; cut += r->a != r->b;
    }
    AsmChart *C = run->charts+c; C->placed = 0; C->placement_state = ASM_PLACE_NONE; C->placed_uv = NULL;
    return cut;
}

/* (lqa20) FIX_PACK_VALID: every placed chart is measured as the region pack will measure it (ala_layout_invalid).  The
 * pack refuses the WHOLE layout for one chart with a face that has no valid map, or whose 3-D metric cannot be prepared;
 * such a chart is left out of the layout here instead (ala_unplace), before the obligations and the tables are made.
 * Returns the charts left out, the first `cap` of them in list; *joins_cut and *area are added to. */
static size_t ala_unplace_invalid(Arena_T scratch, AsmRun *run, uint8_t *join, size_t nr, int workers, const char *dump_dir,
                                  AlaUnplaced *list, size_t cap, size_t *joins_cut, double *area)
{
    size_t nc = run->n_charts, n = 0;
    Arena_Mark mark = Arena_save(scratch);
    size_t *bad = ARENA_CALLOC(scratch, nc ? nc : 1, sizeof *bad);
    int total = (int)nc, ci = 0;
#pragma omp parallel num_threads(workers > 0 ? workers : 1)
    {
        Arena_T ta = Arena_new();
#pragma omp for schedule(dynamic,256)
        for (ci = 0; ci < total; ci++) {
            const AsmChart *C = run->charts+ci;
            if (AsmChart_registered(C) && C->placed_uv && C->nf) bad[ci] = ala_layout_invalid(ta, C, C->placed_uv);
        }
        Arena_dispose(&ta);
    }
    for (size_t c = 0; c < nc; c++) if (bad[c]) {
        AsmChart *C = run->charts+c; size_t invalid = bad[c] == SIZE_MAX ? C->nf : bad[c];
        ala_dump_chart(dump_dir, C, c, "unplaced", NULL, NULL);
        size_t cut = ala_unplace(run, c, join, nr);
        if (n < cap) list[n] = (AlaUnplaced){c, C->nf, invalid, cut, C->area3d, C->parent, 0};
        n++; *joins_cut += cut; *area += C->area3d;
        fprintf(stderr, "[layer assembly] pack check (lqa20): chart %zu (%zu faces, %.1f vox^2%s): %zu faces with no valid map%s -- the region "
                "pack would refuse the whole layout for it; left out of the layout (unplaced), %zu joins cut\n", c, C->nf, C->area3d,
                (C->flags & ASM_CHART_CONTACT_CHILD) ? ", a contact child" : "", invalid,
                bad[c] == SIZE_MAX ? " (its 3-D metric cannot be prepared)" : "", cut);
    }
    Arena_restore(scratch, mark);
    return n;
}

/* (2026-11-18, lqa22) THE SPLIT LEDGER.  The layer assembly separates one source chart into parts in two ways, and until
 * now only part of that reached a ledger:
 * - the second pass's inventory splits a chart that crosses a contact into the chart and a contact child (asm_contact_split.h);
 *   the pair's relation is rejoined, or left open -- a recorded tear when the relation is required, and since lqa22 an
 *   audit-recorded tear (kind contact_split_open) when a gate had rejected the seam; a pair with no usable relation at all
 *   was in no ledger;
 * - the qualification TRIMS a chart's overlapping faces into a contact child with no relation at all (ala_shed_children),
 *   in both passes: each is its own piece, and its cut was in no ledger.
 * One row per contact child in <dir>/layer_split_children.csv, with the 3-D length of the cut between the child and the
 * chart it was cut from (the child's boundary edges whose two ends are source vertices the parent's faces use too), and
 * the totals in AlaSplitLedger.  Reporting only: nothing here changes a chart, a relation or the layout. */
typedef struct AlaSplitLedger {
    size_t split_children, split_rejoined, split_same_piece, split_open_torn, split_open_unrequired, split_open_gate,
           split_open_no_relation, split_unplaced, trim_children, trim_unplaced;
    double split_open_torn_cut, split_open_unrequired_cut, split_open_gate_cut, split_open_no_relation_cut, split_closed_cut,
           trim_cut, trim_area, split_open_area;
    size_t cut_edges;
} AlaSplitLedger;

/* asm_field.c's obligation test (aff_obligation) for a relation that is not torn: the audit's field holds a seam for it */
static int ala_split_field_seam(const AsmRelation *r)
{
    if (r->flags & ASM_REL_TORN) return 0;
    if ((r->flags & ASM_REL_CONTACT) && !(r->continuity & ASM_CONT_INTRACHART_CUT)) return 0;
    return AsmRel_is_join(r) || (r->continuity & (ASM_CONT_SOURCE | ASM_CONT_CUT | ASM_CONT_VERIFIED | ASM_CONT_INCUMBENT |
                                                  ASM_CONT_REQUIRED | ASM_CONT_INTRACHART_CUT)) != 0;
}

/* closed (nullable): closed[i] = relation i is joined (the layer assembly's join[]); with NULL a relation is closed when it
 * is required and not torn (a stored run).  root[c]: chart c's piece.  n_inventory: the charts before the trim children.
 * dir nullable (no CSV).  0, or -1 on a write error. */
static int ala_split_ledger(Arena_T arena, const AsmRun *run, const uint8_t *closed, const size_t *root, size_t n_inventory,
                            const char *dir, AlaSplitLedger *out)
{
    memset(out, 0, sizeof *out);
    size_t nc = run->n_charts, nr = run->n_rels;
    Arena_Mark mark = Arena_save(arena);
    /* the best pair relation of each child: 4 closed, 3 a recorded tear, 2 a field seam no relation requires, 1 any other */
    uint8_t *best = ARENA_CALLOC(arena, nc ? nc : 1, 1); size_t *best_rel = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *best_rel);
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        if (r->a == r->b || !AsmContactSplit_pair(run, r)) continue;
        const AsmChart *A = run->charts+r->a;
        size_t child = (A->flags & ASM_CHART_CONTACT_CHILD) && A->parent == r->b ? (size_t)r->a : (size_t)r->b;
        int is_closed = closed ? closed[i] != 0 : AsmField_relation_required(r);
        uint8_t rank = is_closed ? 4 : AsmField_relation_torn(r) ? 3 : ala_split_field_seam(r) ? 2 : 1;
        if (rank > best[child]) { best[child] = rank; best_rel[child] = i; }
    }
    FILE *f = NULL; int io = 1;
    if (dir) {
        char path[2048]; snprintf(path, sizeof path, "%s/layer_split_children.csv", dir);
        f = fopen(path, "wb"); if (!f) { Arena_restore(arena, mark); return -1; }
        io = fputs("child,parent,kind,faces,area,status,relation,relation_flags,seam_len,cut_edges,cut_length,piece_child,piece_parent\n", f) >= 0;
    }
    for (size_t c = 0; c < nc; c++) {
        const AsmChart *C = run->charts+c;
        if (!(C->flags & ASM_CHART_CONTACT_CHILD) || C->parent < 0 || (size_t)C->parent >= nc || (size_t)C->parent == c) continue;
        size_t p = (size_t)C->parent; const AsmChart *P = run->charts+p;
        size_t edges = 0; double cut = 0; AsmContactSplit_cut(arena, C, P, &edges, &cut);
        int placed = AsmChart_registered(C) && AsmChart_registered(P), trim = c >= n_inventory || (C->flags & ASM_CHART_TRIM_CHILD) != 0;
        const char *status;
        if (trim) {
            out->trim_children++; out->trim_area += C->area3d; out->trim_cut += cut;
            status = placed ? "trim_open" : "trim_unplaced"; out->trim_unplaced += !placed;
        } else {
            out->split_children++;
            if (!placed) { status = "unplaced"; out->split_unplaced++; }
            else if (best[c] == 4) { status = "rejoined"; out->split_rejoined++; out->split_closed_cut += cut; }
            else if (root[c] == root[p]) { status = "same_piece"; out->split_same_piece++; out->split_closed_cut += cut; }
            else {
                out->split_open_area += C->area3d;
                if (best[c] == 3) { status = "open_torn"; out->split_open_torn++; out->split_open_torn_cut += cut; }
                else if (best[c] == 2) { status = "open_unrequired"; out->split_open_unrequired++; out->split_open_unrequired_cut += cut; }
                else if (best[c] == 1) { status = "open_gate"; out->split_open_gate++; out->split_open_gate_cut += cut; }
                else { status = "open_no_relation"; out->split_open_no_relation++; out->split_open_no_relation_cut += cut; }
            }
        }
        out->cut_edges += edges;
        if (f) {
            const AsmRelation *r = best[c] ? run->rels+best_rel[c] : NULL;
            io &= fprintf(f, "%zu,%zu,%s,%zu,%.17g,%s,%ld,%u,%.3f,%zu,%.6g,%zu,%zu\n", c, p, trim ? "trim" : "contact_split", C->nf, C->area3d,
                          status, r ? (long)best_rel[c] : -1L, r ? (unsigned)r->flags : 0u, r ? (double)r->seam_len : 0.0, edges, cut,
                          root[c], root[p]) >= 0;
        }
    }
    if (f && fclose(f)) io = 0;
    Arena_restore(arena, mark);
    return io ? 0 : -1;
}

static void ala_split_ledger_log(const AlaSplitLedger *s)
{
    size_t open = s->split_open_torn+s->split_open_unrequired+s->split_open_gate+s->split_open_no_relation;
    fprintf(stderr, "[layer assembly] split ledger (lqa22): %zu contact-split children: %zu rejoined, %zu in their parent's piece by other "
            "joins, %zu OPEN (%zu recorded tears %.0f vox of cut; %zu no relation required, recorded by the audit, %.0f vox; %zu rejected by "
            "a gate, %.0f vox; %zu with no relation, %.0f vox), %zu not placed\n", s->split_children, s->split_rejoined, s->split_same_piece,
            open, s->split_open_torn, s->split_open_torn_cut, s->split_open_unrequired, s->split_open_unrequired_cut, s->split_open_gate,
            s->split_open_gate_cut, s->split_open_no_relation, s->split_open_no_relation_cut, s->split_unplaced);
    fprintf(stderr, "[layer assembly] split ledger (lqa22): %zu trim children (%.0f vox^2), each its own piece with no relation: %.0f vox of "
            "cut between them and their parents (in no tear ledger), %zu not placed\n", s->trim_children, s->trim_area, s->trim_cut,
            s->trim_unplaced);
}

static int ala_split_ledger_json(FILE *js, const AlaSplitLedger *s, const char *tail)
{
    return fprintf(js, "{\"contact_split_children\":%zu,\"rejoined\":%zu,\"same_piece\":%zu,\"open_recorded_tear\":%zu,"
                   "\"open_recorded_tear_cut\":%.17g,\"open_unrequired\":%zu,\"open_unrequired_cut\":%.17g,\"open_gate\":%zu,"
                   "\"open_gate_cut\":%.17g,\"open_no_relation\":%zu,\"open_no_relation_cut\":%.17g,\"open_area\":%.17g,\"closed_cut\":%.17g,"
                   "\"contact_split_unplaced\":%zu,\"trim_children\":%zu,\"trim_area\":%.17g,\"trim_cut\":%.17g,\"trim_unplaced\":%zu,"
                   "\"cut_edges\":%zu}%s", s->split_children, s->split_rejoined, s->split_same_piece, s->split_open_torn,
                   s->split_open_torn_cut, s->split_open_unrequired, s->split_open_unrequired_cut, s->split_open_gate, s->split_open_gate_cut,
                   s->split_open_no_relation, s->split_open_no_relation_cut, s->split_open_area, s->split_closed_cut, s->split_unplaced,
                   s->trim_children, s->trim_area, s->trim_cut, s->trim_unplaced, s->cut_edges, tail) >= 0;
}

/* The qualification pass's cut rules: a gross metric failure, a gross overlap (ASM_LAYER_FIX_*). */
static int ala_fix_gross_metric(double within10, double within25)
{ return within25 < ASM_LAYER_FIX_W25 || within10 < ASM_LAYER_FIX_W10; }
static int ala_fix_gross_overlap(double area, double area_a, double area_b)
{ return area > ASM_LAYER_FIX_OVERLAP_VOX && area >= ASM_LAYER_FIX_OVERLAP_FRACTION*fmin(area_a, area_b); }

/* (2026-11-16, lqa9) FOLLOW_MEASURE: the listed overlapping pairs with a chart marked in `remeasured` leave the list (its
 * order otherwise kept); returns how many left.  Their groups' new measurement is listed after. */
static size_t ala_ov_drop(int64_t *ov_key, double *ov_area, size_t *n_ov, const uint8_t *remeasured, size_t nc)
{
    size_t kept = 0, n = *n_ov;
    for (size_t k = 0; k < n; k++) {
        size_t a = (size_t)(ov_key[k] >> 32), b = (size_t)(ov_key[k] & 0xffffffff);
        if ((a < nc && remeasured[a]) || (b < nc && remeasured[b])) continue;
        ov_key[kept] = ov_key[k]; ov_area[kept++] = ov_area[k];
    }
    *n_ov = kept;
    return n-kept;
}

/* (2026-11-16, lqa9) FIX_PROGRESS: the culprits of the latest measurement inside glued pieces -- the overlapping pairs the
 * qualification acts on and the charts outside the certificate -- and whether round `round` is the closing round: the
 * last allowed one, or one past the FIX_ROUNDS solve rounds whose culprits did not fall below the round before's. */
static size_t ala_fix_culprits(const AsmRun *run, size_t nc, const int64_t *ov_key, const double *ov_area, size_t n_ov,
                               const uint8_t *metric_bad, const uint8_t *cut, const size_t *comp_of, const size_t *counts)
{
    size_t culprits = 0;
    for (size_t k = 0; k < n_ov; k++) {
        size_t a = (size_t)(ov_key[k] >> 32), b = (size_t)(ov_key[k] & 0xffffffff);
        if (a >= nc || b >= nc || cut[a] || cut[b] || comp_of[a] == SIZE_MAX || comp_of[a] != comp_of[b] || counts[comp_of[a]] < 2) continue;
        culprits += (size_t)ala_fix_gross_overlap(ov_area[k], run->charts[a].area3d, run->charts[b].area3d);
    }
    for (size_t c = 0; c < nc; c++) culprits += (size_t)(metric_bad[c] && !cut[c] && comp_of[c] != SIZE_MAX && counts[comp_of[c]] >= 2);
    return culprits;
}
static int ala_fix_closing(int round, size_t culprits, size_t last)
{
    if (round+1 >= ASM_LAYER_FIX_ROUNDS_MAX) return 1;
    return round >= ASM_LAYER_FIX_ROUNDS && culprits >= last;
}

typedef struct AlaPiece { double area; size_t charts, root; } AlaPiece;
static int ala_piece_order(const void *x, const void *y)
{
    const AlaPiece *a = x, *b = y;
    if (a->area != b->area) return a->area > b->area ? -1 : 1;
    return a->root < b->root ? -1 : a->root > b->root;
}

/* ---- (2026-10-30, pe20y) the child-rejoin guard -----------------------------------------------------------------------
 * The user on the child-rejoin experiment (pe20x: tears 30,294 -> 18,992, slits 2,411 -> 66, but 69 more fused walls in
 * the winding audit): "pursue it".  78 of the 123 fused walls pe20x added had their two charts joined ONLY through
 * rejoined contact children.  ala_rejoin_separate: charts a and b of one group, joined only through rejoins (every path
 * between them crosses a relation AsmContactSplit_pair marks), are separated by a minimum cut over those rejoins alone,
 * each priced by ala_mincut_weight and every other join uncuttable -- the contact split's verdict comes back exactly
 * there, and no other join is torn.  0 when a non-rejoin path joins them (nothing cut), else the rejoins cut. */
static size_t ala_rejoin_separate(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *in_play, uint8_t *join,
                                  size_t a, size_t b)
{
    size_t nc = run->n_charts, cut = 0;
    if (a >= nc || b >= nc || a == b || !in_play[a] || !in_play[b]) return 0;
    Arena_Mark mark = Arena_save(arena);
    int32_t *local = ARENA_ALLOC(arena, nc*sizeof *local);
    size_t *queue = ARENA_ALLOC(arena, nc*sizeof *queue);
    for (size_t c = 0; c < nc; c++) local[c] = -1;
    size_t head = 0, tail = 0; int reach = 0;
    queue[tail++] = a; local[a] = 0;
    while (head < tail && !reach) {   /* without the rejoins: does a reach b? */
        size_t c = queue[head++];
        for (size_t j = touch->first[c]; j < touch->first[c+1] && !reach; j++) {
            size_t i = touch->list[j]; const AsmRelation *r = run->rels+i;
            if (!join[i] || r->a < 0 || r->b < 0 || r->a == r->b || AsmContactSplit_pair(run, r)) continue;
            size_t o = (size_t)(r->a == (int32_t)c ? r->b : r->a);
            if (o >= nc || !in_play[o] || local[o] >= 0) continue;
            reach = o == b; local[o] = 0; queue[tail++] = o;
        }
    }
    if (reach) { Arena_restore(arena, mark); return 0; }
    for (size_t q = 0; q < tail; q++) local[queue[q]] = -1;
    head = tail = 0; queue[tail++] = a; local[a] = 0;
    while (head < tail) {   /* a's group with the rejoins */
        size_t c = queue[head++];
        for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
            size_t i = touch->list[j]; const AsmRelation *r = run->rels+i;
            if (!join[i] || r->a < 0 || r->b < 0 || r->a == r->b) continue;
            size_t o = (size_t)(r->a == (int32_t)c ? r->b : r->a);
            if (o >= nc || !in_play[o] || local[o] >= 0) continue;
            local[o] = (int32_t)tail; queue[tail++] = o;
        }
    }
    if (local[b] < 0) { Arena_restore(arena, mark); return 0; }
    int64_t total = 1; size_t edges = 0;
    for (size_t q = 0; q < tail; q++) {
        size_t c = queue[q];
        for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
            const AsmRelation *r = run->rels+touch->list[j];
            if (!join[touch->list[j]] || r->a != (int32_t)c || r->b < 0 || r->a == r->b || (size_t)r->b >= nc || local[r->b] < 0) continue;
            edges++;
            if (AsmContactSplit_pair(run, r) && total < (int64_t)1e17) total += ala_mincut_weight(run, r, in_play);
        }
    }
    Maxflow_T mf = Maxflow_new(arena, (int32_t)tail, 2*edges+2);
    for (size_t q = 0; q < tail; q++) {
        size_t c = queue[q];
        for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
            const AsmRelation *r = run->rels+touch->list[j];
            if (!join[touch->list[j]] || r->a != (int32_t)c || r->b < 0 || r->a == r->b || (size_t)r->b >= nc || local[r->b] < 0) continue;
            int64_t w = AsmContactSplit_pair(run, r) ? ala_mincut_weight(run, r, in_play) : total;
            Maxflow_add_edge(mf, local[r->a], local[r->b], w, w);
        }
    }
    Maxflow_add_terminal(mf, local[a], total, 0);
    Maxflow_add_terminal(mf, local[b], 0, total);
    Maxflow_solve(mf);
    for (size_t q = 0; q < tail; q++) {
        size_t c = queue[q];
        for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
            size_t i = touch->list[j]; const AsmRelation *r = run->rels+i;
            if (!join[i] || r->a != (int32_t)c || r->b < 0 || r->a == r->b || (size_t)r->b >= nc || local[r->b] < 0 ||
                !AsmContactSplit_pair(run, r)) continue;
            if (Maxflow_in_source_side(mf, local[r->a]) != Maxflow_in_source_side(mf, local[r->b])) { join[i] = 0; cut++; }
        }
    }
    Arena_restore(arena, mark);
    return cut;
}

/* Every group of join[] among the charts in play that holds a rejoined contact child is judged by the winding certificate
 * the grouping and the audit use (AsmWinding_union_fused_pos over the group's joins); each fused wall it names goes to
 * ala_rejoin_separate.  Counts: groups judged, fused walls, the rejoin-dependent ones, rejoins cut. */
static void ala_cut_rejoin_fused(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *in_play, uint8_t *join,
                                 const AsmWinding *w, size_t *judged, size_t *fused, size_t *dependent, size_t *cut)
{
    enum { CAP = 4096 };
    size_t nc = run->n_charts, nr = run->n_rels;
    if (!nc || !w) return;
    Arena_Mark mark = Arena_save(arena);
    size_t *owner = ARENA_ALLOC(arena, nc*sizeof *owner), *pos = ARENA_ALLOC(arena, nc*sizeof *pos);
    size_t *queue = ARENA_ALLOC(arena, nc*sizeof *queue), *rel_first = ARENA_CALLOC(arena, nc+1, sizeof *rel_first);
    size_t *fill = ARENA_CALLOC(arena, nc, sizeof *fill);
    int32_t *pairs = ARENA_ALLOC(arena, 2*CAP*sizeof *pairs);
    for (size_t c = 0; c < nc; c++) { owner[c] = SIZE_MAX; pos[c] = SIZE_MAX; }
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        if (!join[i] || r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= nc || (size_t)r->b >= nc || !in_play[r->a] || !in_play[r->b]) continue;
        rel_first[(size_t)r->a+1]++; rel_first[(size_t)r->b+1]++;
    }
    for (size_t c = 0; c < nc; c++) rel_first[c+1] += rel_first[c];
    size_t *rel_list = ARENA_ALLOC(arena, (rel_first[nc] ? rel_first[nc] : 1)*sizeof *rel_list);
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        if (!join[i] || r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= nc || (size_t)r->b >= nc || !in_play[r->a] || !in_play[r->b]) continue;
        size_t a = (size_t)r->a, b = (size_t)r->b;
        rel_list[rel_first[a]+fill[a]++] = i; rel_list[rel_first[b]+fill[b]++] = i;
    }
    for (size_t c0 = 0; c0 < nc; c0++) {
        if (!in_play[c0] || owner[c0] != SIZE_MAX) continue;
        size_t head = 0, tail = 0; int rejoined = 0;
        queue[tail++] = c0; owner[c0] = c0;
        while (head < tail) {
            size_t c = queue[head++];
            for (size_t j = rel_first[c]; j < rel_first[c+1]; j++) {
                const AsmRelation *r = run->rels+rel_list[j];
                rejoined |= AsmContactSplit_pair(run, r);
                size_t o = (size_t)(r->a == (int32_t)c ? r->b : r->a);
                if (owner[o] == SIZE_MAX) { owner[o] = c0; queue[tail++] = o; }
            }
        }
        if (tail < 2 || !rejoined) continue;
        AsmWindingVerdict v; memset(&v, 0, sizeof v); size_t n_out = 0;
        Arena_Mark inner = Arena_save(arena);
        int bad = AsmWinding_union_fused_pos(w, run, arena, queue, tail, owner, c0, c0, rel_first, rel_list, pos, &v, pairs, CAP, &n_out);
        Arena_restore(arena, inner);
        if (bad) continue;
        (*judged)++; *fused += v.fused;
        for (size_t k = 0; k < n_out && k < CAP; k++) {
            size_t got = ala_rejoin_separate(arena, run, touch, in_play, join, (size_t)pairs[2*k], (size_t)pairs[2*k+1]);
            if (got) { (*dependent)++; *cut += got; }
        }
    }
    Arena_restore(arena, mark);
}

/* (2026-10-30, pe20z; the default since pe22: ASM_LAYER_FUSED_CUT, VESUVIUS_LAYER_FUSED_CUT=0 turns it off) EVERY fused
 * wall inside a live group -- two stacked
 * layers with a wall between them joined without a turn, the winding certificate's verdict (the grouping refuses a union
 * that makes one; later joins and regroups still fuse layers, and the overlap cuts only see layers that land on each other)
 * -- is a cannot-link for the overlap cut's minimum cut (ala_cut_cannot_links, pairwise, joins priced by
 * ala_mincut_weight).  A fused wall that also has a path around the axis is a ring, which ala_cut_windings opens first.
 * pe20y's guarded first pass still held 1,272 fused-wall pairs (the control 1,312).  Counts: groups judged, fused walls,
 * pairs separated, joins cut, their price. */
static void ala_cut_fused_walls(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *in_play, uint8_t *join,
                                const AsmWinding *w, size_t *judged, size_t *fused, size_t *pairs_cut, size_t *rels_cut, double *price)
{
    enum { CAP = 4096 };
    size_t nc = run->n_charts, nr = run->n_rels;
    if (!nc || !w) return;
    Arena_Mark mark = Arena_save(arena);
    size_t *owner = ARENA_ALLOC(arena, nc*sizeof *owner), *pos = ARENA_ALLOC(arena, nc*sizeof *pos);
    size_t *queue = ARENA_ALLOC(arena, nc*sizeof *queue), *rel_first = ARENA_CALLOC(arena, nc+1, sizeof *rel_first);
    size_t *fill = ARENA_CALLOC(arena, nc, sizeof *fill), n_keys = 0, cap_keys = 1u << 16;
    int32_t *pairs = ARENA_ALLOC(arena, 2*CAP*sizeof *pairs);
    int64_t *keys = malloc(cap_keys*sizeof *keys);
    if (!keys) { Arena_restore(arena, mark); return; }
    for (size_t c = 0; c < nc; c++) { owner[c] = SIZE_MAX; pos[c] = SIZE_MAX; }
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        if (!join[i] || r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= nc || (size_t)r->b >= nc || !in_play[r->a] || !in_play[r->b]) continue;
        rel_first[(size_t)r->a+1]++; rel_first[(size_t)r->b+1]++;
    }
    for (size_t c = 0; c < nc; c++) rel_first[c+1] += rel_first[c];
    size_t *rel_list = ARENA_ALLOC(arena, (rel_first[nc] ? rel_first[nc] : 1)*sizeof *rel_list);
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        if (!join[i] || r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= nc || (size_t)r->b >= nc || !in_play[r->a] || !in_play[r->b]) continue;
        size_t a = (size_t)r->a, b = (size_t)r->b;
        rel_list[rel_first[a]+fill[a]++] = i; rel_list[rel_first[b]+fill[b]++] = i;
    }
    for (size_t c0 = 0; c0 < nc; c0++) {
        if (!in_play[c0] || owner[c0] != SIZE_MAX) continue;
        size_t head = 0, tail = 0;
        queue[tail++] = c0; owner[c0] = c0;
        while (head < tail) {
            size_t c = queue[head++];
            for (size_t j = rel_first[c]; j < rel_first[c+1]; j++) {
                const AsmRelation *r = run->rels+rel_list[j];
                size_t o = (size_t)(r->a == (int32_t)c ? r->b : r->a);
                if (owner[o] == SIZE_MAX) { owner[o] = c0; queue[tail++] = o; }
            }
        }
        if (tail < 2) continue;
        AsmWindingVerdict v; memset(&v, 0, sizeof v); size_t n_out = 0;
        Arena_Mark inner = Arena_save(arena);
        int bad = AsmWinding_union_fused_pos(w, run, arena, queue, tail, owner, c0, c0, rel_first, rel_list, pos, &v, pairs, CAP, &n_out);
        Arena_restore(arena, inner);
        if (bad) continue;
        (*judged)++; *fused += v.fused;
        for (size_t k = 0; k < n_out && k < CAP; k++) {
            if (n_keys == cap_keys) {
                int64_t *grown = realloc(keys, 2*cap_keys*sizeof *grown);
                if (!grown) break;
                keys = grown; cap_keys *= 2;
            }
            keys[n_keys++] = ala_pair_key((size_t)pairs[2*k], (size_t)pairs[2*k+1]);
        }
    }
    if (n_keys) ala_cut_cannot_links(arena, run, touch, in_play, join, keys, n_keys, 0, pairs_cut, rels_cut, price);
    free(keys);
    Arena_restore(arena, mark);
}

/* (2026-10-31, pe23b) The winding audit's own view of the pieces (AsmWinding_audit): each component of join[] among the
 * charts in play, its charts in id order, judged over the relations whose seams pass (pass[i]: any obligation, joined or
 * not, as stage7_seams.csv lists them) between two of its charts.  The joins' own spanning tree can read a turn where the
 * audit's reads none: PHerc0800 32^3 pe23's final cut judged 0 fused walls over the joins, while the audit of the same
 * pieces names charts 158350 / 158382 at a turn of 1.514 rad.  Each fused pair is a cannot-link for the same minimum cut
 * over join[].  Counts as ala_cut_fused_walls. */
static void ala_cut_fused_walls_audit(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *in_play, uint8_t *join,
                                      const uint8_t *pass, const AsmWinding *w, size_t *judged, size_t *fused, size_t *pairs_cut,
                                      size_t *rels_cut, double *price)
{
    enum { CAP = 4096 };
    size_t nc = run->n_charts, nr = run->n_rels;
    if (!nc || !w || !pass) return;
    Arena_Mark mark = Arena_save(arena);
    size_t *owner = ARENA_ALLOC(arena, nc*sizeof *owner), *pos = ARENA_ALLOC(arena, nc*sizeof *pos);
    size_t *queue = ARENA_ALLOC(arena, nc*sizeof *queue), *rel_first = ARENA_CALLOC(arena, nc+1, sizeof *rel_first);
    size_t *fill = ARENA_CALLOC(arena, nc, sizeof *fill), *start = ARENA_CALLOC(arena, nc+1, sizeof *start), n_keys = 0, cap_keys = 1u << 16;
    int32_t *pairs = ARENA_ALLOC(arena, 2*CAP*sizeof *pairs);
    int64_t *keys = malloc(cap_keys*sizeof *keys);
    if (!keys) { Arena_restore(arena, mark); return; }
    for (size_t c = 0; c < nc; c++) { owner[c] = SIZE_MAX; pos[c] = SIZE_MAX; }
    for (size_t c0 = 0; c0 < nc; c0++) {   /* the pieces; each chart's owner is its piece's lowest chart */
        if (!in_play[c0] || owner[c0] != SIZE_MAX) continue;
        size_t head = 0, tail = 0;
        queue[tail++] = c0; owner[c0] = c0;
        while (head < tail) {
            size_t c = queue[head++];
            for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
                const AsmRelation *r = run->rels+touch->list[j];
                if (!join[touch->list[j]] || r->a < 0 || r->b < 0 || r->a == r->b) continue;
                size_t o = (size_t)(r->a == (int32_t)c ? r->b : r->a);
                if (o < nc && in_play[o] && owner[o] == SIZE_MAX) { owner[o] = c0; queue[tail++] = o; }
            }
        }
    }
    size_t *rel_list = NULL;
    for (int fill_pass = 0; fill_pass < 2; fill_pass++) {   /* the audit's relations: passing seams inside one piece */
        for (size_t i = 0; i < nr; i++) {
            const AsmRelation *r = run->rels+i;
            if (!pass[i] || r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= nc || (size_t)r->b >= nc) continue;
            size_t a = (size_t)r->a, b = (size_t)r->b;
            if (owner[a] == SIZE_MAX || owner[a] != owner[b]) continue;
            if (!fill_pass) { rel_first[a+1]++; rel_first[b+1]++; continue; }
            rel_list[rel_first[a]+fill[a]++] = i; rel_list[rel_first[b]+fill[b]++] = i;
        }
        if (fill_pass) break;
        for (size_t c = 0; c < nc; c++) rel_first[c+1] += rel_first[c];
        rel_list = ARENA_ALLOC(arena, (rel_first[nc] ? rel_first[nc] : 1)*sizeof *rel_list);
    }
    size_t *list = ARENA_ALLOC(arena, nc*sizeof *list);   /* each piece's charts in id order, as the audit lists them */
    for (size_t c = 0; c < nc; c++) if (owner[c] != SIZE_MAX) start[owner[c]+1]++;
    for (size_t c = 0; c < nc; c++) start[c+1] += start[c];
    memset(fill, 0, nc*sizeof *fill);
    for (size_t c = 0; c < nc; c++) if (owner[c] != SIZE_MAX) list[start[owner[c]]+fill[owner[c]]++] = c;
    for (size_t p = 0; p < nc; p++) {
        size_t n = start[p+1]-start[p];
        if (n < 2) continue;
        AsmWindingVerdict v; memset(&v, 0, sizeof v); size_t n_out = 0;
        Arena_Mark inner = Arena_save(arena);
        int bad = AsmWinding_union_fused_pos(w, run, arena, list+start[p], n, owner, p, p, rel_first, rel_list, pos, &v, pairs, CAP, &n_out);
        Arena_restore(arena, inner);
        if (bad) continue;
        (*judged)++; *fused += v.fused;
        for (size_t k = 0; k < n_out && k < CAP; k++) {
            if (n_keys == cap_keys) {
                int64_t *grown = realloc(keys, 2*cap_keys*sizeof *grown);
                if (!grown) break;
                keys = grown; cap_keys *= 2;
            }
            keys[n_keys++] = ala_pair_key((size_t)pairs[2*k], (size_t)pairs[2*k+1]);
        }
    }
    if (n_keys) ala_cut_cannot_links(arena, run, touch, in_play, join, keys, n_keys, 0, pairs_cut, rels_cut, price);
    free(keys);
    Arena_restore(arena, mark);
}










static void ala_final_fused_cut(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *leaf, uint8_t *in_play,
                                uint8_t *join, const uint8_t *pass, const AsmWinding *w, size_t *judged, size_t *fused,
                                size_t *audit_fused, size_t *pairs_cut, size_t *rels_cut, double *price, int *passes)
{
    size_t nc = run->n_charts;
    for (size_t c = 0; c < nc; c++) in_play[c] = leaf[c];
    for (int round = 0; round < 3; round++) {
        size_t jg = 0, fu = 0, ja = 0, fa = 0, before = *rels_cut;
        ala_cut_fused_walls(arena, run, touch, in_play, join, w, &jg, &fu, pairs_cut, rels_cut, price);
        if (pass) ala_cut_fused_walls_audit(arena, run, touch, in_play, join, pass, w, &ja, &fa, pairs_cut, rels_cut, price);
        if (!round) { *judged = jg; *fused = fu; *audit_fused = fa; }
        (*passes)++;
        if (*rels_cut == before) break;
    }
}

/* (2026-11-02, vesuvius-c-28; the user's goal "achieve parity on pherc1203 with the Big Sheet") The final fused-wall cut
 * over a STORED proposal's pieces.  The Big Sheet's own engine (the 10-09 bottom-up) gives PHerc1203's core back as one
 * clean region, but leaves a few fused walls in small pieces (the core crop: 2 of 12,869 pieces) that only the layer
 * assembly's final cut separated.  A stored proposal's pieces are the pack's: present charts joined by required or passing
 * seams (asv_piece_owners).  join[] gets those relations, and ala_final_fused_cut judges each piece over them and, with
 * pass[], as the winding audit will; each fused pair is a cannot-link for the same priced minimum cut.  A join it cuts is
 * recorded as what it is: a fused-wrap bridge (ASM_REL_LAYER_CUT | ASM_REL_DROPPED, which the grow-join's torn evidence and
 * the layer classes never rejoin) and a tear (ASM_REL_TORN: no obligation, ledgered by the audit).  owner[] (out) names
 * each present chart's piece by its lowest chart after the cut (absent charts their own), for the pack.  join[] (out) holds
 * the joins kept. */
typedef struct AlaStoredCut {
    size_t pieces_before, pieces_after, judged, fused, audit_fused, pairs_cut, rels_cut, required_cut;
    double price;
    int passes;
} AlaStoredCut;

static size_t ala_stored_owners(const AsmRun *run, const uint8_t *present, const uint8_t *join, size_t *owner)
{
    size_t nc = run->n_charts, roots = 0;
    for (size_t c = 0; c < nc; c++) owner[c] = c;
    for (size_t i = 0; i < run->n_rels; i++) {
        if (!join[i]) continue;
        size_t a = apr_root(owner, (size_t)run->rels[i].a), b = apr_root(owner, (size_t)run->rels[i].b);
        owner[a > b ? a : b] = a < b ? a : b;
    }
    for (size_t c = 0; c < nc; c++) { owner[c] = apr_root(owner, c); roots += present[c] && owner[c] == c; }
    return roots;
}

static void ala_stored_fused_cut(Arena_T arena, AsmRun *run, const AsmWinding *w, const uint8_t *present, const uint8_t *pass,
                                 uint8_t *join, size_t *owner, AlaStoredCut *rep)
{
    size_t nc = run->n_charts, nr = run->n_rels;
    memset(rep, 0, sizeof *rep);
    if (!nc) return;
    Arena_Mark mark = Arena_save(arena);
    uint8_t *before = ARENA_ALLOC(arena, nr ? nr : 1), *audit_pass = ARENA_ALLOC(arena, nr ? nr : 1);
    uint8_t *in_play = ARENA_ALLOC(arena, nc);
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        join[i] = (uint8_t)(r->a >= 0 && r->b >= 0 && r->a != r->b && (size_t)r->a < nc && (size_t)r->b < nc &&
                            present[r->a] && present[r->b] && (pass[i] || AsmField_relation_required(r)));
        before[i] = join[i]; audit_pass[i] = (uint8_t)(join[i] && pass[i]);
    }
    rep->pieces_before = ala_stored_owners(run, present, join, owner);
    if (w) {
        AlaTouch touch; ala_touch_build(arena, run, &touch);
        ala_final_fused_cut(arena, run, &touch, present, in_play, join, audit_pass, w, &rep->judged, &rep->fused, &rep->audit_fused,
                            &rep->pairs_cut, &rep->rels_cut, &rep->price, &rep->passes);
    }
    for (size_t i = 0; i < nr; i++) if (before[i] && !join[i]) {
        rep->required_cut += (size_t)AsmField_relation_required(run->rels+i);
        run->rels[i].flags |= ASM_REL_TORN | ASM_REL_LAYER_CUT | ASM_REL_DROPPED;
    }
    rep->pieces_after = ala_stored_owners(run, present, join, owner);
    Arena_restore(arena, mark);
}

/* ---- rings around the scroll axis (2026-10-29, pe18) --------------------------------------------------------------
 * PHerc0306B 32^3 line81's round-0 group (2,938 charts) spanned 376 degrees around the axis: 31 of its joins closed
 * cycles winding once around it.  A ring cannot be flattened without a cut or a fold; its converged layout folded, the
 * overlaps split it and the box rows fell off.  A spiral sheet never closes on itself -- a winding cycle needs a join
 * between consecutive wraps -- and the cheapest set of joins whose removal leaves no winding cycle (a minimum cut in the
 * group's cyclic cover: a chart from its own lift one turn later) was two weak joins (1.0 witness units, one between
 * charts ~100 vox apart in radius).  ala_cut_windings makes that cut before each round's solves.  The axis is the run's
 * --axis (or VESUVIUS_LAYER_AXIS for an experiment without the fibre gauge); a chart's angle is the circular mean of its
 * vertices' angles about the axis at their height. */
#define ALA_PI 3.14159265358979323846
typedef struct AlaAxis { double *z, *y, *x; size_t n; } AlaAxis;

/* axis.csv: "z,y,x" rows (comments and the header skipped), increasing z.  0, or -1 when fewer than two rows. */
static int ala_axis_load(Arena_T arena, const char *path, AlaAxis *ax)
{
    memset(ax, 0, sizeof *ax);
    FILE *fp = path ? fopen(path, "rb") : NULL; if (!fp) return -1;
    size_t cap = 64, n = 0; char line[512];
    double *z = malloc(cap*sizeof *z), *y = malloc(cap*sizeof *y), *x = malloc(cap*sizeof *x);
    while (z && y && x && fgets(line, sizeof line, fp)) {
        double a = 0, b = 0, c = 0;
        if (line[0] == '#' || sscanf(line, "%lf,%lf,%lf", &a, &b, &c) != 3) continue;
        if (n == cap) {
            cap *= 2; double *gz = realloc(z, cap*sizeof *z), *gy = realloc(y, cap*sizeof *y), *gx = realloc(x, cap*sizeof *x);
            if (gz) z = gz; if (gy) y = gy; if (gx) x = gx;
            if (!gz || !gy || !gx) break;
        }
        z[n] = a; y[n] = b; x[n] = c; n++;
    }
    fclose(fp);
    int ok = z && y && x && n >= 2;
    if (ok) {
        ax->z = ARENA_ALLOC(arena, n*sizeof *ax->z); ax->y = ARENA_ALLOC(arena, n*sizeof *ax->y); ax->x = ARENA_ALLOC(arena, n*sizeof *ax->x);
        memcpy(ax->z, z, n*sizeof *z); memcpy(ax->y, y, n*sizeof *y); memcpy(ax->x, x, n*sizeof *x); ax->n = n;
    }
    free(z); free(y); free(x);
    return ok ? 0 : -1;
}

static void ala_axis_at(const AlaAxis *ax, double z, double *cy, double *cx)
{
    size_t i = 0;
    if (z <= ax->z[0]) { *cy = ax->y[0]; *cx = ax->x[0]; return; }
    if (z >= ax->z[ax->n-1]) { *cy = ax->y[ax->n-1]; *cx = ax->x[ax->n-1]; return; }
    while (i+2 < ax->n && ax->z[i+1] < z) i++;
    double t = ax->z[i+1] > ax->z[i] ? (z-ax->z[i])/(ax->z[i+1]-ax->z[i]) : 0;
    *cy = ax->y[i]+t*(ax->y[i+1]-ax->y[i]); *cx = ax->x[i]+t*(ax->x[i+1]-ax->x[i]);
}

/* theta[c]: the circular mean angle of chart c's vertices about the axis (every fourth vertex); have[c] = 0 when the
 * chart is out of the layout or its angles cancel (a chart around the axis itself). */
static void ala_chart_angles(const AsmRun *run, const AlaAxis *ax, double *theta, uint8_t *have, int workers)
{
    int total = (int)run->n_charts, ci = 0;
#pragma omp parallel for schedule(dynamic,256) num_threads(workers)
    for (ci = 0; ci < total; ci++) {
        const AsmChart *C = run->charts+ci; double sc = 0, ss = 0; size_t n = 0;
        theta[ci] = 0; have[ci] = 0;
        if (!AsmChart_in_layout(C) || !C->xyz) continue;
        for (size_t v = 0; v < C->nv; v += 4) {
            double cy = 0, cx = 0, z = C->xyz[3*v]; ala_axis_at(ax, z, &cy, &cx);
            double a = atan2((double)C->xyz[3*v+1]-cy, (double)C->xyz[3*v+2]-cx); sc += cos(a); ss += sin(a); n++;
        }
        if (n && hypot(sc, ss) > .1*(double)n) { theta[ci] = atan2(ss, sc); have[ci] = 1; }
    }
}

static double ala_wrap_angle(double d) { while (d > ALA_PI) d -= 2*ALA_PI; while (d <= -ALA_PI) d += 2*ALA_PI; return d; }

/* Every component of join[] among the charts in play whose joins close a cycle winding around the axis (angles unwrapped
 * along a BFS tree; a join whose unwrapped ends disagree by a whole turn) loses the cheapest set of joins that leaves it
 * no such cycle: a minimum cut, in its cyclic cover with four turns, between a chart's lift on turn 1 and on turn 2, each
 * join priced by ala_mincut_weight.  join[] loses the cut joins.  Counts: components wound, joins cut, their price. */
static void ala_cut_windings(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *in_play, uint8_t *join,
                             const double *theta, const uint8_t *have, size_t *wound, size_t *cut, double *price)
{
    enum { LV = 4 };
    size_t nc = run->n_charts;
    if (!nc) return;
    Arena_Mark mark = Arena_save(arena);
    int32_t *local = ARENA_ALLOC(arena, nc*sizeof *local);
    size_t *queue = ARENA_ALLOC(arena, nc*sizeof *queue);
    double *unw = ARENA_ALLOC(arena, nc*sizeof *unw);
    uint8_t *done = ARENA_CALLOC(arena, nc, 1);
    for (size_t c = 0; c < nc; c++) local[c] = -1;
    for (size_t c0 = 0; c0 < nc; c0++) {
        if (!in_play[c0] || done[c0]) continue;
        size_t head = 0, tail = 0; int winding = 0;
        queue[tail++] = c0; local[c0] = 0; unw[c0] = have[c0] ? theta[c0] : 0;
        while (head < tail) {   /* the component, its angles unwrapped along the BFS tree */
            size_t c = queue[head++];
            for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
                const AsmRelation *r = run->rels+touch->list[j];
                if (!join[touch->list[j]] || r->a < 0 || r->b < 0 || r->a == r->b) continue;
                size_t o = (size_t)(r->a == (int32_t)c ? r->b : r->a);
                if (o >= nc || !in_play[o] || local[o] >= 0) continue;
                unw[o] = unw[c]+(have[c] && have[o] ? ala_wrap_angle(theta[o]-theta[c]) : 0);
                local[o] = (int32_t)tail; queue[tail++] = o;
            }
        }
        for (size_t q = 0; q < tail && !winding; q++) {   /* a join closing a whole turn */
            size_t c = queue[q];
            for (size_t j = touch->first[c]; j < touch->first[c+1] && !winding; j++) {
                const AsmRelation *r = run->rels+touch->list[j];
                if (!join[touch->list[j]] || r->a != (int32_t)c || r->b < 0 || r->a == r->b || (size_t)r->b >= nc || local[r->b] < 0) continue;
                size_t a = (size_t)r->a, b = (size_t)r->b;
                double d = have[a] && have[b] ? ala_wrap_angle(theta[b]-theta[a]) : 0;
                winding = fabs(unw[a]+d-unw[b]) > ALA_PI;
            }
        }
        if (winding) {
            Arena_Mark inner = Arena_save(arena);
            Maxflow_T mf = Maxflow_new(arena, (int32_t)(LV*tail), 2*LV*tail);
            int64_t total = 1;
            for (size_t q = 0; q < tail; q++) {
                size_t c = queue[q];
                for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
                    const AsmRelation *r = run->rels+touch->list[j];
                    if (!join[touch->list[j]] || r->a != (int32_t)c || r->b < 0 || r->a == r->b || (size_t)r->b >= nc || local[r->b] < 0) continue;
                    size_t a = (size_t)r->a, b = (size_t)r->b;
                    double d = have[a] && have[b] ? ala_wrap_angle(theta[b]-theta[a]) : 0;
                    int inc = (int)lround((unw[a]+d-unw[b])/(2*ALA_PI));
                    int64_t w = ala_mincut_weight(run, r, in_play);
                    for (int k = 0; k < LV; k++) {
                        int k2 = k+inc; if (k2 < 0 || k2 >= LV) continue;
                        Maxflow_add_edge(mf, (int32_t)((size_t)k*tail+(size_t)local[a]), (int32_t)((size_t)k2*tail+(size_t)local[b]), w, w);
                        total += w;
                    }
                }
            }
            Maxflow_add_terminal(mf, (int32_t)(1*tail+(size_t)local[c0]), total, 0);
            Maxflow_add_terminal(mf, (int32_t)(2*tail+(size_t)local[c0]), 0, total);
            Maxflow_solve(mf);
            for (size_t q = 0; q < tail; q++) {
                size_t c = queue[q];
                for (size_t j = touch->first[c]; j < touch->first[c+1]; j++) {
                    size_t i = touch->list[j]; const AsmRelation *r = run->rels+i;
                    if (!join[i] || r->a != (int32_t)c || r->b < 0 || r->a == r->b || (size_t)r->b >= nc || local[r->b] < 0) continue;
                    size_t a = (size_t)r->a, b = (size_t)r->b;
                    double d = have[a] && have[b] ? ala_wrap_angle(theta[b]-theta[a]) : 0;
                    int inc = (int)lround((unw[a]+d-unw[b])/(2*ALA_PI)), crosses = 0;
                    for (int k = 0; k < LV && !crosses; k++) {
                        int k2 = k+inc; if (k2 < 0 || k2 >= LV) continue;
                        crosses = Maxflow_in_source_side(mf, (int32_t)((size_t)k*tail+(size_t)local[a])) !=
                                  Maxflow_in_source_side(mf, (int32_t)((size_t)k2*tail+(size_t)local[b]));
                    }
                    if (!crosses) continue;
                    *price += (double)ala_mincut_weight(run, r, in_play)/ASM_LAYER_MINCUT_SCALE; join[i] = 0; (*cut)++;
                }
            }
            (*wound)++;
            Arena_restore(arena, inner);
        }
        for (size_t q = 0; q < tail; q++) { done[queue[q]] = 1; local[queue[q]] = -1; }
    }
    Arena_restore(arena, mark);
}

/* ---- the inputs a layer assembly must have, checked before any work (2026-10-29) ---------------------------------
 * The user, after every worker first pass had run without relate's rejected pairs: "put engineering in place so this
 * doesn't happen again".  The inventory's sibling ledgers -- stage2_pairs.csv (relate's rejected pairs: the
 * reconstruction re-gate) and stage2_layer_hits.csv (the stacked-layer certificate) -- were silently optional: a copy of
 * the inventory alone regrouped with ~8,400 more reconstructed joins (relate had rejected their pairs) and 819 rather
 * than 22 cross-wrap.  And the audit re-reads every source cube mesh at the END: a run that cannot read them spent its
 * hours for an incomplete audit.  Both are required up front (experiment-only overrides, recorded:
 * VESUVIUS_LAYER_ALLOW_MISSING_LEDGERS=1, VESUVIUS_LAYER_ALLOW_MISSING_SOURCES=1), and each run records what it read in
 * <dir>/layer_inputs.json. */
static int ala_file_bytes(const char *path, uint64_t *bytes)
{
    *bytes = 0;
#ifdef _WIN32
    struct _stat64 st; if (_stat64(path, &st) || !(st.st_mode & _S_IFREG)) return -1;
#else
    struct stat st; if (stat(path, &st) || !S_ISREG(st.st_mode)) return -1;
#endif
    *bytes = (uint64_t)st.st_size; return 0;
}

static const char *const ala_ledger_name[2] = {"stage2_pairs.csv", "stage2_layer_hits.csv"};

typedef struct AlaInputs {
    char ledger_path[2][2048]; uint64_t ledger_bytes[2]; int ledger_present[2], allow_ledgers, allow_sources;
    size_t cubes, sources_missing; char first_missing[2048];
} AlaInputs;

/* The inventory's sibling ledgers: 0 when both are present (non-empty) or their absence is allowed, else -1. */
static int ala_check_ledgers(const char *input, AlaInputs *in)
{
    const char *env = getenv("VESUVIUS_LAYER_ALLOW_MISSING_LEDGERS");
    int missing = 0;
    in->allow_ledgers = env && env[0] == '1';
    for (int k = 0; k < 2; k++) {
        in->ledger_present[k] = 0; in->ledger_bytes[k] = 0; in->ledger_path[k][0] = 0;
        if (!ahb_sibling_path(input, ala_ledger_name[k], in->ledger_path[k], sizeof in->ledger_path[k]))
            in->ledger_present[k] = !ala_file_bytes(in->ledger_path[k], in->ledger_bytes+k) && in->ledger_bytes[k] > 0;
        if (in->ledger_present[k]) continue;
        missing++;
        fprintf(stderr, "[layer assembly] %s: the inventory's %s is missing or empty (%s)\n", in->allow_ledgers ? "WARNING (allowed)" : "REFUSED",
                ala_ledger_name[k], in->ledger_path[k][0] ? in->ledger_path[k] : ala_ledger_name[k]);
    }
    if (missing && !in->allow_ledgers)
        fprintf(stderr, "[layer assembly] copy the inventory's stage2_pairs.csv and stage2_layer_hits.csv beside it (the reconstruction "
                "re-gate and the stacked-layer certificate read them), or set VESUVIUS_LAYER_ALLOW_MISSING_LEDGERS=1 for an experiment\n");
    return missing && !in->allow_ledgers ? -1 : 0;
}

/* Every source cube mesh the audit re-reads: 0 when all are readable, non-empty files or their absence is allowed. */
static int ala_check_sources(const AsmRun *run, AlaInputs *in)
{
    const char *env = getenv("VESUVIUS_LAYER_ALLOW_MISSING_SOURCES");
    in->allow_sources = env && env[0] == '1';
    in->cubes = run->n_cubes; in->sources_missing = 0; in->first_missing[0] = 0;
    for (size_t c = 0; c < run->n_cubes; c++) {
        uint64_t b = 0;
        if (!ala_file_bytes(run->pile[c].path, &b) && b > 0) continue;
        if (!in->sources_missing++) snprintf(in->first_missing, sizeof in->first_missing, "%s", run->pile[c].path);
    }
    if (in->sources_missing)
        fprintf(stderr, "[layer assembly] %s: %zu of %zu source cube meshes cannot be read (first: %s) -- the audit re-reads every one; "
                "mirror them at the paths the inventory records%s\n", in->allow_sources ? "WARNING (allowed)" : "REFUSED", in->sources_missing,
                in->cubes, in->first_missing, in->allow_sources ? "" : ", or set VESUVIUS_LAYER_ALLOW_MISSING_SOURCES=1 for an experiment");
    return in->sources_missing && !in->allow_sources ? -1 : 0;
}

static int ala_json_string(FILE *fp, const char *s)
{
    int io = fputc('"', fp) != EOF;
    for (; *s; s++) {
        if (*s == '\\' || *s == '"') io &= fputc('\\', fp) != EOF;
        io &= fputc(*s, fp) != EOF;
    }
    return io & (fputc('"', fp) != EOF);
}

/* <dir>/layer_inputs.json: the inventory, its two ledgers and the source meshes as this run found them. */
static int ala_write_inputs(const char *dir, const char *input, const AlaInputs *in)
{
    char path[2048]; snprintf(path, sizeof path, "%s/layer_inputs.json", dir);
    FILE *fp = fopen(path, "wb"); if (!fp) return -1;
    uint64_t inv = 0; (void)ala_file_bytes(input, &inv);
    int io = fputs("{\n  \"schema\":\"layer-assembly-inputs-v1\",\n  \"inventory\":{\"path\":", fp) >= 0 && ala_json_string(fp, input);
    io &= fprintf(fp, ",\"bytes\":%llu},\n  \"ledgers\":{", (unsigned long long)inv) >= 0;
    for (int k = 0; k < 2; k++) {
        io &= fprintf(fp, "%s\n    \"%s\":{\"present\":%s,\"bytes\":%llu,\"path\":", k ? "," : "", ala_ledger_name[k],
                      in->ledger_present[k] ? "true" : "false", (unsigned long long)in->ledger_bytes[k]) >= 0;
        io &= ala_json_string(fp, in->ledger_path[k]) && fputc('}', fp) != EOF;
    }
    io &= fprintf(fp, "\n  },\n  \"source_meshes\":{\"cubes\":%zu,\"missing\":%zu,\"first_missing\":", in->cubes, in->sources_missing) >= 0;
    io &= ala_json_string(fp, in->first_missing);
    io &= fprintf(fp, "},\n  \"allowed_missing\":{\"ledgers\":%s,\"sources\":%s}\n}\n", in->allow_ledgers ? "true" : "false",
                  in->allow_sources ? "true" : "false") >= 0;
    if (fclose(fp)) io = 0;
    return io ? 0 : -1;
}

#include "asm_layer_ordinary.inc"
#include "asm_layer_gate.inc"
#include "asm_layer_recut.inc"
#include "asm_layer_place.inc"
#include "asm_layer_names.inc"
#include "asm_layer_climb.inc"
#include "asm_layer_self.inc"
#include "asm_layer_rejoin.inc"

static int ala_assembly_case(const char *input, const char *dir, int workers, int proposal_only,
                             const char *raw,const char *fibre,const char *axis_path)
{
    if (!input || !dir || workers < 1 || workers > 64) return -1;
    double started = ves_clock_sec();
    Arena_T arena = Arena_new(), scratch = Arena_new(); AsmRun run = {0}; run.arena = arena; int rc = -1; char path[2048];
    AlaReport rep; memset(&rep, 0, sizeof rep); AlaGroupStats gs; memset(&gs, 0, sizeof gs);AfaReport fibre_report={0};
    AhbLedger cut_ledger; memset(&cut_ledger, 0, sizeof cut_ledger);
    AsmRecertStats recert; memset(&recert, 0, sizeof recert); AsmRegateStats regate; memset(&regate, 0, sizeof regate);
    FILE *leaves = NULL, *groups_csv = NULL, *contacts_csv = NULL, *bad_csv = NULL; int threads = 1, threads_set = 0;
    int64_t *extra = NULL; size_t n_extra = 0, cap_extra = 0;
    int64_t *ov_key = NULL; double *ov_area = NULL; size_t n_ov = 0, cap_ov = 0;   /* overlap pairs inside glued groups */
    AlaShed *sheds = NULL; size_t n_sheds = 0, cap_sheds = 0;   /* the trims' faces, for their contact children */
    AlaAside aside_st; memset(&aside_st, 0, sizeof aside_st); FILE *gaps_csv = NULL;   /* (2026-12-24) asm_layer_ordinary.inc */
    int class_max = ASM_LAYER_CLASS_MAX; size_t class_left[6] = {0, 0, 0, 0, 0, 0}, class_children = 0;
    int fix_clear = 0; size_t fix_cleared = 0, fix_cleared_left = 0; int trim_band_on = 0; size_t trim_band_all = 0;
    int free_trim_on = 0; AlaFreeTrim free_trim; memset(&free_trim, 0, sizeof free_trim);
    AlaCarryCount carry_all; memset(&carry_all, 0, sizeof carry_all);   /* (CARRY_ON) */
    AlaJoinTrace join_trace; memset(&join_trace, 0, sizeof join_trace);
    AlaClimbTotal climb; memset(&climb, 0, sizeof climb);   /* (2026-12-25) asm_layer_climb.inc */
    AlaSelf own_price; memset(&own_price, 0, sizeof own_price); ala_self_drop();   /* (2026-12-25) asm_layer_self.inc */
    AlaNamesStats names; memset(&names, 0, sizeof names);   /* (2026-12-25) asm_layer_names.inc */
    AlaPlace place; memset(&place, 0, sizeof place); double place_price[ALA_ODDS]; memset(place_price, 0, sizeof place_price);   /* (2026-12-25) asm_layer_place.inc */
    AlaRejoin rejoin; memset(&rejoin, 0, sizeof rejoin); rejoin.io = 1;   /* (2026-12-26) asm_layer_rejoin.inc */
    int recut_passes = 0; AlaRecut recut; memset(&recut, 0, sizeof recut); double first_size = 0;   /* (2026-12-24) asm_layer_recut.inc */
    AlaInputs inputs; memset(&inputs, 0, sizeof inputs);
    ves_mkdir(dir);
    if (ala_check_ledgers(input, &inputs)) goto done;   /* before any work: the inventory's ledgers, then its source meshes */
    {   /* contact children rejoining their parents (pe22 default), decided before the grouping reads ala_class */
        ala_child_rejoin = ala_switch(getenv("VESUVIUS_LAYER_CHILD_REJOIN"), ASM_LAYER_CHILD_REJOIN);
        fprintf(stderr, "[layer assembly] contact children %s their parents (class 5; VESUVIUS_LAYER_CHILD_REJOIN)\n",
                ala_child_rejoin ? "may rejoin" : "never rejoin");
    }
    {   /* (2026-12-24, EXPERIMENT, off) ordinary joins first; overlapping copies set aside (asm_layer_ordinary.inc) */
        class_max = ala_class_max(getenv("VESUVIUS_LAYER_CLASS_MAX")); aside_st.workers = workers;
        aside_st.limit = ala_env_number(getenv("VESUVIUS_LAYER_SET_ASIDE"), 0, 1, ASM_LAYER_SET_ASIDE);
        aside_st.gap = ala_env_number(getenv("VESUVIUS_LAYER_SET_ASIDE_GAP"), 0, 1e30, ASM_LAYER_SET_ASIDE_GAP_VOX);
        aside_st.stages = (int)ala_env_number(getenv("VESUVIUS_LAYER_SET_ASIDE_STAGES"), 0, 3, 3);
        fix_clear = (int)ala_env_number(getenv("VESUVIUS_LAYER_FIX_CLEAR"), 0, 2, ASM_LAYER_FIX_CLEAR);
        if (fix_clear) fprintf(stderr, "[layer assembly] the qualification forgets overlaps an earlier round trimmed away%s (VESUVIUS_LAYER_FIX_CLEAR)\n",
                               fix_clear > 1 ? ", and pairs its trims leave within the contact bound" : "");
        trim_band_on = ala_switch(getenv("VESUVIUS_LAYER_TRIM_BAND"), ASM_LAYER_TRIM_BAND);
        if (trim_band_on) fprintf(stderr, "[layer assembly] a chart the qualification only trimmed is measured on the faces it has left (VESUVIUS_LAYER_TRIM_BAND)\n");
        free_trim_on = ala_env_number(getenv("VESUVIUS_LAYER_FREE_TRIM"), 0, 1, ASM_LAYER_FREE_TRIM) > 0;
        if (free_trim_on) fprintf(stderr, "[layer assembly] a free piece's own overlaps are trimmed before joins are cut for them (VESUVIUS_LAYER_FREE_TRIM)\n");
        ala_follow_trim_on = ala_switch(getenv("VESUVIUS_LAYER_FOLLOW_TRIM"), ASM_LAYER_FOLLOW_TRIM);
        if (ala_follow_trim_on) fprintf(stderr, "[layer assembly] the follow-up pass leaves overlaps to the face-level trim and puts small charts out only for their metric (VESUVIUS_LAYER_FOLLOW_TRIM)\n");
        ala_trim_share_read(getenv("VESUVIUS_LAYER_TRIM_SHARE"));
        if (ala_trim_share != ASM_LAYER_FIX_TRIM_MAX_FRACTION) fprintf(stderr, "[layer assembly] overlaps under %.4g%% of the smaller chart are left to the face-level trim, which may leave %.4g%% of a chart "
                                                                              "(VESUVIUS_LAYER_TRIM_SHARE)\n", 100*ala_trim_share, 100*ala_trim_rest);
        ala_pose_on = ala_switch(getenv("VESUVIUS_LAYER_POSE"), ASM_LAYER_POSE); memset(&ala_pose_total, 0, sizeof ala_pose_total);
        ala_pose_apart = ala_env_number(getenv("VESUVIUS_LAYER_POSE_APART"), 0, 1e9, ASM_LAYER_POSE_APART);
        ala_carry_on = ala_switch(getenv("VESUVIUS_LAYER_CARRY_ON"), ASM_LAYER_CARRY_ON);
        ala_warm_fail = ala_env_number(getenv("VESUVIUS_LAYER_WARM_FAIL"), 0, 1, ASM_LAYER_SOURCE_WARM_SEAM_FAIL); ala_steps_read(getenv("VESUVIUS_LAYER_STEPS"), ala_source_steps);
        if (ala_pose_on) fprintf(stderr, "[layer assembly] each group's rigid seed is fitted for all its charts at once (VESUVIUS_LAYER_POSE); seams then more than %.4g vox open "
                                         "take no part in the flattening (_POSE_APART, 0 = all do)\n", ala_pose_apart);
        ala_level_weight = ala_env_number(getenv("VESUVIUS_LAYER_LEVEL"), 0, 1, ASM_LAYER_LEVEL); memset(&ala_level_total, 0, sizeof ala_level_total);
        if (ala_level_weight > 0) fprintf(stderr, "[layer assembly] groups flattened in neighbourhoods are held level: the papyrus at one scan height is pulled to one height of the sheet, weight %.3g (VESUVIUS_LAYER_LEVEL)\n", ala_level_weight);
        ala_firm_read(getenv("VESUVIUS_LAYER_FIRM")); memset(&ala_firm_total, 0, sizeof ala_firm_total);
        if (ala_firm_rounds) fprintf(stderr, "[layer assembly] faces that a free solve leaves outside their chart's certificate get firmer and the solve goes on, up to %d times (VESUVIUS_LAYER_FIRM)\n", ala_firm_rounds);
        ala_blocks_read(getenv("VESUVIUS_LAYER_BLOCKS")); memset(&ala_blocks_total, 0, sizeof ala_blocks_total);
        if (ala_blocks_min > 0) fprintf(stderr, "[layer assembly] groups of %.4g vertices and more are flattened in neighbourhoods of about %.4g (VESUVIUS_LAYER_BLOCKS)\n", ala_blocks_min, ala_blocks_size);
        ala_rejoin_read(getenv("VESUVIUS_LAYER_REJOIN"));
        if (ala_rejoin_least > 0) fprintf(stderr, "[layer assembly] after the rounds joins that they cut are closed again where joins of odds %.4g together ask for one motion that lays under %.4g%% of the smaller sheet on the other; "
                                                  "the merged sheets go through up to %d more rounds; %d time(s) (VESUVIUS_LAYER_REJOIN)\n", ala_rejoin_least, 100*ala_rejoin_share, ASM_LAYER_REJOIN_ROUNDS, ala_rejoin_passes);
        else if (getenv("VESUVIUS_LAYER_REJOIN") && strcmp(getenv("VESUVIUS_LAYER_REJOIN"), "0")) { fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_REJOIN=e[,s[,p]] needs the least odds, a share of 0 to 1 and 1 to 9 passes\n"); goto done; }
        if (ala_carry_on) fprintf(stderr, "[layer assembly] a group with open seams is solved again before its overlaps are judged, an unfinished fit keeps its joins, and the last %d rounds "
                                          "keep a group's layout (VESUVIUS_LAYER_CARRY_ON)\n", ASM_LAYER_CARRY_LATE);
        if (ala_warm_fail != ASM_LAYER_SOURCE_WARM_SEAM_FAIL) fprintf(stderr, "[layer assembly] the guarded solve starts from a proposal with up to %.4g%% of its seams open (VESUVIUS_LAYER_WARM_FAIL)\n", 100*ala_warm_fail);
        if (ala_source_steps[0] != ASM_LAYER_SLIM_ITERS || ala_source_steps[1] != ASM_LAYER_SOURCE_SLIM_ITERS)
            fprintf(stderr, "[layer assembly] TEST: the rounds' solves stop after %d and %d steps (VESUVIUS_LAYER_STEPS)\n", ala_source_steps[0], ala_source_steps[1]);
        if (class_max < 5) fprintf(stderr, "[layer assembly] the first grouping stops at join class %d (VESUVIUS_LAYER_CLASS_MAX)\n", class_max);
        ala_order_mode = (int)ala_env_number(getenv("VESUVIUS_LAYER_ORDER"), 0, 3, ASM_LAYER_ORDER);
        ala_odds_on = ala_odds_read(getenv("VESUVIUS_LAYER_PRICE"), ala_odds_table);
        if (getenv("VESUVIUS_LAYER_PRICE") && !ala_odds_on) { fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_PRICE needs ten or eleven numbers\n"); goto done; }
        if (ala_order_mode == 3 && !ala_odds_on) { fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_ORDER=3 needs VESUVIUS_LAYER_PRICE\n"); goto done; }
        if (ala_odds_on) fprintf(stderr, "[layer assembly] joins are priced by the odds that they are right: %s (VESUVIUS_LAYER_PRICE)\n", getenv("VESUVIUS_LAYER_PRICE"));
        recut_passes = (int)ala_env_number(getenv("VESUVIUS_LAYER_RECUT"), 0, 99, ASM_LAYER_RECUT);
        if (getenv("VESUVIUS_LAYER_PLACE")) {   /* (2026-12-25, off) the cuts of the whole box at once */
            const char *pp = getenv("VESUVIUS_LAYER_PLACE_PRICE"); int priced = pp ? ala_odds_read(pp, place_price) : ala_odds_on;
            if (!pp && ala_odds_on) memcpy(place_price, ala_odds_table, sizeof place_price);
            if (getenv("VESUVIUS_LAYER_SELF")) {   /* (2026-12-25, off) the box sets the prices itself */
                if (!ala_self_read(getenv("VESUVIUS_LAYER_SELF"), &own_price.rounds, &own_price.least)) { fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_SELF=n[,t] needs a number of rounds, 1 to 10\n"); goto done; }
                priced = ala_odds_on = 1;
            }
            if (!ala_place_read(getenv("VESUVIUS_LAYER_PLACE"), &place.stack, &place.beyond, &place.least, &place.reach, &place.attach) || !priced) {
                fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_PLACE=s[,u[,t[,r]]] needs one to four numbers and the odds of a join (VESUVIUS_LAYER_PLACE_PRICE)\n"); goto done;
            }
            place.net = ala_switch(getenv("VESUVIUS_LAYER_NET"), 0);
            if (ala_second_read(getenv("VESUVIUS_LAYER_SECOND"), &place)) { fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_SECOND=x[,q[,n]] needs one to three numbers: 0 to 100, over 0 to 1000, 1 to %d\n", ALA_SECOND_MOST); goto done; }   /* (2026-12-26, off) */
            if (ala_zone_read(getenv("VESUVIUS_LAYER_ZONES"), &place)) { fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_ZONES=k[,turns[,height[,lean[,rounds]]]] needs one to five numbers: over 0 to 10, .5 to 1000, 1 to 1e6 vox, 0 to 1e9, 1 to %d\n", ALA_ZONE_MOST); goto done; }   /* (2026-12-26, off) */
            if (ala_outward_read(getenv("VESUVIUS_LAYER_OUTWARD"))) { fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_OUTWARD=u[,w] needs one or two numbers: over 0 to 100, 0 to 100\n"); goto done; }   /* (2026-12-26, off) */
        } else if ((getenv("VESUVIUS_LAYER_SECOND") && strcmp(getenv("VESUVIUS_LAYER_SECOND"), "0")) || (getenv("VESUVIUS_LAYER_OUTWARD") && strcmp(getenv("VESUVIUS_LAYER_OUTWARD"), "0")) || (getenv("VESUVIUS_LAYER_ZONES") && strcmp(getenv("VESUVIUS_LAYER_ZONES"), "0"))) { fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_SECOND, VESUVIUS_LAYER_OUTWARD and VESUVIUS_LAYER_ZONES need VESUVIUS_LAYER_PLACE\n"); goto done; }
        if (ala_order_mode) fprintf(stderr, "[layer assembly] joins are met by %s (VESUVIUS_LAYER_ORDER)\n", ala_order_mode == 1 ? "seam length times class trust" : ala_order_mode == 2 ? "seam length alone" : "the odds that they are right");
        if (aside_st.limit > 0 && !aside_st.stages) fprintf(stderr, "[layer assembly] overlapping pairs are measured in the scroll (copies: within %.4g vox) and cut "
                                                                    "as ever (VESUVIUS_LAYER_SET_ASIDE_STAGES=0)\n", aside_st.gap);
        else if (aside_st.limit > 0) fprintf(stderr, "[layer assembly] overlapping copies (within %.4g vox in the scroll) are set aside while at most %.4g%% of "
                                                "a group's area leaves its main part, in %s (VESUVIUS_LAYER_SET_ASIDE, _GAP, _STAGES)\n", aside_st.gap,
                                                100*aside_st.limit, aside_st.stages == 3 ? "the rounds and the qualification" : aside_st.stages == 1 ?
                                                "the rounds" : "the qualification");
    }
    if (AsmStore_read_run(input, &run) || !run.continuity_ready) { fprintf(stderr, "[layer assembly] cannot read inventory %s\n", input); goto done; }
    if (arc_setup()) {fprintf(stderr,"[layer recovery FAILED] invalid scope or storage\n");goto done;}
    if (ala_check_sources(&run, &inputs) || ala_write_inputs(dir, input, &inputs)) goto done;
    fprintf(stderr, "[layer assembly] inputs: both ledgers %s, %zu of %zu source cube meshes readable (layer_inputs.json)\n",
            inputs.ledger_present[0] && inputs.ledger_present[1] ? "present" : "NOT ALL PRESENT (allowed)", inputs.cubes-inputs.sources_missing,
            inputs.cubes);
    size_t nc = run.n_charts, nr = run.n_rels; rep.charts = nc;
    fprintf(stderr, "[layer assembly] %zu charts, %zu relations, %zu witnesses, %zu layer pairs (read in %.1f s)\n",
            nc, nr, run.n_corr, run.n_layers, ves_clock_sec()-started);
    /* the bottom-up's own preparation, in its order */
    {
        size_t bits = 0; for (size_t i = 0; i < nr; i++) bits += (run.rels[i].flags & ASM_REL_LAYER_CUT) != 0;
        if (!bits && ahb_layer_cut_ledger(&run, input, &cut_ledger)) fprintf(stderr, "[layer assembly] no layer-cut ledger beside the inventory\n");
        if (AsmBoundary_recertify_sources(scratch, &run, ASM_SWITCH_OFF, &recert)) goto done;
        char pairs[2048]; int64_t *rejected = NULL; size_t n_rejected = 0; int ledger = -1;
        if (!ahb_sibling_path(input, "stage2_pairs.csv", pairs, sizeof pairs)) ledger = AsmRelate_read_rejected(scratch, pairs, &rejected, &n_rejected);
        if (AsmRelate_regate_reconstructed(scratch, &run, ledger == 0 ? rejected : NULL, ledger == 0 ? n_rejected : 0, NULL, &regate)) goto done;
        fprintf(stderr, "[layer assembly] source re-certification: %zu of %zu gained a run; reconstruction re-gate: %zu judged, %zu withdrawn, %zu cross-wrap\n",
                recert.gained, recert.tested, regate.reconstructed, regate.relate_rejected+regate.gate_rejected, regate.crosswrap);
    }
    apf_clear_placement(&run);
    /* certified leaves: each chart alone, its intra-chart cuts closed (ahb_leaf_certify) */
    uint8_t *leaf = ARENA_CALLOC(arena, nc ? nc : 1, 1), *base_mirror = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    uint8_t *certified_leaf = ARENA_CALLOC(arena, nc ? nc : 1, 1), *needs_polish = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    double **leaf_uv = ARENA_CALLOC(arena, nc ? nc : 1, sizeof *leaf_uv); const char **why = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *why);
    {
        size_t *cut_first = ARENA_CALLOC(scratch, nc+1, sizeof *cut_first);
        for (size_t i = 0; i < nr; i++) { const AsmRelation *r = run.rels+i; if ((r->continuity & ASM_CONT_INTRACHART_CUT) && r->a == r->b && r->a >= 0 && (size_t)r->a < nc) cut_first[(size_t)r->a+1]++; }
        for (size_t c = 0; c < nc; c++) cut_first[c+1] += cut_first[c];
        size_t *cut_rel = ARENA_ALLOC(scratch, (cut_first[nc] ? cut_first[nc] : 1)*sizeof *cut_rel), *fill = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *fill);
        memcpy(fill, cut_first, nc*sizeof *fill);
        for (size_t i = 0; i < nr; i++) { const AsmRelation *r = run.rels+i; if ((r->continuity & ASM_CONT_INTRACHART_CUT) && r->a == r->b && r->a >= 0 && (size_t)r->a < nc) cut_rel[fill[r->a]++] = i; }
        for (size_t c = 0; c < nc; c++) { why[c] = "excluded_source_chart"; if (AsmChart_in_layout(run.charts+c)) leaf_uv[c] = ARENA_ALLOC(arena, 2*run.charts[c].nv*sizeof **leaf_uv); }
        Arena_T *pool = ARENA_ALLOC(scratch, (size_t)workers*sizeof *pool);
        for (int t = 0; t < workers; t++) pool[t] = Arena_new_sized((size_t)1 << 22);
        int total = (int)nc, i = 0;
#pragma omp parallel for schedule(dynamic,8) num_threads(workers)
        for (i = 0; i < total; i++) {
            int t = 0;
#ifdef _OPENMP
            t = omp_get_thread_num();
#endif
            size_t c = (size_t)i; if (!leaf_uv[c]) continue;
            Arena_Mark mark = Arena_save(pool[t]);
            leaf[c] = (uint8_t)ala_leaf(&run, pool[t], c, cut_rel+cut_first[c], cut_first[c+1]-cut_first[c], leaf_uv[c], why+c, certified_leaf+c);
            Arena_restore(pool[t], mark);
        }
        for (int t = 0; t < workers; t++) Arena_dispose(pool+t);
        {   /* experiment-only (2026-10-29): VESUVIUS_LAYER_CROP="z0 z1 y0 y1 x0 x1" keeps only the charts whose centroid
             * lies in the box -- quick measurements of the group solves around a region; never a deliverable */
            const char *crop = getenv("VESUVIUS_LAYER_CROP"); double b[6];
            if (crop && sscanf(crop, "%lf %lf %lf %lf %lf %lf", b, b+1, b+2, b+3, b+4, b+5) == 6) {
                size_t kept = 0;
                for (size_t c = 0; c < nc; c++) {
                    const double *m = run.charts[c].centroid;
                    int in = m[0] >= b[0] && m[0] < b[1] && m[1] >= b[2] && m[1] < b[3] && m[2] >= b[4] && m[2] < b[5];
                    if (!in && leaf[c]) { leaf[c] = 0; why[c] = "outside_experiment_crop"; }
                    kept += leaf[c];
                }
                fprintf(stderr, "[layer assembly] EXPERIMENT CROP %s: %zu leaves kept\n", crop, kept);
            }
        }
        snprintf(path, sizeof path, "%s/hierarchy_leaves.csv", dir); leaves = fopen(path, "wb"); if (!leaves) goto done;
        int io = fputs("chart,source_area,kept,reason\n", leaves) >= 0;
        for (size_t c = 0; c < nc; c++) {
            base_mirror[c] = (run.charts[c].flags & ASM_CHART_MIRROR) != 0;
            if (leaf_uv[c]) { if (leaf[c]) { rep.leaves++; if (!certified_leaf[c]) { rep.uncertified_leaves++; needs_polish[c] = 1; } } else rep.leaf_failed++; }
            io &= fprintf(leaves, "%zu,%.17g,%d,%s\n", c, run.charts[c].area3d, leaf[c], why[c]) >= 0;
        }
        if (fclose(leaves)) io = 0; leaves = NULL; if (!io) goto done;
    }
    rep.prepare_seconds = ves_clock_sec()-started;
    fprintf(stderr, "[layer assembly] %zu leaves (%zu of them valid maps outside the metric certificate, deferred), %zu charts refused as leaves (%.1f s)\n",
            rep.leaves, rep.uncertified_leaves, rep.leaf_failed, rep.prepare_seconds);
    /* grouping */
    double grouped = ves_clock_sec();
    uint8_t *join = ARENA_CALLOC(arena, nr ? nr : 1, 1), *mirror = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    size_t *root_of = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *root_of);
    uint8_t *decision = ARENA_CALLOC(arena, nr ? nr : 1, 1);   /* the first grouping: 1 tree, 2 cycle, 3 stacked, 4 parity */
    /* the bottom-up's stacked-layer certificate, for the stacked unions (relate's layer hits beside the inventory) */
    AsmWinding winding; memset(&winding, 0, sizeof winding); AsmWindingStats wst; memset(&wst, 0, sizeof wst); const AsmWinding *wp = NULL;
    if (ASM_LAYER_STACK_CERTIFICATE) {
        char hits[2048];
        if (!ahb_sibling_path(input, "stage2_layer_hits.csv", hits, sizeof hits) && !AsmWinding_build(arena, &run, hits, &winding, &wst)) wp = &winding;
        fprintf(stderr, "[layer assembly] stacked-layer certificate: %s (%zu layer pairs, %zu walls)\n", wp ? "on" : "unavailable, every stacked pair refused",
                wst.pairs_valid, wst.pairs_wall);
    }
    /* (EJECT) the bottom-up's merge-phase judgement of the stacked unions (ASM_LAYER_EJECT, VESUVIUS_LAYER_EJECT): a grouping
     * that ejected charts runs again without them, so no ejected chart stays inside a group */
    int eject_mode = wp ? ala_eject_mode(getenv("VESUVIUS_LAYER_EJECT"), ASM_LAYER_EJECT) : 0, eject_on = eject_mode == 1;
    uint8_t *eject = eject_on ? ARENA_CALLOC(arena, nc ? nc : 1, 1) : NULL;
    size_t ej_passes = 0, ej_charts = 0, ej_unions = 0, ej_refused = 0; double ej_area = 0;
    uint8_t *class_allowed = NULL;   /* (CLASS_MAX) NULL: every candidate, as ever */
    if (class_max < 5) {
        class_allowed = ARENA_ALLOC(arena, nr ? nr : 1);
        size_t left_out = ala_class_allowed(&run, leaf, class_max, class_allowed, class_left, &class_children);
        fprintf(stderr, "[layer assembly] join classes above %d left out: %zu candidates (ordinary/short/weak/layer-cut/cross-wrap %zu/%zu/%zu/%zu/%zu); "
                "%zu contact-child rejoins stay candidates\n", class_max, left_out, class_left[1], class_left[2], class_left[3], class_left[4],
                class_left[5], class_children);
    }
    if ((ala_odds_on && ala_odds_table[ALA_ODDS-1] != 0) || (place.stack > 0 && place_price[ALA_ODDS-1] != 0) || getenv("VESUVIUS_LAYER_CLIMB") || own_price.rounds) {   /* (2026-12-25) */
        double step_clock = ves_clock_sec();
        if (ala_steps_measure(&run, workers, ala_switch(getenv("VESUVIUS_LAYER_JOIN_LEDGER"), 0) ? dir : NULL)) {
            fprintf(stderr, "[layer assembly] the own steps of the joins could not be measured\n"); goto done;
        }
        fprintf(stderr, "[layer assembly] the own step of %zu joins measured in %.1f s (the last number of VESUVIUS_LAYER_PRICE)\n", ala_steps.n, ves_clock_sec()-step_clock);
    }
    if (getenv("VESUVIUS_LAYER_ODDS")) {   /* (2026-12-25) the odds of single joins from a table */
        if (!(place.stack > 0) || !ala_odds_on || ala_given_read(getenv("VESUVIUS_LAYER_ODDS"), &run)) {
            fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_ODDS needs a table (relation,a,b,odds) of this inventory, VESUVIUS_LAYER_PLACE and VESUVIUS_LAYER_PRICE\n"); goto done;
        }
        fprintf(stderr, "[layer assembly] the odds of %zu joins from a table of %zu rows (VESUVIUS_LAYER_ODDS); %zu are more likely wrong than right and no candidates\n", ala_given.known, ala_given.rows, ala_given.against);
    } else if (getenv("VESUVIUS_LAYER_CLIMB")) {   /* (2026-12-25) or measured now: does the papyrus itself run on across the join */
        const char *scan = getenv("VESUVIUS_LAYER_CLIMB"); if (!strcmp(scan, "1")) scan = raw;
        if (!scan || !(place.stack > 0) || !ala_odds_on || ala_climb_measure(&run, leaf, scan, workers, dir, &climb)) {
            fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_CLIMB needs the scan (an uncompressed uint8 zarr v2), VESUVIUS_LAYER_PLACE and VESUVIUS_LAYER_PRICE\n"); goto done;
        }
        fprintf(stderr, "[layer assembly] does the papyrus run on across a join (VESUVIUS_LAYER_CLIMB): %zu joins priced, %zu of them measured on the scan (%zu nodes in %zu cubes), %zu more likely wrong than right "
                "and no candidates; %.1f s\n", climb.joins, climb.measured, climb.nodes, climb.cubes, climb.against, climb.seconds);
        if (ala_switch(getenv("VESUVIUS_LAYER_CLIMB_ONLY"), 0)) { fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_CLIMB_ONLY: measured, nothing assembled\n"); rc = 0; goto done; }
    }
    if (place.stack > 0) {   /* (2026-12-25, PLACE) a join across one of the cuts is no candidate */
        const char *pa = getenv("VESUVIUS_LAYER_PLACE_AXIS"); AlaAxis pax; int32_t *number = ARENA_CALLOC(arena, nc ? nc : 1, sizeof *number);
        if (ala_axis_load(arena, pa ? pa : axis_path ? axis_path : getenv("VESUVIUS_LAYER_AXIS"), &pax)) {
            fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_PLACE needs the scroll's axis (VESUVIUS_LAYER_PLACE_AXIS)\n"); goto done;
        }
        if (!class_allowed) { class_allowed = ARENA_ALLOC(arena, nr ? nr : 1); memset(class_allowed, 1, nr); }
        if (own_price.rounds) {   /* (2026-12-25, SELF) */
            if (ala_self_measure(scratch, &run, leaf, &pax, &place, workers, class_allowed, dir, &own_price)) { fprintf(stderr, "[layer assembly] the box could not set its own prices (VESUVIUS_LAYER_SELF)\n"); goto done; }
            for (int k = 0; k < own_price.rounds; k++) fprintf(stderr, "[layer assembly] prices set by the box itself (VESUVIUS_LAYER_SELF), round %d: the rest speaks about %zu of %zu joins, %zu of them wrong (%.2f%%), and about %zu of %zu pairs, %zu in the wrong order (%.2f%%); "
                "regression in %d turns%s, prices moved by %.3f on average\n", k+1, own_price.told[k], own_price.joins, own_price.wrong[k], 100.*(double)own_price.wrong[k]/(double)(own_price.told[k] ? own_price.told[k] : 1), own_price.pairs_told[k], own_price.pairs, own_price.pairs_wrong[k],
                100.*(double)own_price.pairs_wrong[k]/(double)(own_price.pairs_told[k] ? own_price.pairs_told[k] : 1), abs(own_price.steps[k]), own_price.steps[k] < 0 ? " (not settled)" : "", own_price.moved[k]);
            fprintf(stderr, "[layer assembly] prices set by the box itself: the rest is mistaken where 4 or 16 holds: about a join in %.2f%% or %.2f%% of the cases in quiet surroundings, %.2f%% or %.2f%% where a quarter of the other evidence is contradicted; about a pair %.2f%% or %.2f%%, %.2f%% or %.2f%%\n",
                100*ala_self_miss_at(own_price.miss, 4, 0), 100*ala_self_miss_at(own_price.miss, 16, 0), 100*ala_self_miss_at(own_price.miss, 4, .25), 100*ala_self_miss_at(own_price.miss, 16, .25),
                100*ala_self_miss_at(own_price.pairs_miss, 4, 0), 100*ala_self_miss_at(own_price.pairs_miss, 16, 0), 100*ala_self_miss_at(own_price.pairs_miss, 4, .25), 100*ala_self_miss_at(own_price.pairs_miss, 16, .25));
            fprintf(stderr, "[layer assembly] prices set by the box itself: %zu joins are more likely wrong than right and no candidates; %.1f s\n", own_price.against, own_price.seconds);
            if (ala_switch(getenv("VESUVIUS_LAYER_SELF_ONLY"), 0)) { fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_SELF_ONLY: prices set, nothing assembled\n"); rc = 0; goto done; }
        }
        const char *place_table = getenv("VESUVIUS_LAYER_PLACE_TABLE"); size_t nameless = 0; char place_ask[2048]; snprintf(place_ask, sizeof place_ask, "%s/layer_place_ask.bin", dir);
        if (ala_switch(getenv("VESUVIUS_LAYER_PLACE_ONLY"), 0)) place.ask = place_ask;
        char place_zones[2048]; snprintf(place_zones, sizeof place_zones, "%s/layer_zones.csv", dir); if (place.zone > 0) place.zone_table = place_zones;   /* (2026-12-26) */
        if (place_table && *place_table) {   /* (2026-12-25) one numbering for all boxes: asm_layer_names.inc */
            if (ala_names_read(scratch, place_table, &run, leaf, &pax, workers, class_allowed, number, &names)) {
                fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_PLACE_TABLE: no such table, a broken row, or two rows with one name: %s\n", place_table); goto done;
            }
            fprintf(stderr, "[layer assembly] numbers and groups of %zu patches from a table of %zu rows (VESUVIUS_LAYER_PLACE_TABLE), %zu patches it does not name; of %zu joins %zu lead to another group and %zu to another number and are no candidates\n", names.named, names.rows, names.missing, names.joins, names.apart, names.turned); place.turn = names.turn;
        } else if (ala_place_cuts(scratch, &run, leaf, &pax, place_price, workers, class_allowed, number, &place)) { fprintf(stderr, "[layer assembly] the placement of the cuts failed\n"); goto done; }
        if (ala_place_write(dir, &run, leaf, number) || ala_names_write(scratch, dir, &run, leaf, class_allowed, number, &nameless)) { fprintf(stderr, "[layer assembly] the numbers could not be written\n"); goto done; }
        if (nameless) fprintf(stderr, "[layer assembly] %zu patches have no name (no mesh vertex ids) and are not in layer_place_names.csv\n", nameless);
        if (!names.rows) fprintf(stderr, "[layer assembly] all cuts placed at once (VESUVIUS_LAYER_PLACE=%g,%g): %zu joins and %zu pairs over each other (pitch %.1f vox; %zu one sheet twice, "
                "%zu undecided, %zu without an outer side); %zu joins opened (cut/join/short/weak/layer-cut/cross-wrap %zu/%zu/%zu/%zu/%zu/%zu), %zu pairs still too close; "
                "cost %.1f, the other way round %.1f; %.1f s\n", place.stack, place.beyond, place.links, place.pairs, place.pitch, place.twice, place.unsure, place.sideless,
                place.opened, place.opened_class[0], place.opened_class[1], place.opened_class[2], place.opened_class[3], place.opened_class[4], place.opened_class[5],
                place.short_of, (double)place.cost[place.turn < 0]/ALA_PLACE_UNITS, (double)place.cost[place.turn > 0]/ALA_PLACE_UNITS, place.seconds);
        if (place.least > 0 && !names.rows) fprintf(stderr, "[layer assembly] weak ties: %zu more joins opened between groups that hang together by less than %g (cut/join/short/weak/layer-cut/cross-wrap "
                "%zu/%zu/%zu/%zu/%zu/%zu; %d rounds; %d groups under %g vox^2 tied on again)\n", place.weak, place.least, place.weak_class[0], place.weak_class[1], place.weak_class[2], place.weak_class[3], place.weak_class[4],
                place.weak_class[5], (int)place.weak_rounds, (int)place.attached, place.attach);
        if (place.net && !names.rows) fprintf(stderr, "[layer assembly] net evidence (VESUVIUS_LAYER_NET): %zu more joins opened where the joins alone would number the patches otherwise (cut/join/short/weak/layer-cut/cross-wrap "
                "%zu/%zu/%zu/%zu/%zu/%zu)\n", place.net_cut, place.net_class[0], place.net_class[1], place.net_class[2], place.net_class[3], place.net_class[4], place.net_class[5]);
        if (ala_outward.u > 0) fprintf(stderr, "[layer assembly] outer sides handed on along the sheets (VESUVIUS_LAYER_OUTWARD=%g,%g): %zu of %zu patches, %.2f%% of their area, face the other way than the radius says; of %zu pairs over each other %zu had no outer side by the radius and %zu have none now; %d levels, %d steps, %.1f s\n",
                ala_outward.u, ala_outward.w, ala_outward.turned, ala_outward.patches, ala_outward.area > 0 ? 100*ala_outward.turned_area/ala_outward.area : 0., ala_outward.pairs, ala_outward.unsure, ala_outward.now_unsure, ala_outward.levels, ala_outward.steps, ala_outward.seconds);
        for (int k = 0; !names.rows && k < place.zone_done; k++) ala_zone_tell("[layer assembly]", &place, k);
        for (int k = 0; !names.rows && k < place.second_done; k++) ala_second_tell("[layer assembly]", &place, k);
        if (ala_switch(getenv("VESUVIUS_LAYER_PLACE_ONLY"), 0)) { fprintf(stderr, "[layer assembly] VESUVIUS_LAYER_PLACE_ONLY: layer_place_names.csv%s written, nothing assembled\n", names.rows ? "" : " and layer_place_ask.bin"); rc = 0; goto done; }
    }
    for (int pass = 0; ; pass++) {
        Arena_Mark group_mark = Arena_save(scratch);
        ala_group(scratch, &run, leaf, class_allowed, NULL, 0, join, mirror, root_of, &gs, decision, wp, eject, eject_mode, workers);
        ej_passes++; ej_charts += gs.ejected_new; ej_unions += gs.eject_unions; ej_refused += gs.eject_refused; ej_area += gs.ejected_area;
        if (eject_mode == 4) {   /* (EJECT 4) its passes run inside the grouping */
            ej_passes = gs.hier_passes; ej_charts += gs.hier_ejected; ej_unions += gs.hier_unions; ej_area += gs.hier_area;
            ej_refused += gs.hier_refused+gs.hier_rollbacks;
        }
        if (!eject_on || !gs.ejected_new || pass+1 >= ASM_LAYER_EJECT_PASSES) break;
        Arena_restore(scratch, group_mark);
    }
    if (eject_on) fprintf(stderr, "[layer assembly] ejection (VESUVIUS_LAYER_EJECT=1): %zu grouping pass(es), %zu charts ejected (%.0f vox^2) by %zu "
                          "unions, %zu unions refused on layer loss\n", ej_passes, ej_charts, ej_area, ej_unions, ej_refused);
    else if (eject_mode == 4) fprintf(stderr, "[layer assembly] ejection (VESUVIUS_LAYER_EJECT=4, the hierarchy's, detached charts free): %zu "
                                      "grouping pass(es); %zu stacked unions made by detaching %zu charts (%.0f vox^2 lost from their sides, "
                                      "bound %.3g of the smaller side); %zu detachments undone, %zu conflicts refused outright\n",
                                      gs.hier_passes, gs.hier_unions, gs.hier_ejected, gs.hier_area,
                                      ala_hier_fraction(getenv("VESUVIUS_LAYER_EJECT_FRACTION")), gs.hier_rollbacks, gs.hier_refused);
    else if (eject_mode == 2) fprintf(stderr, "[layer assembly] ejection (VESUVIUS_LAYER_EJECT=2, relax): only a fused or duplicated pair refuses a "
                                      "stacked union (%zu refused); cycles, unreached and untested pairs pass\n", ej_refused);
    else if (eject_mode == 3) fprintf(stderr, "[layer assembly] ejection (VESUVIUS_LAYER_EJECT=3): no certificate veto at the grouping; fused walls "
                                      "are left to the rounds' minimum cut\n");
    else fprintf(stderr, "[layer assembly] ejection (VESUVIUS_LAYER_EJECT): off, the certificate refuses a stacked union whole\n");
    if (recut_passes > 0) {   /* (2026-12-24, RECUT) pairs of groups with refused joins between them, cut again together */
        ala_recut(scratch, &run, leaf, class_allowed, recut_passes, join, mirror, root_of, decision, &gs, &recut);
        fprintf(stderr, "[layer assembly] re-cut (VESUVIUS_LAYER_RECUT): %zu passes, %zu pairs of groups taken together, %zu cut anew (%zu charts changed side), %zu glued; "
                "refused joins' price %.1f -> %.1f; area-weighted size of the first groups %.0f -> %.0f vox^2 (%.1f s)\n", recut.passes, recut.taken, recut.cut, recut.charts,
                recut.glued, recut.before, recut.after, recut.size_before, recut.size_after, recut.seconds);
    }
    first_size = ala_group_size(scratch, &run, leaf, root_of);
    if (ala_order_mode || recut_passes) fprintf(stderr, "[layer assembly] first groups: area-weighted size %.0f vox^2\n", first_size);
    /* each group's root keeps its leaf handedness; members follow the seam parities */
    for (size_t c = 0; c < nc; c++) {
        AsmChart *ch = run.charts+c; if (!leaf[c]) continue;
        uint8_t want = (uint8_t)(mirror[c] ^ base_mirror[root_of[c]]);
        if (want != base_mirror[c]) { ch->flags ^= ASM_CHART_MIRROR; for (size_t v = 0; v < ch->nv; v++) leaf_uv[c][2*v] = -leaf_uv[c][2*v]; }
        ch->placed = 1; ch->placement_state = c == root_of[c] ? ASM_PLACE_ROOT : ASM_PLACE_SEAM; ch->placement_group = (int32_t)root_of[c];
        ch->placement_parent = -1; ch->pose_x = ch->pose_y = ch->pose_theta = 0;
        ch->placed_uv = ARENA_ALLOC(arena, 2*ch->nv*sizeof *ch->placed_uv); memcpy(ch->placed_uv, leaf_uv[c], 2*ch->nv*sizeof *ch->placed_uv);
    }
    rep.group_seconds = ves_clock_sec()-grouped;
    if (ala_switch(getenv("VESUVIUS_LAYER_JOIN_LEDGER"), 0)) {   /* (2026-12-24) */
        join_trace.nr = nr; join_trace.seen = ARENA_CALLOC(arena, nr ? nr : 1, 1); if (ala_join_trace(&join_trace, join, NULL, 0)) goto done;
        snprintf(path, sizeof path, "%s/layer_first_decisions.csv", dir); FILE *fd = fopen(path, "wb"); if (!fd) goto done;   /* before any layout: scripts/group_only.py */
        int fio = fputs("relation,chart_a,chart_b,class,decision\n", fd) >= 0;
        for (size_t i = 0; i < nr; i++) { int cls = ala_class(&run, run.rels+i, leaf); if (cls >= 0) fio &= fprintf(fd, "%zu,%d,%d,%d,%d\n", i, run.rels[i].a, run.rels[i].b, cls, (int)decision[i]) >= 0; }
        if (fclose(fd)) fio = 0; if (!fio) goto done;
    }
    fprintf(stderr, "[layer assembly] grouping: candidates cut/join/short/weak/layer-cut/cross-wrap %zu/%zu/%zu/%zu/%zu/%zu, joined %zu/%zu/%zu/%zu/%zu/%zu, "
            "%zu cycles; refused %zu stacked, %zu parity (%zu stacked pairs); certificate: %zu stacked unions one sheet (folds/turns), "
            "%zu fusing two wraps\n",
            gs.candidates[0], gs.candidates[1], gs.candidates[2], gs.candidates[3], gs.candidates[4], gs.candidates[5],
            gs.joined[0], gs.joined[1], gs.joined[2], gs.joined[3], gs.joined[4], gs.joined[5],
            gs.cycles, gs.refused_stack, gs.refused_parity, gs.stacked_pairs, gs.certified_folds, gs.certified_fused);
    /* rounds of joint solves */
    double solving = ves_clock_sec();
    AlaTouch touch; ala_touch_build(arena, &run, &touch);
    threads = AsmField_threads(1); threads_set = 1;
    uint8_t *in_play = ARENA_CALLOC(arena, nc ? nc : 1, 1), *drop_rel = ARENA_CALLOC(arena, nr ? nr : 1, 1), *detach = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    uint8_t *allowed = ARENA_ALLOC(arena, nr ? nr : 1), *metric_bad = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    double *fix_w10 = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *fix_w10), *fix_w25 = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *fix_w25);
    for (size_t c = 0; c < nc; c++) fix_w10[c] = fix_w25[c] = 1;   /* the latest measured area shares within 10% and 25% */
    uint8_t *member = ARENA_CALLOC(arena, nc ? nc : 1, 1), *evict = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    size_t *order = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *order), *starts = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *starts),
           *counts = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *counts);
    AlaJob *jobs = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *jobs);
    for (size_t c = 0; c < nc; c++) in_play[c] = leaf[c];
    snprintf(path, sizeof path, "%s/layer_groups.csv", dir); groups_csv = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/layer_contacts.csv", dir); contacts_csv = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/layer_metric_charts.csv", dir); bad_csv = fopen(path, "wb");
    if (!groups_csv || !contacts_csv || !bad_csv) goto done;
    uint8_t *aside = ARENA_CALLOC(arena, nc ? nc : 1, 1);   /* (SET_ASIDE) the charts leaving their groups now */
    size_t *carry_last = ARENA_CALLOC(arena, ala_carry_on && nc ? nc : 1, sizeof *carry_last);   /* (CARRY_ON) the open seams of each chart's group in the round before */
    if (aside_st.limit > 0) {
        snprintf(path, sizeof path, "%s/layer_overlap_gaps.csv", dir); gaps_csv = fopen(path, "wb");
        if (!gaps_csv || fputs("round,group,chart_a,chart_b,overlap_area,shared_area,area_within_bound,mean_gap,kind,outcome,a_z,a_y,a_x,b_z,b_y,b_x,"
                       "area_a,area_b,joins_a,joins_b,joined_directly,why,area_level,mean_across,mean_along,contact_now\n", gaps_csv) < 0) goto done;
    }
    int gio = fputs("round,group,charts,area,rows,seams,ok,solved,failed_solve,failing_seams,unseated,metric_charts,contact_pairs,split_pairs,split_area,"
                    "deferred_pairs,deferred_area,self_pairs,self_area,iterations,converged,energy_before,energy_after,unknowns,nonzeros,slim_seconds,seconds,"
                    "setup_s,assemble_s,first_factor_s,factor_s,solve_s,search_s,mean_alpha,extended,cap_stopped,converged_unqualified,certificate_blocks,max_move,settled\n", groups_csv) >= 0;
    gio &= fputs("round,group,chart_a,chart_b,triangle_pairs,overlap_area,split,cube_a,cube_b,area_a,area_b,relation,joined,relation_flags,stack_hits,stack_d\n", contacts_csv) >= 0;
    gio &= fputs("round,group,chart,cube,area,sigma_min,sigma_max,within10,within25\n", bad_csv) >= 0;
    /* (pe18) the axis and every chart's angle about it, for the rings (ala_cut_windings) */
    const char *wind_env = getenv("VESUVIUS_LAYER_WINDING_CUT"), *axis_env = getenv("VESUVIUS_LAYER_AXIS");
    AlaAxis axis; memset(&axis, 0, sizeof axis);
    int winding_on = ASM_LAYER_WINDING_CUT && !(wind_env && wind_env[0] == '0');
    int axis_ok = winding_on && !ala_axis_load(arena, axis_path ? axis_path : axis_env, &axis);
    double *chart_theta = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *chart_theta);
    uint8_t *chart_have = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    if (axis_ok) ala_chart_angles(&run, &axis, chart_theta, chart_have, workers);
    fprintf(stderr, "[layer assembly] rings around the axis: %s\n", !winding_on ? "not cut (VESUVIUS_LAYER_WINDING_CUT=0)" :
            axis_ok ? "cut before each round (axis loaded)" : "NOT CUT: no axis (--axis or VESUVIUS_LAYER_AXIS)");
    int fused_cut_on = ala_switch(getenv("VESUVIUS_LAYER_FUSED_CUT"), ASM_LAYER_FUSED_CUT);   /* (pe20z; pe22 default) */
    fprintf(stderr, "[layer assembly] fused walls in a live group: %s (VESUVIUS_LAYER_FUSED_CUT)\n",
            fused_cut_on ? "cannot-links for the minimum cut" : "left to the overlap cuts");
    rep.final_on = ala_switch(getenv("VESUVIUS_LAYER_FINAL_FUSED_CUT"), ASM_LAYER_FINAL_FUSED_CUT);   /* (pe23, experiment) */
    fprintf(stderr, "[layer assembly] fused walls left in a piece after the qualification: %s (VESUVIUS_LAYER_FINAL_FUSED_CUT)\n",
            rep.final_on ? (wp ? "cut by a final pass over every piece" : "NOT CUT: no stacked-layer certificate") : "not judged again");
    int rounds_end = ASM_LAYER_ROUNDS;   /* (2026-12-26, REJOIN) more of them after joins were closed again */
    AlaRejoinCase rejoin_case = {&run, &touch, leaf, class_allowed, join, in_play, needs_polish, metric_bad, fix_w10, fix_w25, carry_last, &ov_key, &ov_area, &n_ov, &cap_ov, NULL, &n_extra, &aside_st, workers};
    if (ala_rejoin_least > 0) {
        rejoin.tried = ARENA_CALLOC(arena, nr ? nr : 1, 1); snprintf(path, sizeof path, "%s/layer_rejoin.csv", dir); rejoin.csv = fopen(path, "wb");
        if (!rejoin.csv || fputs("pass,sheet_a,sheet_b,relation,chart_a,chart_b,area_a,area_b,joins,rows,odds,misfit,cover_pair,cover_sheets,loop_gap,outcome\n", rejoin.csv) < 0) goto done;
    }
    for (int round = 0; round < rounds_end; round++) {
        int turn = rejoin.open ? ASM_LAYER_ROUNDS-(rounds_end-round) : round;   /* the rounds after a pass are the last ones */
        if (axis_ok) {   /* a group that closes a turn around the axis cannot flatten: its cheapest opening cut first */
            size_t wound = 0, cut_now = 0; double price = 0;
            for (int pass = 0; pass < 3; pass++) {
                size_t before = cut_now, w = 0;
                ala_cut_windings(scratch, &run, &touch, in_play, join, chart_theta, chart_have, &w, &cut_now, &price);
                if (!pass) wound = w;
                if (cut_now == before) break;
            }
            rep.winding_groups += wound; rep.winding_cut += cut_now; rep.winding_price += price; rep.dropped_rels += cut_now;
            fprintf(stderr, "[layer assembly] round %d: %zu groups closed a turn around the axis; %zu joins cut to open them (price %.1f witness units)\n",
                    round, wound, cut_now, price);
        }
        if (ala_child_rejoin == 1 && wp) {   /* (pe20y) a fused wall only rejoined contact children connect: back to the split there */
            size_t judged = 0, fused_n = 0, dep = 0, cut_rj = 0;
            for (int pass = 0; pass < 3; pass++) {
                size_t before = cut_rj, jg = 0, fu = 0, de = 0;
                ala_cut_rejoin_fused(scratch, &run, &touch, in_play, join, wp, &jg, &fu, &de, &cut_rj);
                if (!pass) { judged = jg; fused_n = fu; } dep += de;
                if (cut_rj == before) break;
            }
            rep.guard_fused += fused_n; rep.guard_dependent += dep; rep.guard_cut += cut_rj; rep.dropped_rels += cut_rj;
            fprintf(stderr, "[layer assembly] round %d: child-rejoin guard: %zu groups judged, %zu fused walls, %zu joined only through "
                    "rejoins; %zu rejoins cut\n", round, judged, fused_n, dep, cut_rj);
        }
        if (fused_cut_on && wp) {   /* (pe20z; pe22 default) every fused wall in a live group: the overlap cut's minimum cut */
            size_t judged = 0, walls = 0, sep = 0, cut_f = 0; double price_f = 0;
            if (ala_join_trace(&join_trace, join, "before_fused_walls", round)) goto done;   /* (2026-12-24) */
            ala_cut_fused_walls(scratch, &run, &touch, in_play, join, wp, &judged, &walls, &sep, &cut_f, &price_f);
            if (ala_join_trace(&join_trace, join, "fused_walls", round)) goto done;
            rep.fused_cut_walls += walls; rep.fused_cut_pairs += sep; rep.fused_cut_rels += cut_f; rep.fused_cut_price += price_f;
            rep.dropped_rels += cut_f;
            fprintf(stderr, "[layer assembly] round %d: fused-wall cut: %zu groups judged, %zu fused walls, %zu separated by %zu joins cut "
                    "(price %.1f)\n", round, judged, walls, sep, cut_f, price_f);
        }
        size_t n = ala_components(scratch, &run, join, in_play, order, starts, counts), live = 0;
        if (join_trace.seen && !round) {
            snprintf(path, sizeof path, "%s/layer_round0_joins.csv", dir); FILE *fd = fopen(path, "wb"); if (!fd) goto done;
            int fio = fputs("relation,chart_a,chart_b,class,decision\n", fd) >= 0;
            for (size_t i = 0; i < nr; i++) if (join[i]) fio &= fprintf(fd, "%zu,%d,%d,%d,1\n", i, run.rels[i].a, run.rels[i].b, ala_class(&run, run.rels+i, leaf)) >= 0;
            if (fclose(fd)) fio = 0; if (!fio) goto done;
        }
        if (join_trace.seen || ala_order_mode || recut_passes) {   /* (2026-12-24) the groups as this round solves them, single charts included */
            double sum = 0, square = 0, most = 0; size_t big = 0;
            for (size_t g = 0; g < n; g++) {
                double a = 0; size_t nv = 0; for (size_t q = 0; q < counts[g]; q++) { a += run.charts[order[starts[g]+q]].area3d; nv += run.charts[order[starts[g]+q]].nv; }
                sum += a; square += a*a; most = fmax(most, a); if (nv > big) big = nv;
            }
            fprintf(stderr, "[layer assembly] round %d: groups before the solves: %zu, area-weighted size %.0f vox^2, largest %.0f, most vertices %zu\n",
                    round, n, sum > 0 ? square/sum : 0, most, big);
        }
        for (size_t g = 0; g < n; g++) {
            if (counts[g] == 1) { in_play[order[starts[g]]] = 0; if (!round) rep.singles++; continue; }
            AlaJob *j = jobs+live++; memset(j, 0, sizeof *j); j->first = starts[g]; j->count = counts[g];
        }
        if (!round) rep.groups = n;
        if (!live) {   /* only single charts are left: the rounds are over here too (2026-12-26, REJOIN) */
            int more = ala_rejoin_over(scratch, &rejoin_case, &rejoin, &join_trace, extra, round); if (more < 0) goto done;
            if (!more) break;
            rounds_end = round+1+ASM_LAYER_REJOIN_ROUNDS; continue;
        }
        rep.rounds++;
        qsort(jobs, live, sizeof *jobs, ala_job_order);   /* largest first */
        AlaShared sh = {&run, order, join, drop_rel, detach, &touch};
        memset(drop_rel, 0, nr ? nr : 1); memset(detach, 0, nc ? nc : 1);
        int total = (int)live, i = 0;
        AsmProgress gp;
        arc_begin(round?"regroup":"initial",(size_t)total);
        AsmProgress_begin(&gp, "layer assembly: group solves (largest first)", (size_t)total);
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
        {
            int previous=VesPool_cores();
            VesPool_configure(workers);
#pragma omp parallel num_threads(workers)
            {
                VesPool_job_enter();
#pragma omp barrier
#pragma omp for schedule(dynamic,1) nowait
                for (i = 0; i < total; i++) { ala_gate_job(&sh, jobs, total, i); AsmProgress_step(&gp, 1); }
                VesPool_job_leave();
            }
            VesPool_configure(previous);
        }
#else
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
        for (i = 0; i < total; i++) { ala_gate_job(&sh, jobs, total, i); AsmProgress_step(&gp, 1); }
#endif
        AsmProgress_end(&gp);
        if(arc_batch.fault || arc_batch.done!=arc_batch.total)goto done;
        size_t ok = 0, failed = 0, split_now = 0;
        uint8_t *as_plan = ARENA_CALLOC(scratch, live, 1); AlaAsideTry *as_try = ARENA_CALLOC(scratch, live, sizeof *as_try);   /* (SET_ASIDE) */
        AlaAsideCount as_was = aside_st.glue; AlaCarryCount carry_n = {0};
        Arena_Mark ix_mark = Arena_save(scratch); uint8_t *join_left = NULL;   /* (CARRY_ON) join[] without the seams the solves left open */
        AlaPairIndex rel_ix, lay_ix; ala_pair_index_init(scratch, &rel_ix, nr); ala_pair_index_init(scratch, &lay_ix, run.n_layers);
        for (size_t i2 = 0; i2 < nr; i2++) ala_pair_index_put(&rel_ix, run.rels[i2].a, run.rels[i2].b, i2);
        for (size_t i2 = 0; i2 < run.n_layers; i2++) ala_pair_index_put(&lay_ix, run.layers[i2].a, run.layers[i2].b, i2);
        for (size_t k = 0; k < live; k++) {
            AlaJob *j = jobs+k; uint8_t *as_copy = NULL; int as_kept = 0;
            size_t open_before = ala_carry_on ? ala_carry_before(order, j, carry_last) : 0;
            int carry = ala_carry_plan(j, turn, open_before), late = !ala_carry_on ? 0 : turn+1 == ASM_LAYER_ROUNDS ? 2 : carry == 2;   /* (CARRY_ON) */
            if (carry == 1) {
                size_t stay = ala_carry_keep(&run, &touch, join, order, j, open_before, carry_last, drop_rel);
                carry_n.waited++; carry_n.pairs += j->split_pairs; carry_n.seams_kept += stay; carry_n.unfinished += stay > 0;
            }
            if (carry == 2 && !join_left) { join_left = ARENA_ALLOC(scratch, (nr ? nr : 1)*sizeof *join_left); for (size_t i2 = 0; i2 < nr; i2++) join_left[i2] = join[i2] && !drop_rel[i2]; }
            if (carry != 1 && aside_st.limit > 0 && !j->ok && j->n_contact) {   /* (SET_ASIDE) 1 = kept without the charts now in aside[] */
                as_copy = ARENA_CALLOC(scratch, j->n_contact, 1);
                as_plan[k] = (uint8_t)ala_aside_plan(scratch, &run, &touch, carry == 2 ? join_left : join, order, j, round, k, &aside_st, late, aside, as_copy, as_try+k, gaps_csv, &gio);
                as_kept = as_plan[k] == 1;
            }
            if (carry == 2 && !as_kept && !j->split_pairs && !j->unseated) as_kept = 1;   /* only open seams: they are cut below, the layout stands */
            if (carry == 2 && as_kept) { carry_n.late++; carry_n.late_seams += j->failing_seams; }
            for (size_t q = 0; q < j->n_contact; q++) {
                int64_t key = j->contact[q]; size_t a = (size_t)(key >> 32), b = (size_t)(key & 0xffffffff), rel = SIZE_MAX, stack = 0; double d = 0;
                rel = ala_pair_index_get(&rel_ix, a, b);
                {
                    size_t l2 = ala_pair_index_get(&lay_ix, a, b);
                    if (l2 != SIZE_MAX) { stack = (size_t)run.layers[l2].count; d = run.layers[l2].d_median; }
                }
                gio &= fprintf(contacts_csv, "%d,%zu,%zu,%zu,%zu,%.9g,%d,%d,%d,%.17g,%.17g,%lld,%d,%u,%zu,%.3f\n", round, k, a, b, j->contact_count[q],
                    j->contact_area[q], j->contact_split[q], run.charts[a].cube, run.charts[b].cube, run.charts[a].area3d, run.charts[b].area3d,
                    rel == SIZE_MAX ? -1LL : (long long)rel, rel == SIZE_MAX ? 0 : (int)join[rel], rel == SIZE_MAX ? 0u : run.rels[rel].flags, stack, d) >= 0;
                if (as_plan[k] == 2 && as_copy[q]) continue;   /* (SET_ASIDE) judged again when the parts are solved */
                if (carry == 1 && j->contact_split[q]) continue;   /* (CARRY_ON) judged once the group is solved again */
                if (j->contact_split[q]) {   /* a new cannot-link for the regrouping */
                    if (n_extra == cap_extra) {
                        size_t cap = cap_extra ? 2*cap_extra : 64; int64_t *grown = realloc(extra, cap*sizeof *grown);
                        if (!grown) goto done; extra = grown; cap_extra = cap;
                    }
                    extra[n_extra++] = key; split_now++;
                } else if (j->ok || (as_kept && !aside[a] && !aside[b])) {
                    needs_polish[a] = needs_polish[b] = 1;
                    if (n_ov == cap_ov) {
                        size_t cap = cap_ov ? 2*cap_ov : 64; int64_t *gk = realloc(ov_key, cap*sizeof *gk); if (gk) ov_key = gk;
                        double *ga = realloc(ov_area, cap*sizeof *ga); if (ga) ov_area = ga;
                        if (!gk || !ga) goto done;
                        cap_ov = cap;
                    }
                    ov_key[n_ov] = key; ov_area[n_ov++] = j->contact_area[q];
                }
            }
            for (size_t q = 0; q < j->n_bad; q++) {
                const double *row = j->bad+5*q; size_t c = (size_t)row[0];
                gio &= fprintf(bad_csv, "%d,%zu,%zu,%d,%.17g,%.9g,%.9g,%.6f,%.6f\n", round, k, c, run.charts[c].cube, run.charts[c].area3d,
                    row[1], row[2], row[3], row[4]) >= 0;
                if (j->ok || (as_kept && !aside[c])) { metric_bad[c] = needs_polish[c] = 1; fix_w10[c] = row[3]; fix_w25[c] = row[4]; }
            }
            gio &= fprintf(groups_csv, "%d,%zu,%zu,%.17g,%zu,%zu,%d,%d,%d,%zu,%zu,%zu,%zu,%zu,%.9g,%zu,%.9g,%zu,%.9g,%d,%d,%.17g,%.17g,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%d,%d,%d,%d,%.6g,%d\n",
                round, k, j->count, j->area, j->rows, j->seams, as_kept ? 2 : j->ok, j->solved, j->failed_solve, j->failing_seams, j->unseated, j->bad_charts,
                j->contact_pairs, j->split_pairs, j->split_area, j->deferred_pairs, j->deferred_area, j->self_pairs, j->self_area,
                j->slim.iterations, j->slim.converged, j->slim.energy_before, j->slim.energy_after, j->slim.unknowns, j->slim.nonzeros,
                j->slim.seconds, j->seconds, j->slim.setup_s, j->slim.assemble_s, j->slim.first_factor_s, j->slim.factor_s, j->slim.solve_s,
                j->slim.search_s, j->slim.iterations ? j->slim.alpha_sum/j->slim.iterations : 0,
                j->slim.extended, j->slim.cap_stopped, j->slim.converged_unqualified, j->slim.certificate_blocks, j->slim.max_move_last, j->slim.settled) >= 0;
            if ((j->ok || as_kept) && (j->n_contact || j->n_bad)) {
                /* the follow-up's eviction, straight from this measurement: a small chart still on top of a
                 * neighbour, or with under 99% of its area in the 25% band, leaves the glued group where the
                 * group stays one piece without it.  Removing a chart leaves the rest's layout valid: no re-solve. */
                for (size_t q = 0; q < j->count; q++) member[order[j->first+q]] = !aside[order[j->first+q]];
                const char *evict_env = getenv("VESUVIUS_LAYER_EVICT_TRIM");   /* experiment-only: "0" evicts as before */
                int overlap_to_trim = ASM_LAYER_EVICT_OVERLAP_TRIM && ASM_LAYER_FIX_OVERLAP_TRIM && !(evict_env && evict_env[0] == '0');
                for (size_t q = 0; q < j->n_contact + j->n_bad; q++) {
                    size_t c;
                    if (q < j->n_contact) {
                        if (j->contact_split[q]) continue;
                        /* (2026-10-29) an overlap stays for the qualification's face-level trim (ala_trim_overlap):
                         * evicting the small chart dropped all of it (5,804 charts on the full PHerc0306B 32^3) */
                        if (overlap_to_trim) continue;
                        size_t a = (size_t)(j->contact[q] >> 32), b = (size_t)(j->contact[q] & 0xffffffff);
                        c = run.charts[a].area3d <= run.charts[b].area3d ? a : b;
                    } else {
                        const double *row = j->bad+5*(q-j->n_contact); if (!(row[4] < .99)) continue;
                        c = (size_t)row[0];
                    }
                    if (evict[c] || aside[c] || run.charts[c].area3d > ASM_LAYER_EVICT_AREA) continue;
                    if (ala_evictable(scratch, &run, join, member, order+j->first, j->count, c, &touch)) { evict[c] = 1; member[c] = 0; }
                }
                for (size_t q = 0; q < j->count; q++) member[order[j->first+q]] = 0;
            }
            free(j->contact); free(j->contact_area); free(j->contact_split); free(j->contact_count); free(j->bad); free(j->fit_seams); j->fit_seams = NULL; free(j->end_seams); j->end_seams = NULL;
            j->contact = NULL; j->contact_area = NULL; j->contact_split = NULL; j->contact_count = NULL; j->bad = NULL;
            rep.solves += j->solved; rep.failed_solves += j->failed_solve; rep.unmeasured_pairs += j->unmeasured;
            if (j->seconds > rep.largest_group_seconds) rep.largest_group_seconds = j->seconds;
            if (j->ok || as_kept) {   /* (a kept group's small overlaps are counted with those of its charts set aside) */
                ok++; rep.deferred_pairs += j->deferred_pairs; rep.deferred_area += j->deferred_area;
                rep.self_pairs += j->self_pairs; rep.self_area += j->self_area;
                for (size_t q = 0; q < j->count; q++) in_play[order[j->first+q]] = aside[order[j->first+q]];
            } else {
                failed++;
                /* a numerical failure leaves no layout to regroup from: its charts stand alone */
                if (j->failed_solve) for (size_t q = 0; q < j->count; q++) detach[order[j->first+q]] = 1;
            }
        }
        Arena_restore(scratch, ix_mark);
        rep.split_links += split_now;
        size_t as_now = aside_st.glue.charts-as_was.charts;
        if (carry_n.waited || carry_n.late)
            fprintf(stderr, "[layer assembly] round %d: %zu groups with open seams are solved again before their %zu overlapping pairs are judged (%zu of them had run out of steps and keep "
                    "%zu open seams); %zu keep their layout with %zu open seams cut\n", round, carry_n.waited, carry_n.pairs, carry_n.unfinished, carry_n.seams_kept, carry_n.late, carry_n.late_seams);
        carry_all.waited += carry_n.waited; carry_all.pairs += carry_n.pairs; carry_all.unfinished += carry_n.unfinished; carry_all.seams_kept += carry_n.seams_kept;
        carry_all.late += carry_n.late; carry_all.late_seams += carry_n.late_seams;
        if (aside_st.glue.groups != as_was.groups) {   /* (SET_ASIDE) the charts set aside leave their groups, which keep their layout */
            Arena_Mark as_mark = Arena_save(scratch); size_t *cut_of = ARENA_CALLOC(scratch, nc ? nc : 1, sizeof *cut_of);
            size_t as_cut = as_now ? ala_aside_apply(&run, &touch, leaf_uv, aside, join, in_play, cut_of) : 0;
            for (size_t k = 0; k < live; k++) if (as_plan[k] == 1) for (size_t q = 0; q < jobs[k].count; q++) {
                size_t c = order[jobs[k].first+q]; if (!aside[c]) continue;
                if (ala_aside_record(&aside_st, (AlaAsideRow){round, k, c, jobs[k].count, cut_of[c], as_try[k]})) goto done;
            }
            rep.dropped_rels += as_cut; aside_st.glue.joins_cut += as_cut; memset(aside, 0, nc ? nc : 1);
            const AlaAsideCount *an = &aside_st.glue;
            fprintf(stderr, "[layer assembly] round %d: %zu groups failed on overlaps only (%zu pairs the same papyrus, %zu pairs apart in the scroll): %zu keep "
                    "their layout with %zu charts set aside (%.0f vox^2, %zu joins cut, %zu fell into parts), %zu beyond the share, %zu cut between pairs apart\n",
                    round, an->groups-as_was.groups, an->copies-as_was.copies, an->apart-as_was.apart, an->kept-as_was.kept, as_now, an->area-as_was.area,
                    as_cut, an->split_groups-as_was.split_groups, an->over-as_was.over, an->apart_groups-as_was.apart_groups);
            Arena_restore(scratch, as_mark);
        }
        for (size_t c = 0; c < nc; c++) if (evict[c]) {
            for (size_t tj = touch.first[c]; tj < touch.first[c+1]; tj++) { size_t i2 = touch.list[tj]; if (join[i2] && (run.rels[i2].a == (int32_t)c || run.rels[i2].b == (int32_t)c)) { join[i2] = 0; rep.dropped_rels++; } }
            memcpy(run.charts[c].placed_uv, leaf_uv[c], 2*run.charts[c].nv*sizeof(double));
            evict[c] = 0; needs_polish[c] = metric_bad[c] = 0; rep.evicted++;
        }
        /* failing groups: their unclosable seams leave the joins, unseated charts leave the group */
        for (size_t i2 = 0; i2 < nr; i2++) if (drop_rel[i2] && join[i2]) { join[i2] = 0; rep.dropped_rels++; }
        for (size_t c = 0; c < nc; c++) if (detach[c] && in_play[c]) {
            for (size_t tj = touch.first[c]; tj < touch.first[c+1]; tj++) { size_t i2 = touch.list[tj]; if (join[i2] && (run.rels[i2].a == (int32_t)c || run.rels[i2].b == (int32_t)c)) { join[i2] = 0; rep.dropped_rels++; } }
            memcpy(run.charts[c].placed_uv, leaf_uv[c], 2*run.charts[c].nv*sizeof(double)); in_play[c] = 0; rep.detached++;
        }
        if (ala_join_trace(&join_trace, join, "round", round)) goto done;   /* (2026-12-24) */
        fprintf(stderr, "[layer assembly] round %d: %zu groups solved jointly, %zu glued, %zu regrouped (%zu new cannot-links, %zu relations dropped, "
                "%zu charts detached, %zu small charts evicted so far) %.1f s\n",
                round, live, ok, failed, split_now, rep.dropped_rels, rep.detached, rep.evicted, ves_clock_sec()-solving);
        if (rep.unmeasured_pairs)
            fprintf(stderr, "[layer assembly] round %d: %zu triangle pairs so far whose material test could not finish (their groups' contacts a "
                    "lower bound, never a failed solve)\n", round, rep.unmeasured_pairs);
        int over = !failed && !as_now;   /* (2026-12-26, REJOIN) */
        if (!over && round+1 == rounds_end) {   /* out of rounds: what is still contested stands alone */
            for (size_t c = 0; c < nc; c++) if (in_play[c]) {
                for (size_t tj = touch.first[c]; tj < touch.first[c+1]; tj++) { size_t i2 = touch.list[tj]; if (join[i2] && (run.rels[i2].a == (int32_t)c || run.rels[i2].b == (int32_t)c)) { join[i2] = 0; rep.dropped_rels++; } }
                memcpy(run.charts[c].placed_uv, leaf_uv[c], 2*run.charts[c].nv*sizeof(double)); in_play[c] = 0; rep.detached++;
            }
            over = 1;
        }
        if (over) {
            int more = ala_rejoin_over(scratch, &rejoin_case, &rejoin, &join_trace, extra, round); if (more < 0) goto done;
            if (!more) break;
            rounds_end = round+1+ASM_LAYER_REJOIN_ROUNDS; continue;
        }
        /* regroup the contested charts along their own surviving joins, with every cannot-link so far */
        for (size_t i2 = 0; i2 < nr; i2++) allowed[i2] = join[i2];
        {   /* each cannot-link first takes the cheapest joins between its charts (ala_cut_cannot_links) */
            const char *cut_env = getenv("VESUVIUS_LAYER_MINCUT");   /* experiment-only: "0" leaves it to the greedy regrouping */
            if (ASM_LAYER_MINCUT && !(cut_env && cut_env[0] == '0')) {
                size_t pairs = 0, cut = 0; double price = 0;
                const char *joint_env = getenv("VESUVIUS_LAYER_MINCUT_JOINT");   /* experiment-only: "0" pairwise, "1" joint */
                int joint = joint_env && (joint_env[0] == '0' || joint_env[0] == '1') ? joint_env[0] == '1' : ASM_LAYER_MINCUT_JOINT;
                ala_cut_cannot_links(scratch, &run, &touch, in_play, allowed, extra, n_extra, joint, &pairs, &cut, &price);
                for (size_t i2 = 0; i2 < nr; i2++) if (join[i2] && !allowed[i2]) { join[i2] = 0; rep.dropped_rels++; }
                rep.mincut_pairs += pairs; rep.mincut_rels += cut; rep.mincut_capacity += price;
                fprintf(stderr, "[layer assembly] round %d: %zu cannot-links still joined were separated by minimum cuts: %zu joins cut "
                        "(price %.1f witness units)\n", round, pairs, cut, price);
            }
        }
        AlaGroupStats rg;
        for (int pass = 0; ; pass++) {   /* (EJECT) as the first grouping: again without the charts it ejected */
            Arena_Mark group_mark = Arena_save(scratch);
            ala_group(scratch, &run, in_play, allowed, extra, n_extra, join, mirror, root_of, &rg, NULL, wp, eject, eject_mode, workers);
            ej_charts += rg.ejected_new; ej_unions += rg.eject_unions; ej_refused += rg.eject_refused; ej_area += rg.ejected_area;
            ej_charts += rg.hier_ejected; ej_unions += rg.hier_unions; ej_area += rg.hier_area; ej_refused += rg.hier_refused+rg.hier_rollbacks;
            if (!eject_on || !rg.ejected_new || pass+1 >= ASM_LAYER_EJECT_PASSES) break;
            Arena_restore(scratch, group_mark);
        }
    }
    rejoin_case.extra = extra; if (ala_rejoin_settle(&rejoin_case, &rejoin)) goto done;   /* (REJOIN) a pass whose rounds ended early */
    if (ala_rejoin_least > 0 && !rejoin.pass) fprintf(stderr, "[layer rejoin] the rounds ended without the step\n");
    if (rejoin.csv) { int closed = fclose(rejoin.csv); rejoin.csv = NULL; if (closed || !rejoin.io) { fprintf(stderr, "[layer rejoin] layer_rejoin.csv could not be written\n"); goto done; } }
    rep.solve_seconds = ves_clock_sec()-solving;
    /* the follow-up pass (the user, 2026-10-20: "fix the distortion afterwards ... if there are things like
     * overlaps that SLIM will also evict in a follow-up pass, we can also just plan on having that follow-up
     * pass"): every glued group holding a chart outside the metric certificate or in contact is solved again
     * from its own layout to convergence; a small chart still on top of a neighbour or still out of band
     * leaves the group where the group stays whole without it, and that group is solved again */
    double polishing = ves_clock_sec();
    uint8_t *changed = ARENA_CALLOC(arena, nc ? nc : 1, 1);   /* charts whose group lost an evicted chart */
    /* (2026-11-16, lqa9) FOLLOW_MEASURE: the follow-up's measurement of each group it solves replaces the glue rounds' in
     * the lists the qualification starts from (ASM_LAYER_FOLLOW_MEASURE) */
    uint8_t *remeasured = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    rep.follow_measure_on = ala_switch(getenv("VESUVIUS_LAYER_FOLLOW_MEASURE"), ASM_LAYER_FOLLOW_MEASURE);
    int polish_rounds = ala_polish_rounds(getenv("VESUVIUS_LAYER_POLISH_ROUNDS"));
    fprintf(stderr, "[layer assembly] follow-up pass: %d rounds at most (VESUVIUS_LAYER_POLISH_ROUNDS); its measurement %s\n", polish_rounds,
            rep.follow_measure_on ? "replaces the glue rounds' for the qualification (VESUVIUS_LAYER_FOLLOW_MEASURE)" : "not passed on");
    for (int round = 0; round < polish_rounds; round++) {
        for (size_t c = 0; c < nc; c++) in_play[c] = leaf[c];
        size_t n = ala_components(scratch, &run, join, in_play, order, starts, counts), live = 0;
        for (size_t g = 0; g < n; g++) {
            if (counts[g] < 2) continue;
            int needs = 0;
            for (size_t q = 0; q < counts[g]; q++) needs |= round ? changed[order[starts[g]+q]] : needs_polish[order[starts[g]+q]];
            if (!needs) continue;
            AlaJob *j = jobs+live++; memset(j, 0, sizeof *j); j->first = starts[g]; j->count = counts[g]; j->polish = 1;
        }
        memset(changed, 0, nc ? nc : 1);
        if (!live) break;
        qsort(jobs, live, sizeof *jobs, ala_job_order);
        AlaShared sh = {&run, order, join, drop_rel, detach, &touch};
        memset(drop_rel, 0, nr ? nr : 1); memset(detach, 0, nc ? nc : 1);
        int total = (int)live, i = 0;
        AsmProgress gp;
        arc_begin("polish",(size_t)total);
        AsmProgress_begin(&gp, "layer assembly: group solves (largest first)", (size_t)total);
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
        {
            int previous=VesPool_cores();
            VesPool_configure(workers);
#pragma omp parallel num_threads(workers)
            {
                VesPool_job_enter();
#pragma omp barrier
#pragma omp for schedule(dynamic,1) nowait
                for (i = 0; i < total; i++) { ala_gate_job(&sh, jobs, total, i); AsmProgress_step(&gp, 1); }
                VesPool_job_leave();
            }
            VesPool_configure(previous);
        }
#else
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
        for (i = 0; i < total; i++) { ala_gate_job(&sh, jobs, total, i); AsmProgress_step(&gp, 1); }
#endif
        AsmProgress_end(&gp);
        if(arc_batch.fault || arc_batch.done!=arc_batch.total)goto done;
        size_t evicted_now = 0, dropped_now = 0, listed_now = 0, shares_now = 0;
        if (rep.follow_measure_on) {   /* (lqa9) the listed pairs of every group solved to a standing layout leave; its own are listed below */
            memset(remeasured, 0, nc ? nc : 1);
            for (size_t k = 0; k < live; k++) if (jobs[k].ok) for (size_t q = 0; q < jobs[k].count; q++) remeasured[order[jobs[k].first+q]] = 1;
            dropped_now = ala_ov_drop(ov_key, ov_area, &n_ov, remeasured, nc);
        }
        for (size_t k = 0; k < live; k++) {
            AlaJob *j = jobs+k;
            int measure = rep.follow_measure_on && j->ok;   /* (lqa9) */
            for (size_t q = 0; q < j->count; q++) { size_t c = order[j->first+q]; needs_polish[c] = 0; metric_bad[c] = 0; }
            for (size_t q = 0; q < j->n_contact; q++) {
                size_t a = (size_t)(j->contact[q] >> 32), b = (size_t)(j->contact[q] & 0xffffffff);
                needs_polish[a] = needs_polish[b] = 1;
                gio &= fprintf(contacts_csv, "%d,%zu,%zu,%zu,%zu,%.9g,%d,%d,%d,%.17g,%.17g,-1,0,0,0,0\n", 100+round, k, a, b, j->contact_count[q],
                    j->contact_area[q], 0, run.charts[a].cube, run.charts[b].cube, run.charts[a].area3d, run.charts[b].area3d) >= 0;
                if (measure) {
                    if (n_ov == cap_ov) {
                        size_t cap = cap_ov ? 2*cap_ov : 64; int64_t *gk = realloc(ov_key, cap*sizeof *gk); if (gk) ov_key = gk;
                        double *ga = realloc(ov_area, cap*sizeof *ga); if (ga) ov_area = ga;
                        if (!gk || !ga) goto done;
                        cap_ov = cap;
                    }
                    ov_key[n_ov] = j->contact[q]; ov_area[n_ov++] = j->contact_area[q]; listed_now++;
                }
            }
            for (size_t q = 0; q < j->n_bad; q++) {
                const double *row = j->bad+5*q; size_t c = (size_t)row[0]; metric_bad[c] = needs_polish[c] = 1;
                if (measure) { fix_w10[c] = row[3]; fix_w25[c] = row[4]; shares_now++; }   /* (lqa9) the shares the qualification sorts by */
                gio &= fprintf(bad_csv, "%d,%zu,%zu,%d,%.17g,%.9g,%.9g,%.6f,%.6f\n", 100+round, k, c, run.charts[c].cube, run.charts[c].area3d,
                    row[1], row[2], row[3], row[4]) >= 0;
            }
            gio &= fprintf(groups_csv, "%d,%zu,%zu,%.17g,%zu,%zu,%d,%d,%d,%zu,%zu,%zu,%zu,%zu,%.9g,%zu,%.9g,%zu,%.9g,%d,%d,%.17g,%.17g,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%d,%d,%d,%d,%.6g,%d\n",
                100+round, k, j->count, j->area, j->rows, j->seams, j->ok, j->solved, j->failed_solve, j->failing_seams, j->evicted, j->bad_charts,
                j->contact_pairs, j->split_pairs, j->split_area, j->deferred_pairs, j->deferred_area, j->self_pairs, j->self_area,
                j->slim.iterations, j->slim.converged, j->slim.energy_before, j->slim.energy_after, j->slim.unknowns, j->slim.nonzeros,
                j->slim.seconds, j->seconds, j->slim.setup_s, j->slim.assemble_s, j->slim.first_factor_s, j->slim.factor_s, j->slim.solve_s,
                j->slim.search_s, j->slim.iterations ? j->slim.alpha_sum/j->slim.iterations : 0,
                j->slim.extended, j->slim.cap_stopped, j->slim.converged_unqualified, j->slim.certificate_blocks, j->slim.max_move_last, j->slim.settled) >= 0;
            free(j->contact); free(j->contact_area); free(j->contact_split); free(j->contact_count); free(j->bad); free(j->fit_seams); j->fit_seams = NULL; free(j->end_seams); j->end_seams = NULL;
            j->contact = NULL; j->contact_area = NULL; j->contact_split = NULL; j->contact_count = NULL; j->bad = NULL;
            rep.polished++; rep.polish_reverted += (size_t)j->reverted; evicted_now += j->evicted;
        }
        for (size_t c = 0; c < nc; c++) if (detach[c]) {
            for (size_t tj = touch.first[c]; tj < touch.first[c+1]; tj++) {
                size_t i2 = touch.list[tj];
                if (!(join[i2] && (run.rels[i2].a == (int32_t)c || run.rels[i2].b == (int32_t)c))) continue;
                join[i2] = 0; rep.dropped_rels++;
                changed[run.rels[i2].a == (int32_t)c ? run.rels[i2].b : run.rels[i2].a] = 1;   /* its group is solved again */
            }
            memcpy(run.charts[c].placed_uv, leaf_uv[c], 2*run.charts[c].nv*sizeof(double)); needs_polish[c] = metric_bad[c] = 0; rep.evicted++;
        }
        if (ala_join_trace(&join_trace, join, "follow_up", round)) goto done;   /* (2026-12-24) */
        fprintf(stderr, "[layer assembly] follow-up pass %d: %zu glued groups solved to convergence, %zu small charts evicted (%zu reverted to the glued layout) %.1f s\n",
                round, live, evicted_now, rep.polish_reverted, ves_clock_sec()-polishing);
        if (rep.follow_measure_on) {
            rep.follow_dropped += dropped_now; rep.follow_listed += listed_now; rep.follow_shares += shares_now;
            fprintf(stderr, "[layer assembly] follow-up pass %d (lqa9): its measurement replaced %zu listed overlapping pairs with %zu "
                    "(%zu listed for the qualification now) and set %zu charts' metric shares\n", round, dropped_now, listed_now, n_ov, shares_now);
        }
        if (!evicted_now) break;
    }
    rep.polish_seconds = ves_clock_sec()-polishing;
    /* the qualification pass (cheap cuts at chart granularity; the user, 2026-10-20: "Cheapcuts maybe appropriate as we
     * are a somewhat more restricted problem and we have some knowledge about the domains"): a glued piece must end with
     * no two of its charts on top of each other and every chart inside the metric certificate.  The cut unit is the
     * chart -- a piece is per-cube charts glued along seams -- and the overlaps sit at crumpled charts whose own geometry
     * does not fit their neighbours (PHerc0358 4x5x5: every overlapping face pair 5-150 vox apart in 3-D, none duplicate
     * material, 94% of the area at an uncertified chart).  Only GROSS failures are cut (ala_fix_gross_*; the per-face
     * certificate had cut out 88 charts that "genuinely ... look fine"): the crumpled chart of every gross overlap pair
     * (else the smaller one) and every grossly distorted chart.  With ASM_LAYER_FIX_SOLVE the failing pieces are then
     * solved warm to convergence and measured again for further rounds.  A cut-out chart stands alone (the lone pass
     * below); a piece it bridged falls apart into its parts, each still glued; its seams become recorded tears. */
    double fixing = ves_clock_sec();
    {
        uint8_t *cut = ARENA_CALLOC(arena, nc ? nc : 1, 1), *touched = ARENA_CALLOC(arena, nc ? nc : 1, 1);
        uint8_t *solved = ARENA_CALLOC(arena, nc ? nc : 1, 1);
        uint8_t *was_gross = ARENA_CALLOC(arena, nc ? nc : 1, 1);   /* (2026-11-16, lqa6) measured gross in any round */
        size_t *comp_of = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *comp_of);
        const char *fix_env = getenv("VESUVIUS_LAYER_FIX_SOLVE");   /* experiment-only: "1" = the weighted re-solves */
        /* (2026-11-16) FIX_SLIVERS re-solves the sliver charts too, so it implies the weighted re-solves; FIX_SEPARATE separates
         * the overlaps the trim keeps, and with re-solves a closing round treats the last solves' measurement the same way */
        rep.fix_slivers_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_SLIVERS"), ASM_LAYER_FIX_SLIVERS);
        rep.fix_separate_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_SEPARATE"), ASM_LAYER_FIX_SEPARATE);
        /* (2026-11-16, lqa3) FIX_BAND10: the re-solves also weigh the 10% band in a chart refused for it (ala_fix_chart_weights) */
        rep.fix_band10_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_BAND10"), ASM_LAYER_FIX_BAND10);
        /* (2026-11-16, lqa4) FIX_BARRIER_AUDIT: a refused chart's faces get the audit's 25% barrier, not the inner 10% one */
        rep.fix_barrier_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_BARRIER_AUDIT"), ASM_LAYER_FIX_BARRIER_AUDIT);
        /* (2026-11-16, lqa5) FIX_RELAX: the feasible local step after each qualification solve (ala_fix_relax) */
        rep.fix_relax_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_RELAX"), ASM_LAYER_FIX_RELAX);
        int fix_solve = ASM_LAYER_FIX_SOLVE || (fix_env && fix_env[0] == '1') || rep.fix_slivers_on;
        int fix_rounds_total = ASM_LAYER_FIX_ROUNDS+(rep.fix_separate_on && fix_solve ? 1 : 0);
        /* (2026-11-16, lqa9) FIX_PROGRESS: past FIX_ROUNDS, the solve rounds go on while the measured culprits fall
         * (ala_fix_closing); it needs the closing round, so FIX_SEPARATE and the re-solves */
        rep.fix_progress_on = rep.fix_separate_on && fix_solve && ala_switch(getenv("VESUVIUS_LAYER_FIX_PROGRESS"), ASM_LAYER_FIX_PROGRESS);
        if (rep.fix_progress_on) fix_rounds_total = ASM_LAYER_FIX_ROUNDS_MAX;
        fprintf(stderr, "[layer assembly] qualification: weighted re-solves %s (%d iterations at most, the 10%% band %s, refused charts' "
                "barrier %s), sliver charts %s, kept overlaps %s (%d rounds at most%s)\n", fix_solve ? "on" : "off", ASM_LAYER_FIX_ITERS,
                rep.fix_band10_on ? "weighed in charts refused for it (VESUVIUS_LAYER_FIX_BAND10)" : "not weighed",
                rep.fix_barrier_on ? "the audit's 25% band (VESUVIUS_LAYER_FIX_BARRIER_AUDIT)" : "the inner 10% band",
                rep.fix_slivers_on ? "re-solved (VESUVIUS_LAYER_FIX_SLIVERS)" : "left for the follow-up",
                rep.fix_separate_on ? "separated by minimum cuts (VESUVIUS_LAYER_FIX_SEPARATE)" : "kept", fix_rounds_total,
                rep.fix_progress_on ? "; solve rounds past the first ones while the culprits fall (VESUVIUS_LAYER_FIX_PROGRESS)" : "");
        size_t last_culprits = SIZE_MAX;
        for (int round = 0; round < fix_rounds_total; round++) {
            int closing = rep.fix_separate_on && fix_solve && round == fix_rounds_total-1;   /* trims, separations, cuts; no re-solve */
            for (size_t c = 0; c < nc; c++) in_play[c] = leaf[c];
            size_t n = ala_components(scratch, &run, join, in_play, order, starts, counts), chosen = 0, failing = 0;
            for (size_t c = 0; c < nc; c++) comp_of[c] = SIZE_MAX;
            for (size_t g = 0; g < n; g++) for (size_t q = 0; q < counts[g]; q++) comp_of[order[starts[g]+q]] = g;
            if (fix_clear) {   /* (2026-12-24, FIX_CLEAR) before anything reads the list */
                size_t listed = n_ov, gone = ala_ov_clear(scratch, &run, &touch, fix_clear, ov_key, ov_area, &n_ov, cut, comp_of, workers); fix_cleared += gone;
                fprintf(stderr, "[layer assembly] qualification round %d: %zu of %zu listed overlaps are gone already and leave the list\n", round, gone, listed);
            }
            if (rep.fix_progress_on) {   /* (lqa9) the culprits of the latest measurement decide the closing round */
                size_t culprits = ala_fix_culprits(&run, nc, ov_key, ov_area, n_ov, metric_bad, cut, comp_of, counts);
                closing = ala_fix_closing(round, culprits, last_culprits) || ala_finish_asked("this is the qualification's closing round");   /* (2026-12-25) */
                rep.fix_culprits[round] = culprits; rep.fix_culprit_rounds = (size_t)round+1;
                fprintf(stderr, "[layer assembly] qualification round %d%s (lqa9): %zu culprits inside glued pieces measured (overlapping "
                        "pairs and charts outside the certificate)", round, closing ? " (closing)" : "", culprits);
                if (last_culprits != SIZE_MAX) fprintf(stderr, ", %zu the round before", last_culprits);
                fputc('\n', stderr);
                last_culprits = culprits;
            }
            memset(touched, 0, nc ? nc : 1);
            /* the culprits of the latest measurement, inside glued pieces only */
            const char *trim_env = getenv("VESUVIUS_LAYER_TRIM");   /* experiment-only: "0" cuts whole charts as before */
            int trim_on = ASM_LAYER_FIX_OVERLAP_TRIM && !(trim_env && trim_env[0] == '0');
            const char *shed_env = getenv("VESUVIUS_LAYER_SHED");   /* experiment-only: "0" deletes the trimmed faces (pe9) */
            int shed_on = ASM_LAYER_FIX_TRIM_SHED && !(shed_env && shed_env[0] == '0');
            const char *verify_env = getenv("VESUVIUS_LAYER_TRIM_VERIFY");   /* experiment-only: "0" trusts every trim (pe10) */
            int verify_on = ASM_LAYER_FIX_TRIM_VERIFY && !(verify_env && verify_env[0] == '0');
            const char *keep_env = getenv("VESUVIUS_LAYER_TRIM_SEAM_KEEP");   /* experiment-only: "0" cuts them whole (pe12c) */
            int seam_keep = ASM_LAYER_FIX_TRIM_SEAM_KEEP && !(keep_env && keep_env[0] == '0');
            size_t seam_kept = 0;
            size_t cap_saves = 2*n_ov, n_saves = 0, round_sheds = n_sheds;   /* a pair saves at most its two charts */
            AlaTrimSave *saves = ARENA_ALLOC(scratch, (cap_saves ? cap_saves : 1)*sizeof *saves);
            uint32_t *save_at = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *save_at);
            for (size_t c = 0; c < nc; c++) save_at[c] = UINT32_MAX;
            uint8_t *trimmed = ARENA_CALLOC(scratch, nc ? nc : 1, 1); size_t n_trimmed = 0, trim_faces = 0, trim_refused = 0, kept_pairs = 0;
            double trim_area = 0;
            /* (pe14) per overlap pair: the chart its trim chose, and whether a seam sends it to the partner pass */
            size_t *pick = ARENA_ALLOC(scratch, (n_ov ? n_ov : 1)*sizeof *pick);
            uint8_t *pending = ARENA_CALLOC(scratch, n_ov ? n_ov : 1, 1);
            uint8_t *unresolved = ARENA_CALLOC(scratch, n_ov ? n_ov : 1, 1);   /* (2026-11-16) a pair the trim left overlapping */
            uint8_t *left_why = ARENA_CALLOC(scratch, n_ov ? n_ov : 1, 1);   /* (2026-12-24) and why (ala_aside_pair_csv) */
            for (size_t k = 0; k < n_ov; k++) pick[k] = SIZE_MAX;
            for (size_t k = 0; k < n_ov; k++) {
                size_t a = (size_t)(ov_key[k] >> 32), b = (size_t)(ov_key[k] & 0xffffffff), c;
                if (a >= nc || b >= nc || cut[a] || cut[b] || comp_of[a] == SIZE_MAX || comp_of[a] != comp_of[b] || counts[comp_of[a]] < 2) continue;
                if (!ala_fix_gross_overlap(ov_area[k], run.charts[a].area3d, run.charts[b].area3d)) continue;   /* the follow-up's */
                if (a == b) c = a;
                else {
                    int ua = !certified_leaf[a], ub = !certified_leaf[b];
                    c = ua != ub ? (ua ? a : b) : (run.charts[a].area3d <= run.charts[b].area3d ? a : b);
                }
                /* (2026-10-29) an overlap under ASM_LAYER_FIX_TRIM_MAX_FRACTION of the smaller chart: only the overlapping
                 * faces of c go (ala_trim_overlap); the chart stays glued.  Larger overlaps, self-overlaps and refused
                 * trims cut the whole chart as before. */
                if (trim_on && a != b && ov_area[k] < ala_trim_share*fmin(run.charts[a].area3d, run.charts[b].area3d)) {
                    size_t removed = 0; double removed_area = 0; AlaShed got = {0, 0, 0, NULL};
                    if (verify_on && save_at[c] == UINT32_MAX && n_saves < cap_saves) {   /* the chart before its first trim */
                        const AsmChart *C = run.charts+c; AlaTrimSave *sv = saves+n_saves;
                        sv->chart = c; sv->nf = C->nf; sv->area3d = C->area3d;
                        sv->faces = ARENA_ALLOC(scratch, (3*C->nf ? 3*C->nf : 1)*sizeof *sv->faces);
                        memcpy(sv->faces, C->faces, 3*C->nf*sizeof *sv->faces);
                        sv->boundary = C->boundary ? ARENA_ALLOC(scratch, C->nv ? C->nv : 1) : NULL;
                        if (sv->boundary) memcpy(sv->boundary, C->boundary, C->nv);
                        save_at[c] = (uint32_t)n_saves++;
                    }
                    size_t left = 0;
                    int trc = ala_trim_overlap(scratch, &run, &touch, join, c, c == a ? b : a, &removed, &removed_area,
                                               shed_on ? arena : NULL, &got, seam_keep ? &left : NULL);
                    if (trc == 2 && seam_keep) { pick[k] = c; pending[k] = 1; continue; }   /* (pe13/14) no hole: the partner pass */
                    if (!trc) {
                        pick[k] = c;
                        if (left) pending[k] = 1;   /* (pe15) its protected faces still on o: the partner pass */
                        if (removed) { trimmed[c] = 1; trim_faces += removed; trim_area += removed_area; }
                        else { kept_pairs++; if (!left) { unresolved[k] = 1; left_why[k] = 5; } }   /* nothing removed and no partner pass */
                        if (got.nf) {   /* the removed faces, for the chart's contact child */
                            if (n_sheds == cap_sheds) {
                                size_t cap = cap_sheds ? 2*cap_sheds : 256; AlaShed *grown = realloc(sheds, cap*sizeof *grown);
                                if (!grown) goto done; sheds = grown; cap_sheds = cap;
                            }
                            got.order = n_sheds; sheds[n_sheds++] = got;
                        }
                        continue;
                    }
                    trim_refused++;
                }
                if (!cut[c]) { cut[c] = 2; chosen++; }
                touched[a] = touched[b] = 1; failing++;
            }
            for (size_t c = 0; c < nc; c++) n_trimmed += trimmed[c] && !cut[c];
            if (n_trimmed) {   /* the trimmed charts' correspondences: trims and gaps from their faces as they now are */
                size_t retrims = 0;
                for (size_t c = 0; c < nc; c++) if (cut[c]) trimmed[c] = 0;
                if (AsmContinuity_retrim(scratch, &run, trimmed, &retrims)) goto done;
            }
            /* (2026-10-29, pe12) every joined seam of a trimmed chart must stay measurable as the audit measures it
             * (ala_trim_verify); one that does not gets its faces back and its contact child of this round goes.  pe12c then
             * cut it whole (a whole cut drops its joins); pe13/14 (seam_keep) send its overlaps to the partner pass */
            size_t reverted = 0, reverted_faces = 0; double reverted_area = 0;
            uint8_t *revert = ARENA_CALLOC(scratch, nc ? nc : 1, 1);
            if (verify_on && n_trimmed && n_saves) {
                long r = ala_trim_verify(scratch, &run, &touch, join, trimmed, cut, saves, n_saves, sheds, &n_sheds, round_sheds, workers,
                                         revert, &reverted_faces, &reverted_area);
                if (r < 0) goto done;
                reverted = (size_t)r;
                for (size_t c = 0; c < nc; c++) if (revert[c]) {
                    trimmed[c] = 0; n_trimmed--;
                    if (seam_keep) continue;
                    trim_refused++;
                    if (!cut[c]) { cut[c] = 2; chosen++; }
                    touched[c] = 1; failing++;
                }
                trim_faces -= reverted_faces; trim_area -= reverted_area;
                if (seam_keep) for (size_t k = 0; k < n_ov; k++) if (pick[k] != SIZE_MAX && revert[pick[k]]) pending[k] = 1;
            }





            size_t partner_trimmed = 0, partner_reverted = 0, n_partners = 0;
            if (seam_keep && trim_on) {
                uint8_t *trimmed2 = ARENA_CALLOC(scratch, nc ? nc : 1, 1); size_t first2 = n_sheds;
                for (size_t k = 0; k < n_ov; k++) {
                    if (!pending[k]) continue;
                    size_t a = (size_t)(ov_key[k] >> 32), b = (size_t)(ov_key[k] & 0xffffffff), c = pick[k], o = c == a ? b : a;
                    if (o == c || o >= nc || cut[o] || cut[c] || trimmed[o]) {
                        kept_pairs++; seam_kept++; pending[k] = 0;
                        if (o != c && o < nc && !cut[o] && !cut[c]) { unresolved[k] = 1; left_why[k] = 1; }   /* a cut chart resolves its pair */
                        continue;
                    }
                    if (verify_on && save_at[o] == UINT32_MAX && n_saves < cap_saves) {   /* the partner before its first trim */
                        const AsmChart *P = run.charts+o; AlaTrimSave *sv = saves+n_saves;
                        sv->chart = o; sv->nf = P->nf; sv->area3d = P->area3d;
                        sv->faces = ARENA_ALLOC(scratch, (3*P->nf ? 3*P->nf : 1)*sizeof *sv->faces);
                        memcpy(sv->faces, P->faces, 3*P->nf*sizeof *sv->faces);
                        sv->boundary = P->boundary ? ARENA_ALLOC(scratch, P->nv ? P->nv : 1) : NULL;
                        if (sv->boundary) memcpy(sv->boundary, P->boundary, P->nv);
                        save_at[o] = (uint32_t)n_saves++;
                    }
                    if (verify_on && save_at[o] == UINT32_MAX) { kept_pairs++; seam_kept++; pending[k] = 0; unresolved[k] = 1; left_why[k] = 4; continue; }
                    size_t removed = 0; double removed_area = 0; AlaShed got = {0, 0, 0, NULL};
                    int trc = ala_trim_overlap(scratch, &run, &touch, join, o, c, &removed, &removed_area, shed_on ? arena : NULL, &got, NULL);
                    if (trc || !removed) { kept_pairs++; seam_kept++; pending[k] = 0; unresolved[k] = 1; left_why[k] = trc == 1 ? 6 : 2; continue; }
                    trimmed2[o] = 1; partner_trimmed++; trim_faces += removed; trim_area += removed_area;
                    if (got.nf) {
                        if (n_sheds == cap_sheds) {
                            size_t cap = cap_sheds ? 2*cap_sheds : 256; AlaShed *grown = realloc(sheds, cap*sizeof *grown);
                            if (!grown) goto done; sheds = grown; cap_sheds = cap;
                        }
                        got.order = n_sheds; sheds[n_sheds++] = got;
                    }
                }
                for (size_t c = 0; c < nc; c++) n_partners += trimmed2[c];
                if (n_partners) {
                    size_t retrims = 0;
                    if (AsmContinuity_retrim(scratch, &run, trimmed2, &retrims)) goto done;
                    if (verify_on) {
                        uint8_t *revert2 = ARENA_CALLOC(scratch, nc ? nc : 1, 1); size_t faces2 = 0; double area2 = 0;
                        long r = ala_trim_verify(scratch, &run, &touch, join, trimmed2, cut, saves, n_saves, sheds, &n_sheds, first2, workers,
                                                 revert2, &faces2, &area2);
                        if (r < 0) goto done;
                        partner_reverted = (size_t)r; trim_faces -= faces2; trim_area -= area2;
                        for (size_t k = 0; k < n_ov; k++) {
                            if (!pending[k]) continue;
                            size_t a = (size_t)(ov_key[k] >> 32), b = (size_t)(ov_key[k] & 0xffffffff), o = pick[k] == a ? b : a;
                            if (revert2[o]) { partner_trimmed--; kept_pairs++; seam_kept++; unresolved[k] = 1; left_why[k] = 3; }
                        }
                        for (size_t c = 0; c < nc; c++) if (revert2[c]) { trimmed2[c] = 0; n_partners--; }
                    }
                }
                n_trimmed += n_partners;
                for (size_t c = 0; trim_band_on && c < nc; c++) trimmed[c] |= trimmed2[c];   /* (2026-12-25) */
            }
            if (trim_on)
                fprintf(stderr, "[layer assembly] qualification round %d: %zu charts trimmed instead of cut (%zu faces, %.0f vox^2 %s); "
                        "%zu trims rolled back for a joined seam; %zu overlaps removed from the partner instead (%zu partner trims rolled "
                        "back); %zu overlaps left at joined-seam witnesses (%zu of them kept for a seam: neither side could lose them); "
                        "%zu trims refused (cut whole)\n", round, n_trimmed, trim_faces, trim_area,
                        shed_on ? "kept for their contact children" : "removed", reverted, partner_trimmed, partner_reverted, kept_pairs,
                        seam_kept, trim_refused);
            /* (2026-11-16, FIX_SEPARATE) the pairs the trim left overlapping inside a piece are failures of this round */
            if (fix_clear > 1) {   /* (2026-12-24, FIX_CLEAR 2) what the trims left may be within the contact bound: no contact, no cut */
                size_t within = ala_left_clear(scratch, &run, &touch, ov_key, unresolved, n_ov, workers); fix_cleared_left += within;
                fprintf(stderr, "[layer assembly] qualification round %d: %zu overlaps the trims left are within the contact bound\n", round, within);
            }
            size_t unresolved_n = 0;
            if (rep.fix_separate_on) {
                for (size_t k = 0; k < n_ov; k++) {
                    size_t a = (size_t)(ov_key[k] >> 32), b = (size_t)(ov_key[k] & 0xffffffff);
                    if (unresolved[k] && a != b && a < nc && b < nc && !cut[a] && !cut[b]) unresolved_n++;
                    else unresolved[k] = 0;
                }
                failing += unresolved_n;
            }
            if (trim_band_on && n_trimmed) {   /* (2026-12-25, TRIM_BAND) a share of fewer faces may fall short: such a chart counts as a solve would have listed it */
                size_t short_now = ala_trim_band(scratch, &run, &touch, trimmed, cut, workers, metric_bad, fix_w10, fix_w25); trim_band_all += short_now;
                fprintf(stderr, "[layer assembly] qualification round %d: %zu of the trimmed charts are outside the certificate on the faces they have left\n", round, short_now);
            }
            size_t slivers = 0;
            for (size_t c = 0; c < nc; c++) {
                if (!metric_bad[c] || cut[c] || comp_of[c] == SIZE_MAX || counts[comp_of[c]] < 2) continue;
                /* (2026-11-16, lqa6) a chart once measured gross stays on the gross track: a re-solve that only takes it past the
                 * gross line is no qualification (PHerc1545 10^3, lqa5: chart 21195, a certified leaf the glue crushed to sigma
                 * 0.33-2.65, re-solved to 98.4% inside the 25% band, then kept glued as a sliver with 38 faces refused -- cut, it
                 * takes its certified leaf layout back) */
                int gross = ala_fix_gross_metric(fix_w10[c], fix_w25[c]);
                if (gross) was_gross[c] = 1; else if (ASM_LAYER_FIX_GROSS_STAYS && was_gross[c]) gross = 1;
                if (!gross) {   /* a few faces past the band: the follow-up's -- */
                    if (rep.fix_slivers_on && !closing) { touched[c] = 1; failing++; slivers++; }   /* (2026-11-16) or re-solved now */
                    continue;
                }
                touched[c] = 1; failing++;
                if (round >= ASM_LAYER_FIX_METRIC_ROUND || !fix_solve) { cut[c] = 2; chosen++; }   /* the weighted solves first */
            }
            rep.fix_sliver_charts += slivers;
            if (!failing) break;
            rep.fix_rounds++;
            /* every chart of a touched piece is solved again after the cuts */
            for (size_t g = 0; g < n; g++) {
                int any = 0; for (size_t q = 0; q < counts[g] && !any; q++) any = touched[order[starts[g]+q]];
                if (any) for (size_t q = 0; q < counts[g]; q++) touched[order[starts[g]+q]] = 1;
            }
            for (size_t c = 0; c < nc; c++) if (cut[c] == 2) {
                cut[c] = 1; rep.fix_cut++; rep.fix_cut_area += run.charts[c].area3d; metric_bad[c] = 0;
                for (size_t tj = touch.first[c]; tj < touch.first[c+1]; tj++) {
                    size_t i2 = touch.list[tj];
                    if (join[i2] && run.rels[i2].a != run.rels[i2].b &&
                        (run.rels[i2].a == (int32_t)c || run.rels[i2].b == (int32_t)c)) { join[i2] = 0; rep.dropped_rels++; }
                }
                memcpy(run.charts[c].placed_uv, leaf_uv[c], 2*run.charts[c].nv*sizeof(double));
            }
            if (unresolved_n && aside_st.limit > 0 && aside_st.stages != 1) {   /* (SET_ASIDE) copies leave their piece instead */
                AlaAsideCount as_was = aside_st.fix; size_t as_rels = 0;
                long as_done = ala_aside_fix(scratch, &run, &touch, leaf_uv, order, starts, counts, comp_of, ov_key, ov_area, left_why, unresolved, n_ov, round,
                                             &aside_st, aside, join, cut, metric_bad, gaps_csv, &as_rels);
                if (as_done < 0) goto done;
                unresolved_n -= (size_t)as_done; rep.dropped_rels += as_rels; const AlaAsideCount *an = &aside_st.fix;
                fprintf(stderr, "[layer assembly] qualification round %d: %zu pieces with overlaps the trim kept (%zu pairs the same papyrus, %zu apart in the "
                        "scroll): %zu keep all but %.0f vox^2 with %zu charts set aside (%zu joins cut), %zu beyond the share; %zu pairs left for the "
                        "minimum cuts\n", round, an->groups-as_was.groups, an->copies-as_was.copies, an->apart-as_was.apart, an->kept-as_was.kept,
                        an->left-as_was.left, an->charts-as_was.charts, as_rels, an->over-as_was.over, unresolved_n);
            }
            if (unresolved_n) {   /* (2026-11-16, FIX_SEPARATE) after the cuts: the cheapest joins between each kept pair go */
                size_t sep_pairs = 0, sep_rels = 0; double sep_price = 0;
                if (ala_join_trace(&join_trace, join, "chart_out", round)) goto done;   /* (2026-12-24) */
                size_t links = ala_fix_separate(scratch, &run, &touch, in_play, join, ov_key, unresolved, n_ov, cut, &sep_pairs, &sep_rels,
                                                &sep_price);
                if (ala_join_trace(&join_trace, join, "kept_overlap", round)) goto done;
                rep.fix_sep_links += links; rep.fix_sep_pairs += sep_pairs; rep.fix_sep_rels += sep_rels; rep.fix_sep_price += sep_price;
                rep.dropped_rels += sep_rels;
                fprintf(stderr, "[layer assembly] qualification round %d: %zu overlaps the trim kept made cannot-links, %zu pairs "
                        "separated by %zu joins cut (price %.1f)\n", round, links, sep_pairs, sep_rels, sep_price);
            }
            if (!fix_solve || closing) {   /* the rest of each piece keeps its layout: nothing to solve or measure again */
                fprintf(stderr, "[layer assembly] qualification round %d%s: %zu gross failures, %zu charts cut out (%.0f vox^2), no re-solve\n",
                        round, closing ? " (closing)" : "", failing, chosen, rep.fix_cut_area);
                break;
            }
            /* the pieces after the cuts; each with a touched chart is solved and measured */
            n = ala_components(scratch, &run, join, in_play, order, starts, counts);
            size_t live = 0;
            memset(solved, 0, nc ? nc : 1);
            for (size_t g = 0; g < n; g++) {
                if (counts[g] < 2) continue;
                int any = 0; for (size_t q = 0; q < counts[g] && !any; q++) any = touched[order[starts[g]+q]];
                if (!any) continue;
                for (size_t q = 0; q < counts[g]; q++) solved[order[starts[g]+q]] = 1;
                AlaJob *j = jobs+live++; memset(j, 0, sizeof *j); j->first = starts[g]; j->count = counts[g]; j->polish = 1; j->fix = 1;
                j->band10 = rep.fix_band10_on; j->barrier_audit = rep.fix_barrier_on; j->relax = rep.fix_relax_on;
            }
            /* the measurement of the pieces solved now replaces theirs */
            size_t kept_ov = 0;
            for (size_t k = 0; k < n_ov; k++) {
                size_t a = (size_t)(ov_key[k] >> 32), b = (size_t)(ov_key[k] & 0xffffffff);
                if (a >= nc || b >= nc || cut[a] || cut[b] || solved[a] || solved[b]) continue;
                ov_key[kept_ov] = ov_key[k]; ov_area[kept_ov++] = ov_area[k];
            }
            n_ov = kept_ov;
            for (size_t c = 0; c < nc; c++) if (solved[c]) metric_bad[c] = 0;
            qsort(jobs, live, sizeof *jobs, ala_job_order);
            AlaShared sh = {&run, order, join, drop_rel, detach, &touch};
            memset(drop_rel, 0, nr ? nr : 1); memset(detach, 0, nc ? nc : 1);
            int total = (int)live, i = 0;
            AsmProgress gp;
            arc_begin("qualification",(size_t)total);
            AsmProgress_begin(&gp, "layer assembly: fix-round group solves", (size_t)total);
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
            {
                int previous=VesPool_cores();
                VesPool_configure(workers);
#pragma omp parallel num_threads(workers)
                {
                    VesPool_job_enter();
#pragma omp barrier
#pragma omp for schedule(dynamic,1) nowait
                    for (i = 0; i < total; i++) { ala_gate_job(&sh, jobs, total, i); AsmProgress_step(&gp, 1); }
                    VesPool_job_leave();
                }
                VesPool_configure(previous);
            }
#else
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
            for (i = 0; i < total; i++) { ala_gate_job(&sh, jobs, total, i); AsmProgress_step(&gp, 1); }
#endif
            AsmProgress_end(&gp);
            if(arc_batch.fault || arc_batch.done!=arc_batch.total)goto done;
            for (size_t k = 0; k < live; k++) {
                AlaJob *j = jobs+k;
                rep.fix_solved++; rep.fix_reverted += (size_t)j->reverted; rep.fix_released_rows += j->released_rows;
                rep.fix_band10_charts += j->band10_charts; rep.fix_barrier_charts += j->barrier_charts;
                rep.fix_relax_moves += j->relax_moves; rep.fix_relax_bad_before += j->relax_bad_before; rep.fix_relax_bad_after += j->relax_bad_after;
                for (size_t q = 0; q < j->n_contact; q++) {
                    size_t a = (size_t)(j->contact[q] >> 32), b = (size_t)(j->contact[q] & 0xffffffff);
                    gio &= fprintf(contacts_csv, "%d,%zu,%zu,%zu,%zu,%.9g,%d,%d,%d,%.17g,%.17g,-1,0,0,0,0\n", 400+round, k, a, b, j->contact_count[q],
                        j->contact_area[q], (int)j->contact_split[q], run.charts[a].cube, run.charts[b].cube, run.charts[a].area3d, run.charts[b].area3d) >= 0;
                    if (n_ov == cap_ov) {
                        size_t cap = cap_ov ? 2*cap_ov : 64; int64_t *gk = realloc(ov_key, cap*sizeof *gk); if (gk) ov_key = gk;
                        double *ga = realloc(ov_area, cap*sizeof *ga); if (ga) ov_area = ga;
                        if (!gk || !ga) goto done;
                        cap_ov = cap;
                    }
                    ov_key[n_ov] = j->contact[q]; ov_area[n_ov++] = j->contact_area[q];
                }
                for (size_t q = 0; q < j->n_bad; q++) {
                    const double *row = j->bad+5*q; size_t c = (size_t)row[0]; metric_bad[c] = 1; fix_w10[c] = row[3]; fix_w25[c] = row[4];
                    gio &= fprintf(bad_csv, "%d,%zu,%zu,%d,%.17g,%.9g,%.9g,%.6f,%.6f\n", 400+round, k, c, run.charts[c].cube, run.charts[c].area3d,
                        row[1], row[2], row[3], row[4]) >= 0;
                }
                gio &= fprintf(groups_csv, "%d,%zu,%zu,%.17g,%zu,%zu,%d,%d,%d,%zu,%zu,%zu,%zu,%zu,%.9g,%zu,%.9g,%zu,%.9g,%d,%d,%.17g,%.17g,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%d,%d,%d,%d,%.6g,%d\n",
                    400+round, k, j->count, j->area, j->rows, j->seams, j->ok, j->solved, j->failed_solve, j->failing_seams, j->unseated, j->bad_charts,
                    j->contact_pairs, j->split_pairs, j->split_area, j->deferred_pairs, j->deferred_area, j->self_pairs, j->self_area,
                    j->slim.iterations, j->slim.converged, j->slim.energy_before, j->slim.energy_after, j->slim.unknowns, j->slim.nonzeros,
                    j->slim.seconds, j->seconds, j->slim.setup_s, j->slim.assemble_s, j->slim.first_factor_s, j->slim.factor_s, j->slim.solve_s,
                    j->slim.search_s, j->slim.iterations ? j->slim.alpha_sum/j->slim.iterations : 0,
                j->slim.extended, j->slim.cap_stopped, j->slim.converged_unqualified, j->slim.certificate_blocks, j->slim.max_move_last, j->slim.settled) >= 0;
                free(j->contact); free(j->contact_area); free(j->contact_split); free(j->contact_count); free(j->bad); free(j->fit_seams); j->fit_seams = NULL; free(j->end_seams); j->end_seams = NULL;
                j->contact = NULL; j->contact_area = NULL; j->contact_split = NULL; j->contact_count = NULL; j->bad = NULL;
            }
            fprintf(stderr, "[layer assembly] qualification round %d: %zu failing charts and pairs (%zu sliver charts), %zu charts cut out "
                    "(%.0f vox^2 so far), %zu pieces solved again (%zu witness rows released so far), %.1f s\n", round, failing, slivers, chosen,
                    rep.fix_cut_area, live, rep.fix_released_rows, ves_clock_sec()-fixing);
        }
        /* what is left: failures inside glued pieces after the last round */
        for (size_t c = 0; c < nc; c++) in_play[c] = leaf[c];
        size_t n = ala_components(scratch, &run, join, in_play, order, starts, counts);
        for (size_t c = 0; c < nc; c++) comp_of[c] = SIZE_MAX;
        for (size_t g = 0; g < n; g++) for (size_t q = 0; q < counts[g]; q++) comp_of[order[starts[g]+q]] = g;
        for (size_t c = 0; c < nc; c++) if (metric_bad[c] && !cut[c] && comp_of[c] != SIZE_MAX && counts[comp_of[c]] >= 2) rep.fix_left_metric++;
        for (size_t k = 0; k < n_ov; k++) {
            size_t a = (size_t)(ov_key[k] >> 32), b = (size_t)(ov_key[k] & 0xffffffff);
            if (a < nc && b < nc && !cut[a] && !cut[b] && comp_of[a] != SIZE_MAX && comp_of[a] == comp_of[b] && counts[comp_of[a]] >= 2) {
                rep.fix_left_pairs++; rep.fix_left_overlap += ov_area[k];
            }
        }
        /* cut-out charts are alone now: the lone pass solves the uncertified ones */
        for (size_t c = 0; c < nc; c++) if (cut[c]) metric_bad[c] = 0;
    }
    rep.fix_seconds = ves_clock_sec()-fixing;
    if (ala_join_trace(&join_trace, join, "qualification_rest", 0)) goto done;   /* (2026-12-24) */
    fprintf(stderr, "[layer assembly] qualification: %zu rounds, %zu charts cut out (%.0f vox^2), %zu piece solves (%zu reverted to the glued layout); "
            "left inside glued pieces for the follow-up: %zu charts with a face outside the 25%% band, %zu overlapping pairs (%.0f vox^2); %.1f s\n",
            rep.fix_rounds, rep.fix_cut, rep.fix_cut_area, rep.fix_solved, rep.fix_reverted, rep.fix_left_metric, rep.fix_left_pairs,
            rep.fix_left_overlap, rep.fix_seconds);
    if (rep.fix_slivers_on || rep.fix_separate_on)
        fprintf(stderr, "[layer assembly] qualification (2026-11-16 switches): %zu sliver charts re-solved over the rounds (%zu chart solves "
                "weighed on the 10%% band, %zu with the audit's 25%% barrier; the feasible local step: %zu moves, faces outside the 25%% "
                "band %zu -> %zu summed over its solves); %zu kept overlaps made cannot-links, %zu pairs separated by %zu joins cut "
                "(price %.1f)\n", rep.fix_sliver_charts, rep.fix_band10_charts, rep.fix_barrier_charts, rep.fix_relax_moves,
                rep.fix_relax_bad_before, rep.fix_relax_bad_after, rep.fix_sep_links, rep.fix_sep_pairs, rep.fix_sep_rels, rep.fix_sep_price);
    if (rep.fix_progress_on || rep.follow_measure_on) {   /* (lqa9) */
        fprintf(stderr, "[layer assembly] qualification (lqa9): the follow-up's measurement %s (%zu listed pairs replaced by %zu, %zu metric "
                "shares); rounds %s, culprits per round:", rep.follow_measure_on ? "passed on" : "not passed on", rep.follow_dropped,
                rep.follow_listed, rep.follow_shares, rep.fix_progress_on ? "while the culprits fall" : "fixed");
        for (size_t r = 0; r < rep.fix_culprit_rounds && r < ASM_LAYER_FIX_ROUNDS_MAX; r++) fprintf(stderr, " %zu", rep.fix_culprits[r]);
        fputc('\n', stderr);
    }
    /* (2026-11-16, lqa10, vesuvius-c-16) FIX_FREE_PIECES: a glued piece the qualification's rounds left with a chart outside
     * the certificate is solved once more as a whole WITHOUT the source-metric guard and barrier, with ala_free_solve's
     * band weights, its joined seams as rows (released at faces outside the margin band, as in the fix solves).  The new
     * layout stays only when every chart of the piece passes the certificate, every joined seam still passes and no
     * contact appears; otherwise the piece keeps its layout.  Slab a, lqa9 pass 1: 30 charts left in glued pieces; of six
     * measured, five flattened ALONE to sigma 0.99-1.01 with their faces outside the band at the seam: the joint guarded
     * solve held them, not their own geometry.  VESUVIUS_LAYER_FIX_FREE_PIECES=0 turns it off for an A/B. */
    rep.fix_free_pieces_on = rep.fix_slivers_on && ala_switch(getenv("VESUVIUS_LAYER_FIX_FREE_PIECES"), ASM_LAYER_FIX_FREE_PIECES);
    /* (2026-11-16, lqa11) FIX_GLUED_REFINE: a piece the free solve puts back has its charts still outside the certificate
     * refined exactly IN PLACE (asm_refine.h: every vertex keeps its index, so every witness keeps its vertex), those
     * charts' witness trims and gaps rebuilt from the refined faces (AsmContinuity_retrim, as after the overlap trims), and
     * is solved free again, 1..REFINE_LEVELS levels; kept on the same rule.  A level that fails puts every chart, every
     * witness side and every layout of the piece back as it was.  Slab a, lqa10 pass 1: about 125 of the 155 strict faces
     * left were in six glued charts that stay outside the band even alone at their own density -- the lone cones' and
     * holes' problem inside a glued piece.  VESUVIUS_LAYER_FIX_GLUED_REFINE=0 turns it off for an A/B. */
    rep.fix_glued_refine_on = rep.fix_free_pieces_on && ala_switch(getenv("VESUVIUS_LAYER_FIX_GLUED_REFINE"), ASM_LAYER_FIX_GLUED_REFINE);
    /* (2026-11-17, lqa12) FIX_RESEED: before refinement, the failing charts of a piece put back restart from their certified
     * leaf layout, fitted rigidly in the piece (ala_job's re-seed), and the refinement levels start from it too.
     * vesuvius-c-fd measured slab a's six stuck glued charts: from the glued layout never inside (x1..x64); from a fresh
     * injective start all six inside both bands at level 0 -- the glued layout is a trapped start, not too few vertices.
     * VESUVIUS_LAYER_FIX_RESEED=0 turns it off for an A/B. */
    rep.fix_reseed_on = rep.fix_free_pieces_on && ala_switch(getenv("VESUVIUS_LAYER_FIX_RESEED"), ASM_LAYER_FIX_RESEED);




    rep.fix_free_separate_on = rep.fix_free_pieces_on && ala_switch(getenv("VESUVIUS_LAYER_FIX_FREE_SEPARATE"), ASM_LAYER_FIX_FREE_SEPARATE);
    rep.fix_last_cut_on = rep.fix_reseed_on && ala_switch(getenv("VESUVIUS_LAYER_FIX_LAST_CUT"), ASM_LAYER_FIX_LAST_CUT);
    /* (2026-11-17, lqa15) FIX_TARGETED_REFINE: a refinement attempt raises only the charts still outside at the piece's last
     * attempt; the rest keep the level they came inside at.  VESUVIUS_LAYER_FIX_TARGETED_REFINE=0: every candidate goes up
     * (lqa11..14) */
    rep.fix_targeted_refine_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_TARGETED_REFINE"), ASM_LAYER_FIX_TARGETED_REFINE);
    /* (2026-11-17, lqa16) FIX_LAST_CUT_REJOIN (vesuvius-c-fd): a piece the last resort kept after several cuts has each but
     * its worst-fitting cut joined again, the best-fitting first, kept joined when the piece still passes.
     * VESUVIUS_LAYER_FIX_LAST_CUT_REJOIN=0 turns it off for an A/B */
    rep.fix_last_cut_rejoin_on = rep.fix_last_cut_on && ala_switch(getenv("VESUVIUS_LAYER_FIX_LAST_CUT_REJOIN"), ASM_LAYER_FIX_LAST_CUT_REJOIN);
    /* (2026-11-17, lqa17) FIX_LONE_RECHECK: lone certified leaves measured as they now stand (after the overlap trims), those
     * outside solved alone; FIX_CONE_SLIT: a lone chart outside after every attempt is slit at its cone singularity.
     * VESUVIUS_LAYER_FIX_LONE_RECHECK=0 / VESUVIUS_LAYER_FIX_CONE_SLIT=0 turn each off for an A/B */
    rep.fix_lone_recheck_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_LONE_RECHECK"), ASM_LAYER_FIX_LONE_RECHECK);
    /* (2026-11-18, lqa18) FIX_KEEP_REVERTED: a free piece job whose solve opened a joined seam ends on the layout before the
     * solve; that layout is kept when it passes as it stands.  VESUVIUS_LAYER_FIX_KEEP_REVERTED=0: every reverted job is
     * refused (lqa10..17) */
    rep.fix_keep_reverted_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_KEEP_REVERTED"), ASM_LAYER_FIX_KEEP_REVERTED);
    rep.fix_cone_slit_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_CONE_SLIT"), ASM_LAYER_FIX_CONE_SLIT);
    if (rep.fix_free_pieces_on) {
        double free_started = ves_clock_sec();
        for (size_t c = 0; c < nc; c++) in_play[c] = leaf[c];
        size_t n = ala_components(scratch, &run, join, in_play, order, starts, counts), np = 0;
        size_t *pfirst = ARENA_ALLOC(scratch, (n ? n : 1)*sizeof *pfirst), *pcount = ARENA_ALLOC(scratch, (n ? n : 1)*sizeof *pcount);
        for (size_t g = 0; g < n; g++) {
            if (counts[g] < 2) continue;
            int any = 0; for (size_t q = 0; q < counts[g] && !any; q++) any = metric_bad[order[starts[g]+q]];
            if (any) { pfirst[np] = starts[g]; pcount[np++] = counts[g]; }
        }
        rep.free_pieces = np;
        if (np) {
            double **saved = ARENA_ALLOC(scratch, np*sizeof *saved);   /* each piece's layout before this pass, to put back */
            for (size_t p = 0; p < np; p++) {
                size_t total = 0;
                for (size_t q = 0; q < pcount[p]; q++) total += 2*run.charts[order[pfirst[p]+q]].nv;
                saved[p] = ARENA_ALLOC(scratch, (total ? total : 1)*sizeof **saved); total = 0;
                for (size_t q = 0; q < pcount[p]; q++) {
                    const AsmChart *C = run.charts+order[pfirst[p]+q];
                    memcpy(saved[p]+total, C->placed_uv, 2*C->nv*sizeof **saved); total += 2*C->nv;
                }
            }
            uint8_t *done = ARENA_CALLOC(scratch, np, 1), *cand = ARENA_CALLOC(scratch, nc ? nc : 1, 1);
            /* (lqa15) FIX_TARGETED_REFINE: a candidate's refinement level (0 = its own density) and whether it was outside
             * the certificate at its piece's last attempt */
            uint8_t *rlev = ARENA_CALLOC(scratch, nc ? nc : 1, 1), *out_last = ARENA_CALLOC(scratch, nc ? nc : 1, 1);
            uint8_t *have_orig = ARENA_CALLOC(scratch, nc ? nc : 1, 1), *corr_saved = ARENA_CALLOC(scratch, nr ? nr : 1, 1);
            AsmChart *orig = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *orig);
            double **orig_leaf = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *orig_leaf);
            AsmCorr **corr_copy = ARENA_CALLOC(scratch, nr ? nr : 1, sizeof *corr_copy);
            size_t *jp = ARENA_ALLOC(scratch, np*sizeof *jp);
            /* (lqa12) attempts: 0 the unguarded solve as the glue left the piece; 1 its charts outside the certificate re-seeded
             * from their certified leaf (FIX_RESEED); 2.. those charts refined x4, x16, x64 in place, from their certified
             * leaf, re-seeded the same way (FIX_GLUED_REFINE) */
            uint8_t *reseed_mark = ARENA_CALLOC(scratch, nc ? nc : 1, 1), *prun = ARENA_CALLOC(scratch, np, 1);
            AlaShared sh = {&run, order, join, drop_rel, detach, &touch, reseed_mark};
            /* (lqa13) every join this pass cuts, for layer_free_piece_cuts.csv; the joins before a separation */
            uint8_t *join_before = ARENA_ALLOC(scratch, nr ? nr : 1);
            AlaCutRecord *cut_log = NULL; size_t n_cut_log = 0, cap_cut_log = 0;
            int top = 1+(rep.fix_glued_refine_on ? ASM_LAYER_REFINE_LEVELS : 0);
            for (int level = 0; level <= top; level++) {
                int rl = level-1;   /* the refinement level of attempts 2.. */
                if (ala_finish_asked("no further attempt on the pieces outside the certificate")) break;   /* (2026-12-25) */
                memset(reseed_mark, 0, nc ? nc : 1); memset(prun, level == 0, np);   /* later attempts: the pieces they change */
                size_t marked = 0;
                if (level == 1) {   /* (lqa12) re-seed: each candidate's certified leaf, fitted rigidly in the job */
                    if (!rep.fix_reseed_on) continue;
                    for (size_t p = 0; p < np; p++) if (!done[p]) for (size_t q = 0; q < pcount[p]; q++) {
                        size_t c = order[pfirst[p]+q]; if (!cand[c] || !certified_leaf[c] || !leaf_uv[c]) continue;
                        memcpy(run.charts[c].placed_uv, leaf_uv[c], 2*run.charts[c].nv*sizeof(double)); reseed_mark[c] = 1; marked++; prun[p] = 1;
                    }
                    if (!marked) continue;
                } else if (level >= 2) {   /* (lqa11) refine the candidates of the pieces still put back, from their certified leaf */
                    uint8_t *refined_now = ARENA_CALLOC(scratch, nc ? nc : 1, 1); size_t nref = 0;
                    for (size_t p = 0; p < np; p++) {
                        if (done[p]) continue;
                        /* (lqa15) FIX_TARGETED_REFINE: only a chart still outside at the piece's last attempt goes up to this
                         * level; a candidate that came inside keeps the level it came inside at (0: re-seeded at its own
                         * density, as attempt 1).  A piece none of whose charts goes up would repeat its last attempt: skipped. */
                        int up = 0;
                        for (size_t q = 0; q < pcount[p]; q++) {
                            size_t c = order[pfirst[p]+q];
                            if (cand[c] && (!rep.fix_targeted_refine_on || out_last[c]) && rlev[c] < (uint8_t)rl) up = 1;
                        }
                        if (!up) { rep.targeted_skipped++; continue; }
                        for (size_t q = 0; q < pcount[p]; q++) {
                        size_t c = order[pfirst[p]+q]; if (!cand[c]) continue;
                        int target = (!rep.fix_targeted_refine_on || out_last[c]) ? rl : rlev[c];
                        if (target > rlev[c]) rlev[c] = (uint8_t)target;
                        if (target == 0) {   /* came inside at its own density: re-seeded from its leaf as in attempt 1 */
                            if (rep.fix_reseed_on && certified_leaf[c] && leaf_uv[c]) {
                                memcpy(run.charts[c].placed_uv, leaf_uv[c], 2*run.charts[c].nv*sizeof(double)); reseed_mark[c] = 1; marked++;
                            }
                            prun[p] = 1; rep.targeted_kept_level++;
                            continue;
                        }
                        if (target < rl) rep.targeted_kept_level++;
                        if (!have_orig[c]) {
                            orig[c] = run.charts[c]; orig_leaf[c] = leaf_uv[c]; have_orig[c] = 1;
                            for (size_t tj = touch.first[c]; tj < touch.first[c+1]; tj++) {
                                size_t i2 = touch.list[tj]; const AsmRelation *R = run.rels+i2;
                                if (corr_saved[i2] || R->corr_first < 0 || R->corr_count <= 0) continue;
                                corr_copy[i2] = ARENA_ALLOC(scratch, (size_t)R->corr_count*sizeof **corr_copy);
                                memcpy(corr_copy[i2], run.corr+R->corr_first, (size_t)R->corr_count*sizeof **corr_copy); corr_saved[i2] = 1;
                            }
                        }
                        AsmChart from = orig[c], refined;
                        int seeded = rep.fix_reseed_on && certified_leaf[c] && orig_leaf[c];
                        if (seeded) from.placed_uv = orig_leaf[c];   /* (lqa12) refined from the certified leaf, then fitted */
                        if (AsmRefine_chart(arena, &from, target, &refined)) { rep.glued_errors++; continue; }
                        run.charts[c] = refined; leaf_uv[c] = NULL; refined_now[c] = 1; nref++; prun[p] = 1;
                        if (seeded) { reseed_mark[c] = 1; marked++; }
                        }
                    }
                    if (!nref) break;
                    size_t retrims = 0;
                    if (AsmContinuity_retrim(scratch, &run, refined_now, &retrims)) goto done;
                }
                size_t live = 0;
                for (size_t p = 0; p < np; p++) if (!done[p] && prun[p]) {
                    AlaJob *j = jobs+live; memset(j, 0, sizeof *j); j->first = pfirst[p]; j->count = pcount[p]; j->polish = 1; j->fix = 1;
                    j->band10 = 1; j->free_solve = 1; j->reseed = marked > 0; jp[live++] = p;
                    for (size_t q = 0; q < pcount[p]; q++) j->area += run.charts[order[pfirst[p]+q]].area3d;
                }
                if (!live) break;
                memset(drop_rel, 0, nr ? nr : 1); memset(detach, 0, nc ? nc : 1);
                int total = (int)live, i = 0;
                AsmProgress gp;
                arc_begin(level==0?"free":level==1?"reseed":"refine",(size_t)total);
                AsmProgress_begin(&gp, level == 0 ? "layer assembly: free piece solves" : level == 1 ? "layer assembly: free piece solves, re-seeded" :
                                  "layer assembly: free piece solves, refined and re-seeded", (size_t)total);
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
                {
                    int previous=VesPool_cores();
                    VesPool_configure(workers);
#pragma omp parallel num_threads(workers)
                    {
                        VesPool_job_enter();
#pragma omp barrier
#pragma omp for schedule(dynamic,1) nowait
                        for (i = 0; i < total; i++) { ala_gate_job(&sh, jobs, total, i); AsmProgress_step(&gp, 1); }
                        VesPool_job_leave();
                    }
                    VesPool_configure(previous);
                }
#else
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
                for (i = 0; i < total; i++) { ala_gate_job(&sh, jobs, total, i); AsmProgress_step(&gp, 1); }
#endif
                AsmProgress_end(&gp);
                if(arc_batch.fault || arc_batch.done!=arc_batch.total)goto done;
                for (size_t k = 0; k < live; k++) {
                    AlaJob *j = jobs+k; size_t p = jp[k];
                    /* (lqa18) the layout the job ends on is judged as it stands, reverted or not (ala_job_clean) */
                    int kept = rep.fix_keep_reverted_on ? ala_job_clean(j) : ala_job_clean(j) && !j->reverted;
                    rep.free_rounds += j->free_rounds; rep.reseed_charts += j->reseeded;
                    if (kept && j->reverted) {
                        rep.free_kept_reverted++;
                        fprintf(stderr, "[layer assembly] free piece (lqa18): %zu charts, attempt %d: the solve opened a joined seam and was "
                                "reverted; the layout before it (the re-seeded leaves, fitted rigidly) passes as it stands -- kept\n", j->count, level);
                    }
                    if (!kept && rep.fix_free_separate_on && j->ok && (rep.fix_keep_reverted_on || !j->reverted) && !j->failed_solve && !j->n_bad &&
                        !j->failing_seams && j->n_contact) {   /* (lqa13) FIX_FREE_SEPARATE: every chart inside, only the contacts it made */
                        size_t before = rep.free_sep_rels;
                        memcpy(join_before, join, nr ? nr : 1);
                        kept = free_trim_on ? ala_free_clear(scratch, arena, &run, &touch, in_play, join, certified_leaf, j->contact, j->contact_area,   /* (2026-12-24) */
                                                             j->n_contact, order+pfirst[p], pcount[p], workers, &sheds, &n_sheds, &cap_sheds,
                                                             &rep.free_sep_pairs, &rep.free_sep_rels, &free_trim) :
                               ala_free_separate(scratch, &run, &touch, in_play, join, j->contact, j->n_contact, order+pfirst[p], pcount[p],
                                                 &rep.free_sep_pairs, &rep.free_sep_rels);
                        if (kept < 0) { free(cut_log); goto done; }
                        fprintf(stderr, "[layer assembly] free piece (lqa13): %zu charts, attempt %d: every chart inside, %zu contact pairs: %s "
                                "(%zu joins cut)\n", j->count, level, j->n_contact, kept ? "separated by the minimum cut -- kept" :
                                "not separable -- put back", rep.free_sep_rels-before);
                        if (kept) {
                            rep.free_sep_pieces++; rep.dropped_rels += rep.free_sep_rels-before;
                            for (size_t i2 = 0; i2 < nr; i2++) {
                                if (!join_before[i2] || join[i2]) continue;
                                AlaCutRecord r = {.rel = i2, .piece = p, .piece_charts = pcount[p], .rms = 0, .out_chart = -1, .kind = 0,
                                                  .when = level, .kept = 1};
                                if (ala_cut_record_add(&cut_log, &n_cut_log, &cap_cut_log, r)) { free(cut_log); goto done; }
                            }
                        }
                    }
                    if (kept) {
                        done[p] = 1;
                        if (!level) rep.free_pieces_kept++; else if (level == 1) rep.reseed_kept++; else rep.glued_kept[rl]++;
                        if (j->reseeded) rep.reseed_rms_kept = fmax(rep.reseed_rms_kept, j->reseed_rms);
                        for (size_t q = 0; q < j->count; q++) {
                            size_t c = order[j->first+q];
                            if (metric_bad[c]) { rep.free_charts_fixed++; metric_bad[c] = 0; }
                            if (level >= 2 && have_orig[c] && AsmRefine_level(run.charts+c)) { rep.glued_charts++; rep.glued_added += run.charts[c].nf-orig[c].nf; }
                        }
                    } else {
                        /* (lqa11/12) why it goes back, and its charts outside the certificate: the next attempt's candidates */
                        if (j->reseeded) rep.reseed_rms_back = fmax(rep.reseed_rms_back, j->reseed_rms);
                        rep.reseed_refused += j->reseed && (j->reseed_unfit || j->reseed_flipped);
                        fprintf(stderr, "[layer assembly] free piece (lqa12): %zu charts, %s: put back --%s%s %zu charts outside the "
                                "certificate, %zu failing seams, %zu contact pairs, %zu solves", j->count,
                                level == 0 ? "as glued" : level == 1 ? "re-seeded" : rl == 1 ? "x4 re-seeded" : rl == 2 ? "x16 re-seeded" : "x64 re-seeded",
                                j->failed_solve ? " solve failed;" : "", j->reverted ? " a joined seam opened (reverted);" : "", j->n_bad,
                                j->failing_seams, j->n_contact, j->free_rounds);
                        if (j->reseed) fprintf(stderr, "; re-seed: %zu fitted (witness RMS %.3g vox after the fit), %zu unfitted, %zu faces flipped",
                                               j->reseeded, j->reseed_rms, j->reseed_unfit, j->reseed_flipped);
                        for (size_t q = 0; q < j->n_bad && q < 4; q++)
                            fprintf(stderr, "%s chart %.0f sigma %.3f..%.3f, %.1f%% inside 10%%", q ? ";" : ":", j->bad[5*q], j->bad[5*q+1],
                                    j->bad[5*q+2], 100*j->bad[5*q+3]);
                        fputc('\n', stderr);
                        for (size_t q = 0; q < pcount[p]; q++) out_last[order[pfirst[p]+q]] = 0;   /* (lqa15) this attempt's outside set */
                        for (size_t q = 0; q < j->n_bad; q++) { size_t c = (size_t)j->bad[5*q]; if (c < nc) { cand[c] = 1; out_last[c] = 1; } }
                        for (size_t q = 0; q < pcount[p]; q++) {   /* the charts and their witness sides as they were */
                            size_t c = order[pfirst[p]+q];
                            if (!have_orig[c] || !AsmRefine_level(run.charts+c)) continue;
                            run.charts[c] = orig[c]; leaf_uv[c] = orig_leaf[c];
                            for (size_t tj = touch.first[c]; tj < touch.first[c+1]; tj++) {
                                size_t i2 = touch.list[tj]; const AsmRelation *R = run.rels+i2; if (!corr_saved[i2]) continue;
                                for (int32_t m = 0; m < R->corr_count; m++) {
                                    AsmCorr *dst = run.corr+R->corr_first+m; const AsmCorr *src = corr_copy[i2]+m;
                                    if (R->a == (int32_t)c) { dst->trim_a = src->trim_a; memcpy(dst->gap_a, src->gap_a, sizeof dst->gap_a); dst->valid = (dst->valid & ~1u) | (src->valid & 1u); }
                                    if (R->b == (int32_t)c) { dst->trim_b = src->trim_b; memcpy(dst->gap_b, src->gap_b, sizeof dst->gap_b); dst->valid = (dst->valid & ~2u) | (src->valid & 2u); }
                                }
                            }
                        }
                        size_t at = 0;
                        for (size_t q = 0; q < pcount[p]; q++) {
                            AsmChart *C = run.charts+order[pfirst[p]+q];
                            memcpy(C->placed_uv, saved[p]+at, 2*C->nv*sizeof **saved); at += 2*C->nv;
                        }
                    }
                    free(j->contact); free(j->contact_area); free(j->contact_split); free(j->contact_count); free(j->bad); free(j->fit_seams); j->fit_seams = NULL; free(j->end_seams); j->end_seams = NULL;
                    j->contact = NULL; j->contact_area = NULL; j->contact_split = NULL; j->contact_count = NULL; j->bad = NULL;
                }
            }
            if (rep.fix_last_cut_on) {








                uint8_t *lc_stop = ARENA_CALLOC(scratch, np, 1), *can_fit = ARENA_CALLOC(scratch, nc ? nc : 1, 1);
                size_t *lc_cuts = ARENA_CALLOC(scratch, np, sizeof *lc_cuts);
                for (size_t c = 0; c < nc; c++) can_fit[c] = (uint8_t)(certified_leaf[c] && leaf_uv[c]);
                for (int round = 0; round < ASM_LAYER_LAST_CUT_ROUNDS && !ala_finish_asked("no further round of the last resort"); round++) {   /* (2026-12-25) */
                    memset(reseed_mark, 0, nc ? nc : 1);
                    size_t live = 0;
                    for (size_t p = 0; p < np; p++) {
                        if (done[p] || lc_stop[p]) continue;
                        for (size_t q = 0; q < pcount[p]; q++) {
                            size_t c = order[pfirst[p]+q]; if (!cand[c] || !can_fit[c]) continue;
                            memcpy(run.charts[c].placed_uv, leaf_uv[c], 2*run.charts[c].nv*sizeof(double)); reseed_mark[c] = 1;
                        }
                        /* (lqa18) a piece with nothing to re-seed runs too: its plan frees the charts that cannot be fitted and
                         * cuts its failing seams (lqa13..17 stopped it here) */
                        AlaJob *j = jobs+live; memset(j, 0, sizeof *j); j->first = pfirst[p]; j->count = pcount[p]; j->polish = 1; j->fix = 1;
                        j->band10 = 1; j->free_solve = 1; j->reseed = 1; jp[live++] = p;
                        for (size_t q = 0; q < pcount[p]; q++) j->area += run.charts[order[pfirst[p]+q]].area3d;
                    }
                    if (!live) break;
                    rep.last_cut_rounds++;
                    memset(drop_rel, 0, nr ? nr : 1); memset(detach, 0, nc ? nc : 1);
                    int total = (int)live, i = 0;
                    AsmProgress gp;
                    arc_begin("last-cut",(size_t)total);
                    AsmProgress_begin(&gp, "layer assembly: free piece solves, the last resort", (size_t)total);
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
                    {
                        int previous=VesPool_cores();
                        VesPool_configure(workers);
#pragma omp parallel num_threads(workers)
                        {
                            VesPool_job_enter();
#pragma omp barrier
#pragma omp for schedule(dynamic,1) nowait
                            for (i = 0; i < total; i++) { ala_gate_job(&sh, jobs, total, i); AsmProgress_step(&gp, 1); }
                            VesPool_job_leave();
                        }
                        VesPool_configure(previous);
                    }
#else
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
                    for (i = 0; i < total; i++) { ala_gate_job(&sh, jobs, total, i); AsmProgress_step(&gp, 1); }
#endif
                    AsmProgress_end(&gp);
                    if(arc_batch.fault || arc_batch.done!=arc_batch.total)goto done;
                    for (size_t k = 0; k < live; k++) {
                        AlaJob *j = jobs+k; size_t p = jp[k];
                        rep.free_rounds += j->free_rounds; rep.reseed_charts += j->reseeded;
                        /* what the piece still fails on: joined charts outside the certificate or folded on themselves */
                        size_t lone_bad = 0;
                        size_t *outc = ARENA_ALLOC(scratch, (j->n_bad+j->n_contact+1)*sizeof *outc);
                        size_t n_out = ala_job_fails_on(&run, &touch, join, j, outc, &lone_bad);
                        int base = j->ok && !j->failed_solve && !j->failing_seams && !n_out;
                        int kept = base && ala_contacts_apart(scratch, &run, &touch, join, order+pfirst[p], pcount[p], j->contact, j->n_contact);
                        if (!kept && base && rep.fix_free_separate_on && j->n_contact) {
                            /* the pairs between two charts (a chart on itself that stands alone is the lone stage's) */
                            int64_t *pairs2 = ARENA_ALLOC(scratch, j->n_contact*sizeof *pairs2); size_t n2 = 0;
                            double *area2 = ARENA_ALLOC(scratch, j->n_contact*sizeof *area2);   /* (2026-12-24) */
                            for (size_t q = 0; q < j->n_contact; q++)
                                if ((j->contact[q] >> 32) != (j->contact[q] & 0xffffffff)) { area2[n2] = j->contact_area[q]; pairs2[n2++] = j->contact[q]; }
                            size_t before = rep.free_sep_rels;
                            memcpy(join_before, join, nr ? nr : 1);
                            kept = free_trim_on ? ala_free_clear(scratch, arena, &run, &touch, in_play, join, certified_leaf, pairs2, area2, n2, order+pfirst[p],   /* (2026-12-24) */
                                                                 pcount[p], workers, &sheds, &n_sheds, &cap_sheds, &rep.free_sep_pairs, &rep.free_sep_rels, &free_trim) :
                                   n2 && ala_free_separate(scratch, &run, &touch, in_play, join, pairs2, n2, order+pfirst[p], pcount[p],
                                                           &rep.free_sep_pairs, &rep.free_sep_rels);
                            if (kept < 0) { free(cut_log); goto done; }
                            fprintf(stderr, "[layer assembly] last resort (lqa13): %zu charts, every joined chart inside, %zu contact pairs: %s "
                                    "(%zu joins cut)\n", j->count, n2, kept ? "separated by the minimum cut -- kept" : "not separable",
                                    rep.free_sep_rels-before);
                            if (kept) {
                                rep.free_sep_pieces++; rep.dropped_rels += rep.free_sep_rels-before;
                                for (size_t i2 = 0; i2 < nr; i2++) {
                                    if (!join_before[i2] || join[i2]) continue;
                                    AlaCutRecord r = {.rel = i2, .piece = p, .piece_charts = pcount[p], .rms = 0, .out_chart = -1, .kind = 2,
                                                      .when = round, .kept = 1};
                                    if (ala_cut_record_add(&cut_log, &n_cut_log, &cap_cut_log, r)) { free(cut_log); goto done; }
                                }
                            }
                        }
                        if (kept) {
                            done[p] = 1; rep.last_cut_kept++; rep.last_cut_rels += lc_cuts[p]; rep.dropped_rels += lc_cuts[p];
                            rep.last_cut_lone_bad += lone_bad; rep.free_kept_reverted += j->reverted != 0;
                            for (size_t q = 0; q < j->count; q++) {
                                size_t c = order[j->first+q];
                                if (metric_bad[c]) { rep.free_charts_fixed++; metric_bad[c] = 0; }
                            }
                            fprintf(stderr, "[layer assembly] last resort (lqa13): %zu charts kept after %zu seam cut(s), round %d%s; %zu chart(s) "
                                    "outside stand alone (the lone stage's)\n", j->count, lc_cuts[p], round,
                                    j->reverted ? " (on the re-seeded layout: the solve opened a seam and was reverted)" : "", lone_bad);
                        } else {
                            for (size_t q = 0; q < j->n_bad; q++) { size_t c = (size_t)j->bad[5*q]; if (c < nc) cand[c] = 1; }
                            for (size_t q = 0; q < n_out; q++) cand[outc[q]] = 1;   /* a folded chart is re-seeded too */
                            size_t at = 0;
                            for (size_t q = 0; q < pcount[p]; q++) {
                                AsmChart *C = run.charts+order[pfirst[p]+q];
                                memcpy(C->placed_uv, saved[p]+at, 2*C->nv*sizeof **saved); at += 2*C->nv;
                            }
                            int last = round+1 >= ASM_LAYER_LAST_CUT_ROUNDS, refit = 0;
                            size_t ncut = 0, capc = n_out+2;
                            for (size_t q = 0; q < n_out; q++) capc += touch.first[outc[q]+1]-touch.first[outc[q]];
                            AlaPlannedCut *pc = ARENA_ALLOC(scratch, capc*sizeof *pc);
                            /* (lqa19) one seam at a time; from FREE_ALL_ROUND on the charts still out are freed outright -- the
                             * run-time bound (the rounds are solver work), counted apart and put to the user */
                            int free_all = round >= ASM_LAYER_LAST_CUT_FREE_ALL_ROUND;
                            if (!last && !j->failed_solve)
                                ncut = ala_last_cut_plan(&run, &touch, join, outc, n_out, j->fit_seams, j->n_fit_seams, j->end_seams, j->n_end_seams,
                                                         reseed_mark, can_fit, free_all, pc, capc, &refit);
                            if (ncut) {
                                rep.last_cut_multi_rounds += ncut > 1;
                                for (size_t kc = 0; kc < ncut; kc++) {
                                    size_t rel = pc[kc].rel; int kind = pc[kc].kind;
                                    join[rel] = 0; lc_cuts[p]++;
                                    rep.last_cut_freed_seams += kind == 3; rep.last_cut_fail_seams += kind == 4; rep.last_cut_unfitted_seams += kind == 5;
                                    AlaCutRecord r = {.rel = rel, .piece = p, .piece_charts = pcount[p], .rms = pc[kc].rms, .out_chart = pc[kc].chart,
                                                      .kind = kind, .when = round, .kept = 0};
                                    if (ala_cut_record_add(&cut_log, &n_cut_log, &cap_cut_log, r)) { free(cut_log); goto done; }
                                    fprintf(stderr, "[layer assembly] last resort (lqa18): %zu charts still out (%zu joined charts it fails on, %zu "
                                            "contact pairs, %zu failing seams%s), round %d; cut relation %zu (charts %d-%d): %s (chart %d), witness RMS "
                                            "%.3g vox after the fit\n", j->count, n_out, j->n_contact, j->failing_seams,
                                            j->reverted ? ", reverted" : "", round, rel, run.rels[rel].a, run.rels[rel].b,
                                            kind == 1 ? "the seam that holds a chart outside hardest" : kind == 3 ? "a seam of a chart freed outright" :
                                            kind == 5 ? "the seam the solved layout fits worst, of a chart with no certified leaf" :
                                            "the joined seam that fails the witness test worst", pc[kc].chart, pc[kc].rms);
                                }
                            } else if (!last && refit && !j->failed_solve) {
                                fprintf(stderr, "[layer assembly] last resort (lqa13): %zu charts still out (%zu joined charts it fails on); a chart "
                                        "outside that this round did not fit is re-seeded first -- no cut this round\n", j->count, n_out);
                            } else {
                                lc_stop[p] = 1;
                                fprintf(stderr, "[layer assembly] last resort (lqa13): %zu charts still out (%zu joined charts it fails on, %zu contact "
                                        "pairs, %zu failing seams)%s -- put back\n", j->count, n_out, j->n_contact, j->failing_seams,
                                        j->failed_solve ? ", the solve failed" : last ? ", the rounds are spent" : ", nothing left to cut");
                            }
                        }
                        free(j->contact); free(j->contact_area); free(j->contact_split); free(j->contact_count); free(j->bad); free(j->fit_seams); j->fit_seams = NULL; free(j->end_seams); j->end_seams = NULL;
                        j->contact = NULL; j->contact_area = NULL; j->contact_split = NULL; j->contact_count = NULL; j->bad = NULL;
                    }
                }
                rep.last_cut_undone = ala_last_cut_undo(join, nr, cut_log, n_cut_log, done, np);
                if (rep.last_cut_undone)
                    fprintf(stderr, "[layer assembly] last resort (lqa13): %zu seams cut for pieces still out joined again (no tear without a "
                            "piece brought inside)\n", rep.last_cut_undone);
                if (rep.fix_last_cut_rejoin_on && n_cut_log) {
                    /* (2026-11-17, lqa16) FIX_LAST_CUT_REJOIN (vesuvius-c-fd): a round cuts one seam per chart outside, so a piece
                     * kept after several cuts may hold one that a single cut and a re-solve would have spared (the plan the user
                     * approved: "for the worst chart, cut the one seam ... then re-solve; repeat only while the chart is still
                     * out").  Each such cut is joined again, the best-fitting first, the piece solved from its kept layout; the
                     * re-join stays when the piece passes as it stands (the free pieces' keep rule), else the seam is cut again
                     * and the kept layout put back.  The worst-fitting cut is never tried. */
                    size_t *tidx = ARENA_ALLOC(scratch, n_cut_log*sizeof *tidx), *tfirst = ARENA_CALLOC(scratch, np, sizeof *tfirst);
                    size_t *tcount = ARENA_CALLOC(scratch, np, sizeof *tcount), *tnext = ARENA_CALLOC(scratch, np, sizeof *tnext), nt = 0;
                    double **kept_uv = ARENA_CALLOC(scratch, np, sizeof *kept_uv);
                    for (size_t p = 0; p < np; p++) {
                        if (!done[p]) continue;
                        size_t cnt = ala_rejoin_plan(cut_log, n_cut_log, p, tidx+nt);
                        if (!cnt) continue;
                        /* (lqa18) at most REJOIN_TRIALS trials a piece, the best-fitting first: each is a solve of the whole piece */
                        tfirst[p] = nt; tcount[p] = cnt > (size_t)ASM_LAYER_LAST_CUT_REJOIN_TRIALS ? (size_t)ASM_LAYER_LAST_CUT_REJOIN_TRIALS : cnt;
                        rep.last_cut_rejoin_skipped += cnt-tcount[p];
                        nt += cnt+1;   /* the plan's last entry (the worst) is not tried */
                        size_t total = 0;
                        for (size_t q = 0; q < pcount[p]; q++) total += 2*run.charts[order[pfirst[p]+q]].nv;
                        kept_uv[p] = ARENA_ALLOC(scratch, (total ? total : 1)*sizeof **kept_uv);
                    }
                    while (!ala_finish_asked("no further re-join trial")) {   /* (2026-12-25) */
                        size_t live = 0;
                        for (size_t p = 0; p < np; p++) {
                            if (!kept_uv[p] || tnext[p] >= tcount[p]) continue;
                            const AlaCutRecord *r = cut_log+tidx[tfirst[p]+tnext[p]];
                            size_t at = 0;
                            for (size_t q = 0; q < pcount[p]; q++) {
                                const AsmChart *C = run.charts+order[pfirst[p]+q];
                                memcpy(kept_uv[p]+at, C->placed_uv, 2*C->nv*sizeof **kept_uv); at += 2*C->nv;
                            }
                            join[r->rel] = 1;
                            AlaJob *j = jobs+live; memset(j, 0, sizeof *j); j->first = pfirst[p]; j->count = pcount[p]; j->polish = 1; j->fix = 1;
                            j->band10 = 1; j->free_solve = 1; j->reseed = 0; jp[live++] = p;
                            for (size_t q = 0; q < pcount[p]; q++) j->area += run.charts[order[pfirst[p]+q]].area3d;
                        }
                        if (!live) break;
                        memset(reseed_mark, 0, nc ? nc : 1); memset(drop_rel, 0, nr ? nr : 1); memset(detach, 0, nc ? nc : 1);
                        int rtotal = (int)live, ri = 0;
                        AsmProgress rgp;
                        arc_begin("rejoin",(size_t)rtotal);
                        AsmProgress_begin(&rgp, "layer assembly: the last resort's re-join trials", (size_t)rtotal);
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
                        {
                            int previous=VesPool_cores();
                            VesPool_configure(workers);
#pragma omp parallel num_threads(workers)
                            {
                                VesPool_job_enter();
#pragma omp barrier
#pragma omp for schedule(dynamic,1) nowait
                                for (ri = 0; ri < rtotal; ri++) { ala_gate_job(&sh, jobs, rtotal, ri); AsmProgress_step(&rgp, 1); }
                                VesPool_job_leave();
                            }
                            VesPool_configure(previous);
                        }
#else
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
                        for (ri = 0; ri < rtotal; ri++) { ala_gate_job(&sh, jobs, rtotal, ri); AsmProgress_step(&rgp, 1); }
#endif
                        AsmProgress_end(&rgp);
                        if(arc_batch.fault || arc_batch.done!=arc_batch.total)goto done;
                        for (size_t k = 0; k < live; k++) {
                            AlaJob *j = jobs+k; size_t p = jp[k];
                            AlaCutRecord *r = cut_log+tidx[tfirst[p]+tnext[p]];
                            /* (lqa18) the piece as it is joined now, judged as the rounds judge it: no joined chart outside or
                             * folded, every joined seam passing, every contact pair in two parts */
                            size_t *out2 = ARENA_ALLOC(scratch, (j->n_bad+j->n_contact+1)*sizeof *out2);
                            int ok = j->ok && !j->failed_solve && !j->failing_seams && !ala_job_fails_on(&run, &touch, join, j, out2, NULL) &&
                                     ala_contacts_apart(scratch, &run, &touch, join, order+pfirst[p], pcount[p], j->contact, j->n_contact);
                            rep.free_rounds += j->free_rounds; rep.last_cut_rejoin_trials++;
                            if (ok) {
                                r->kept = 2; rep.last_cut_rejoined++;
                                if (rep.last_cut_rels) rep.last_cut_rels--;
                                if (rep.dropped_rels) rep.dropped_rels--;
                            } else {
                                join[r->rel] = 0;
                                size_t at = 0;
                                for (size_t q = 0; q < pcount[p]; q++) {
                                    AsmChart *C = run.charts+order[pfirst[p]+q];
                                    memcpy(C->placed_uv, kept_uv[p]+at, 2*C->nv*sizeof **kept_uv); at += 2*C->nv;
                                }
                            }
                            fprintf(stderr, "[layer assembly] last resort re-join (lqa16): %zu charts, relation %zu (charts %d-%d, witness RMS %.3g "
                                    "vox): %s (%zu charts outside, %zu contact pairs, %zu failing seams%s)\n", j->count, r->rel, run.rels[r->rel].a,
                                    run.rels[r->rel].b, r->rms, ok ? "joined again -- the piece passes without that cut" : "cut again",
                                    j->n_bad, j->n_contact, j->failing_seams, j->failed_solve ? ", solve failed" : "");
                            tnext[p]++;
                            free(j->contact); free(j->contact_area); free(j->contact_split); free(j->contact_count); free(j->bad); free(j->fit_seams); j->fit_seams = NULL; free(j->end_seams); j->end_seams = NULL;
                            j->contact = NULL; j->contact_area = NULL; j->contact_split = NULL; j->contact_count = NULL; j->bad = NULL;
                        }
                    }
                }
            }
            {   /* (lqa13) every join the pass cut: the user reviews the separations and the last resort's cuts by seam */
                snprintf(path, sizeof path, "%s/layer_free_piece_cuts.csv", dir);
                FILE *fc = fopen(path, "wb");
                if (!fc) { free(cut_log); goto done; }
                int fio = fputs("kind,relation,chart_a,chart_b,witness_rms,outside_chart,piece,piece_charts,attempt,outcome\n", fc) >= 0;
                for (size_t k = 0; k < n_cut_log; k++) {
                    const AlaCutRecord *r = cut_log+k;
                    fio &= fprintf(fc, "%s,%zu,%d,%d,%.6g,%d,%zu,%zu,%d,%s\n", r->kind == 0 ? "separation" : r->kind == 1 ? "last_resort" :
                                   r->kind == 3 ? "last_resort_freed" : r->kind == 4 ? "last_resort_failing_seam" : r->kind == 5 ? "last_resort_unfitted" :
                                   "last_resort_separation", r->rel, run.rels[r->rel].a, run.rels[r->rel].b, r->rms, r->out_chart, r->piece,
                                   r->piece_charts, r->when, r->kept == 2 ? "rejoined_not_needed" : r->kept ? "kept" : "joined_again") >= 0;
                }
                if (fclose(fc)) fio = 0;
                free(cut_log); cut_log = NULL;
                if (!fio) goto done;
            }
        }
        rep.free_seconds = ves_clock_sec()-free_started;
        size_t still = rep.free_pieces-rep.free_pieces_kept-rep.reseed_kept-rep.glued_kept[1]-rep.glued_kept[2]-rep.glued_kept[3]-
                       rep.last_cut_kept;
        fprintf(stderr, "[layer assembly] free piece cuts (lqa13): %zu pieces kept once the %zu contact pairs they made were separated "
                "(%zu joins cut); the last resort: %zu rounds (%zu cutting for several charts outside), %zu pieces kept by it after %zu "
                "seams cut that stay (%zu cut for pieces still out, joined again; %zu re-join trials, %zu cuts joined again as not "
                "needed); targeted refinement (lqa15) %s: %zu piece attempts skipped (none of their charts went up), %zu chart attempts "
                "at a lower level than the attempt's\n", rep.free_sep_pieces, rep.free_sep_pairs, rep.free_sep_rels, rep.last_cut_rounds,
                rep.last_cut_multi_rounds, rep.last_cut_kept, rep.last_cut_rels, rep.last_cut_undone, rep.last_cut_rejoin_trials,
                rep.last_cut_rejoined, rep.fix_targeted_refine_on ? "on" : "off", rep.targeted_skipped, rep.targeted_kept_level);
        fprintf(stderr, "[layer assembly] free piece cuts (lqa18): %zu pieces kept on the layout before a reverted solve; of the last "
                "resort's seams %zu FREED A CHART OUTRIGHT (the run-time bound: for the user), %zu failed the witness test and %zu were "
                "of charts with no certified leaf; %zu charts outside left standing alone for the lone stage; %zu re-join trials not "
                "run (at most %d a piece)\n", rep.free_kept_reverted, rep.last_cut_freed_seams, rep.last_cut_fail_seams,
                rep.last_cut_unfitted_seams, rep.last_cut_lone_bad, rep.last_cut_rejoin_skipped, ASM_LAYER_LAST_CUT_REJOIN_TRIALS);
        fprintf(stderr, "[layer assembly] free piece solves (lqa10/11/12): %zu glued pieces with a chart outside the certificate solved "
                "unguarded; %zu kept as glued, %zu re-seeded from the certified leaf (%zu chart fits in all, %zu re-seeds refused, "
                "witness RMS after the fit up to %.3g vox kept / %.3g put back), refined in place x4 %zu, x16 %zu, x64 %zu (%zu charts, "
                "%zu faces added); %zu put back (%zu charts brought inside in all); %zu refinements could not be built; %zu free "
                "solves, %.1f s\n", rep.free_pieces, rep.free_pieces_kept, rep.reseed_kept, rep.reseed_charts, rep.reseed_refused,
                rep.reseed_rms_kept, rep.reseed_rms_back, rep.glued_kept[1], rep.glued_kept[2], rep.glued_kept[3], rep.glued_charts,
                rep.glued_added, still, rep.free_charts_fixed, rep.glued_errors, rep.free_rounds, rep.free_seconds);
    }
    if (rep.final_on && wp) {   /* (pe23, experiment) a fused wall no round saw: the joins it cuts in layer_final_fused_cut.csv */
        uint8_t *before = ARENA_ALLOC(scratch, nr ? nr : 1); memcpy(before, join, nr ? nr : 1);
        /* (pe23b) the seams that pass now pass in the audit too: the pack and the fibre turn move whole pieces rigidly */
        AsmSeamMeasure *sm = ARENA_CALLOC(scratch, nr ? nr : 1, sizeof *sm);
        uint8_t *passing = ARENA_CALLOC(scratch, nr ? nr : 1, 1);
        if (AsmField_measure_source_seams(&run, sm)) {
            fprintf(stderr, "[layer assembly] final fused-wall cut: the seams could not be measured; judged over the joins only\n");
            passing = NULL;
        } else for (size_t i = 0; i < nr; i++) passing[i] = (uint8_t)(sm[i].pass != 0);
        ala_final_fused_cut(scratch, &run, &touch, leaf, in_play, join, passing, wp, &rep.final_judged, &rep.final_walls,
                            &rep.final_audit_walls, &rep.final_pairs, &rep.final_rels, &rep.final_price, &rep.final_passes);
        rep.dropped_rels += rep.final_rels;
        snprintf(path, sizeof path, "%s/layer_final_fused_cut.csv", dir); FILE *fc = fopen(path, "wb"); if (!fc) goto done;
        int fio = fputs("relation,chart_a,chart_b,class,corr_count,rms,first_decision\n", fc) >= 0;
        for (size_t i = 0; i < nr; i++) if (before[i] && !join[i])
            fio &= fprintf(fc, "%zu,%d,%d,%d,%d,%.6g,%d\n", i, run.rels[i].a, run.rels[i].b, ala_class(&run, run.rels+i, leaf),
                           run.rels[i].corr_count, run.rels[i].rms, decision[i]) >= 0;
        if (fclose(fc)) fio = 0; if (!fio) goto done;
        fprintf(stderr, "[layer assembly] final fused-wall cut: %zu pieces judged, %zu fused walls over the joins, %zu in the winding "
                "audit's view (passing seams); %zu separated by %zu joins cut (price %.1f) in %d passes\n", rep.final_judged,
                rep.final_walls, rep.final_audit_walls, rep.final_pairs, rep.final_rels, rep.final_price, rep.final_passes);
    }
    /* lone charts (the user, 2026-10-19: all 2-D flattening is SLIM, seeds and recovery paths included): a chart
     * that ends alone with a leaf outside the metric certificate -- often the inventory's Tutte disc, which stood
     * where its own SLIM was not certified -- is solved by the same SLIM alone, its intra-chart cuts its seams.
     * A failed solve or an opened cut keeps the leaf and counts as kept. */
    double alone = ves_clock_sec();
    /* (lqa10) FIX_REFINE's candidates: lone charts still outside the certificate after their solve (here), contact children
     * still outside after theirs (below) */
    size_t *refine_lone = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *refine_lone), n_refine_lone = 0;
    size_t *refine_kids = NULL, n_refine_kids = 0;
    uint8_t *recheck_bad = ARENA_CALLOC(arena, nc ? nc : 1, 1);   /* (lqa17) lone certified leaves outside as they now stand */
    {   /* (2026-10-29, pe12) a chart that ends alone has no seam left to close: a certified leaf takes its leaf layout back.
         * The cut, evicted and detached charts always did; one whose last joins a minimum cut or a dropped seam took kept
         * the group solve's layout (pe10: 598 lone charts, 120,502 strict faces, every one of the 2,833 self-overlapping
         * triangle pairs) */
        for (size_t c = 0; c < nc; c++) in_play[c] = leaf[c];
        size_t n = ala_components(scratch, &run, join, in_play, order, starts, counts), restored = 0;
        for (size_t g = 0; g < n; g++) {
            size_t c = order[starts[g]]; AsmChart *C = run.charts+c;
            if (counts[g] != 1 || !certified_leaf[c] || !leaf_uv[c] || !C->placed_uv) continue;
            if (!memcmp(C->placed_uv, leaf_uv[c], 2*C->nv*sizeof *C->placed_uv)) continue;
            memcpy(C->placed_uv, leaf_uv[c], 2*C->nv*sizeof *C->placed_uv); metric_bad[c] = 0; restored++;
        }
        rep.lone_restored = restored;
        fprintf(stderr, "[layer assembly] lone charts: %zu certified leaves that ended alone took their leaf layout back\n", restored);
        /* (2026-11-17, lqa17) FIX_LONE_RECHECK: a leaf's certificate is its chart's as the hierarchy cut it; the layer
         * assembly's overlap trims can take faces away since (PHerc0358 42^3 slab a: chart 592012 certified at 4,093 vox^2,
         * placed with 3,114 vox^2 left, 94.82% inside the 10% band under the former 95% requirement).  Every lone
         * certified leaf is measured as it now stands; one outside is solved alone like an uncertified one (below). */
        if (rep.fix_lone_recheck_on) {
            size_t *lc = ARENA_ALLOC(scratch, (n ? n : 1)*sizeof *lc), nlc = 0;
            for (size_t g = 0; g < n; g++) {
                size_t c = order[starts[g]];
                if (counts[g] == 1 && certified_leaf[c] && run.charts[c].placed_uv) lc[nlc++] = c;
            }
            int nl = (int)nlc, li = 0;
            int lthreads = AsmField_threads(1);
            Arena_Mark before_links=Arena_save(scratch);
            AlaTouch links={0};
            AsmProgress cp;
            AsmProgress_begin(&cp,"layer assembly: single chart metric checks",nlc);
            ala_touch_build(scratch,&run,&links);
            int slow=0;
#pragma omp parallel num_threads(workers) reduction(+:slow)
            {
                Arena_T ta = Arena_new(); uint8_t *mem = ARENA_CALLOC(ta, nc ? nc : 1, 1);
#pragma omp for schedule(dynamic,16)
                for (li = 0; li < nl; li++) {
                    size_t c = lc[li]; Arena_Mark mk = Arena_save(ta);
                    int yes=arc_lone_check(ta,&run,&links,c);
                    if (yes<0) {
                        slow++;
                        mem[c] = 1;
                        AsmField *lf = AsmField_new_local(ta, &run, mem, NULL);
                        yes=lf && apa_chart_metric(lf,c);
                        mem[c] = 0;
                    }
                    recheck_bad[c]=(uint8_t)!yes;
                    Arena_restore(ta,mk);
                    AsmProgress_step(&cp,1);
                }
                Arena_dispose(&ta);
            }
            Arena_restore(scratch,before_links);
            AsmProgress_end(&cp);
            fprintf(stderr,"[layer metric] checked=%zu indexed=%zu fallback=%d\n",nlc,nlc-(size_t)slow,slow);
            AsmField_threads(lthreads);
            for (size_t q = 0; q < nlc; q++) rep.lone_recheck_bad += recheck_bad[lc[q]];
            rep.lone_rechecked = nlc;
            fprintf(stderr, "[layer assembly] lone charts (lqa17): %zu certified leaves measured as they now stand, %zu outside the chart "
                    "certificate (solved alone below)\n", rep.lone_rechecked, rep.lone_recheck_bad);
        }
    }
    {
        for (size_t c = 0; c < nc; c++) in_play[c] = leaf[c];
        size_t n = ala_components(scratch, &run, join, in_play, order, starts, counts), live = 0;
        for (size_t g = 0; g < n; g++) {
            size_t c = order[starts[g]]; if (counts[g] != 1 || (certified_leaf[c] && !recheck_bad[c])) continue;
            AlaJob *j = jobs+live++; memset(j, 0, sizeof *j); j->first = starts[g]; j->count = 1; j->solo = 1; j->area = run.charts[c].area3d;
            j->fix = rep.fix_slivers_on;   /* (2026-11-16, FIX_SLIVERS) the qualification's face weights in the lone solve too */
            j->band10 = rep.fix_slivers_on && rep.fix_band10_on;   /* (lqa3) and its 10% band */
            j->barrier_audit = rep.fix_slivers_on && rep.fix_barrier_on;   /* (lqa4) and the audit's 25% barrier */
            j->relax = rep.fix_slivers_on && rep.fix_relax_on;   /* (lqa5) and the feasible local step */
        }
        qsort(jobs, live, sizeof *jobs, ala_job_area_order);   /* the longest solves start first */
        AlaShared sh = {&run, order, join, drop_rel, detach, &touch};
        memset(drop_rel, 0, nr ? nr : 1); memset(detach, 0, nc ? nc : 1);
        int total = (int)live, i = 0;
        AsmProgress gp;
        arc_begin("lone",(size_t)total);
        AsmProgress_begin(&gp, "layer assembly: group solves (largest first)", (size_t)total);
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
        {
            int previous=VesPool_cores();
            VesPool_configure(workers);
#pragma omp parallel num_threads(workers)
            {
                VesPool_job_enter();
#pragma omp barrier
#pragma omp for schedule(dynamic,1) nowait
                for (i = 0; i < total; i++) { ala_gate_job(&sh, jobs, total, i); AsmProgress_step(&gp, 1); }
                VesPool_job_leave();
            }
            VesPool_configure(previous);
        }
#else
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
        for (i = 0; i < total; i++) { ala_gate_job(&sh, jobs, total, i); AsmProgress_step(&gp, 1); }
#endif
        AsmProgress_end(&gp);
        if(arc_batch.fault || arc_batch.done!=arc_batch.total)goto done;
        for (size_t k = 0; k < live; k++) {
            AlaJob *j = jobs+k; size_t c = order[j->first];
            rep.fix_band10_charts += j->band10_charts; rep.fix_barrier_charts += j->barrier_charts;
            rep.fix_relax_moves += j->relax_moves; rep.fix_relax_bad_before += j->relax_bad_before; rep.fix_relax_bad_after += j->relax_bad_after;
            if (j->ok) {
                rep.solo_solved++; rep.self_pairs += j->self_pairs; rep.self_area += j->self_area; rep.solo_self_area += j->self_area;
                metric_bad[c] = (uint8_t)(j->n_bad > 0);
            } else {
                /* (lqa21) a chart the free piece pass refined has no leaf left (leaf_uv NULL): it keeps the layout it stands on */
                if (leaf_uv[c]) memcpy(run.charts[c].placed_uv, leaf_uv[c], 2*run.charts[c].nv*sizeof(double));
                rep.solo_kept++; metric_bad[c] = 1;
            }
            rep.solo_metric += metric_bad[c];
            if (metric_bad[c]) refine_lone[n_refine_lone++] = c;   /* (lqa10) */
            for (size_t q = 0; q < j->n_contact; q++)
                gio &= fprintf(contacts_csv, "%d,%zu,%zu,%zu,%zu,%.9g,%d,%d,%d,%.17g,%.17g,-1,0,0,0,0\n", 200, k, c, c, j->contact_count[q],
                    j->contact_area[q], 0, run.charts[c].cube, run.charts[c].cube, run.charts[c].area3d, run.charts[c].area3d) >= 0;
            for (size_t q = 0; q < j->n_bad; q++) {
                const double *row = j->bad+5*q;
                gio &= fprintf(bad_csv, "%d,%zu,%zu,%d,%.17g,%.9g,%.9g,%.6f,%.6f\n", 200, k, c, run.charts[c].cube, run.charts[c].area3d,
                    row[1], row[2], row[3], row[4]) >= 0;
            }
            gio &= fprintf(groups_csv, "%d,%zu,%zu,%.17g,%zu,%zu,%d,%d,%d,%zu,%zu,%zu,%zu,%zu,%.9g,%zu,%.9g,%zu,%.9g,%d,%d,%.17g,%.17g,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%d,%d,%d,%d,%.6g,%d\n",
                200, k, j->count, j->area, j->rows, j->seams, j->ok, j->solved, j->failed_solve, j->failing_seams, j->unseated, j->bad_charts,
                j->contact_pairs, j->split_pairs, j->split_area, j->deferred_pairs, j->deferred_area, j->self_pairs, j->self_area,
                j->slim.iterations, j->slim.converged, j->slim.energy_before, j->slim.energy_after, j->slim.unknowns, j->slim.nonzeros,
                j->slim.seconds, j->seconds, j->slim.setup_s, j->slim.assemble_s, j->slim.first_factor_s, j->slim.factor_s, j->slim.solve_s,
                j->slim.search_s, j->slim.iterations ? j->slim.alpha_sum/j->slim.iterations : 0,
                j->slim.extended, j->slim.cap_stopped, j->slim.converged_unqualified, j->slim.certificate_blocks, j->slim.max_move_last, j->slim.settled) >= 0;
            free(j->contact); free(j->contact_area); free(j->contact_split); free(j->contact_count); free(j->bad); free(j->fit_seams); j->fit_seams = NULL; free(j->end_seams); j->end_seams = NULL;
            j->contact = NULL; j->contact_area = NULL; j->contact_split = NULL; j->contact_count = NULL; j->bad = NULL;
        }
        rep.solo_seconds = ves_clock_sec()-alone;
        fprintf(stderr, "[layer assembly] lone charts: %zu outside the metric certificate solved alone by SLIM, %zu kept their leaf; "
                "%zu still outside the band, self-overlap %.0f vox^2 (deferred) %.1f s\n",
                rep.solo_solved, rep.solo_kept, rep.solo_metric, rep.solo_self_area, rep.solo_seconds);
    }
    if (fclose(groups_csv)) gio = 0; groups_csv = NULL;
    if (fclose(contacts_csv)) gio = 0; contacts_csv = NULL;
    if (fclose(bad_csv)) gio = 0; bad_csv = NULL;
    if (!gio) goto done;
    AsmField_threads(threads); threads_set = 0;
    for (size_t c = 0; c < nc; c++) rep.metric_charts += metric_bad[c];
    /* the trims' faces join the run as contact children, each its own piece (ala_shed_children); every chart-sized array
     * from here on is sized by the run with them */
    size_t nc_leaf = nc;   /* (lqa20) the charts the leaf arrays cover: the contact children come after them */
    rep.fix_child_seed_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_CHILD_SEED"), ASM_LAYER_FIX_CHILD_SEED);
    rep.fix_child_slit_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_CHILD_SLIT"), ASM_LAYER_FIX_CHILD_SLIT);
    if (n_sheds) {
        AlaChildSeed child_seed; memset(&child_seed, 0, sizeof child_seed);
        const char *force_env = getenv("VESUVIUS_LAYER_CHILD_SEED_FORCE");   /* an experiment: every child of a parent that is not a certified leaf */
        if (ala_shed_children(arena, &run, sheds, n_sheds, leaf_uv, certified_leaf, &rep.shed_children, &rep.shed_faces, &rep.shed_area,
                              dir, force_env && *force_env == '1', rep.fix_child_seed_on ? &child_seed : NULL)) {
            fprintf(stderr, "[layer assembly] a trimmed chart's contact child could not be built\n"); goto done;
        }
        rep.child_seed_invalid = child_seed.invalid; rep.child_seed_leaf = child_seed.from_leaf; rep.child_seed_source = child_seed.from_source;
        rep.child_seed_left = child_seed.left; rep.child_seed_forced = child_seed.forced;
        fprintf(stderr, "[layer assembly] %zu trimmed charts shed %zu faces (%.0f vox^2) into contact children, each its own piece; "
                "charts %zu -> %zu\n", rep.shed_children, rep.shed_faces, rep.shed_area, nc, run.n_charts);
        if (rep.fix_child_seed_on)
            fprintf(stderr, "[layer assembly] contact child seeds (lqa20): %zu children inherited a layout with faces that have no valid map "
                    "(%zu faces); %zu seeded from the parent's leaf, %zu from their own source map, %zu left as inherited%s\n",
                    child_seed.invalid, child_seed.invalid_faces, child_seed.from_leaf, child_seed.from_source, child_seed.left,
                    child_seed.forced ? " (experiment: valid children re-seeded from the leaf as well)" : "");
        if (child_seed.forced)
            fprintf(stderr, "[layer assembly] contact child seeds (lqa20): VESUVIUS_LAYER_CHILD_SEED_FORCE=1 re-seeded %zu children with a valid "
                    "inherited layout from the parent's leaf\n", child_seed.forced);
        size_t nc_before = nc;
        nc = run.n_charts;
        /* (2026-11-16, lqa7, vesuvius-c-16) A contact child holds its faces at the glued layout (or its certified parent's leaf
         * layout), with no relation: its own piece, which no solve visits again.  Each is solved alone here like a lone chart,
         * with the qualification's weights and local step -- nothing holds a lone piece, so SLIM can flatten it into the band.
         * PHerc1545 10^3, lqa6: 0 strict faces, 0 overlaps, and the audit's last three refused charts were contact children
         * at 79-94% of their area inside the 10% band.  A solve that fails keeps the child's layout.
         * VESUVIUS_LAYER_FIX_CHILD_SOLVE=0 turns it off for an A/B. */
        rep.fix_child_on = rep.fix_slivers_on && ala_switch(getenv("VESUVIUS_LAYER_FIX_CHILD_SOLVE"), ASM_LAYER_FIX_CHILD_SOLVE);
        if (rep.fix_child_on && nc > nc_before) {
            double child_started = ves_clock_sec();
            size_t nch = nc-nc_before;
            size_t *corder = ARENA_ALLOC(arena, nch*sizeof *corder);
            AlaJob *cjobs = ARENA_CALLOC(arena, nch, sizeof *cjobs);
            double **saved = ARENA_ALLOC(arena, nch*sizeof *saved);
            uint8_t *cin = ARENA_CALLOC(arena, nch, 1);   /* (lqa10) children inside the certificate after their solves */
            uint8_t *cdetach = ARENA_CALLOC(arena, nc, 1), *cdrop = ARENA_CALLOC(arena, nr ? nr : 1, 1);
            for (size_t k = 0; k < nch; k++) {
                size_t c = nc_before+k; corder[k] = c;
                AlaJob *j = cjobs+k; j->first = k; j->count = 1; j->solo = 1; j->area = run.charts[c].area3d;
                j->fix = 1; j->band10 = rep.fix_band10_on; j->barrier_audit = rep.fix_barrier_on; j->relax = rep.fix_relax_on;
                saved[k] = ARENA_ALLOC(arena, 2*run.charts[c].nv*sizeof **saved);
                memcpy(saved[k], run.charts[c].placed_uv, 2*run.charts[c].nv*sizeof **saved);
            }
            /* The original index predates these appended charts. Build
             * one expanded table, shared read-only by both parallel loops.
             * A chart with no relations is a valid one-chart local solve. */
            AlaTouch child_index;
            ala_touch_build(arena,&run,&child_index);
            AlaShared csh = {&run, corder, join, cdrop, cdetach,
                             child_index.valid ? &child_index : NULL};
            arc_begin("children",nch);
            int child_threads = AsmField_threads(1);
            int ctotal = (int)nch, ci = 0;
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
            {
                int previous=VesPool_cores();
                VesPool_configure(workers);
#pragma omp parallel num_threads(workers)
                {
                    VesPool_job_enter();
#pragma omp barrier
#pragma omp for schedule(dynamic,1) nowait
                    for (ci = 0; ci < ctotal; ci++) ala_gate_job(&csh, cjobs, ctotal, ci);
                    VesPool_job_leave();
                }
                VesPool_configure(previous);
            }
#else
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
            for (ci = 0; ci < ctotal; ci++) ala_gate_job(&csh, cjobs, ctotal, ci);
#endif
            AsmField_threads(child_threads);
            if(arc_batch.fault || arc_batch.done!=arc_batch.total)goto done;
            /* (2026-11-16, lqa8) a child still outside the certificate is solved once more from that layout with the audit's 25%
             * barrier (AlaSystem.barrier_outer): a lone piece has no neighbour to drag, and the inner barrier held its faces
             * inside the 10% band where the weights could not bring the rest in (PHerc1545 10^3, lqa7: one child of 262 faces
             * ended at 94.56% inside the 10% band).  The second layout is kept only when it passes the certificate. */
            size_t nretry = 0;
            AlaJob *rjobs = ARENA_CALLOC(arena, nch, sizeof *rjobs);
            size_t *rorder = ARENA_ALLOC(arena, nch*sizeof *rorder), *rk = ARENA_ALLOC(arena, nch*sizeof *rk);
            for (size_t k = 0; k < nch; k++) {
                AlaJob *j = cjobs+k; size_t c = corder[k];
                rep.fix_child_solved++;
                rep.fix_relax_moves += j->relax_moves; rep.fix_relax_bad_before += j->relax_bad_before; rep.fix_relax_bad_after += j->relax_bad_after;
                if (!j->ok) {
                    memcpy(run.charts[c].placed_uv, saved[k], 2*run.charts[c].nv*sizeof **saved); rep.fix_child_kept++;
                    fprintf(stderr, "[layer assembly] contact child %zu (%zu faces, %.1f vox^2, of chart %d): its solve alone failed; it keeps "
                            "its layout\n", c, run.charts[c].nf, run.charts[c].area3d, (int)run.charts[c].parent);   /* (lqa20) */
                }
                else if (!j->n_bad) { rep.fix_child_inside++; cin[k] = 1; }
                else if (ASM_LAYER_FIX_CHILD_RETRY) {   /* the retry, from this layout */
                    memcpy(saved[k], run.charts[c].placed_uv, 2*run.charts[c].nv*sizeof **saved);
                    AlaJob *r = rjobs+nretry; rorder[nretry] = c; rk[nretry] = k;
                    r->first = nretry; r->count = 1; r->solo = 1; r->area = j->area;
                    r->fix = 1; r->band10 = j->band10; r->barrier_audit = 1; r->relax = j->relax; nretry++;
                }
                free(j->contact); free(j->contact_area); free(j->contact_split); free(j->contact_count); free(j->bad); free(j->fit_seams); j->fit_seams = NULL; free(j->end_seams); j->end_seams = NULL;
                j->contact = NULL; j->contact_area = NULL; j->contact_split = NULL; j->contact_count = NULL; j->bad = NULL;
            }
            if (nretry) {
                AlaShared rsh = {&run, rorder, join, cdrop, cdetach,csh.touch};
                arc_begin("retry-children",nretry);
                int retry_threads = AsmField_threads(1);
                int rtotal = (int)nretry, ri = 0;
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
                {
                    int previous=VesPool_cores();
                    VesPool_configure(workers);
#pragma omp parallel num_threads(workers)
                    {
                        VesPool_job_enter();
#pragma omp barrier
#pragma omp for schedule(dynamic,1) nowait
                        for (ri = 0; ri < rtotal; ri++) ala_gate_job(&rsh, rjobs, rtotal, ri);
                        VesPool_job_leave();
                    }
                    VesPool_configure(previous);
                }
#else
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
                for (ri = 0; ri < rtotal; ri++) ala_gate_job(&rsh, rjobs, rtotal, ri);
#endif
                AsmField_threads(retry_threads);
                if(arc_batch.fault || arc_batch.done!=arc_batch.total)goto done;
                for (size_t q = 0; q < nretry; q++) {
                    AlaJob *r = rjobs+q; size_t c = rorder[q], k = rk[q];
                    rep.fix_child_retried++;
                    if (r->ok && !r->n_bad) { rep.fix_child_inside++; rep.fix_child_retry_inside++; cin[k] = 1; }
                    else memcpy(run.charts[c].placed_uv, saved[k], 2*run.charts[c].nv*sizeof **saved);   /* the first layout */
                    free(r->contact); free(r->contact_area); free(r->contact_split); free(r->contact_count); free(r->bad);
                }
            }
            fprintf(stderr, "[layer assembly] contact children solved alone (lqa7/8): %zu children, %zu inside the chart certificate after "
                    "(%zu of %zu retried with the 25%% barrier), %zu kept their layout (solve failed); %.1f s\n", rep.fix_child_solved,
                    rep.fix_child_inside, rep.fix_child_retry_inside, rep.fix_child_retried, rep.fix_child_kept, ves_clock_sec()-child_started);
            refine_kids = ARENA_ALLOC(arena, nch*sizeof *refine_kids);   /* (lqa10) FIX_REFINE's candidates among them */
            for (size_t k = 0; k < nch; k++) if (!cin[k]) refine_kids[n_refine_kids++] = corder[k];
            for (size_t k = 0; k < nch; k++)   /* (lqa20) VESUVIUS_LAYER_DUMP_CHARTS */
                if (ala_dump_wanted(corder[k])) ala_dump_chart(dir, run.charts+corder[k], corder[k], "solved", NULL, NULL);
        }
    }
    /* (2026-11-16, lqa10, vesuvius-c-16) FIX_REFINE: each piece of one chart still outside the certificate -- a lone chart
     * after its solve, a contact child after its solve and retry -- is solved unguarded with reweighted rounds, then on its
     * exact refinements (ala_refine_one, asm_refine.h).  The user, 2026-11-16: "the original geometry doesn't have enough
     * DOF for SLIM to be happy"; "Do exact for now".  VESUVIUS_LAYER_FIX_REFINE=0 turns it off for an A/B. */
    rep.fix_refine_on = rep.fix_slivers_on && ala_switch(getenv("VESUVIUS_LAYER_FIX_REFINE"), ASM_LAYER_FIX_REFINE);
    /* (2026-11-18, lqa20) the charts left out of the layout: FIX_UNPLACE_OUTSIDE (below), the pack check and the pack */
    rep.fix_unplace_outside_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_UNPLACE_OUTSIDE"), ASM_LAYER_FIX_UNPLACE_OUTSIDE);
    size_t cap_unplaced = 256, n_unplaced = 0;
    AlaUnplaced *unplaced = ARENA_ALLOC(arena, cap_unplaced*sizeof *unplaced);
    rep.refine_candidates = n_refine_lone+n_refine_kids;
    if (rep.fix_refine_on && rep.refine_candidates) {
        double refine_started = ves_clock_sec();
        uint8_t *rdetach = ARENA_CALLOC(arena, nc ? nc : 1, 1), *rdrop = ARENA_CALLOC(arena, nr ? nr : 1, 1);
        size_t cap_cone_rec = ASM_LAYER_CONE_SLITS*(rep.refine_candidates ? rep.refine_candidates : 1), n_cone_rec = 0;   /* (lqa17) */
        AlaConeSlit *cone_rec = ARENA_ALLOC(arena, cap_cone_rec*sizeof *cone_rec);
        for (size_t q = 0; q < rep.refine_candidates; q++) {
            size_t c = q < n_refine_lone ? refine_lone[q] : refine_kids[q-n_refine_lone], added = 0;
            if (c >= nc) continue;
            int level = ala_refine_one(arena, &run, c, join, rdrop, rdetach, &added, &rep.refine_rounds, ASM_LAYER_REFINE_LEVELS);
            if (level >= 0) { rep.refine_levels[level]++; rep.refine_added += added; }
            else if (level == -2) rep.refine_errors++;
            else rep.refine_none++;
            if (level > 0)
                fprintf(stderr, "[layer assembly] refinement (lqa10): chart %zu (%s): inside the certificate refined %d time(s), %zu faces (%zu added)\n",
                        c, q < n_refine_lone ? "lone" : "contact child", level, run.charts[c].nf, added);
            else
                fprintf(stderr, "[layer assembly] refinement (lqa10): chart %zu (%s, %zu faces): %s\n", c, q < n_refine_lone ? "lone" : "contact child",
                        run.charts[c].nf, level == 0 ? "inside the certificate on its own faces, unguarded" :
                        level == -2 ? "no refinement could be built; kept as it was" : "outside the certificate at every level; kept as it was");
            /* (2026-11-17, lqa17) FIX_CONE_SLIT -- the user, 2026-10-29: "Only a tear required to correct a cone singularity is
             * allowed; optimize its placement."  A lone chart outside the certificate after every attempt (its solve alone,
             * unguarded, refined x4..x64) whose interior holds a cone singularity (|angle defect| > ASM_LAYER_CONE_SLIT_RAD)
             * is slit from its strongest cone to the boundary along the shortest 3-D edge path (ala_cone_slit) and solved
             * alone again on its own faces; the slit stays only when the chart then passes the certificate.  One cone at a
             * time, the next only while the chart is still outside; none kept: the chart is put back as it was.  (Slab a:
             * chart 336204, 16 faces, a +53.1 deg cone, 62% inside the 10% band at every refinement.) */
            /* (2026-11-18, lqa20) FIX_CHILD_SLIT: a contact child still outside after its solve, retry and refinements is a piece
             * of one chart like a lone chart, and is slit the same way (its kind recorded) */
            int slit_level = -1, is_child = q >= n_refine_lone;
            if (level == -1 && rep.fix_cone_slit_on && (!is_child || rep.fix_child_slit_on)) {
                AsmChart before = run.charts[c]; size_t first_rec = n_cone_rec;
                for (int sl = 0; sl < ASM_LAYER_CONE_SLITS && slit_level < 0; sl++) {
                    AsmChart sc; size_t cone = 0, edges = 0; double defect = 0, len = 0;
                    int src = ala_cone_slit(arena, run.charts+c, ASM_LAYER_CONE_SLIT_RAD, &sc, &cone, &defect, &edges, &len);
                    if (src) {
                        fprintf(stderr, "[layer assembly] cone slit (lqa17): chart %zu: %s\n", c, src > 0 ?
                                (sl ? "no cone left in its interior" : "no cone singularity in its interior: no tear") :
                                "the surface around the path is not a manifold the path splits in two: no slit");
                        break;
                    }
                    run.charts[c] = sc;
                    size_t added2 = 0;
                    slit_level = ala_refine_one(arena, &run, c, join, rdrop, rdetach, &added2, &rep.refine_rounds, 0);
                    if (n_cone_rec < cap_cone_rec) {
                        AlaConeSlit *rec = cone_rec+n_cone_rec++;
                        rec->chart = c; rec->slit = sl+1; rec->vertex = cone; rec->vid = sc.vid[cone]; rec->defect = defect;
                        rec->edges = edges; rec->length = len; rec->kept = 0; rec->child = is_child;
                    }
                    fprintf(stderr, "[layer assembly] cone slit (lqa17): chart %zu, slit %d: cone vertex %zu (source vertex %d, angle defect %+.2f "
                            "deg), %zu edges, %.4g vox to the boundary: %s\n", c, sl+1, cone, sc.vid[cone], defect*180/ALA_PI, edges, len,
                            slit_level >= 0 ? "inside the certificate on its own faces" : "still outside");
                }
                if (slit_level >= 0) {
                    rep.cone_slit_charts++; rep.cone_slit_children += (size_t)is_child; if (rep.refine_none) rep.refine_none--;
                    for (size_t k = first_rec; k < n_cone_rec; k++) {
                        cone_rec[k].kept = 1; rep.cone_slits++; rep.cone_slit_edges += cone_rec[k].edges; rep.cone_slit_length += cone_rec[k].length;
                    }
                    if (c < nc_leaf) leaf_uv[c] = NULL;   /* its leaf has the old vertex count (a contact child has none) */
                } else if (n_cone_rec > first_rec) {
                    run.charts[c] = before; rep.cone_slits_undone += n_cone_rec-first_rec;
                    fprintf(stderr, "[layer assembly] cone slit (lqa17): chart %zu still outside after %zu slit(s): put back as it was\n", c,
                            n_cone_rec-first_rec);
                }
            }
            /* (lqa20) a piece of one chart that stays outside is dumped for analysis (layer_chart_<id>_outside.txt), and with
             * FIX_UNPLACE_OUTSIDE left out of the layout: an accepted chart outside the certificate refuses the whole slab at
             * the audit, an unplaced one is retained unresolved work (its faces stay in the run) */
            if (level < 0 && slit_level < 0) {
                AsmChart *O = run.charts+c;
                ala_dump_chart(dir, O, c, "outside", NULL, NULL);
                if (rep.fix_unplace_outside_on && O->placed_uv) {
                    size_t ocut = ala_unplace(&run, c, join, nr);   /* a piece of one chart: no join to another chart */
                    if (n_unplaced < cap_unplaced) unplaced[n_unplaced] = (AlaUnplaced){c, O->nf, 0, ocut, O->area3d, O->parent, 2};
                    n_unplaced++; rep.charts_unplaced++; rep.outside_unplaced++; rep.unplaced_area += O->area3d; rep.unplaced_joins_cut += ocut;
                    fprintf(stderr, "[layer assembly] outside (lqa20): chart %zu (%s, %zu faces, %.1f vox^2) is outside the chart certificate "
                            "after every attempt: left out of the layout (unplaced), for the user's review\n", c,
                            is_child ? "contact child" : "lone", O->nf, O->area3d);
                }
            } else if (ala_dump_wanted(c)) ala_dump_chart(dir, run.charts+c, c, "final", NULL, NULL);
        }
        rep.refine_seconds = ves_clock_sec()-refine_started;
        fprintf(stderr, "[layer assembly] refinement (lqa10): %zu pieces of one chart outside the certificate; inside after the unguarded "
                "solve %zu, refined x4 %zu, x16 %zu, x64 %zu (%zu faces added); %zu still outside, %zu errors; %zu free solves, %.1f s\n",
                rep.refine_candidates, rep.refine_levels[0], rep.refine_levels[1], rep.refine_levels[2], rep.refine_levels[3],
                rep.refine_added, rep.refine_none, rep.refine_errors, rep.refine_rounds, rep.refine_seconds);
        fprintf(stderr, "[layer assembly] cone slits (lqa17): %zu pieces of one chart (%zu of them contact children, lqa20) brought inside by "
                "%zu slit(s) (%zu edges, %.4g vox of tear inside the charts), %zu slit(s) put back with charts still outside\n",
                rep.cone_slit_charts, rep.cone_slit_children, rep.cone_slits, rep.cone_slit_edges, rep.cone_slit_length, rep.cone_slits_undone);
        snprintf(path, sizeof path, "%s/layer_cone_slits.csv", dir);   /* (lqa17) every slit, for the user's review */
        FILE *cf = fopen(path, "wb"); if (!cf) goto done;
        int cio = fputs("chart,slit,cone_vertex,source_vertex,angle_defect_deg,edges,length_vox,outcome,kind\n", cf) >= 0;   /* kind: lqa20 */
        for (size_t k = 0; k < n_cone_rec; k++)
            cio &= fprintf(cf, "%zu,%d,%zu,%d,%.6f,%zu,%.6g,%s,%s\n", cone_rec[k].chart, cone_rec[k].slit, cone_rec[k].vertex, cone_rec[k].vid,
                           cone_rec[k].defect*180/ALA_PI, cone_rec[k].edges, cone_rec[k].length, cone_rec[k].kept ? "kept" : "put_back",
                           cone_rec[k].child ? "contact_child" : "lone") >= 0;
        if (fclose(cf)) cio = 0;
        if (!cio) goto done;
    }
    /* (2026-11-18, lqa20) FIX_PACK_VALID: the region pack certifies every placed face and refuses the WHOLE layout for one
     * chart with a face that has no valid map (slab a's second pass on lqa19: contact child 687693; no audit after 6.7
     * hours).  Every placed chart is measured here as the pack will measure it, before the obligations and the tables; one
     * the pack would refuse is left out of the layout (unplaced: its faces stay in the run, the audit's unplaced source),
     * its joins cut.  VESUVIUS_LAYER_FIX_PACK_VALID=0 turns it off for an A/B. */
    rep.fix_pack_valid_on = ala_switch(getenv("VESUVIUS_LAYER_FIX_PACK_VALID"), ASM_LAYER_FIX_PACK_VALID);
    if (rep.fix_pack_valid_on) {
        double valid_started = ves_clock_sec();
        size_t found = ala_unplace_invalid(scratch, &run, join, nr, workers, dir, unplaced+(n_unplaced < cap_unplaced ? n_unplaced : cap_unplaced),
                                           n_unplaced < cap_unplaced ? cap_unplaced-n_unplaced : 0, &rep.unplaced_joins_cut, &rep.unplaced_area);
        n_unplaced += found; rep.charts_unplaced += found;
        fprintf(stderr, "[layer assembly] pack check (lqa20): %zu placed charts hold a face with no valid map and are left out of the layout; "
                "%zu charts left out so far (%.1f vox^2, %zu joins cut); %.1f s\n", found, rep.charts_unplaced, rep.unplaced_area,
                rep.unplaced_joins_cut, ves_clock_sec()-valid_started);
    }
    /* obligations: a joined relation is required.  Any other required relation
     * stands only where it already passes inside one group; else it is a
     * recorded tear (the user's policy, 2026-09-27), including one whose far
     * chart is not placed, so no missing chart fuses two pieces' regions. */
    double finalizing = ves_clock_sec();
    size_t *piece = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *piece);
    for (size_t c = 0; c < nc; c++) piece[c] = c;
    for (size_t i = 0; i < nr; i++) if (join[i]) {
        size_t a = apr_root(piece, (size_t)run.rels[i].a), b = apr_root(piece, (size_t)run.rels[i].b); if (a != b) piece[a > b ? a : b] = a < b ? a : b;
    }
    {
        AsmSeamMeasure *m = ARENA_CALLOC(scratch, nr ? nr : 1, sizeof *m);
        if (AsmField_measure_source_seams(&run, m)) goto done;
        for (size_t i = 0; i < nr; i++) {
            AsmRelation *r = run.rels+i;
            if (join[i]) { if (!(r->continuity & ASM_CONT_REQUIRED)) { r->continuity |= ASM_CONT_REQUIRED; rep.joins_required++; } continue; }
            if (r->a == r->b || !AsmField_relation_required(r)) continue;
            if (r->a < 0 || r->b < 0 || (size_t)r->a >= nc || (size_t)r->b >= nc) continue;
            int both = AsmChart_registered(run.charts+r->a) && AsmChart_registered(run.charts+r->b);
            if (both && apr_root(piece, (size_t)r->a) == apr_root(piece, (size_t)r->b) && m[i].pass) continue;
            r->flags |= ASM_REL_TORN; rep.torn++;
        }
    }
    /* the relation ledger: every relation between two charts, its class, the first grouping's decision and the end */
    {
        snprintf(path, sizeof path, "%s/layer_relations.csv", dir); FILE *lr = fopen(path, "wb"); if (!lr) goto done;
        int lio = fputs("relation,chart_a,chart_b,class,flags,continuity,corr_count,seam_len,first_decision,joined,torn,piece_a,piece_b\n", lr) >= 0;
        for (size_t i = 0; i < nr; i++) {
            const AsmRelation *r = run.rels+i;
            if (r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= nc || (size_t)r->b >= nc) continue;
            lio &= fprintf(lr, "%zu,%d,%d,%d,%u,%u,%d,%.3f,%d,%d,%d,%zu,%zu\n", i, r->a, r->b, ala_class(&run, r, leaf), r->flags, r->continuity,
                           r->corr_count, r->seam_len, decision[i], join[i], (r->flags & ASM_REL_TORN) != 0,
                           apr_root(piece, (size_t)r->a), apr_root(piece, (size_t)r->b)) >= 0;
        }
        if (fclose(lr)) lio = 0; if (!lio) goto done;
    }
    if (join_trace.seen) {   /* (JOIN_LEDGER) */
        if (ala_join_trace(&join_trace, join, "late", 0)) goto done;
        snprintf(path, sizeof path, "%s/layer_join_changes.csv", dir); FILE *jc = fopen(path, "wb"); if (!jc) goto done;
        int jio = fputs("relation,chart_a,chart_b,class,seam_len,stage,round,joined\n", jc) >= 0;
        for (size_t k = 0; k < join_trace.n; k++) {
            const AlaJoinChange *w = join_trace.row+k; const AsmRelation *R = run.rels+w->rel;
            jio &= fprintf(jc, "%zu,%d,%d,%d,%.5g,%s,%d,%d\n", w->rel, R->a, R->b, ala_class(&run, R, leaf), R->seam_len, w->stage, w->round, (int)w->now) >= 0;
        }
        if (fclose(jc)) jio = 0; if (!jio) goto done;
    }
    if (aside_st.limit > 0) {   /* (SET_ASIDE) every chart set aside, and the piece it ended in */
        int aio = !fclose(gaps_csv); gaps_csv = NULL; if (!aio) goto done;
        double *pa = ARENA_CALLOC(scratch, nc ? nc : 1, sizeof *pa);
        for (size_t c = 0; c < nc; c++) pa[apr_root(piece, c)] += ala_chart_area(&run, c);
        snprintf(path, sizeof path, "%s/layer_set_aside.csv", dir); FILE *as_csv = fopen(path, "wb"); if (!as_csv) goto done;
        aio = fputs("round,group,group_charts,group_area,group_left,group_parts,chart,cube,area,joins_cut,final_piece,final_piece_area\n", as_csv) >= 0;
        for (size_t k = 0; k < aside_st.n_row; k++) {
            const AlaAsideRow *w = aside_st.row+k; size_t end_piece = apr_root(piece, w->chart);
            aio &= fprintf(as_csv, "%d,%zu,%zu,%.6g,%.6g,%zu,%zu,%d,%.6g,%zu,%zu,%.6g\n", w->round, w->group, w->group_charts, w->t.total, w->t.left, w->t.parts,
                           w->chart, run.charts[w->chart].cube, run.charts[w->chart].area3d, w->joins_cut, end_piece, pa[end_piece]) >= 0;
        }
        if (fclose(as_csv)) aio = 0; if (!aio) goto done;
    }
    /* the contact split plan (asm_contact_split.h): the charts of refused joins that cross a contact, for the next
     * inventory to split */
    if (ASM_CONTACT_SPLIT) {
        size_t *croot = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *croot);
        for (size_t c = 0; c < nc; c++) croot[c] = apr_root(piece, c);
        if (AsmContactSplit_plan(scratch, &run, decision, croot, dir) < 0) goto done;
    }
    /* (2026-11-18, lqa22) the split ledger: every contact-split child and every trim child, what became of the seam between
     * it and the chart it was cut from, and the length of the cut (layer_split_children.csv; reporting only) */
    AlaSplitLedger split_ledger; memset(&split_ledger, 0, sizeof split_ledger);
    {
        size_t *sroot = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *sroot);
        for (size_t c = 0; c < nc; c++) sroot[c] = apr_root(piece, c);
        if (ala_split_ledger(scratch, &run, join, sroot, nc_leaf, dir, &split_ledger)) goto done;
        ala_split_ledger_log(&split_ledger);
    }
    /* the pieces, largest first: the selection reads this table */
    size_t n_pieces = 0; AlaPiece *pieces = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *pieces);
    {
        double *area = ARENA_CALLOC(scratch, nc ? nc : 1, sizeof *area); size_t *charts = ARENA_CALLOC(scratch, nc ? nc : 1, sizeof *charts);
        for (size_t c = 0; c < nc; c++) if (AsmChart_registered(run.charts+c)) { size_t r = apr_root(piece, c); area[r] += run.charts[c].area3d; charts[r]++; }
        for (size_t c = 0; c < nc; c++) if (charts[c]) pieces[n_pieces++] = (AlaPiece){area[c], charts[c], c};
        qsort(pieces, n_pieces, sizeof *pieces, ala_piece_order);
        snprintf(path, sizeof path, "%s/layer_pieces.csv", dir); FILE *pc = fopen(path, "wb"); if (!pc) goto done;
        int pio = fputs("rank,root_chart,charts,area\n", pc) >= 0;
        for (size_t k = 0; k < n_pieces; k++) pio &= fprintf(pc, "%zu,%zu,%zu,%.17g\n", k+1, pieces[k].root, pieces[k].charts, pieces[k].area) >= 0;
        if (fclose(pc)) pio = 0; if (!pio) goto done;
    }
    for(size_t c=0;c<nc;c++)piece[c]=apr_root(piece,c);
    if(afa_initial(&run,piece,dir,workers,raw,fibre,axis_path,&fibre_report))goto done;
    /* pack each piece as one frame (the finisher's pack), then the proposal and the audit */
    {
        size_t *frame = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *frame), *first = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *first);
        double **own = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *own);
        for (size_t c = 0; c < nc; c++) own[c] = run.charts[c].placed_uv;
        size_t faces = 0; for (size_t c = 0; c < nc; c++) faces += run.charts[c].nf;
        double pack_seconds = fmax(60, ASM_REPAIR_HIERARCHY_PACK_SEC_PER_MFACE*(double)faces/1e6);
        /* (2026-11-18, lqa20) FIX_PACK_VALID: a piece of one chart that the pack refuses (a chart the check above let
         * through) is left out of the layout and the rest packed again, at most ASM_LAYER_PACK_DROPS times; a chart of a
         * larger piece still refuses the layout, as before */
        for (int attempt = 0;; attempt++) {
            for (size_t c = 0; c < nc; c++) first[c] = SIZE_MAX;
            for (size_t c = 0; c < nc; c++) {
                frame[c] = c; if (!AsmChart_registered(run.charts+c)) continue;
                size_t r = apr_root(piece, c); if (first[r] == SIZE_MAX) first[r] = c; frame[c] = first[r];
            }
            Arena_T pack = Arena_new(); AsmField *packed = AsmField_new_pack(pack, &run); AnpStats ps; memset(&ps, 0, sizeof ps); ps.first_bad_chart = -1;
            int packed_ok = packed && apf_pack_mode_until(&run, packed, dir, !fibre_report.requested, ves_clock_sec()+pack_seconds, frame, &ps);
            for (size_t c = 0; c < nc; c++) {
                AsmChart *ch = run.charts+c; if (!ch->placed_uv || ch->placed_uv == own[c]) continue;
                if (own[c]) memcpy(own[c], ch->placed_uv, 2*ch->nv*sizeof *own[c]); else packed_ok = 0;
                ch->placed_uv = own[c];
            }
            Arena_dispose(&pack);
            if (packed_ok) break;
            size_t bad = ps.first_bad_chart >= 0 ? (size_t)ps.first_bad_chart : SIZE_MAX; int single = 0;
            if (rep.fix_pack_valid_on && attempt < ASM_LAYER_PACK_DROPS && bad < nc && ps.reason && AsmChart_registered(run.charts+bad) &&
                (!strcmp(ps.reason, "metric_regression") || !strcmp(ps.reason, "source_metric_failed"))) {
                single = 1;
                for (size_t c = 0; c < nc && single; c++) if (c != bad && AsmChart_registered(run.charts+c) && piece[c] == piece[bad]) single = 0;
            }
            fprintf(stderr, "[layer assembly] the pack refused the layout (%s, chart %d)%s\n", ps.reason ? ps.reason : "?", ps.first_bad_chart,
                    single ? ": a piece of one chart, left out of the layout (lqa20); packing again" : "");
            if (!single) goto done;
            AsmChart *B = run.charts+bad;
            ala_dump_chart(dir, B, bad, "unplaced", NULL, NULL);
            size_t cut = ala_unplace(&run, bad, join, nr);   /* a piece of one chart: it has no join to another chart */
            if (n_unplaced < cap_unplaced) unplaced[n_unplaced] = (AlaUnplaced){bad, B->nf, 0, cut, B->area3d, B->parent, 1};
            n_unplaced++; rep.charts_unplaced++; rep.pack_drops++; rep.unplaced_area += B->area3d; rep.unplaced_joins_cut += cut;
            /* its row leaves the pieces table (the selection reads layer_pieces.csv) */
            size_t kept_rows = 0; for (size_t k = 0; k < n_pieces; k++) if (pieces[k].root != piece[bad]) pieces[kept_rows++] = pieces[k];
            n_pieces = kept_rows;
            snprintf(path, sizeof path, "%s/layer_pieces.csv", dir); FILE *pc = fopen(path, "wb"); if (!pc) goto done;
            int pio = fputs("rank,root_chart,charts,area\n", pc) >= 0;
            for (size_t k = 0; k < n_pieces; k++) pio &= fprintf(pc, "%zu,%zu,%zu,%.17g\n", k+1, pieces[k].root, pieces[k].charts, pieces[k].area) >= 0;
            if (fclose(pc)) pio = 0; if (!pio) goto done;
        }
    }
    if (rep.fix_pack_valid_on || rep.fix_unplace_outside_on) {   /* (lqa20) every chart left out of the layout, for the user's review */
        snprintf(path, sizeof path, "%s/layer_unplaced_charts.csv", dir); FILE *uf = fopen(path, "wb"); if (!uf) goto done;
        int uio = fputs("chart,parent,faces,faces_without_valid_map,area,joins_cut,stage\n", uf) >= 0;
        for (size_t k = 0; k < n_unplaced && k < cap_unplaced; k++)
            uio &= fprintf(uf, "%zu,%d,%zu,%zu,%.17g,%zu,%s\n", unplaced[k].chart, (int)unplaced[k].parent, unplaced[k].faces, unplaced[k].invalid,
                           unplaced[k].area, unplaced[k].joins,
                           unplaced[k].where == 2 ? "outside_certificate" : unplaced[k].where ? "region_pack" : "pack_check") >= 0;
        if (fclose(uf)) uio = 0; if (!uio) goto done;
    }
    /* Measure the exact packed coordinates before the diagnostic checkpoint.
     * This pass cannot rotate or otherwise change any source UV. */
    if(afa_final(&run,piece,dir,workers,raw,fibre,axis_path,&fibre_report))goto done;
    run.repair_resume = NULL; run.repair_resume_size = 0;
    snprintf(path, sizeof path, "%s/proposal.asr", dir); if (AsmStore_write_run(path, &run)) goto done;
    AsmAuditStats audit; memset(&audit, 0, sizeof audit);
    if (AsmAudit_checkpoint_team(&run, dir, &audit, workers)) goto done;
    rep.finalize_seconds = ves_clock_sec()-finalizing; rep.wall_seconds = ves_clock_sec()-started;
    snprintf(path, sizeof path, "%s/layer_assembly.json", dir); FILE *js = fopen(path, "wb"); if (!js) goto done;
    char input_json[2048]; size_t wrote_at = 0;   /* a Windows path is not a valid JSON string as it stands */
    for (const char *q = input; *q && wrote_at+3 < sizeof input_json; q++) { if (*q == '\\' || *q == '"') input_json[wrote_at++] = '\\'; input_json[wrote_at++] = *q; }
    input_json[wrote_at] = 0;
    char culprits_json[16*ASM_LAYER_FIX_ROUNDS_MAX+1]; size_t cj = 0; culprits_json[0] = 0;   /* (lqa9) per round, FIX_PROGRESS */
    for (size_t r = 0; r < rep.fix_culprit_rounds && r < ASM_LAYER_FIX_ROUNDS_MAX; r++) {
        int w = snprintf(culprits_json+cj, sizeof culprits_json-cj, "%s%zu", r ? "," : "", rep.fix_culprits[r]);
        if (w < 0 || (size_t)w >= sizeof culprits_json-cj) break;
        cj += (size_t)w;
    }
    int okay = fprintf(js, "{\n  \"schema\":\"native-layer-assembly-v5\",\n  \"input\":\"%s\",\n  \"workers\":%d,\n  \"charts\":%zu,\n  \"certified_leaves\":%zu,\n  \"refused_leaves\":%zu,\n"
        "  \"candidates\":{\"cut\":%zu,\"join\":%zu,\"short\":%zu,\"weak\":%zu,\"layer_cut\":%zu,\"crosswrap\":%zu},\n"
        "  \"joined_first\":{\"cut\":%zu,\"join\":%zu,\"short\":%zu,\"weak\":%zu,\"layer_cut\":%zu,\"crosswrap\":%zu},\n"
        "  \"cycles\":%zu,\n  \"certified_folds\":%zu,\n  \"certified_fused\":%zu,\n  \"refused_stacked\":%zu,\n  \"refused_parity\":%zu,\n  \"stacked_pairs\":%zu,\n  \"groups\":%zu,\n  \"single_chart_groups\":%zu,\n"
        "  \"rounds\":%zu,\n  \"solves\":%zu,\n  \"failed_solves\":%zu,\n  \"overlap_cannot_links\":%zu,\n  \"relations_dropped\":%zu,\n  \"charts_detached\":%zu,\n"
        "  \"joins_made_required\":%zu,\n  \"tears\":%zu,\n  \"pieces\":%zu,\n",
        input_json, workers, rep.charts, rep.leaves, rep.leaf_failed, gs.candidates[0], gs.candidates[1], gs.candidates[2], gs.candidates[3],
        gs.candidates[4], gs.candidates[5], gs.joined[0], gs.joined[1], gs.joined[2], gs.joined[3], gs.joined[4], gs.joined[5], gs.cycles, gs.certified_folds, gs.certified_fused, gs.refused_stack, gs.refused_parity,
        gs.stacked_pairs, rep.groups, rep.singles,
        rep.rounds, rep.solves, rep.failed_solves, rep.split_links, rep.dropped_rels, rep.detached, rep.joins_required, rep.torn, n_pieces) >= 0;
    okay &= fprintf(js, "  \"eject\":{\"mode\":%d,\"first_grouping_passes\":%zu,\"charts\":%zu,\"area\":%.1f,\"unions\":%zu,\"refused\":%zu},\n",
                    eject_mode, ej_passes, ej_charts, ej_area, ej_unions, ej_refused) >= 0;
    if (climb.joins) okay &= fprintf(js, "  \"climb\":{\"joins\":%zu,\"measured\":%zu,\"nodes\":%zu,\"cubes\":%zu,\"no_candidates\":%zu,\"seconds\":%.3f},\n", climb.joins, climb.measured, climb.nodes, climb.cubes, climb.against, climb.seconds) >= 0;
    if (own_price.rounds) {
        okay &= fprintf(js, "  \"own_prices\":{\"rounds\":%d,\"least\":%g,\"joins\":%zu,\"pairs\":%zu,\"no_candidates\":%zu,\"seconds\":%.3f,\"mistaken\":[%.6g,%.6g,%.6g],\"mistaken_pairs\":[%.6g,%.6g,%.6g],\"told\":[", own_price.rounds, own_price.least, own_price.joins, own_price.pairs, own_price.against, own_price.seconds,
            own_price.miss[0], own_price.miss[1], own_price.miss[2], own_price.pairs_miss[0], own_price.pairs_miss[1], own_price.pairs_miss[2]) >= 0;
        for (int k = 0; k < own_price.rounds; k++) okay &= fprintf(js, "%s[%zu,%zu,%zu,%zu,%d,%.6g]", k ? "," : "", own_price.told[k], own_price.wrong[k], own_price.pairs_told[k], own_price.pairs_wrong[k], own_price.steps[k], own_price.moved[k]) >= 0;
        okay &= fprintf(js, "],\"coefficients\":[") >= 0; for (int k = 0; k < ALA_SELF_TERMS; k++) okay &= fprintf(js, "%s%.6g", k ? "," : "", ala_self_price.c[k]) >= 0;
        okay &= fprintf(js, "],\"medians\":[%.6g,%.6g,%.6g]},\n", ala_self_price.median[0], ala_self_price.median[1], ala_self_price.median[2]) >= 0;
    }
    if (place.stack > 0) okay &= fprintf(js, "  \"place\":{\"stack\":%g,\"beyond\":%g,\"joins\":%zu,\"opened\":%zu,\"pairs\":%zu,\"one_sheet_twice\":%zu,\"undecided\":%zu,"
        "\"no_outer_side\":%zu,\"still_too_close\":%zu,\"pitch\":%.6g,\"turn\":%d,\"cost\":[%lld,%lld],\"seconds\":%.3f,\"least_tie\":%g,\"weak_ties_opened\":%zu,\"groups_tied_on_again\":%d,\"tied_on_below\":%g,\"reach\":%g,\"odds_from_a_table\":%zu,\"no_candidates_by_the_table\":%zu,\"net\":%d,\"net_opened\":%zu},\n", place.stack, place.beyond, place.links,
        place.opened, place.pairs, place.twice, place.unsure, place.sideless, place.short_of, place.pitch, place.turn, (long long)place.cost[0], (long long)place.cost[1], place.seconds, place.least, place.weak, (int)place.attached, place.attach, place.reach, ala_given.known, ala_given.against, place.net, place.net_cut) >= 0;
    if (place.stack > 0 && ala_outward.u > 0) okay &= fprintf(js, "  \"outward\":{\"u\":%g,\"w\":%g,\"patches\":%zu,\"turned\":%zu,\"turned_area\":%.6g,\"area\":%.6g,\"pairs\":%zu,\"no_side_by_the_radius\":%zu,\"no_side_now\":%zu,\"levels\":%d,\"steps\":%d,\"seconds\":%.3f},\n",
        ala_outward.u, ala_outward.w, ala_outward.patches, ala_outward.turned, ala_outward.turned_area, ala_outward.area, ala_outward.pairs, ala_outward.unsure, ala_outward.now_unsure, ala_outward.levels, ala_outward.steps, ala_outward.seconds) >= 0;
    if (place.zone_done) {   /* (2026-12-26, ZONES) */
        okay &= fprintf(js, "  \"zones\":{\"k\":%g,\"turns\":%g,\"height\":%g,\"lean\":%g,\"rounds_at_most\":%d,\"settled\":%s,\"rounds\":[", place.zone, place.zone_turns, place.zone_height, place.zone_lean, place.zone_rounds, place.zone_settled ? "true" : "false") >= 0;
        for (int k = 0; k < place.zone_done; k++) { const AlaZone *r = place.zone_at+k; okay &= fprintf(js, "%s{\"one_turn_apart\":%zu,\"two_turns_apart\":%zu,\"price\":[%.6g,%.6g,%.6g],\"patches_moved\":%zu,\"area_moved\":%.6g,\"joins_not_in_force\":%zu}", k ? "," : "", r->one, r->two, r->least, r->mean, r->most, r->moved, r->share, r->refused) >= 0; }
        okay &= fputs("]},\n", js) >= 0;
    }
    if (place.second_done) {
        okay &= fprintf(js, "  \"second\":{\"x\":%g,\"half\":%g,\"rounds_at_most\":%d,\"settled\":%s,\"rounds\":[", place.second, place.second_half, place.second_rounds, place.second_at[place.second_done-1].dearer ? "false" : "true") >= 0;
        for (int k = 0; k < place.second_done; k++) okay &= fprintf(js, "%s{\"pairs\":%zu,\"places\":%zu,\"dearer\":%zu,\"patches_moved\":%zu,\"joins_not_in_force\":%zu}", k ? "," : "", place.second_at[k].pairs, place.second_at[k].places, place.second_at[k].dearer, place.second_at[k].moved, place.second_at[k].refused) >= 0;
        okay &= fprintf(js, "]},\n") >= 0;
    }
    if (names.rows) okay &= fprintf(js, "  \"numbers_from_a_table\":{\"rows\":%zu,\"named\":%zu,\"missing\":%zu,\"joins\":%zu,\"no_candidates\":%zu,\"to_another_group\":%zu,\"to_another_number\":%zu},\n",
        names.rows, names.named, names.missing, names.joins, names.against, names.apart, names.turned) >= 0;
    if (ala_order_mode || recut_passes) okay &= fprintf(js, "  \"regroup\":{\"order\":%d,\"recut_passes\":%d,\"passes\":%zu,\"pairs\":%zu,\"cut\":%zu,\"charts\":%zu,\"glued\":%zu,"
        "\"refused_before\":%.6g,\"refused_after\":%.6g,\"size_before\":%.6g,\"size_after\":%.6g,\"first_size\":%.6g,\"seconds\":%.3f},\n", ala_order_mode, recut_passes,
        recut.passes, recut.taken, recut.cut, recut.charts, recut.glued, recut.before, recut.after, recut.size_before, recut.size_after, first_size, recut.seconds) >= 0;
    if (class_max < 5) okay &= fprintf(js, "  \"ordinary_first\":{\"class_max\":%d,\"left_out\":{\"join\":%zu,\"short\":%zu,\"weak\":%zu,\"layer_cut\":%zu,"
        "\"crosswrap\":%zu},\"contact_child_rejoins\":%zu},\n", class_max, class_left[1], class_left[2], class_left[3], class_left[4], class_left[5],
        class_children) >= 0;   /* (2026-12-24) */
    if (trim_band_on) okay &= fprintf(js, "  \"trimmed_charts_measured_short\":%zu,\n", trim_band_all) >= 0;
    if (fix_clear) okay &= fprintf(js, "  \"overlaps_gone_before_the_cut\":%zu,\n  \"overlaps_left_within_the_bound\":%zu,\n", fix_cleared, fix_cleared_left) >= 0;
    if (ala_follow_trim_on) okay &= fputs("  \"follow_up_leaves_overlaps_to_the_trim\":true,\n", js) >= 0;   /* (2026-12-25, FOLLOW_TRIM) */
    if (ala_trim_share != ASM_LAYER_FIX_TRIM_MAX_FRACTION) okay &= fprintf(js, "  \"overlap_share_left_to_the_trim\":%.17g,\n  \"trim_may_leave\":%.17g,\n", ala_trim_share, ala_trim_rest) >= 0;   /* (2026-12-25, TRIM_SHARE) */
    if (ala_pose_on) okay &= fprintf(js, "  \"rigid_fit_at_once\":{\"groups\":%zu,\"charts\":%zu,\"seams\":%zu,\"open_in_the_seed\":%zu,\"open_after\":%zu,\"apart_vox\":%.17g,"
        "\"left_out_of_the_flattening\":%zu,\"of_those_closed_by_it\":%zu,\"unsolved\":%zu,\"ended_at_the_step_limit\":%zu,\"groups_too_small\":%zu,\"groups_out_of_order\":%zu,\"seconds\":%.3f},\n",
        ala_pose_total.groups, ala_pose_total.charts, ala_pose_total.seams, ala_pose_total.open_before, ala_pose_total.open_after, ala_pose_apart,
        ala_pose_total.apart, ala_pose_total.closed_later, ala_pose_total.unsolved, ala_pose_total.capped, ala_pose_total.small, ala_pose_total.unordered, ala_pose_total.seconds) >= 0;   /* (2026-12-25, POSE) */
    if (ala_blocks_min > 0) okay &= fprintf(js, "  \"neighbourhoods\":{\"from_vertices\":%.17g,\"size\":%.17g,\"groups\":%zu,\"again\":%zu,\"unfinished\":%zu,\"refused\":%zu,\"passes\":%zu,\"solves\":%zu,"
        "\"solved\":%zu,\"with_charts_that_kept_their_shape\":%zu,\"such_charts\":%zu,\"left_as_they_were\":%zu,\"seconds\":%.3f},\n", ala_blocks_min, ala_blocks_size, ala_blocks_total.groups, ala_blocks_total.again, ala_blocks_total.unfinished,
        ala_blocks_total.failed, ala_blocks_total.passes, ala_blocks_total.blocks, ala_blocks_total.free_stood, ala_blocks_total.along, ala_blocks_total.charts_along, ala_blocks_total.kept, ala_blocks_total.seconds) >= 0;   /* (2026-12-25, BLOCKS) */
    if (ala_level_weight > 0) okay &= fprintf(js, "  \"level\":{\"weight\":%.17g,\"solves\":%zu,\"rms_vox_before\":%.6g,\"rms_vox_after\":%.6g},\n", ala_level_weight, ala_level_total.groups,
        ala_level_total.area > 0 ? sqrt(ala_level_total.before/ala_level_total.area) : 0, ala_level_total.area > 0 ? sqrt(ala_level_total.after/ala_level_total.area) : 0) >= 0;   /* (2026-12-25, LEVEL) */
    if (ala_firm_rounds) okay &= fprintf(js, "  \"firm\":{\"at_most\":%d,\"groups\":%zu,\"stood\":%zu,\"rounds\":%zu,\"steps\":%zu},\n", ala_firm_rounds, ala_firm_total.groups, ala_firm_total.stood,
        ala_firm_total.rounds, ala_firm_total.steps) >= 0;   /* (2026-12-25, FIRM) */
    if (ala_rejoin_least > 0) okay &= fprintf(js, "  \"rejoin\":{\"least\":%.17g,\"share\":%.17g,\"passes\":%d,\"open_joins\":%zu,\"motions\":%zu,\"with_the_evidence\":%zu,\"covering_each_other\":%zu,\"covering_when_merged\":%zu,\"merges\":%zu,"
        "\"loops_closed\":%zu,\"loops_open\":%zu,\"joins_closed\":%zu,\"joins_that_stayed\":%zu,\"joins_lost\":%zu,\"sheets_put_back\":%zu,\"their_joins_put_back\":%zu,\"seconds\":%.3f},\n", ala_rejoin_least, ala_rejoin_share, rejoin.pass, rejoin.candidates,
        rejoin.links, rejoin.enough, rejoin.pair, rejoin.sheets, rejoin.merged, rejoin.loops, rejoin.loops_open, rejoin.joins, rejoin.stayed, rejoin.cut, rejoin.undone, rejoin.undone_joins, rejoin.seconds) >= 0;   /* (2026-12-26, REJOIN) */
    if (ala_carry_on) okay &= fprintf(js, "  \"carry_on\":{\"solved_again\":%zu,\"pairs_waited\":%zu,\"unfinished\":%zu,\"open_seams_kept\":%zu,\"kept_late\":%zu,\"open_seams_cut_late\":%zu},\n",
        carry_all.waited, carry_all.pairs, carry_all.unfinished, carry_all.seams_kept, carry_all.late, carry_all.late_seams) >= 0;   /* (2026-12-25, CARRY_ON) */
    if (ala_warm_fail != ASM_LAYER_SOURCE_WARM_SEAM_FAIL) okay &= fprintf(js, "  \"warm_start_open_share\":%.17g,\n", ala_warm_fail) >= 0;
    if (ala_source_steps[0] != ASM_LAYER_SLIM_ITERS || ala_source_steps[1] != ASM_LAYER_SOURCE_SLIM_ITERS) okay &= fprintf(js, "  \"test_steps\":[%d,%d],\n", ala_source_steps[0], ala_source_steps[1]) >= 0;
    if (free_trim_on) okay &= fprintf(js, "  \"free_trim\":{\"solves\":%zu,\"kept_without_a_cut\":%zu,\"pairs\":%zu,\"pairs_cleared\":%zu,\"charts_trimmed\":%zu,\"faces\":%zu,"
        "\"area\":%.6g,\"charts_restored\":%zu},\n", free_trim.tried, free_trim.spared, free_trim.pairs, free_trim.cleared, free_trim.charts, free_trim.faces,
        free_trim.area, free_trim.back) >= 0;   /* (2026-12-24, FREE_TRIM) */
    if (aside_st.limit > 0) {   /* (2026-12-24) */
        okay &= fprintf(js, "  \"set_aside\":{\"limit\":%.17g,\"gap_vox\":%.17g,\"stages\":%d", aside_st.limit, aside_st.gap, aside_st.stages) >= 0;
        for (int s = 0; s < 2; s++) {
            const AlaAsideCount *an = s ? &aside_st.fix : &aside_st.glue;
            okay &= fprintf(js, ",\n    \"%s\":{\"groups\":%zu,\"kept\":%zu,\"beyond_share\":%zu,\"with_pairs_apart\":%zu,\"copies_waited\":%zu,\"pairs_copy\":%zu,"
                            "\"pairs_apart\":%zu,\"charts\":%zu,\"area\":%.6g,\"left_main_part\":%.6g,\"kept_area\":%.6g,\"joins_cut\":%zu,\"fell_into_parts\":%zu}",
                            s ? "qualification" : "rounds", an->groups, an->kept, an->over, an->apart_groups, an->waiting_groups, an->copies, an->apart,
                            an->charts, an->area, an->left, an->kept_area, an->joins_cut, an->split_groups) >= 0;
        }
        okay &= fputs("},\n", js) >= 0;
    }
    okay &= fputs("  \"largest_pieces\":[", js) >= 0;
    for (size_t k = 0; k < n_pieces && k < 40; k++) okay &= fprintf(js, "%s%.1f", k ? "," : "", pieces[k].area) >= 0;
    okay &= fputs("],\n  \"split_ledger\":", js) >= 0;   /* (lqa22) */
    okay &= ala_split_ledger_json(js, &split_ledger, ",\n");
    okay &= fprintf(js, "  \"after_glue\":{\"metric_charts\":%zu,\"overlap_pairs\":%zu,\"overlap_area\":%.6g,\"self_overlap_pairs\":%zu,\"self_overlap_area\":%.6g},\n"
        "  \"uncertified_leaves\":%zu,\n  \"follow_up\":{\"groups_polished\":%zu,\"reverted_to_glue\":%zu,\"charts_evicted\":%zu,\"metric_charts_left\":%zu},\n"
        "  \"lone_charts\":{\"solved_alone\":%zu,\"kept_leaf\":%zu,\"outside_metric_band\":%zu,\"self_overlap_area\":%.6g},\n"
        "  \"overlap_min_cuts\":{\"pairs_separated\":%zu,\"joins_cut\":%zu,\"price\":%.6g},\n"
        "  \"winding_cuts\":{\"groups\":%zu,\"joins_cut\":%zu,\"price\":%.6g},\n  \"unmeasured_contact_pairs\":%zu,\n"
        "  \"child_rejoin\":{\"on\":%d,\"guard_fused_walls\":%zu,\"guard_rejoin_dependent\":%zu,\"guard_rejoins_cut\":%zu},\n"
        "  \"fused_wall_cut\":{\"fused_walls\":%zu,\"pairs_separated\":%zu,\"joins_cut\":%zu,\"price\":%.6g},\n"
        "  \"final_fused_cut\":{\"on\":%d,\"pieces_judged\":%zu,\"fused_walls\":%zu,\"audit_view_fused_walls\":%zu,\"pairs_separated\":%zu,\"joins_cut\":%zu,\"price\":%.6g,\"passes\":%d},\n"
        "  \"trim_children\":{\"children\":%zu,\"faces\":%zu,\"area\":%.6g},\n"
        "  \"qualification\":{\"rounds\":%zu,\"charts_cut_out\":%zu,\"area_cut_out\":%.6g,\"piece_solves\":%zu,\"reverted\":%zu,\"left_metric_charts\":%zu,\"left_overlap_pairs\":%zu,\"left_overlap_area\":%.6g,"
        "\"slivers\":%d,\"separate\":%d,\"sliver_charts_resolved\":%zu,\"separation_links\":%zu,\"separated_pairs\":%zu,\"separation_joins_cut\":%zu,\"separation_price\":%.6g,\"band10\":%d,\"band10_charts\":%zu,\"fix_iters\":%d,\"barrier_audit\":%d,\"barrier_charts\":%zu,\"relax\":%d,\"relax_moves\":%zu,\"relax_bad_before\":%zu,\"relax_bad_after\":%zu,\"child_solve\":%d,\"children_solved\":%zu,\"children_inside\":%zu,\"children_kept\":%zu,\"children_retried\":%zu,\"children_retry_inside\":%zu,\"progress\":%d,\"rounds_max\":%d,\"culprits\":[%s],\"follow_measure\":%d,\"follow_dropped\":%zu,\"follow_listed\":%zu,\"follow_shares\":%zu,"
        "\"refine\":%d,\"refine_candidates\":%zu,\"refine_unguarded\":%zu,\"refine_x4\":%zu,\"refine_x16\":%zu,\"refine_x64\":%zu,\"refine_faces_added\":%zu,\"refine_outside\":%zu,\"refine_errors\":%zu,\"refine_free_solves\":%zu,"
        "\"free_pieces_on\":%d,\"free_pieces\":%zu,\"free_pieces_kept\":%zu,\"free_charts_fixed\":%zu,\"free_piece_solves\":%zu,"
        "\"glued_refine\":%d,\"glued_x4\":%zu,\"glued_x16\":%zu,\"glued_x64\":%zu,\"glued_charts\":%zu,\"glued_faces_added\":%zu,\"glued_errors\":%zu,"
        "\"reseed\":%d,\"reseed_kept\":%zu,\"reseed_chart_fits\":%zu,\"reseed_refused\":%zu,\"reseed_rms_kept\":%.17g,\"reseed_rms_put_back\":%.17g,"
        "\"free_separate\":%d,\"free_sep_pieces\":%zu,\"free_sep_pairs\":%zu,\"free_sep_joins_cut\":%zu,"
        "\"last_cut\":%d,\"last_cut_rounds\":%zu,\"last_cut_seams_cut\":%zu,\"last_cut_kept\":%zu,\"last_cut_undone\":%zu,"
        "\"last_cut_multi_rounds\":%zu,\"targeted_refine\":%d,\"targeted_skipped\":%zu,\"targeted_kept_level\":%zu,"
        "\"last_cut_rejoin\":%d,\"last_cut_rejoin_trials\":%zu,\"last_cut_rejoined\":%zu,"
        "\"lone_recheck\":%d,\"lone_rechecked\":%zu,\"lone_recheck_bad\":%zu,\"cone_slit\":%d,\"cone_slit_charts\":%zu,\"cone_slits\":%zu,"
        "\"cone_slit_edges\":%zu,\"cone_slit_length\":%.17g,\"cone_slits_undone\":%zu,"
        "\"keep_reverted\":%d,\"free_kept_reverted\":%zu,\"last_cut_freed_seams\":%zu,\"last_cut_failing_seams\":%zu,"
        "\"last_cut_lone_bad\":%zu,\"last_cut_rejoin_skipped\":%zu,\"last_cut_unfitted_seams\":%zu,"
        "\"child_seed\":%d,\"child_seed_invalid\":%zu,\"child_seed_leaf\":%zu,\"child_seed_source\":%zu,\"child_seed_left\":%zu,"
        "\"child_seed_forced\":%zu,\"child_slit\":%d,\"cone_slit_children\":%zu,\"pack_valid\":%d,\"charts_unplaced\":%zu,"
        "\"unplaced_area\":%.17g,\"unplaced_joins_cut\":%zu,\"pack_drops\":%zu,\"unplace_outside\":%d,\"outside_unplaced\":%zu},\n"
        "  \"audit\":{\"continuity_components\":%zu,\"largest_connected_area\":%.17g,\"coverage\":%.17g,\"strict_bad_faces\":%zu,\"bad_metric_charts\":%zu,"
        "\"overlapping_triangle_pairs\":%zu,\"overlap_area\":%.9g,\"unresolved_present_repair_seams\":%zu,\"geometry_qualified\":%s},\n"
        "  \"seconds\":{\"prepare\":%.3f,\"group\":%.3f,\"solve\":%.3f,\"follow_up\":%.3f,\"qualification\":%.3f,\"lone\":%.3f,\"largest_group\":%.3f,\"finalize\":%.3f,\"wall\":%.3f},\n"
        "  \"constants\":{\"stack_hits\":%d,\"stack_vox\":%.17g,\"overlap_vox\":%.17g,\"overlap_fraction\":%.17g,\"seam_weight\":%.17g,\"slim_iters\":%d,"
        "\"slim_tolerance\":%.17g,\"proximal\":%.17g,\"pose_sweeps\":%d,\"rounds\":%d,\"polish_rounds\":%d,\"polish_iters\":%d,\"polish_tolerance\":%.17g,"
        "\"evict_area\":%.17g,\"solo_iters\":%d,\"solo_tolerance\":%.17g,\"fix_rounds\":%d,\"fix_face_band\":%.17g,\"fix_face_weight\":%.17g,\"fix_metric_round\":%d}\n}\n",
        rep.metric_charts, rep.deferred_pairs, rep.deferred_area, rep.self_pairs, rep.self_area,
        rep.uncertified_leaves, rep.polished, rep.polish_reverted, rep.evicted, rep.metric_charts,
        rep.solo_solved, rep.solo_kept, rep.solo_metric, rep.solo_self_area,
        rep.mincut_pairs, rep.mincut_rels, rep.mincut_capacity, rep.winding_groups, rep.winding_cut, rep.winding_price, rep.unmeasured_pairs,
        ala_child_rejoin == 1, rep.guard_fused, rep.guard_dependent, rep.guard_cut,
        rep.fused_cut_walls, rep.fused_cut_pairs, rep.fused_cut_rels, rep.fused_cut_price,
        rep.final_on && wp, rep.final_judged, rep.final_walls, rep.final_audit_walls, rep.final_pairs, rep.final_rels, rep.final_price,
        rep.final_passes,
        rep.shed_children, rep.shed_faces, rep.shed_area,
        rep.fix_rounds, rep.fix_cut, rep.fix_cut_area, rep.fix_solved, rep.fix_reverted, rep.fix_left_metric, rep.fix_left_pairs, rep.fix_left_overlap,
        rep.fix_slivers_on, rep.fix_separate_on, rep.fix_sliver_charts, rep.fix_sep_links, rep.fix_sep_pairs, rep.fix_sep_rels, rep.fix_sep_price,
        rep.fix_band10_on, rep.fix_band10_charts, ASM_LAYER_FIX_ITERS, rep.fix_barrier_on, rep.fix_barrier_charts,
        rep.fix_relax_on, rep.fix_relax_moves, rep.fix_relax_bad_before, rep.fix_relax_bad_after,
        rep.fix_child_on, rep.fix_child_solved, rep.fix_child_inside, rep.fix_child_kept, rep.fix_child_retried, rep.fix_child_retry_inside,
        rep.fix_progress_on, ASM_LAYER_FIX_ROUNDS_MAX, culprits_json, rep.follow_measure_on, rep.follow_dropped, rep.follow_listed, rep.follow_shares,
        rep.fix_refine_on, rep.refine_candidates, rep.refine_levels[0], rep.refine_levels[1], rep.refine_levels[2], rep.refine_levels[3],
        rep.refine_added, rep.refine_none, rep.refine_errors, rep.refine_rounds,
        rep.fix_free_pieces_on, rep.free_pieces, rep.free_pieces_kept, rep.free_charts_fixed, rep.free_rounds,
        rep.fix_glued_refine_on, rep.glued_kept[1], rep.glued_kept[2], rep.glued_kept[3], rep.glued_charts, rep.glued_added, rep.glued_errors,
        rep.fix_reseed_on, rep.reseed_kept, rep.reseed_charts, rep.reseed_refused, rep.reseed_rms_kept, rep.reseed_rms_back,
        rep.fix_free_separate_on, rep.free_sep_pieces, rep.free_sep_pairs, rep.free_sep_rels,
        rep.fix_last_cut_on, rep.last_cut_rounds, rep.last_cut_rels, rep.last_cut_kept, rep.last_cut_undone,
        rep.last_cut_multi_rounds, rep.fix_targeted_refine_on, rep.targeted_skipped, rep.targeted_kept_level,
        rep.fix_last_cut_rejoin_on, rep.last_cut_rejoin_trials, rep.last_cut_rejoined,
        rep.fix_lone_recheck_on, rep.lone_rechecked, rep.lone_recheck_bad, rep.fix_cone_slit_on, rep.cone_slit_charts, rep.cone_slits,
        rep.cone_slit_edges, rep.cone_slit_length, rep.cone_slits_undone,
        rep.fix_keep_reverted_on, rep.free_kept_reverted, rep.last_cut_freed_seams, rep.last_cut_fail_seams, rep.last_cut_lone_bad,
        rep.last_cut_rejoin_skipped, rep.last_cut_unfitted_seams,
        rep.fix_child_seed_on, rep.child_seed_invalid, rep.child_seed_leaf, rep.child_seed_source, rep.child_seed_left,
        rep.child_seed_forced, rep.fix_child_slit_on, rep.cone_slit_children, rep.fix_pack_valid_on, rep.charts_unplaced,
        rep.unplaced_area, rep.unplaced_joins_cut, rep.pack_drops, rep.fix_unplace_outside_on, rep.outside_unplaced,
        audit.continuity_components, audit.largest_connected_area, audit.source_area > 0 ? audit.represented_area/audit.source_area : 0,
        audit.strict_bad_faces, audit.bad_metric_charts, audit.overlapping_pairs, audit.overlap_area, audit.unresolved_present_repair_seams,
        audit.geometry_qualified ? "true" : "false", rep.prepare_seconds, rep.group_seconds, rep.solve_seconds, rep.polish_seconds,
        rep.fix_seconds, rep.solo_seconds, rep.largest_group_seconds, rep.finalize_seconds, rep.wall_seconds, ASM_LAYER_STACK_HITS, (double)ASM_LAYER_STACK_VOX,
        (double)ASM_LAYER_OVERLAP_VOX, (double)ASM_LAYER_OVERLAP_FRACTION, (double)ASM_LAYER_SEAM_WEIGHT, ASM_LAYER_SLIM_ITERS,
        (double)ASM_LAYER_SLIM_TOLERANCE, (double)ASM_LAYER_PROXIMAL, ASM_LAYER_POSE_SWEEPS, ASM_LAYER_ROUNDS, polish_rounds,
        ASM_LAYER_POLISH_ITERS, (double)ASM_LAYER_POLISH_TOLERANCE, (double)ASM_LAYER_EVICT_AREA, ASM_LAYER_SOLO_ITERS,
        (double)ASM_LAYER_SOLO_TOLERANCE, ASM_LAYER_FIX_ROUNDS, (double)ASM_LAYER_FIX_FACE_BAND, (double)ASM_LAYER_FIX_FACE_WEIGHT,
        ASM_LAYER_FIX_METRIC_ROUND) >= 0;
    if (fclose(js)) okay = 0;
    fprintf(stderr, "[layer assembly] %zu pieces (largest %.0f vox^2; top:", n_pieces, n_pieces ? pieces[0].area : 0);
    for (size_t k = 0; k < n_pieces && k < 24; k++) fprintf(stderr, " %.0fk", pieces[k].area/1000);
    fprintf(stderr, "), %zu tears, coverage %.3f%%; follow-up pass: %zu groups polished, %zu charts evicted, %zu charts still outside the metric band; "
            "audit: %zu strict faces, %zu overlapping pairs, geometry %s; %.1f s (prepare %.1f, glue %.1f, follow-up %.1f, qualification %.1f, lone %.1f, finalize %.1f)\n",
            rep.torn, audit.source_area > 0 ? 100*audit.represented_area/audit.source_area : 0, rep.polished, rep.evicted, rep.metric_charts,
            audit.strict_bad_faces, audit.overlapping_pairs, audit.geometry_qualified ? "PASS" : "UNQUALIFIED", rep.wall_seconds, rep.prepare_seconds,
            rep.solve_seconds, rep.polish_seconds, rep.fix_seconds, rep.solo_seconds, rep.finalize_seconds);
    if (!okay) goto done;
    if(!ala_audit_allows_continuation(&audit,proposal_only)) {
        fprintf(stderr,"[layer assembly] final geometry audit refused continuation; diagnostic proposal retained, selection and fill not started\n");
        goto done;
    }
    if(fibre_report.requested && !fibre_report.qualified && !proposal_only){
        fprintf(stderr,"[layer assembly] initial fibre frame measured but absolute local alignment remains unqualified; diagnostic proposal retained\n");
        goto done;
    }
    /* the selection (the user, 2026-10-20: "a small (<20) ... selection of components"): the largest
     * ASM_LAYER_SELECT_PIECES pieces, by the finisher's own minimum-piece rule, audited on their own */
    if (!proposal_only && n_pieces) {
        size_t keep = n_pieces < ASM_LAYER_SELECT_PIECES ? n_pieces : ASM_LAYER_SELECT_PIECES;
        double minimum = keep < n_pieces ? .5*(pieces[keep-1].area+pieces[keep].area) : 0;
        double kept = 0; for (size_t k = 0; k < keep; k++) kept += pieces[k].area;
        double represented = audit.represented_area;
        /* The proposal and audit are committed. Selection and fill each read
         * their own checkpoint; retaining the full assembly here duplicates
         * all source geometry during those independent stages. Only these
         * scalar summaries survive the handoff. Arena_dispose clears its
         * handle, so the shared error path must also accept released arenas. */
        Arena_dispose(&scratch); Arena_dispose(&arena);
        memset(&run, 0, sizeof run); pieces = NULL;
        fprintf(stderr, "[layer assembly] released assembly geometry before selection\n");
        char selection[2048], proposal[2048];
        snprintf(selection, sizeof selection, "%s/selection", dir); snprintf(proposal, sizeof proposal, "%s/proposal.asr", dir);
        double selecting = ves_clock_sec();
        if (AsmRepair_min_piece_case(proposal, selection, minimum, NULL)) { fprintf(stderr, "[layer assembly] the selection failed\n"); goto done; }
        fprintf(stderr, "[layer assembly] selection: the %zu largest pieces (%.2fM vox^2, %.1f%% of the placed area; minimum %.0f vox^2) in %s, %.1f s\n",
                keep, kept/1e6, represented > 0 ? 100*kept/represented : 0, minimum, selection, ves_clock_sec()-selecting);
        /* the selection's holes, for its renders (beside the export, never in it) */
        char selected[2048]; snprintf(selected, sizeof selected, "%s/proposal.asr", selection);
        if (AsmRepair_layer_fill_case(selected, selection)) { fprintf(stderr, "[layer assembly] the selection's hole fill failed\n"); goto done; }
    }
    if (proposal_only) fprintf(stderr, "[layer assembly] proposal-only: full proposal and audit complete; selection and fill skipped\n");
    rc = 0;
done:
    if (threads_set) AsmField_threads(threads);
    if (leaves) fclose(leaves); if (groups_csv) fclose(groups_csv); if (contacts_csv) fclose(contacts_csv); if (bad_csv) fclose(bad_csv);
    if (gaps_csv) fclose(gaps_csv);
    if (rejoin.csv) fclose(rejoin.csv); if (rejoin.open) Arena_dispose(&rejoin.keep);
    free(extra); free(ov_key); free(ov_area); free(sheds); free(aside_st.row); free(join_trace.row);
    if (scratch) Arena_dispose(&scratch); if (arena) Arena_dispose(&arena); return rc;
}

/* (2026-11-18, lqa22) The split ledger of a STORED layer assembly (its proposal.asr), for a result made before the engine
 * wrote one.  trim_children: the "trim_children":{"children":N} of the layer_assembly.json beside the proposal (the run's
 * last N charts are the trims' children).  A relation is closed when it is required and not torn; the pieces are the
 * components of those.  Writes <dir>/layer_split_children.csv and <dir>/layer_split_ledger.json.  Reads the run only. */
int AsmRepair_layer_split_ledger_case(const char *input, const char *dir, long trim_children)
{
    AsmRun run; memset(&run, 0, sizeof run); run.arena = Arena_new(); int rc = -1;
    if (!input || !dir || trim_children < 0 || AsmStore_read_run(input, &run)) {
        fprintf(stderr, "[layer split ledger] cannot read %s\n", input ? input : "(null)"); goto done;
    }
    size_t nc = run.n_charts;
    if ((size_t)trim_children > nc) { fprintf(stderr, "[layer split ledger] %ld trim children of %zu charts\n", trim_children, nc); goto done; }
    size_t *root = ARENA_ALLOC(run.arena, (nc ? nc : 1)*sizeof *root);
    for (size_t c = 0; c < nc; c++) root[c] = c;
    for (size_t i = 0; i < run.n_rels; i++) {
        const AsmRelation *r = run.rels+i;
        if (r->a < 0 || r->b < 0 || (size_t)r->a >= nc || (size_t)r->b >= nc || r->a == r->b || !AsmField_relation_required(r)) continue;
        if (!AsmChart_registered(run.charts+r->a) || !AsmChart_registered(run.charts+r->b)) continue;
        size_t a = apr_root(root, (size_t)r->a), b = apr_root(root, (size_t)r->b); if (a != b) root[a > b ? a : b] = a < b ? a : b;
    }
    for (size_t c = 0; c < nc; c++) root[c] = apr_root(root, c);
    if (trim_children && AsmContactSplit_mark_trims(&run, (size_t)trim_children)) {   /* (lqa23) the flags decide */
        fprintf(stderr, "[layer split ledger] the last %ld charts are not all contact children of earlier charts\n", trim_children); goto done;
    }
    AlaSplitLedger s;
    if (ala_split_ledger(run.arena, &run, NULL, root, nc, dir, &s)) goto done;
    ala_split_ledger_log(&s);
    char path[2048]; snprintf(path, sizeof path, "%s/layer_split_ledger.json", dir);
    FILE *js = fopen(path, "wb"); if (!js) goto done;
    int ok = fprintf(js, "{\n  \"schema\":\"layer-split-ledger-v1\",\n  \"charts\":%zu,\n  \"trim_children_given\":%ld,\n  \"split_ledger\":", nc,
                     trim_children) >= 0;
    ok &= ala_split_ledger_json(js, &s, "\n}\n");
    if (fclose(js)) ok = 0;
    rc = ok ? 0 : -1;
done:
    Arena_dispose(&run.arena);
    return rc;
}

int AsmRepair_layer_assembly_case(const char *input, const char *dir, int workers)
{ return ala_assembly_case(input, dir, workers, 0,NULL,NULL,NULL); }

int AsmRepair_layer_assembly_proposal_case(const char *input, const char *dir, int workers)
{ return ala_assembly_case(input, dir, workers, 1,NULL,NULL,NULL); }

int AsmRepair_layer_assembly_evidence_case(const char *input,const char *dir,int workers,int proposal_only,
                                           const char *raw,const char *fibre,const char *axis)
{ return ala_assembly_case(input,dir,workers,proposal_only,raw,fibre,axis); }

/* ---- the stacked refusals under the stacked-layer certificate (diagnostics) ---- */








int AsmRepair_layer_stack_audit_case(const char *inventory, const char *run_dir, const char *out_prefix)
{
    if (!inventory || !run_dir || !out_prefix) return -1;
    Arena_T arena = Arena_new(), scratch = Arena_new(); AsmRun run = {0}; run.arena = arena; int rc = -1; char path[2048];
    AhbLedger cut_ledger; memset(&cut_ledger, 0, sizeof cut_ledger);
    AsmRecertStats recert; memset(&recert, 0, sizeof recert); AsmRegateStats regate; memset(&regate, 0, sizeof regate);
    FILE *in = NULL, *rel_out = NULL, *pair_out = NULL; AsmWinding w; memset(&w, 0, sizeof w); AsmWindingStats wst; memset(&wst, 0, sizeof wst);
    if (AsmStore_read_run(inventory, &run) || !run.continuity_ready) { fprintf(stderr, "[stack audit] cannot read %s\n", inventory); goto done; }
    size_t nc = run.n_charts, nr = run.n_rels;
    {   /* the case's own preparation, in its order */
        size_t bits = 0; for (size_t i = 0; i < nr; i++) bits += (run.rels[i].flags & ASM_REL_LAYER_CUT) != 0;
        if (!bits) ahb_layer_cut_ledger(&run, inventory, &cut_ledger);
        if (AsmBoundary_recertify_sources(scratch, &run, ASM_SWITCH_OFF, &recert)) goto done;
        char pairs[2048]; int64_t *rejected = NULL; size_t n_rejected = 0; int ledger = -1;
        if (!ahb_sibling_path(inventory, "stage2_pairs.csv", pairs, sizeof pairs)) ledger = AsmRelate_read_rejected(scratch, pairs, &rejected, &n_rejected);
        if (AsmRelate_regate_reconstructed(scratch, &run, ledger == 0 ? rejected : NULL, ledger == 0 ? n_rejected : 0, NULL, &regate)) goto done;
        nr = run.n_rels;
    }
    {
        char hits[2048];
        if (ahb_sibling_path(inventory, "stage2_layer_hits.csv", hits, sizeof hits) || AsmWinding_build(arena, &run, hits, &w, &wst)) {
            fprintf(stderr, "[stack audit] no stacked-layer certificate (stage2_layer_hits.csv beside the inventory)\n"); goto done;
        }
    }
    size_t *piece = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *piece);
    for (size_t c = 0; c < nc; c++) piece[c] = SIZE_MAX;
    snprintf(path, sizeof path, "%s/region_pack.csv", run_dir); in = fopen(path, "rb"); if (!in) goto done;
    {
        char line[4096]; if (!fgets(line, sizeof line, in)) goto done;
        while (fgets(line, sizeof line, in)) {
            long c = -1, g = -1; if (sscanf(line, "%ld,%ld", &c, &g) == 2 && c >= 0 && (size_t)c < nc && g >= 0) piece[c] = (size_t)g;
        }
    }
    fclose(in); in = NULL;
    uint8_t *joined = ARENA_CALLOC(arena, nr ? nr : 1, 1), *refused = ARENA_CALLOC(arena, nr ? nr : 1, 1); size_t mismatched = 0;
    snprintf(path, sizeof path, "%s/layer_relations.csv", run_dir); in = fopen(path, "rb"); if (!in) goto done;
    {
        char line[4096]; if (!fgets(line, sizeof line, in)) goto done;
        while (fgets(line, sizeof line, in)) {
            long i = -1, a = -1, b = -1, cls = 0, dec = 0, jn = 0; unsigned fl = 0, co = 0; long cc = 0; double sl = 0;
            if (sscanf(line, "%ld,%ld,%ld,%ld,%u,%u,%ld,%lf,%ld,%ld", &i, &a, &b, &cls, &fl, &co, &cc, &sl, &dec, &jn) != 10) continue;
            if (i < 0 || (size_t)i >= nr) { mismatched++; continue; }
            if (run.rels[i].a != (int32_t)a || run.rels[i].b != (int32_t)b) { mismatched++; continue; }
            joined[i] = jn != 0; refused[i] = dec == 3;
        }
    }
    fclose(in); in = NULL;
    snprintf(path, sizeof path, "%s_relations.csv", out_prefix); rel_out = fopen(path, "wb");
    snprintf(path, sizeof path, "%s_pairs.txt", out_prefix); pair_out = fopen(path, "wb");
    if (!rel_out || !pair_out) goto done;
    int io = fputs("relation,chart_a,chart_b,piece_a,piece_b,area_a,area_b,tested,fused,double_surface,folds,turns,cancelled_folds,cycles,unreached\n", rel_out) >= 0;
    double *parea = ARENA_CALLOC(arena, nc ? nc : 1, sizeof *parea);
    for (size_t c = 0; c < nc; c++) if (piece[c] < nc) parea[piece[c]] += run.charts[c].area3d;
    size_t *chart = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *chart), *rf = ARENA_ALLOC(arena, (nc+1)*sizeof *rf);
    size_t *rl = ARENA_ALLOC(arena, (2*nr+2)*sizeof *rl), audited = 0, fused_rel = 0, fold_only = 0;
    for (size_t r = 0; r < nr; r++) {
        const AsmRelation *R = run.rels+r;
        if (!refused[r] || R->a < 0 || R->b < 0 || R->a == R->b) continue;
        size_t X = piece[R->a], Y = piece[R->b]; if (X >= nc || Y >= nc || X == Y) continue;
        size_t n = 0; for (size_t c = 0; c < nc; c++) if (piece[c] == X || piece[c] == Y) chart[n++] = c;
        /* the CSR of each chart's usable seams: the joins inside X and inside Y, and the refused relation */
        memset(rf, 0, (nc+1)*sizeof *rf);
        for (size_t i = 0; i < nr; i++) {
            const AsmRelation *Q = run.rels+i; if (Q->a < 0 || Q->b < 0 || Q->a == Q->b) continue;
            size_t pa = piece[Q->a], pb = piece[Q->b];
            int use = i == r || (joined[i] && pa == pb && (pa == X || pa == Y));
            if (use) { rf[(size_t)Q->a+1]++; rf[(size_t)Q->b+1]++; }
        }
        for (size_t c = 0; c < nc; c++) rf[c+1] += rf[c];
        size_t *fill = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *fill); memcpy(fill, rf, nc*sizeof *fill);
        for (size_t i = 0; i < nr; i++) {
            const AsmRelation *Q = run.rels+i; if (Q->a < 0 || Q->b < 0 || Q->a == Q->b) continue;
            size_t pa = piece[Q->a], pb = piece[Q->b];
            int use = i == r || (joined[i] && pa == pb && (pa == X || pa == Y));
            if (use) { rl[fill[Q->a]++] = i; rl[fill[Q->b]++] = i; }
        }
        io &= fprintf(pair_out, "R,%zu,%d,%d,%zu,%zu\n", r, R->a, R->b, X, Y) >= 0;
        AsmWindingVerdict v; memset(&v, 0, sizeof v);
        if (AsmWinding_union_trace(&w, &run, scratch, chart, n, piece, X, Y, rf, rl, &v, pair_out)) { fprintf(stderr, "[stack audit] relation %zu: the certificate failed\n", r); continue; }
        io &= fprintf(rel_out, "%zu,%d,%d,%zu,%zu,%.1f,%.1f,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n", r, R->a, R->b, X, Y, parea[X], parea[Y], v.tested,
                      v.fused, v.double_surface, v.folds, v.turns, v.cancelled_folds, v.cycles, v.unreached) >= 0;
        audited++; fused_rel += v.fused > 0; fold_only += !v.fused && !v.double_surface && v.tested > 0;
    }
    fprintf(stderr, "[stack audit] %zu refused relations between final pieces judged (%zu ledger rows skipped): %zu would fuse two wraps, "
            "%zu only folds/turns; layer pairs %zu (%zu walls); %s_relations.csv\n", audited, mismatched, fused_rel, fold_only,
            wst.pairs_valid, wst.pairs_wall, out_prefix);
    if (!io) goto done;
    rc = 0;
done:
    if (in) fclose(in); if (rel_out && fclose(rel_out)) rc = -1; if (pair_out && fclose(pair_out)) rc = -1;
    Arena_dispose(&scratch); Arena_dispose(&arena); return rc;
}

/* (2026-11-02, vesuvius-c-28) --fused-cut-case <proposal.asr> <the inventory's stage2_layer_hits.csv> <out dir>: the final
 * fused-wall cut over a stored proposal (ala_stored_fused_cut), for a first pass the layer assembly did not make (PHerc1203's
 * bottom-up by the Big Sheet's 10-09 engine).  The seams are measured as the audit measures them, each part keeps its solved
 * layout and the pack places the pieces rigidly (scan-Z aligned, as the bottom-up presents them); then proposal.asr, the full
 * audit (stage6/stage7), region_pack.*, fused_cut.csv (the joins cut) and fused_cut.json.  The input is never modified. */
int AsmRepair_fused_cut_case(const char *input, const char *hits, const char *dir)
{
    double started = ves_clock_sec();
    Arena_T arena = Arena_new(), pack = NULL; AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; int rc = -1;
    FILE *fc = NULL;
    char path[2048];
    if (!input || !hits || !dir || AsmStore_read_run(input, &run)) goto done;
    size_t nc = run.n_charts, nr = run.n_rels;
    AsmField_threads(24);
    uint8_t *present = ARENA_CALLOC(arena, nc ? nc : 1, 1), *pass = ARENA_CALLOC(arena, nr ? nr : 1, 1);
    uint8_t *join = ARENA_CALLOC(arena, nr ? nr : 1, 1);
    size_t *owner = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *owner);
    for (size_t c = 0; c < nc; c++) present[c] = (uint8_t)AsmChart_registered(run.charts+c);
    {
        AsmSeamMeasure *sm = calloc(nr ? nr : 1, sizeof *sm);
        if (!sm) goto done;
        int bad = AsmField_measure_source_seams(&run, sm);
        for (size_t i = 0; !bad && i < nr; i++) pass[i] = (uint8_t)(sm[i].pass != 0);
        free(sm);
        if (bad) { fprintf(stderr, "[fused cut] the seams could not be measured\n"); goto done; }
    }
    AsmWinding w; AsmWindingStats wst;
    if (AsmWinding_build(arena, &run, hits, &w, &wst)) { fprintf(stderr, "[fused cut] no winding certificate from %s\n", hits); goto done; }
    fprintf(stderr, "[fused cut] %zu layer pairs (%zu walls), axis (z,y,x) %.3f %.3f %.3f\n", wst.pairs_valid, wst.pairs_wall,
            w.axis[0], w.axis[1], w.axis[2]);
    uint32_t *flags0 = ARENA_ALLOC(arena, (nr ? nr : 1)*sizeof *flags0);
    for (size_t i = 0; i < nr; i++) flags0[i] = run.rels[i].flags;
    AlaStoredCut rep; ala_stored_fused_cut(arena, &run, &w, present, pass, join, owner, &rep);
    fprintf(stderr, "[fused cut] %zu pieces: %zu judged, %zu fused walls over the joins, %zu in the winding audit's view; %zu pairs "
            "separated by %zu joins cut (%zu required seams, price %.1f) in %d passes -> %zu pieces\n", rep.pieces_before, rep.judged,
            rep.fused, rep.audit_fused, rep.pairs_cut, rep.rels_cut, rep.required_cut, rep.price, rep.passes, rep.pieces_after);
    ves_mkdir(dir);
    snprintf(path, sizeof path, "%s/fused_cut.csv", dir);
    if (!(fc = fopen(path, "wb"))) goto done;
    int io = fputs("relation,chart_a,chart_b,class,corr_count,rms,flags_before,flags_after,piece_a,piece_b\n", fc) >= 0;
    for (size_t i = 0; i < nr; i++) if (run.rels[i].flags != flags0[i]) {
        AsmRelation was = run.rels[i]; was.flags = flags0[i];   /* the class it held as a join */
        io &= fprintf(fc, "%zu,%d,%d,%d,%d,%.6g,%u,%u,%zu,%zu\n", i, run.rels[i].a, run.rels[i].b, ala_class(&run, &was, present),
                      run.rels[i].corr_count, run.rels[i].rms, flags0[i], run.rels[i].flags, owner[run.rels[i].a], owner[run.rels[i].b]) >= 0;
    }
    if (fclose(fc)) io = 0;
    fc = NULL;
    if (!io) goto done;
    /* the pieces placed apart rigidly, on a field that sees the tears (a cut required seam is no longer required) */
    pack = Arena_new();
    AsmField *field = AsmField_new_pack(pack, &run);
    AnpStats ps; memset(&ps, 0, sizeof ps); ps.first_bad_chart = -1;
    if (!field || !apf_pack_mode_until(&run, field, dir, 1, ves_clock_sec()+3600, owner, &ps) || !ps.kept) {
        fprintf(stderr, "[fused cut] the pack refused: %s (chart %d)\n", ps.reason ? ps.reason : "no field", ps.first_bad_chart);
        goto done;
    }
    AsmAuditStats audit; memset(&audit, 0, sizeof audit);
    snprintf(path, sizeof path, "%s/proposal.asr", dir);
    if (AsmStore_write_run(path, &run) || AsmAudit_checkpoint(&run, dir, &audit)) goto done;
    snprintf(path, sizeof path, "%s/fused_cut.json", dir);
    if (!(fc = fopen(path, "wb"))) goto done;
    /* the paths as JSON strings: a Windows path's backslashes escaped (11-02: "\v" in the first record broke its parse) */
    io = fputs("{\"schema\":\"native-stored-fused-cut-v1\",\"input\":", fc) >= 0 && ala_json_string(fc, input);
    io &= fputs(",\"layer_hits\":", fc) >= 0 && ala_json_string(fc, hits);
    io &= fprintf(fc, ",\"pieces_before\":%zu,"
                 "\"pieces_judged\":%zu,\"fused_walls_over_joins\":%zu,\"fused_walls_audit_view\":%zu,\"pairs_separated\":%zu,"
                 "\"joins_cut\":%zu,\"required_seams_cut\":%zu,\"price\":%.17g,\"passes\":%d,\"pieces_after\":%zu,"
                 "\"pack_regions\":%zu,\"geometry_qualified\":%s,\"source_preserved\":%s,\"wall_seconds\":%.17g}\n",
                 rep.pieces_before, rep.judged, rep.fused, rep.audit_fused, rep.pairs_cut, rep.rels_cut, rep.required_cut,
                 rep.price, rep.passes, rep.pieces_after, ps.regions, audit.geometry_qualified ? "true" : "false",
                 audit.source_preserved ? "true" : "false", ves_clock_sec()-started) >= 0;
    if (fclose(fc)) io = 0;
    fc = NULL;
    if (io) rc = 0;
    fprintf(stderr, "[fused cut] %zu regions packed; audit %s, source %s; %.1f s\n", ps.regions,
            audit.geometry_qualified ? "PASS" : "FAIL", audit.source_preserved ? "preserved" : "NOT preserved", ves_clock_sec()-started);
done:
    if (fc) fclose(fc);
    if (pack) Arena_dispose(&pack);
    Arena_dispose(&arena); return rc;
}

/* ---- selftest ------------------------------------------------------------------ */

static int ala_test_qualification_count(void *context)
{ return ++*(int *)context>=3; }

static int ala_selftest_translated_jacobian(void)
{
    float xyz[9]={0,0,0,1.0f/256,1.0f/512,0,1.0f/256,1.0f/512+1.0f/16384,0};
    int32_t face[3]={0,1,2};AsmChart chart={0};chart.nv=3;chart.nf=1;chart.xyz=xyz;chart.faces=face;
    AsmMetricFace metric;int fails=AsmMetric_prepare(&chart,&metric)!=0;
    if(fails)return fails;
    double uv[6],gx[3],gy[3],reference[4];for(int v=0;v<3;v++){uv[2*v]=xyz[3*v];uv[2*v+1]=xyz[3*v+1];}
    ala_gradients(&metric,gx,gy);ala_jacobian_edges(uv,face,gx,gy,reference);
    double worst_old=0,worst_edges=0;const double offsets[2][2]={{1048576,-524288},{4294967296.0,-2147483648.0}};
    for(int q=0;q<2;q++) {
        double translated[6],old[4],edges[4];
        for(int v=0;v<3;v++)for(int d=0;d<2;d++)translated[2*v+d]=uv[2*v+d]+offsets[q][d];
        for(int v=1;v<3;v++)for(int d=0;d<2;d++)if(translated[2*v+d]-translated[d]!=uv[2*v+d]-uv[d])fails++;
        ala_jacobian_absolute_control(translated,face,gx,gy,old);ala_jacobian_edges(translated,face,gx,gy,edges);
        for(int k=0;k<4;k++){worst_old=fmax(worst_old,fabs(old[k]-reference[k]));worst_edges=fmax(worst_edges,fabs(edges[k]-reference[k]));}
        double a=(translated[2]-translated[0])/metric.length,c=(translated[3]-translated[1])/metric.length;
        double b=(translated[4]-translated[0]-metric.along*a)/metric.height,d=(translated[5]-translated[1]-metric.along*c)/metric.height;
        double canonical[4]={a,b,c,d};for(int k=0;k<4;k++)if(fabs(edges[k]-canonical[k])>1e-12)fails++;
    }
    if(!(worst_old>1e-8) || worst_edges>1e-12)fails++;
    fprintf(stderr,"  layer SLIM translated thin-face Jacobian: absolute error %.9g, edge error %.9g: %s\n",worst_old,worst_edges,fails?"FAIL":"ok");
    return fails;
}

/* Two unit-grid squares side by side, the right one rotated and shifted in
 * its own frame and joined by one witnessed seam along their shared edge:
 * the joint SLIM must close the seam to roundoff and keep both isometric. */
static int ala_test_qualification_raise(void *context)
{
    (*(int *)context)++;
    RAISE(Arena_Failed);
    return 0;
}

/* (2026-11-21, lqa27) the free solves' acceleration and convergence stop on a 33 x 33 grid draped over a bump (not
 * developable: the minimum stays above the isometric floor), laid out compressed to 70%:
 *   - the plateau stop alone changes nothing before it fires: the plain solve run for the same number of steps without it
 *     ends on the same layout bit for bit, and with both switches 0 no Anderson step is tried (lqa26's solve);
 *   - Anderson reaches the same plateau in fewer iterations, at an energy as low (within 1e-4 of the excess), with every
 *     face oriented. */
static int ala_selftest_anderson(void)
{
    enum { K = 33 };
    Arena_T arena = Arena_new(); int fails = 0;
    size_t nv = (size_t)K*K, nf = 2*(size_t)(K-1)*(K-1);
    int32_t *faces = ARENA_ALLOC(arena, 3*nf*sizeof *faces); AsmMetricFace *metric = ARENA_ALLOC(arena, nf*sizeof *metric);
    double *xyz = ARENA_ALLOC(arena, 3*nv*sizeof *xyz), *uv0 = ARENA_ALLOC(arena, 2*nv*sizeof *uv0);
    double *uv1 = ARENA_ALLOC(arena, 2*nv*sizeof *uv1), *uv2 = ARENA_ALLOC(arena, 2*nv*sizeof *uv2), *uv3 = ARENA_ALLOC(arena, 2*nv*sizeof *uv3);
    const double pi = 2*ALA_HALF_PI, L = K-1;
    for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) {
        size_t v = (size_t)(y*K+x); double u = x, w = y;
        xyz[3*v] = u; xyz[3*v+1] = w; xyz[3*v+2] = .25*L*sin(pi*u/L)*sin(pi*w/L);
        uv0[2*v] = .7*u; uv0[2*v+1] = .7*w;
    }
    size_t t = 0;
    for (int y = 0; y+1 < K; y++) for (int x = 0; x+1 < K; x++) {
        int32_t a = y*K+x, b = a+1, c = a+K, d = c+1;
        int32_t tri[2][3] = {{a, b, d}, {a, d, c}};
        for (int q = 0; q < 2; q++, t++) for (int k = 0; k < 3; k++) faces[3*t+(size_t)k] = tri[q][k];
    }
    for (size_t f = 0; f < nf; f++) {
        AsmChart view = {0}; float p[9];
        for (int k = 0; k < 3; k++) for (int d = 0; d < 3; d++) p[3*k+d] = (float)xyz[3*(size_t)faces[3*f+(size_t)k]+(size_t)d];
        int32_t loc[3] = {0, 1, 2}; view.nv = 3; view.nf = 1; view.xyz = p; view.faces = loc;
        if (AsmMetric_prepare(&view, metric+f)) fails++;
    }
    AlaSystem s; memset(&s, 0, sizeof s); s.nv = nv; s.nf = nf; s.faces = faces; s.metric = metric; s.seam_weight = ASM_LAYER_SEAM_WEIGHT;
    AlaSlimStats st1, st2, st3;
    s.plateau_tol = ASM_LAYER_FREE_PLATEAU_TOL;                                   /* (1) plain SLIM to the plateau */
    memcpy(uv1, uv0, 2*nv*sizeof *uv0);
    if (ala_slim(arena, &s, uv1, 3000, ASM_LAYER_REFINE_TOLERANCE, &st1)) fails++;
    s.plateau_tol = 0;                                                            /* (2) the same steps, no stop: lqa26 */
    memcpy(uv2, uv0, 2*nv*sizeof *uv0);
    if (ala_slim(arena, &s, uv2, st1.iterations, 0, &st2)) fails++;
    int same = st2.iterations == st1.iterations && !memcmp(uv1, uv2, 2*nv*sizeof *uv1) && !st2.aa_tried && !st2.plateau_stopped;
    s.anderson_m = ASM_LAYER_FREE_ANDERSON; s.plateau_tol = ASM_LAYER_FREE_PLATEAU_TOL;   /* (3) Anderson */
    memcpy(uv3, uv0, 2*nv*sizeof *uv0);
    if (ala_slim(arena, &s, uv3, 3000, ASM_LAYER_REFINE_TOLERANCE, &st3)) fails++;
    double iso = st3.isometric, ex1 = st1.energy_after-iso, ex3 = st3.energy_after-iso;
    int oriented = isfinite(ala_energy(&s, uv3));
    int faster = st1.converged && st3.converged && st3.iterations < st1.iterations && st3.aa_taken > 0;
    int as_low = ex3 <= ex1+1e-4*fmax(ex1, 0);
    if (!same || !faster || !as_low || !oriented) fails++;
    fprintf(stderr, "  layer free solve acceleration (2026-11-21, lqa27): a 33x33 grid over a bump at 70%%: plain SLIM to the "
            "1e-6 plateau in %d iterations (plateau stop %d), Anderson in %d (%d of %d taken, %d resets), excess %.9g vs %.9g; "
            "the plateau stop leaves the trajectory bit for bit %s, switches 0 = lqa26 %s, faster %s, as low %s, every face "
            "oriented %s: %s\n", st1.iterations, st1.plateau_stopped, st3.iterations, st3.aa_taken, st3.aa_tried,
            st3.aa_resets, ex1, ex3, same ? "ok" : "FAIL", same ? "ok" : "FAIL", faster ? "ok" : "FAIL", as_low ? "ok" : "FAIL",
            oriented ? "ok" : "FAIL", fails ? "FAIL" : "ok");
    Arena_dispose(&arena);
    return fails;
}

static int ala_selftest_slim(void)
{
    enum { K = 6 };   /* vertices per side */
    Arena_T arena = Arena_new(); int fails = 0;
    size_t nv1 = K*K, nf1 = 2*(K-1)*(K-1), nv = 2*nv1, nf = 2*nf1;
    int32_t *faces = ARENA_ALLOC(arena, 3*nf*sizeof *faces); AsmMetricFace *metric = ARENA_ALLOC(arena, nf*sizeof *metric);
    double *uv = ARENA_ALLOC(arena, 2*nv*sizeof *uv), xyz[2*K*K][3];
    size_t t = 0;
    for (int side = 0; side < 2; side++) {
        for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) {
            size_t v = (size_t)side*nv1+(size_t)(y*K+x);
            xyz[v][0] = x+side*(K-1)+.5*side; xyz[v][1] = y; xyz[v][2] = 0;   /* half a voxel trim gap */
            double u = x, w = y;
            if (side) { double a = .3, cx = u*cos(a)-w*sin(a)+20, cy = u*sin(a)+w*cos(a)-7; u = cx; w = cy; }
            uv[2*v] = u; uv[2*v+1] = w;
        }
        for (int y = 0; y+1 < K; y++) for (int x = 0; x+1 < K; x++) {
            int32_t o = (int32_t)((size_t)side*nv1), a = o+y*K+x, b = a+1, c = a+K, d = c+1;
            int32_t tri[2][3] = {{a, b, d}, {a, d, c}};
            for (int q = 0; q < 2; q++, t++) for (int k = 0; k < 3; k++) faces[3*t+(size_t)k] = tri[q][k];
        }
    }
    for (size_t f = 0; f < nf; f++) {
        AsmChart view = {0}; float p[9];
        for (int k = 0; k < 3; k++) for (int d = 0; d < 3; d++) p[3*k+d] = (float)xyz[faces[3*f+(size_t)k]][d];
        int32_t loc[3] = {0, 1, 2}; view.nv = 3; view.nf = 1; view.xyz = p; view.faces = loc;
        if (AsmMetric_prepare(&view, metric+f)) fails++;
    }
    /* seam rows: the left square's right column against the right square's left column,
     * each predicted by a face of the other chart across the measured half-voxel gap */
    AlaSystem s; memset(&s, 0, sizeof s); s.nv = nv; s.nf = nf; s.faces = faces; s.metric = metric; s.seam_weight = ASM_LAYER_SEAM_WEIGHT;
    s.preserve_source_metric = 1;  /* the source guard must still permit witnessed rigid seam closure */
    s.source_metric_barrier = ASM_LAYER_SOURCE_BARRIER_WEIGHT;
    s.row = ARENA_ALLOC(arena, 2*K*sizeof *s.row);
    for (int y = 0; y < K; y++) {
        int32_t va = (int32_t)(y*K+K-1), vb = (int32_t)(nv1+(size_t)(y*K));
        int32_t na = va-1, nb = vb+1;   /* the edge neighbour inside each chart */
        /* direction 0: va + (0.5, 0) along chart a's +x = 1.5 va - 0.5 na; direction 1: vb - (0.5, 0) = 1.5 vb - 0.5 nb */
        AlaRow *r0 = s.row+s.rows++, *r1 = s.row+s.rows++;
        r0->v[0] = va; r0->v[1] = na; r0->v[2] = va; r0->v[3] = vb; r0->c[0] = 1.5; r0->c[1] = -.5; r0->c[2] = 0; r0->c[3] = -1; r0->w = .5;
        r1->v[0] = vb; r1->v[1] = nb; r1->v[2] = vb; r1->v[3] = va; r1->c[0] = 1.5; r1->c[1] = -.5; r1->c[2] = 0; r1->c[3] = -1; r1->w = .5;
    }
    double *initial_uv=ARENA_ALLOC(arena,2*nv*sizeof *initial_uv);memcpy(initial_uv,uv,2*nv*sizeof *uv);
    AlaSlimStats st;
    if (ala_slim(arena, &s, uv, 400, 1e-9, &st)) fails++;
    double worst = 0, lo = INFINITY, hi = 0;
    for (size_t r = 0; r < s.rows; r++) {
        double ru = 0, rv = 0; const AlaRow *w = s.row+r;
        for (int k = 0; k < 4; k++) { ru += w->c[k]*uv[2*(size_t)w->v[k]]; rv += w->c[k]*uv[2*(size_t)w->v[k]+1]; }
        worst = fmax(worst, hypot(ru, rv));
    }
    for (size_t f = 0; f < nf; f++) {
        double gx[3], gy[3], j[4]; ala_gradients(metric+f, gx, gy); ala_jacobian(uv, faces+3*f, gx, gy, j);
        double E = .5*(j[0]+j[3]), F = .5*(j[0]-j[3]), G = .5*(j[2]+j[1]), H = .5*(j[2]-j[1]);
        double Q = hypot(E, H), R = hypot(F, G); lo = fmin(lo, Q-R); hi = fmax(hi, Q+R);
    }
    if (!(worst < 1e-3) || !(lo > .999) || !(hi < 1.001)) fails++;
    fprintf(stderr, "  layer assembly joint SLIM: seam residual %.2e, singular values [%.6f, %.6f], %d iterations: %s\n",
            worst, lo, hi, st.iterations, fails ? "FAIL" : "ok");
    {
        /* A small relative drop is a stopping opportunity, not evidence that
         * the geometry certificate passed. Refused checks get bounded work
         * blocks rather than a contact query on every iteration. */
        memcpy(uv,initial_uv,2*nv*sizeof *uv);int checks=0;
        s.source_qualified=ala_test_qualification_count;s.source_qualification_context=&checks;
        if(ala_slim(arena,&s,uv,21,1e9,&st) || checks!=3 || st.iterations!=21 || !st.source_qualified_stop ||
           st.source_qualification_checks!=3 || !(st.energy_after<st.energy_before))fails++;
    }
    {
        /* (2026-11-04) a refused certificate on a converged energy ends the solve after converged_blocks more blocks,
         * converged-unqualified, instead of filling the budget: checks at 1 and 16, 16 iterations, never the third */
        memcpy(uv,initial_uv,2*nv*sizeof *uv);int checks=0;AlaSystem bounded=s;bounded.converged_blocks=1;
        bounded.source_qualified=ala_test_qualification_count;bounded.source_qualification_context=&checks;
        int ok=!ala_slim(arena,&bounded,uv,21,1e9,&st) && checks==2 && st.iterations==16 && st.converged && st.converged_unqualified &&
               !st.source_qualified_stop && st.certificate_blocks==2 && !st.extended && !st.cap_stopped;
        if(!ok)fails++;
        fprintf(stderr,"  layer SLIM converged-unqualified stop: checks %d iterations %d converged %d unqualified %d: %s\n",
                checks,st.iterations,st.converged,st.converged_unqualified,ok?"ok":"FAIL");
        /* the budget is not a convergence condition: a 2-iteration budget on the unconverged seam closure extends (up
         * to 8 budgets more) and the solve converges or reports the ceiling; with extension off it stops at 2 and says so */
        memcpy(uv,initial_uv,2*nv*sizeof *uv);AlaSystem ext=s;ext.source_qualified=NULL;ext.source_qualification_context=NULL;ext.extend_budget=8;
        AlaSlimStats es;int ok2=!ala_slim(arena,&ext,uv,2,1e-9,&es) && es.iterations>2 && es.extended==es.iterations-2 && (es.converged || es.cap_stopped);
        memcpy(uv,initial_uv,2*nv*sizeof *uv);ext.extend_budget=0;AlaSlimStats ns;
        ok2=ok2 && !ala_slim(arena,&ext,uv,2,1e-9,&ns) && ns.iterations==2 && !ns.extended && ns.cap_stopped && !ns.converged;
        if(!ok2)fails++;
        fprintf(stderr,"  layer SLIM budget extension: %d iterations (extended %d, converged %d, cap %d) vs %d at the budget (cap %d): %s\n",
                es.iterations,es.extended,es.converged,es.cap_stopped,ns.iterations,ns.cap_stopped,ok2?"ok":"FAIL");
    }
    {
        /* (2026-11-04, the tolerance study) the settled test: inert tolerances leave the converged-unqualified stop as it
         * is (checks at 1 and 16, 16 iterations, settled); an unattainable move tolerance is never a stopping opportunity,
         * so the checks come at 16 and the budget's end only, no block counts as converged, and the end is the cap */
        memcpy(uv,initial_uv,2*nv*sizeof *uv);int checks=0;AlaSystem moved=s;moved.converged_blocks=1;moved.move_tol=1e30;moved.predicted_tol=1e30;
        moved.source_qualified=ala_test_qualification_count;moved.source_qualification_context=&checks;AlaSlimStats ms;memset(&ms,0,sizeof ms);
        int ok3=!ala_slim(arena,&moved,uv,21,1e9,&ms) && checks==2 && ms.iterations==16 && ms.converged && ms.converged_unqualified && ms.settled;
        int checks_inert=checks;
        memcpy(uv,initial_uv,2*nv*sizeof *uv);checks=0;moved.move_tol=1e-300;moved.predicted_tol=0;AlaSlimStats us;memset(&us,0,sizeof us);
        ok3=ok3 && !ala_slim(arena,&moved,uv,21,1e9,&us) && checks==2 && us.iterations==21 && !us.converged && us.cap_stopped && !us.settled &&
            us.certificate_blocks==0 && us.max_move_last>0;
        if(!ok3)fails++;
        fprintf(stderr,"  layer SLIM settled test: inert tolerances checks %d iterations %d settled %d; unattainable move tolerance checks %d iterations %d cap %d settled %d blocks %d: %s\n",
                checks_inert,ms.iterations,ms.settled,checks,us.iterations,us.cap_stopped,us.settled,us.certificate_blocks,ok3?"ok":"FAIL");
    }
    {
        /* A callback raise happens after a real factor and solve. Keep the
         * observed state outside this setjmp frame's automatic locals. */
        AlaSystem *raised=ARENA_ALLOC(arena,sizeof *raised);*raised=s;
        AlaSlimStats *observed=ARENA_CALLOC(arena,1,sizeof *observed);int *checks=ARENA_CALLOC(arena,1,sizeof *checks);
        raised->source_qualified=ala_test_qualification_raise;raised->source_qualification_context=checks;
        memcpy(uv,initial_uv,2*nv*sizeof *uv);volatile int caught=0;Except_Frame *before=Except_stack;
        TRY
            ala_slim(arena,raised,uv,21,1e9,observed);
        EXCEPT(Arena_Failed)
            caught=1;
        END_TRY;
        if(!caught || *checks!=1 || observed->source_qualification_checks!=1 || !observed->iterations ||
           !observed->factor_released || Except_stack!=before)fails++;
        fprintf(stderr,"  layer source callback failure: factor released, exception propagated: %s\n",fails?"FAIL":"ok");
    }
    Arena_dispose(&arena); return fails;
}

static int ala_test_contacts_allocation_failure(AsmField *trial)
{
    /* Commit scratch before a deterministic allocation overflow raises.
     * The independent owner must survive a partially modified trial. */
    unsigned char *p=ARENA_ALLOC(trial->arena,64);p[0]=1;
    Arena_T scratch=trial->arena;trial->arena=NULL;
    ARENA_CALLOC(scratch,SIZE_MAX,2);
    return -1;
}

static int ala_selftest_qualification(void)
{
    int fails=0;AsmChart charts[2]={{0},{0}};charts[0].nf=charts[1].nf=1;
    AsmRun run={0};run.n_charts=2;run.charts=charts;
    int32_t faces[6]={0,1,2,3,4,5},labels[2]={0,1};size_t offsets[2]={0,1},ids[2]={0,1};
    AsmMetricFace metric[2]={{10,0,10,50},{10,0,10,50}};
    double uv[12]={0,0,10,0,0,10,20,0,30,0,20,10};uint8_t active=1;
    AsmField f={0};f.run=&run;f.nv=6;f.nf=2;f.faces=faces;f.face_chart=labels;f.face_offset=offsets;f.metric=metric;f.uv=uv;
    AlaQualification q={&f,&active,ids,2};
    if(!ala_group_qualified(&q))fails++;
    uv[8]=32; /* 20% stretch is within the face limit, but outside this chart's 10% area certificate. */
    if(ala_group_qualified(&q))fails++;uv[8]=30;
    for(int k=3;k<6;k++)uv[2*k]-=20;
    if(ala_group_qualified(&q))fails++; /* penetration beyond the unchanged four-voxel material policy */
    for(int k=3;k<6;k++)uv[2*k]+=20;
    AsmFieldSeam seam={0};f.seams=&seam;f.n_seams=1;
    if(ala_group_qualified(&q))fails++; /* incomplete active canonical seam */
    {
        AsmField before=f;double saved_uv[12];memcpy(saved_uv,uv,sizeof uv);volatile int caught=0;
        fprintf(stderr,"[layer source scratch] allocation failure control begin\n");
        TRY
            ala_group_contacts_qualified(&f,ala_test_contacts_allocation_failure);
        EXCEPT(Arena_Failed)
            caught=1;
        END_TRY;
        fprintf(stderr,"[layer source scratch] allocation failure control end\n");
        if(!caught || memcmp(&before,&f,sizeof f) || memcmp(saved_uv,uv,sizeof uv))fails++;
    }
    fprintf(stderr,"  layer assembly stop certificate: chart metric, canonical seam, material contact: %s\n",fails?"FAIL":"ok");
    return fails;
}

static int ala_selftest_source_proposal(void)
{
    Arena_T arena=Arena_new();int fails=0;
    float xyz[18]={0,0,0,100,0,0,0,100,0,200,0,0,200.01f,0,0,200,.01f,0};
    int32_t faces[6]={0,1,2,3,4,5},labels[2]={0,1};AsmMetricFace metric[2];
    AsmChart source={0};source.nv=6;source.nf=2;source.xyz=xyz;source.faces=faces;
    if(AsmMetric_prepare(&source,metric)){Arena_dispose(&arena);return 1;}
    double initial[12],target[12],direct_uv[12],retry_uv[12],pin[6];
    for(int v=0;v<6;v++){initial[2*v]=xyz[3*v];initial[2*v+1]=xyz[3*v+1];pin[v]=1e6;}
    memcpy(target,initial,sizeof target);target[8]=initial[6]+4*(initial[8]-initial[6]);
    memcpy(direct_uv,initial,sizeof initial);memcpy(retry_uv,initial,sizeof initial);
    AlaSystem base={0};base.nv=6;base.nf=2;base.faces=faces;base.metric=metric;base.pin_w=pin;base.pin_uv=target;
    base.preserve_source_metric=1;base.source_metric_barrier=ASM_LAYER_SOURCE_BARRIER_WEIGHT;base.source_face_chart=labels;
    AlaSystem direct=base,retry=base;AlaSlimStats direct_stats,retry_stats;
    AsmChart charts[2]={{0},{0}};charts[0].nf=charts[1].nf=1;AsmRun run={0};run.n_charts=2;run.charts=charts;
    size_t offsets[2]={0,1},ids[2]={0,1};AsmField f={0};f.run=&run;f.nv=6;f.nf=2;f.faces=faces;
    f.metric=metric;f.face_chart=labels;f.face_offset=offsets;f.uv=retry_uv;
    AlaQualification qualification={&f,NULL,ids,2};
    if(ala_slim(arena,&direct,direct_uv,64,1e-10,&direct_stats) ||
       ala_source_solve(arena,&retry,retry_uv,64,1e-10,&qualification,&retry_stats) ||
       !retry_stats.source_ordinary_tried || retry_stats.source_ordinary_accepted ||
       memcmp(direct_uv,retry_uv,sizeof direct_uv) || !ala_group_source_qualified(&qualification))fails++;
    /* A qualified ordinary proposal is retained without unnecessary barrier
     * work; the caller still independently resolves contacts afterwards. */
    memcpy(retry_uv,initial,sizeof initial);retry=base;retry.pin_uv=initial;
    if(ala_source_solve(arena,&retry,retry_uv,64,1e-10,&qualification,&retry_stats) ||
       !retry_stats.source_ordinary_accepted || !ala_group_source_qualified(&qualification))fails++;
    /* (2026-10-29) the warm start needs a proposal that closed the group's seams: this field has none, so a refused
     * proposal -- even a mild one, its tiny face stretched 1.4x -- restarts exactly from the glued layout */
    {
        double mild[12];memcpy(mild,initial,sizeof initial);mild[8]=initial[6]+1.4*(initial[8]-initial[6]);
        double cold_uv[12];memcpy(cold_uv,initial,sizeof initial);AlaSystem cold=base;cold.pin_uv=mild;AlaSlimStats cold_stats;
        memcpy(retry_uv,initial,sizeof initial);retry=base;retry.pin_uv=mild;
        int warm_ok=!ala_slim(arena,&cold,cold_uv,64,1e-10,&cold_stats) &&
                    !ala_source_solve(arena,&retry,retry_uv,64,1e-10,&qualification,&retry_stats) &&
                    retry_stats.source_ordinary_tried && !retry_stats.source_ordinary_accepted && !retry_stats.source_warm_start &&
                    !memcmp(cold_uv,retry_uv,sizeof cold_uv);
        if(!warm_ok)fails++;
        fprintf(stderr,"  layer source proposal warm start: none without a closed seam (exact restart): %s\n",warm_ok?"ok":"FAIL");
    }
    AsmAuditStats audit={0};
    if(ala_audit_allows_continuation(&audit,0) || !ala_audit_allows_continuation(&audit,1) ||
       ala_audit_allows_continuation(NULL,0) || ala_audit_allows_continuation(NULL,1))fails++;
    audit.geometry_qualified=1;if(!ala_audit_allows_continuation(&audit,0))fails++;
    fprintf(stderr,"  layer source proposal: invalid private solve restored exactly, qualified fast path, default failed-audit refusal: %s\n",fails?"FAIL":"ok");
    Arena_dispose(&arena);return fails;
}

/* Stacked charts never share a group; parity contradictions inside a group are refused. */
static int ala_selftest_group(void)
{
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch[4]; memset(ch, 0, sizeof ch); float uv[2] = {0, 0};
    AsmRun run = {0}; run.arena = arena; run.charts = ch; run.n_charts = 4;
    for (int c = 0; c < 4; c++) { ch[c].id = c; ch[c].uv = uv; ch[c].nv = 1; ch[c].area3d = 100+c; }
    AsmRelation rel[4]; memset(rel, 0, sizeof rel); AsmCorr corr[6]; memset(corr, 0, sizeof corr);
    run.corr = corr; run.n_corr = 6; run.rels = rel; run.n_rels = 4;
    int pairs[4][2] = {{0, 1}, {1, 2}, {2, 3}, {0, 2}};
    for (int i = 0; i < 4; i++) {
        rel[i].a = pairs[i][0]; rel[i].b = pairs[i][1]; rel[i].corr_first = 0; rel[i].corr_count = 6; rel[i].rms = .5;
        rel[i].continuity = ASM_CONT_SOURCE;
    }
    rel[3].flags = ASM_REL_PARITY;   /* contradicts the parity of the path 0-1-2 */
    AsmLayerPair layer = {0}; layer.a = 0; layer.b = 3; layer.count = ASM_LAYER_STACK_HITS; layer.d_median = 2*ASM_LAYER_STACK_VOX;
    run.layers = &layer; run.n_layers = 1;
    uint8_t leaf[4] = {1, 1, 1, 1}, join[4], mirror[4]; size_t root[4]; AlaGroupStats gs;
    ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, NULL, NULL, NULL, 0, 1);
    /* 0-1 and 1-2 join; 2-3 would stack 3 over 0: refused; 0-2 contradicts parity: refused */
    if (!join[0] || !join[1] || join[2] || join[3] || gs.refused_stack != 1 || gs.refused_parity != 1) fails++;
    if (root[0] != root[1] || root[1] != root[2] || root[3] == root[0]) fails++;
    {   /* (EJECT) an ejected chart joins nothing: chart 3's relation is no candidate, so nothing is refused as stacked */
        uint8_t ejected[4] = {0, 0, 0, 1}; uint8_t decision[4] = {9, 9, 9, 9};
        ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, decision, NULL, ejected, 1, 1);
        if (!join[0] || !join[1] || join[2] || join[3] || gs.refused_stack != 0 || gs.refused_parity != 1 || decision[2] != 0 ||
            gs.candidates[1]+gs.candidates[0]+gs.candidates[2]+gs.candidates[3]+gs.candidates[4]+gs.candidates[5] != 3 ||
            root[3] != 3 || root[0] != root[2]) fails++;
        uint8_t none[4] = {0, 0, 0, 0};   /* no ejection and no certificate: the veto's own result */
        ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, NULL, NULL, none, 1, 1);
        if (!join[0] || !join[1] || join[2] || join[3] || gs.refused_stack != 1 || gs.refused_parity != 1) fails++;
        ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, NULL, NULL, NULL, 3, 1);   /* (EJECT 3) a stacked pair no longer vetoes */
        if (!join[0] || !join[1] || !join[2] || join[3] || gs.refused_stack != 0 || gs.refused_parity != 1 || root[3] != root[0]) fails++;
        ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, NULL, NULL, none, 0, 1);   /* the veto again, for the test below */
        if (!join[0] || !join[1] || join[2] || join[3] || gs.refused_stack != 1 || gs.refused_parity != 1) fails++;
    }
    /* an overlap cannot-link between 0 and 2, regrouping along the surviving joins only:
     * 1-2 (the weaker link here, by index) must give way and 2 leaves 0's group */
    {
        uint8_t allowed[4]; memcpy(allowed, join, sizeof allowed);
        int64_t extra[1] = {ala_pair_key(0, 2)};
        rel[1].rms = 1.0;   /* make 1-2 weaker than 0-1 */
        ala_group(arena, &run, leaf, allowed, extra, 1, join, mirror, root, &gs, NULL, NULL, NULL, 0, 1);
        if (!join[0] || join[1] || join[2] || join[3] || root[0] != root[1] || root[2] == root[0] || gs.refused_stack != 1) fails++;
    }
    fprintf(stderr, "  layer assembly grouping (stacked and parity refusals): %s\n", fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

/* (EJECT) The cheaper-chart cover of conflict pairs and its loss bound (ala_eject_cover / ala_eject_bound). */
static int ala_selftest_eject(void)
{
    int fails = 0; double area[6] = {5, 10, 10, 3, 8, 8}; size_t out[12], no = 0;
    uint8_t clean[6] = {0, 0, 0, 0, 0, 0}, out3[6] = {0, 0, 0, 1, 0, 0};
    int32_t star[4] = {0, 1, 0, 2};          /* chart 0 in both pairs: one cheap ejection covers both */
    double lost = ala_eject_cover(area, star, 2, clean, out, &no);
    if (no != 1 || out[0] != 0 || fabs(lost-5) > 1e-12) fails++;
    int32_t one[2] = {1, 3};                 /* a lone pair: its cheaper chart */
    lost = ala_eject_cover(area, one, 1, clean, out, &no);
    if (no != 1 || out[0] != 3 || fabs(lost-3) > 1e-12) fails++;
    lost = ala_eject_cover(area, one, 1, out3, out, &no);   /* a chart out already covers its pairs */
    if (no != 0 || fabs(lost) > 1e-12) fails++;
    int32_t tie[2] = {5, 4};                 /* equal areas: the lower chart id */
    lost = ala_eject_cover(area, tie, 1, clean, out, &no);
    if (no != 1 || out[0] != 4 || fabs(lost-8) > 1e-12) fails++;
    if (fabs(ala_eject_bound(area, star, 2)-5) > 1e-12 || fabs(ala_eject_bound(area, one, 1)-3) > 1e-12) fails++;
    int32_t path[6] = {1, 2, 2, 4, 4, 5};    /* 1-2-4-5: every pair covered, and the dual bound never above the cover */
    lost = ala_eject_cover(area, path, 3, clean, out, &no);
    uint8_t gone[6] = {0, 0, 0, 0, 0, 0};
    for (size_t k = 0; k < no; k++) gone[out[k]] = 1;
    if (!(gone[1] || gone[2]) || !(gone[2] || gone[4]) || !(gone[4] || gone[5]) || ala_eject_bound(area, path, 3) > lost+1e-12) fails++;
    fprintf(stderr, "  layer assembly ejection cover (EJECT): %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* (EJECT 4, 2026-11-25) the hierarchy's ejection in the grouping, without a certificate (every stacked pair between two sides
 * a conflict).  A = 0-1-2 (2 a small chart stacked on B's 4), B = 3-4, the SHORT seam 1-3 after the joins, then the WEAK
 * seam 2-6.  The veto keeps A and B apart.  Mode 4 detaches 2 (10 vox^2 of the smaller side's 200: within 10%) and joins
 * A and B; 2 joins 6 instead, and 1-2 stays refused (2 cannot rejoin a group that holds 4: a candidate's own chart is never
 * ejected).  With 2 a cut vertex holding 5 as well (110 vox^2 lost) the detachment is undone: mode 4 ends where the veto
 * does. */
static int ala_selftest_hier(void)
{
    enum { NC = 7, NR = 6 };
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch[NC]; memset(ch, 0, sizeof ch); float uv[2] = {0, 0};
    double area[NC] = {100, 100, 10, 100, 100, 100, 50};
    AsmRun run = {0}; run.arena = arena; run.charts = ch; run.n_charts = NC;
    for (int c = 0; c < NC; c++) { ch[c].id = c; ch[c].uv = uv; ch[c].nv = 1; ch[c].area3d = area[c]; }
    AsmRelation rel[NR]; memset(rel, 0, sizeof rel); AsmCorr corr[6]; memset(corr, 0, sizeof corr);
    run.corr = corr; run.n_corr = 6; run.rels = rel;
    int pairs[NR][2] = {{0, 1}, {1, 2}, {3, 4}, {1, 3}, {2, 6}, {2, 5}};
    for (int i = 0; i < NR; i++) {
        rel[i].a = pairs[i][0]; rel[i].b = pairs[i][1]; rel[i].corr_first = 0; rel[i].corr_count = 6; rel[i].rms = .5;
        rel[i].continuity = ASM_CONT_SOURCE;
    }
    rel[3].flags = ASM_REL_SHORT; rel[4].flags = ASM_REL_WEAK;
    AsmLayerPair layer = {0}; layer.a = 2; layer.b = 4; layer.count = ASM_LAYER_STACK_HITS; layer.d_median = 2*ASM_LAYER_STACK_VOX;
    run.layers = &layer; run.n_layers = 1;
    uint8_t leaf[NC] = {1, 1, 1, 1, 1, 1, 1}, join[NR], mirror[NC], decision[NR]; size_t root[NC]; AlaGroupStats gs;
    run.n_rels = 5;   /* fixture 1: without 2-5 */
    ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, NULL, NULL, NULL, 0, 1);   /* the veto */
    if (!join[0] || !join[1] || !join[2] || join[3] || !join[4] || root[0] == root[3] || root[6] != root[0] || gs.refused_stack != 1) fails++;
    memset(decision, 9, sizeof decision);
    ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, decision, NULL, NULL, 4, 1);
    if (!join[0] || join[1] || !join[2] || !join[3] || !join[4]) fails++;
    if (root[0] != root[1] || root[0] != root[3] || root[0] != root[4] || root[2] != root[6] || root[2] == root[0]) fails++;
    if (gs.hier_unions != 1 || gs.hier_ejected != 1 || fabs(gs.hier_area-10) > 1e-9 || gs.hier_refused != 1 || gs.hier_rollbacks != 0 ||
        gs.refused_stack != 1 || gs.hier_passes != 2 || decision[1] != 3 || decision[3] != 1 || decision[4] != 1 ||
        gs.joined[1] != 2 || gs.joined[2] != 1 || gs.joined[3] != 1) fails++;
    int one = fails;
    run.n_rels = 6;   /* fixture 2: 2-5 makes 2 a cut vertex of A */
    ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, NULL, NULL, NULL, 0, 1);
    uint8_t veto_join[NR]; size_t veto_root[NC]; memcpy(veto_join, join, sizeof veto_join); memcpy(veto_root, root, sizeof veto_root);
    ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, NULL, NULL, NULL, 4, 1);
    if (memcmp(join, veto_join, sizeof join) || join[3] || !join[1] || !join[5] || gs.hier_unions != 0 || gs.hier_rollbacks != 2 ||
        gs.refused_stack != 1) fails++;
    for (int c = 0; c < NC; c++) for (int d = 0; d < NC; d++) if ((root[c] == root[d]) != (veto_root[c] == veto_root[d])) { fails++; c = d = NC; }
    fprintf(stderr, "  layer assembly hierarchy ejection (EJECT 4, 2026-11-25): the veto keeps the sheet apart, mode 4 detaches its "
            "stray chart and joins it %s; the stray joins elsewhere and never rejoins over its own conflict %s; a detachment "
            "that cuts off more than its bound is undone, as the veto %s\n", one ? "FAIL" : "ok", one ? "FAIL" : "ok",
            fails > one ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

/* The fixed-pattern refactorization equals the one-shot solver. */
static int ala_selftest_factor(void)
{
    enum { N = 5 };
    int fails = 0, colptr[2*N+1], rowind[4*N]; double values[4*N], b[2*N], x[2*N], y[2*N];
    int rows[4*N], cols[4*N], nt = 0, at = 0;
    for (int j = 0; j < 2*N; j++) {   /* a 1-D Laplacian + identity, lower CCS */
        colptr[j] = at; rowind[at] = j; values[at++] = 3; rows[nt] = j; cols[nt] = j; nt++;
        if (j+1 < 2*N) { rowind[at] = j+1; values[at++] = -1; rows[nt] = j+1; cols[nt] = j; nt++; }
        b[j] = 1+j;
    }
    colptr[2*N] = at;
    SparseFactor_T f = NULL;
    for (int round = 0; round < 2; round++) {
        for (int j = 0; j < 2*N; j++) values[colptr[j]] = 3+round;   /* each column leads with its diagonal */
        double tv[4*N]; for (int k = 0; k < nt; k++) tv[k] = rows[k] == cols[k] ? 3+round : -1;
        int rc = round ? Sparse_factor_refactor_ccs(f, values) : Sparse_factor_spd_ccs(2*N, colptr, rowind, values, &f);
        if (rc || Sparse_factor_solve(f, b, x)) { fails++; break; }
        memset(y, 0, sizeof y);
        if (Sparse_solve_sym(2*N, nt, rows, cols, tv, b, y, SPARSE_SPD)) { fails++; break; }
        for (int j = 0; j < 2*N; j++) if (fabs(x[j]-y[j]) > 1e-12) fails++;
    }
    Sparse_factor_free(&f);
    fprintf(stderr, "  layer assembly fixed-pattern refactorization: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* A lone chart: no seam rows, only the proximal term against the common translation.  A unit grid
 * mapped by a shear-and-stretch (every face oriented, singular values 0.47 and 2.1) must come back
 * to an isometry. */
static int ala_selftest_solo(void)
{
    enum { K = 8 };
    Arena_T arena = Arena_new(); int fails = 0;
    size_t nv = K*K, nf = 2*(K-1)*(K-1), t = 0;
    int32_t *faces = ARENA_ALLOC(arena, 3*nf*sizeof *faces); AsmMetricFace *metric = ARENA_ALLOC(arena, nf*sizeof *metric);
    double *uv = ARENA_ALLOC(arena, 2*nv*sizeof *uv), xyz[K*K][3];
    for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) {
        size_t v = (size_t)(y*K+x); xyz[v][0] = x; xyz[v][1] = y; xyz[v][2] = 0;
        uv[2*v] = 2.0*x+.3*y; uv[2*v+1] = .5*y;
    }
    for (int y = 0; y+1 < K; y++) for (int x = 0; x+1 < K; x++) {
        int32_t a = y*K+x, b = a+1, c = a+K, d = c+1, tri[2][3] = {{a, b, d}, {a, d, c}};
        for (int q = 0; q < 2; q++, t++) for (int k = 0; k < 3; k++) faces[3*t+(size_t)k] = tri[q][k];
    }
    for (size_t f = 0; f < nf; f++) {
        AsmChart view = {0}; float p[9];
        for (int k = 0; k < 3; k++) for (int d = 0; d < 3; d++) p[3*k+d] = (float)xyz[faces[3*f+(size_t)k]][d];
        int32_t loc[3] = {0, 1, 2}; view.nv = 3; view.nf = 1; view.xyz = p; view.faces = loc;
        if (AsmMetric_prepare(&view, metric+f)) fails++;
    }
    AlaSystem s; memset(&s, 0, sizeof s); s.nv = nv; s.nf = nf; s.faces = faces; s.metric = metric; s.seam_weight = ASM_LAYER_SEAM_WEIGHT;
    AlaSlimStats st; double lo = INFINITY, hi = 0;
    if (ala_slim(arena, &s, uv, 400, 1e-9, &st)) fails++;
    for (size_t f = 0; f < nf; f++) {
        double gx[3], gy[3], j[4]; ala_gradients(metric+f, gx, gy); ala_jacobian(uv, faces+3*f, gx, gy, j);
        double E = .5*(j[0]+j[3]), F = .5*(j[0]-j[3]), G = .5*(j[2]+j[1]), H = .5*(j[2]-j[1]);
        double Q = hypot(E, H), R = hypot(F, G); lo = fmin(lo, Q-R); hi = fmax(hi, Q+R);
    }
    if (!(lo > .999) || !(hi < 1.001)) fails++;
    /* per-face weights (the qualification solve): the energy is the weighted sum, and the solve still reaches the isometry */
    {
        double *w = ARENA_ALLOC(arena, nf*sizeof *w), e0 = 0, e1;
        for (size_t f = 0; f < nf; f++) w[f] = f % 7 ? 1 : 1000;
        for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) { size_t v = (size_t)(y*K+x); uv[2*v] = 1.5*x; uv[2*v+1] = y/1.5; }
        for (size_t f = 0; f < nf; f++) {
            double gx[3], gy[3], j[4]; ala_gradients(metric+f, gx, gy); ala_jacobian(uv, faces+3*f, gx, gy, j);
            double det = j[0]*j[3]-j[1]*j[2], fro = j[0]*j[0]+j[1]*j[1]+j[2]*j[2]+j[3]*j[3];
            e0 += metric[f].area*w[f]*fro*(1+1/(det*det));
        }
        s.weight = w; e1 = ala_energy(&s, uv);
        AlaSystem t2; memset(&t2, 0, sizeof t2); t2.nv = nv; t2.nf = nf; t2.faces = faces; t2.metric = metric; t2.seam_weight = ASM_LAYER_SEAM_WEIGHT; t2.weight = w;
        AlaSlimStats st2; double wlo = INFINITY, whi = 0;
        if (ala_slim(arena, &t2, uv, 400, 1e-9, &st2)) fails++;
        for (size_t f = 0; f < nf; f++) {
            double gx[3], gy[3], j[4]; ala_gradients(metric+f, gx, gy); ala_jacobian(uv, faces+3*f, gx, gy, j);
            double E = .5*(j[0]+j[3]), F = .5*(j[0]-j[3]), G = .5*(j[2]+j[1]), H = .5*(j[2]-j[1]);
            double Q = hypot(E, H), R = hypot(F, G); wlo = fmin(wlo, Q-R); whi = fmax(whi, Q+R);
        }
        if (!(fabs(e1-e0) <= 1e-9*e0) || !(wlo > .999) || !(whi < 1.001)) fails++;
        fprintf(stderr, "  layer assembly weighted SLIM: energy %.6g (expected %.6g), singular values [%.6f, %.6f]: %s\n",
                e1, e0, wlo, whi, fails ? "FAIL" : "ok");
    }
    fprintf(stderr, "  layer assembly lone-chart SLIM (no seam rows): singular values [%.6f, %.6f], %d iterations: %s\n",
            lo, hi, st.iterations, fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

/* The qualification pass cuts for gross failures only: PHerc0358 4x5x5's measured charts. */
static int ala_selftest_fix_rules(void)
{
    int fails = 0;
    fails += ala_fix_gross_metric(.9983, .99999);    /* chart 206: one face at sigma 1.267 */
    fails += ala_fix_gross_metric(.8537, .9845);     /* chart 466, the worst crumpled chart left glued */
    fails += !ala_fix_gross_metric(.12, .14);        /* a Tutte disc */
    fails += !ala_fix_gross_metric(.97, .95);        /* 5% of the area outside the 25% band */
    fails += !ala_fix_gross_overlap(1133.8, 21944, 18602);   /* 239 over 573: 6.1% of the smaller */
    fails += !ala_fix_gross_overlap(327.2, 11000, 21944);    /* 234 over 239: 3.0% -- v19 cuts every overlap */
    fails += !ala_fix_gross_overlap(90, 1000, 1000);         /* 9% of a small chart, under ASM_LAYER_OVERLAP_VOX */
    fails += !ala_fix_gross_overlap(6.2, 10011, 10458);      /* PHerc0358 4x5x5 selection, charts 1562-1648: 0.06% */
    fails += ala_fix_gross_overlap(0.0, 1000, 1000);         /* no measured overlap: no cut */
    fprintf(stderr, "  layer assembly qualification cut rules (gross metric failures, every overlap): %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* The join classes of relate's vetoes: a layer-cut drop joins as class 4, a cross-wrap veto as class 5, a contact or
 * a recorded tear never (each switch on). */
static int ala_selftest_classes(void)
{
    int fails = 0; AsmChart ch[2]; memset(ch, 0, sizeof ch); AsmCorr corr[6]; memset(corr, 0, sizeof corr);
    AsmRun run = {0}; run.charts = ch; run.n_charts = 2; run.corr = corr; run.n_corr = 6;
    uint8_t mask[2] = {1, 1};
    AsmRelation r; memset(&r, 0, sizeof r); r.a = 0; r.b = 1; r.corr_first = 0; r.corr_count = 6; r.continuity = ASM_CONT_SOURCE;
    r.flags = ASM_REL_LAYER_CUT | ASM_REL_DROPPED; fails += ala_class(&run, &r, mask) != (ASM_LAYER_JOIN_LAYER_CUT ? 4 : -1);
    r.flags = ASM_REL_CROSSWRAP; fails += ala_class(&run, &r, mask) != (ASM_LAYER_JOIN_CROSSWRAP ? 5 : -1);
    r.flags = ASM_REL_CROSSWRAP | ASM_REL_CONTACT; fails += ala_class(&run, &r, mask) != -1;
    r.flags = ASM_REL_LAYER_CUT | ASM_REL_DROPPED | ASM_REL_TORN; fails += ala_class(&run, &r, mask) != -1;
    r.flags = ASM_REL_WEAK; fails += ala_class(&run, &r, mask) != 3;
    r.flags = ASM_REL_CROSSWRAP; r.continuity = 0; fails += ala_class(&run, &r, mask) != -1;   /* no source evidence */
    {   /* (experiment) a contact child and its parent: never a join; with VESUVIUS_LAYER_CHILD_REJOIN a class-5 one, unless a contact */
        int saved = ala_child_rejoin;
        ch[1].flags = ASM_CHART_CONTACT_CHILD; ch[1].parent = 0; r.flags = 0; r.continuity = ASM_CONT_SOURCE;
        ala_child_rejoin = 0; fails += ala_class(&run, &r, mask) != -1;
        ala_child_rejoin = 1; fails += ala_class(&run, &r, mask) != 5;
        r.flags = ASM_REL_CONTACT; fails += ala_class(&run, &r, mask) != -1;
        ala_child_rejoin = saved; ch[1].flags = 0; ch[1].parent = 0;
    }
    fprintf(stderr, "  layer assembly join classes of relate's vetoes (and the child-rejoin experiment): %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* A spring can lower total energy by stretching a tiny source triangle while
 * the large neighbour keeps aggregate area fractions nearly perfect. The
 * fine-source guard must retain all six vertices/two faces and reject that
 * step; a proxy solve remains explicitly unguarded for its separate transfer
 * certificate. Also check that the roundoff allowance cannot accumulate. */
static int ala_selftest_source_metric(void)
{
    Arena_T arena=Arena_new(); int fails=0;
    float xyz[18]={0,0,0, 100,0,0, 0,100,0, 200,0,0, 200.01f,0,0, 200,.01f,0};
    int32_t faces[6]={0,1,2,3,4,5}; AsmMetricFace ref[2];
    AsmChart chart={0};chart.nv=6;chart.nf=2;chart.xyz=xyz;chart.faces=faces;
    if(AsmMetric_prepare(&chart,ref)){Arena_dispose(&arena);return 1;}
    double initial[12],target[12],pin[6];
    for(int v=0;v<6;v++) {initial[2*v]=xyz[3*v];initial[2*v+1]=xyz[3*v+1];pin[v]=1e6;}
    memcpy(target,initial,sizeof target); target[8]=initial[6]+4*(initial[8]-initial[6]);
    double measured_hi[3]={0,0,0};size_t backtracks=0;
    for(int guarded=0;guarded<3;guarded++) {
        Arena_Mark mark=Arena_save(arena);double uv[12];memcpy(uv,initial,sizeof uv);
        AlaSystem system={0};system.nv=6;system.nf=2;system.faces=faces;system.metric=ref;
        system.pin_w=pin;system.pin_uv=target;system.preserve_source_metric=guarded!=0;
        system.source_metric_barrier=guarded==2?ASM_LAYER_SOURCE_BARRIER_WEIGHT:0;
        AlaSlimStats st;
        if(ala_slim(arena,&system,uv,80,1e-10,&st))fails++;
        double lo,hi;
        if(!ala_source_metric(&system,uv,1,&lo,&hi))fails++;
        measured_hi[guarded]=hi;
        if(guarded) {
            if(!AsmMetric_within25(lo,hi) || !(st.energy_after<st.energy_before))fails++;
            if(guarded==1) {if(!st.source_metric_backtracks)fails++;backtracks=st.source_metric_backtracks;}
        } else if(!(hi>2))fails++; /* prove this fixture exercises the former admission hole */
        if(system.nv!=6 || system.nf!=2 || memcmp(faces,(int32_t[]){0,1,2,3,4,5},sizeof faces))fails++;
        Arena_restore(arena,mark);
    }
    {
        const double samples[]={.76,.85,1,1.2,1.249};double step=1e-7;
        for(size_t k=0;k<sizeof samples/sizeof *samples;k++) {
            double sigma=samples[k],coefficient,unused;
            double energy=ala_source_barrier(.25,sigma,&coefficient);
            double numerical=(ala_source_barrier(.25,sigma+step,&unused)-ala_source_barrier(.25,sigma-step,&unused))/(2*step);
            double analytic=2*(sigma-1)*coefficient;
            if(!(energy>=0) || !(coefficient>0) || fabs(numerical-analytic)>1e-5*fmax(1,fabs(analytic)))fails++;
        }
        double coefficient;
        if(isfinite(ala_source_barrier(.25,.75,&coefficient)) || isfinite(ala_source_barrier(.25,1.25,&coefficient)))fails++;
    }
    {
        /* Check the rotated full-Jacobian surrogate against the actual energy,
         * not just the scalar barrier derivative. A unit reference triangle
         * makes the four non-origin UV coordinates exactly the entries of J. */
        int32_t triangle[3]={0,1,2};AsmMetricFace unit={1,0,1,.5};
        AlaSystem system={0};system.nv=3;system.nf=1;system.faces=triangle;system.metric=&unit;
        system.preserve_source_metric=1;system.source_metric_barrier=ASM_LAYER_SOURCE_BARRIER_WEIGHT;
        double j[4]={1.05,.12,-.06,.87},uv[6]={0,0,j[0],j[2],j[1],j[3]};
        double E=.5*(j[0]+j[3]),F=.5*(j[0]-j[3]),G=.5*(j[2]+j[1]),H=.5*(j[2]-j[1]);
        double Q=hypot(E,H),R=hypot(F,G),s1=Q+R,s2=Q-R,a1=atan2(G,F),a2=atan2(H,E),phi=.5*(a2+a1);
        double cp=cos(phi),sp=sin(phi),ct=cos(a2),sn=sin(a2),b1,b2,radius=ala_source_barrier_radius(&system,0);
        ala_source_barrier(radius,s1,&b1);ala_source_barrier(radius,s2,&b2);
        double m1=(s1+1)*(s1*s1+1)/(s1*s1*s1)+system.source_metric_barrier*b1,m2=(s2+1)*(s2*s2+1)/(s2*s2*s2)+system.source_metric_barrier*b2;
        double M[4]={cp*cp*m1+sp*sp*m2,cp*sp*(m1-m2),cp*sp*(m1-m2),sp*sp*m1+cp*cp*m2};
        double d[4]={j[0]-ct,j[1]+sn,j[2]-sn,j[3]-ct};
        double gradient[4]={M[0]*d[0]+M[1]*d[2],M[0]*d[1]+M[1]*d[3],M[2]*d[0]+M[3]*d[2],M[2]*d[1]+M[3]*d[3]};
        const int at[4]={2,4,3,5};double step=1e-7;
        for(int k=0;k<4;k++) {
            uv[at[k]]+=step;double plus=ala_energy(&system,uv);
            uv[at[k]]-=2*step;double minus=ala_energy(&system,uv);uv[at[k]]+=step;
            double numerical=(plus-minus)/(2*step);
            if(fabs(numerical-gradient[k])>1e-6*fmax(1,fabs(gradient[k])))fails++;
        }
    }
    {
        int32_t triangle[3]={0,1,2};AsmMetricFace unit={1,0,1,.5};
        AlaSystem system={0};system.nv=3;system.nf=1;system.faces=triangle;system.metric=&unit;
        double bounds[2]={.75-.5*ASM_METRIC_ROUNDOFF,1};
        double trial[6]={0,0,.75-1.5*ASM_METRIC_ROUNDOFF,0,0,1};
        if(ala_source_preserved(&system,bounds,trial))fails++;
        bounds[0]=.5;bounds[1]=2;trial[2]=.4;trial[5]=1.8;
        if(ala_source_preserved(&system,bounds,trial))fails++; /* improved stretch cannot buy collapse */
        trial[2]=.6;trial[5]=2.2;
        if(ala_source_preserved(&system,bounds,trial))fails++;
    }
    {
        /* A large chart cannot pay the 10% area allowance of a separate tiny
         * chart. Within one chart the existing 5% area allowance is retained. */
        int32_t chart_ids[2]={0,1};double bounds[4]={1,1,1,1},trial[12];
        memcpy(trial,initial,sizeof trial);trial[8]=initial[6]+1.2*(initial[8]-initial[6]);
        AlaSystem system={0};system.nv=6;system.nf=2;system.faces=faces;system.metric=ref;system.source_face_chart=chart_ids;
        if(ala_source_preserved(&system,bounds,trial))fails++;
        chart_ids[1]=0;if(!ala_source_preserved(&system,bounds,trial))fails++;
    }
    fprintf(stderr,"  layer assembly fine-source metric: unguarded max %.9g, guarded %.9g, barrier %.9g, %zu backtracks; barrier gradient: %s\n",
            measured_hi[0],measured_hi[1],measured_hi[2],backtracks,fails?"FAIL":"ok");
    Arena_dispose(&arena);return fails;
}

/* The stacked-layer certificate on one candidate union (AsmWinding_union, the bottom-up's own): the members of roots ra
 * and rb, their seams joined so far and the candidate relation.  1 = only folds or turns between the union's stacked
 * layer pairs (one sheet); 0 = a fused wall, a duplicated surface, a wrap shortcut or an unreached pair. */
static int ala_union_certified_scan(Arena_T arena, const AsmRun *run, const AsmWinding *w, AlaUnion *u, const uint8_t *join,
                               size_t ra, size_t rb, size_t rel, AlaGroupStats *gs)
{
    size_t nc = run->n_charts, nr = run->n_rels, n = 0; Arena_Mark mark = Arena_save(arena);
    size_t *owner = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *owner), *chart = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *chart);
    uint8_t *in = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    for (size_t c = 0; c < nc; c++) owner[c] = SIZE_MAX;
    for (size_t m = ra; m != SIZE_MAX; m = u->next[m]) { chart[n++] = m; owner[m] = ra; in[m] = 1; }
    for (size_t m = rb; m != SIZE_MAX; m = u->next[m]) { chart[n++] = m; owner[m] = rb; in[m] = 1; }
    size_t *first = ARENA_CALLOC(arena, nc+1, sizeof *first);
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        if (r->a < 0 || r->b < 0 || r->a == r->b || !(join[i] || i == rel) || !in[r->a] || !in[r->b]) continue;
        first[(size_t)r->a+1]++; first[(size_t)r->b+1]++;
    }
    for (size_t c = 0; c < nc; c++) first[c+1] += first[c];
    size_t *list = ARENA_ALLOC(arena, (first[nc] ? first[nc] : 1)*sizeof *list), *fill = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *fill);
    memcpy(fill, first, nc*sizeof *fill);
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        if (r->a < 0 || r->b < 0 || r->a == r->b || !(join[i] || i == rel) || !in[r->a] || !in[r->b]) continue;
        list[fill[r->a]++] = i; list[fill[r->b]++] = i;
    }
    AsmWindingVerdict v; memset(&v, 0, sizeof v);
    int ok = !AsmWinding_union(w, run, arena, chart, n, owner, ra, rb, first, list, &v) && v.tested && !v.fused &&
             !v.double_surface && !v.cycles && !v.unreached;
    if (ok) gs->certified_folds++; else if (v.fused) gs->certified_fused++;
    Arena_restore(arena, mark);
    return ok;
}

static int ala_evictable_scan(Arena_T arena, const AsmRun *run, const uint8_t *join, const uint8_t *member, size_t count, size_t c)
{
    size_t nc = run->n_charts, nr = run->n_rels; Arena_Mark mark = Arena_save(arena);
    size_t *first = ARENA_CALLOC(arena, nc+1, sizeof *first);
    for (size_t i = 0; i < nr; i++) { const AsmRelation *r = run->rels+i; if (join[i] && member[r->a] && member[r->b]) { first[(size_t)r->a+1]++; first[(size_t)r->b+1]++; } }
    for (size_t k = 0; k < nc; k++) first[k+1] += first[k];
    size_t *adj = ARENA_ALLOC(arena, (first[nc] ? first[nc] : 1)*sizeof *adj), *fill = ARENA_ALLOC(arena, nc*sizeof *fill);
    memcpy(fill, first, nc*sizeof *fill);
    for (size_t i = 0; i < nr; i++) { const AsmRelation *r = run->rels+i; if (join[i] && member[r->a] && member[r->b]) { adj[fill[r->a]++] = (size_t)r->b; adj[fill[r->b]++] = (size_t)r->a; } }
    size_t seed = SIZE_MAX; double total = 0;
    for (size_t k = 0; k < nc; k++) if (member[k] && k != c) { total += run->charts[k].area3d; if (seed == SIZE_MAX || run->charts[k].area3d > run->charts[seed].area3d) seed = k; }
    int ok = 1;
    if (seed != SIZE_MAX) {
        uint8_t *seen = ARENA_CALLOC(arena, nc, 1); size_t *queue = ARENA_ALLOC(arena, (count ? count : 1)*sizeof *queue), head = 0, tail = 0;
        double reached = 0; seen[seed] = 1; queue[tail++] = seed;
        while (head < tail) {
            size_t u = queue[head++]; reached += run->charts[u].area3d;
            for (size_t k = first[u]; k < first[u+1]; k++) { size_t v = adj[k]; if (v != c && !seen[v] && tail < count) { seen[v] = 1; queue[tail++] = v; } }
        }
        ok = total-reached < ASM_LAYER_EVICT_AREA;
    }
    Arena_restore(arena, mark); return ok;
}

static uint64_t ala_test_rng(uint64_t *x)   /* splitmix64 */
{ uint64_t z = (*x += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30))*0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27))*0x94d049bb133111ebULL; return z ^ (z >> 31); }

/* (2026-10-27) the pair index against the two linear scans it replaced: duplicates (the first stays), both orders,
 * self pairs, negative ends, absent pairs */
static int ala_selftest_pair_index(void)
{
    Arena_T arena = Arena_new(); int fails = 0; uint64_t rng = 7;
    for (int trial = 0; trial < 40; trial++) {
        size_t nc = 3+(size_t)(ala_test_rng(&rng)%40), nr = (size_t)(ala_test_rng(&rng)%200);
        AsmRelation *rel = ARENA_CALLOC(arena, nr ? nr : 1, sizeof *rel);
        for (size_t i = 0; i < nr; i++) {
            rel[i].a = (int32_t)(ala_test_rng(&rng)%(nc+1))-1; rel[i].b = (int32_t)(ala_test_rng(&rng)%(nc+1))-1;
            if (ala_test_rng(&rng)%9 == 0) rel[i].b = rel[i].a;
        }
        AlaPairIndex x; ala_pair_index_init(arena, &x, nr);
        for (size_t i = 0; i < nr; i++) ala_pair_index_put(&x, rel[i].a, rel[i].b, i);
        for (size_t a = 0; a < nc; a++) for (size_t b = 0; b < nc; b++) {
            size_t want = SIZE_MAX;
            for (size_t i = 0; i < nr && want == SIZE_MAX; i++)
                if (((size_t)rel[i].a == a && (size_t)rel[i].b == b) || ((size_t)rel[i].a == b && (size_t)rel[i].b == a)) want = i;
            if (ala_pair_index_get(&x, a, b) != want) fails++;
        }
    }
    fprintf(stderr, "  layer assembly pair index == the first-match scans (40 random relation sets): %s\n", fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}

/* (2026-10-27) the union-local certificate against the global one on random windings: every union a random grouping
 * proposes, the same verdict counters and the same certificate statistics */
static int ala_selftest_union_local(void)
{
    Arena_T arena = Arena_new(); int fails = 0, tested = 0, certified = 0; uint64_t rng = 11;
    for (int trial = 0; trial < 60; trial++) {
        size_t nc = 4+(size_t)(ala_test_rng(&rng)%36), nr = 2*nc+(size_t)(ala_test_rng(&rng)%(3*nc)), np = nc+(size_t)(ala_test_rng(&rng)%(4*nc));
        AsmChart *ch = ARENA_CALLOC(arena, nc, sizeof *ch); AsmRelation *rel = ARENA_CALLOC(arena, nr, sizeof *rel);
        for (size_t c = 0; c < nc; c++) { ch[c].id = (int32_t)c; ch[c].area3d = 1+(double)(ala_test_rng(&rng)%100); }
        for (size_t i = 0; i < nr; i++) {
            rel[i].a = (int32_t)(ala_test_rng(&rng)%nc); rel[i].b = (int32_t)(ala_test_rng(&rng)%nc);
            rel[i].seam_len = (double)(ala_test_rng(&rng)%50);
            if (ala_test_rng(&rng)%13 == 0) rel[i].a = -1;
        }
        AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = nc; run.rels = rel; run.n_rels = nr;
        AsmWinding w; memset(&w, 0, sizeof w); w.n_charts = nc; w.n_rels = nr; w.n_pairs = np;
        w.cross = ARENA_CALLOC(arena, nr, sizeof *w.cross); w.pair = ARENA_CALLOC(arena, np, sizeof *w.pair);
        for (size_t i = 0; i < nr; i++) {
            w.cross[i].valid = ala_test_rng(&rng)%5 != 0;
            w.cross[i].lift_a = (float)((double)(ala_test_rng(&rng)%2000)/300.0-3.3);
            w.cross[i].lift_b = (float)((double)(ala_test_rng(&rng)%2000)/300.0-3.3);
            w.cross[i].cross = (float)((double)(ala_test_rng(&rng)%1000)/320.0-1.55);
        }
        for (size_t p = 0; p < np; p++) {
            AsmWindingPair *P = w.pair+p; P->a = (int32_t)(ala_test_rng(&rng)%nc);
            do P->b = (int32_t)(ala_test_rng(&rng)%nc); while (P->b == P->a);
            P->lift_a = (float)((double)(ala_test_rng(&rng)%4000)/300.0-6.6); P->lift_b = (float)((double)(ala_test_rng(&rng)%4000)/300.0-6.6);
            P->valid = 1; P->wall = (uint8_t)(ala_test_rng(&rng)%2); P->d_median = (float)(ala_test_rng(&rng)%20);
            P->via = ala_test_rng(&rng)%3 ? -1 : (int32_t)(ala_test_rng(&rng)%nc); P->via_valid = P->via >= 0;
            P->lift_via = (float)((double)(ala_test_rng(&rng)%4000)/300.0-6.6);
        }
        w.pair_first = ARENA_CALLOC(arena, nc+1, sizeof *w.pair_first); w.pair_list = ARENA_ALLOC(arena, 2*np*sizeof *w.pair_list);
        for (size_t p = 0; p < np; p++) { w.pair_first[(size_t)w.pair[p].a+1]++; w.pair_first[(size_t)w.pair[p].b+1]++; }
        for (size_t c = 0; c < nc; c++) w.pair_first[c+1] += w.pair_first[c];
        size_t *fill = ARENA_ALLOC(arena, nc*sizeof *fill); memcpy(fill, w.pair_first, nc*sizeof *fill);
        for (size_t p = 0; p < np; p++) { w.pair_list[fill[w.pair[p].a]++] = p; w.pair_list[fill[w.pair[p].b]++] = p; }
        AlaUnion u;
        u.parent = ARENA_ALLOC(arena, nc*sizeof *u.parent); u.size = ARENA_ALLOC(arena, nc*sizeof *u.size);
        u.next = ARENA_ALLOC(arena, nc*sizeof *u.next); u.tail = ARENA_ALLOC(arena, nc*sizeof *u.tail); u.parity = ARENA_CALLOC(arena, nc, 1);
        for (size_t c = 0; c < nc; c++) { u.parent[c] = c; u.size[c] = 1; u.next[c] = SIZE_MAX; u.tail[c] = c; }
        uint8_t *join = ARENA_CALLOC(arena, nr, 1);
        AlaCert cert; ala_cert_build(arena, &run, &cert);
        for (size_t k = 0; k < nr; k++) {   /* every relation a candidate in turn: certify, then merge either way */
            const AsmRelation *r = rel+k; if (r->a < 0 || r->b < 0 || r->a == r->b) continue;
            size_t ra = ala_find(&u, (size_t)r->a, NULL), rb = ala_find(&u, (size_t)r->b, NULL); if (ra == rb) { join[k] = 1; continue; }
            AlaGroupStats g1, g2; memset(&g1, 0, sizeof g1); memset(&g2, 0, sizeof g2);
            int scan = ala_union_certified_scan(arena, &run, &w, &u, join, ra, rb, k, &g1);
            int local = ala_union_certified(arena, &run, &w, &u, join, ra, rb, k, &g2, &cert);
            tested++; certified += local;
            if (scan != local || g1.certified_folds != g2.certified_folds || g1.certified_fused != g2.certified_fused) fails++;
            if (ala_test_rng(&rng)%4) {   /* merge: small under big, as ala_group does */
                size_t small = u.size[ra] <= u.size[rb] ? ra : rb, big = small == ra ? rb : ra;
                u.parent[small] = big; u.size[big] += u.size[small]; u.next[u.tail[big]] = small; u.tail[big] = u.tail[small];
                join[k] = 1;
            }
        }
        for (size_t c = 0; c < nc; c++) if (cert.owner[c] != SIZE_MAX || cert.pos[c] != SIZE_MAX || cert.in[c]) fails++;
    }
    fprintf(stderr, "  layer assembly union-local certificate == the global scans (%d unions, %d certified, scratch restored): %s\n",
            tested, certified, fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails || !tested;
}

/* (2026-10-27) the group-local eviction test against the scan, on random join graphs with self relations, repeated
 * pairs, relations leaving the group and group charts an earlier eviction took out of member[] */
static int ala_selftest_evictable_local(void)
{
    Arena_T arena = Arena_new(); int fails = 0, checked = 0, evictable = 0; uint64_t rng = 23;
    for (int trial = 0; trial < 80; trial++) {
        size_t nc = 3+(size_t)(ala_test_rng(&rng)%30), nr = (size_t)(ala_test_rng(&rng)%(4*nc));
        AsmChart *ch = ARENA_CALLOC(arena, nc, sizeof *ch); AsmRelation *rel = ARENA_CALLOC(arena, nr ? nr : 1, sizeof *rel);
        for (size_t c = 0; c < nc; c++) ch[c].area3d = (double)(ala_test_rng(&rng)%3 ? 1+ala_test_rng(&rng)%3000 : 1+ala_test_rng(&rng)%30);
        uint8_t *join = ARENA_CALLOC(arena, nr ? nr : 1, 1), *member = ARENA_CALLOC(arena, nc, 1);
        for (size_t i = 0; i < nr; i++) {
            rel[i].a = (int32_t)(ala_test_rng(&rng)%nc); rel[i].b = (int32_t)(ala_test_rng(&rng)%nc);
            join[i] = ala_test_rng(&rng)%4 != 0;
        }
        AsmRun run; memset(&run, 0, sizeof run); run.charts = ch; run.n_charts = nc; run.rels = rel; run.n_rels = nr;
        size_t *group = ARENA_ALLOC(arena, nc*sizeof *group), count = 0;
        for (size_t c = 0; c < nc; c++) if (ala_test_rng(&rng)%5) { member[c] = 1; group[count++] = c; }
        AlaTouch touch; ala_touch_build(arena, &run, &touch);
        for (size_t q = 0; q < count; q++) {
            size_t c = group[q];
            if (ala_test_rng(&rng)%7 == 0) { member[c] = 0; continue; }   /* evicted earlier in the round */
            int scan = ala_evictable_scan(arena, &run, join, member, count, c);
            int local = ala_evictable(arena, &run, join, member, group, count, c, &touch);
            int built = ala_evictable(arena, &run, join, member, group, count, c, NULL);
            checked++; evictable += local;
            if (scan != local || scan != built) fails++;
        }
    }
    fprintf(stderr, "  layer assembly group-local eviction == the scan (%d candidates, %d evictable): %s\n", checked, evictable, fails ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails || !checked;
}

/* (2026-10-29) progressive embedding inside the joint SLIM: a 9 x 9 unit grid with its rim pinned and its centre vertex
 * pulled 2.6 cells across its neighbours.  With the repair the solve must end with every face oriented and no higher
 * energy than without it after the same iterations; when the plain solve was flip-limited, the repair must have taken
 * longer steps. */
static int ala_selftest_progressive_embedding(void)
{
    int fails = ProgEmbed_selftest()+AsmSeamRemesh_selftest();
    enum { K = 9 };
    Arena_T arena = Arena_new();
    size_t nv = K*K, nf = 2*(K-1)*(K-1), t = 0;
    int32_t *faces = ARENA_ALLOC(arena, 3*nf*sizeof *faces); AsmMetricFace *metric = ARENA_ALLOC(arena, nf*sizeof *metric);
    double *rest = ARENA_ALLOC(arena, 2*nv*sizeof *rest), *pin_w = ARENA_CALLOC(arena, nv, sizeof *pin_w);
    double *pin_uv = ARENA_ALLOC(arena, 2*nv*sizeof *pin_uv), *uv = ARENA_ALLOC(arena, 2*nv*sizeof *uv);
    for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) {
        size_t v = (size_t)(y*K+x); rest[2*v] = x; rest[2*v+1] = y;
        pin_uv[2*v] = x; pin_uv[2*v+1] = y;
        if (x == 0 || y == 0 || x == K-1 || y == K-1) pin_w[v] = 1e4;
    }
    size_t centre = (size_t)(4*K+4); pin_w[centre] = 1e4; pin_uv[2*centre] = 6.6; pin_uv[2*centre+1] = 4.3;
    for (int y = 0; y+1 < K; y++) for (int x = 0; x+1 < K; x++) {
        int32_t a = y*K+x, b = a+1, c = a+K, d = c+1, tri[2][3] = {{a, b, d}, {a, d, c}};
        for (int q = 0; q < 2; q++, t++) for (int k = 0; k < 3; k++) faces[3*t+(size_t)k] = tri[q][k];
    }
    for (size_t f = 0; f < nf; f++) {
        AsmChart view = {0}; float p[9]; int32_t loc[3] = {0, 1, 2};
        for (int k = 0; k < 3; k++) { p[3*k] = (float)rest[2*(size_t)faces[3*f+(size_t)k]]; p[3*k+1] = (float)rest[2*(size_t)faces[3*f+(size_t)k]+1]; p[3*k+2] = 0; }
        view.nv = 3; view.nf = 1; view.xyz = p; view.faces = loc;
        if (AsmMetric_prepare(&view, metric+f)) fails++;
    }
    double energy[2] = {0, 0}; AlaSlimStats st[2]; int oriented[2] = {1, 1};
    for (int arm = 0; arm < 2; arm++) {
        AlaSystem s; memset(&s, 0, sizeof s); s.nv = nv; s.nf = nf; s.faces = faces; s.metric = metric; s.seam_weight = ASM_LAYER_SEAM_WEIGHT;
        s.pin_w = pin_w; s.pin_uv = pin_uv; s.no_progressive_embedding = arm == 0;
        memcpy(uv, rest, 2*nv*sizeof *uv);
        Arena_Mark m = Arena_save(arena);
        if (ala_slim(arena, &s, uv, 12, 1e-12, &st[arm])) fails++;
        Arena_restore(arena, m);
        energy[arm] = st[arm].energy_after;
        for (size_t f = 0; f < nf; f++) oriented[arm] &= UvGuard_positive(uv, faces+3*f);
    }
    int ok = oriented[0] && oriented[1] && energy[1] <= energy[0]*(1+1e-9) &&
             (st[0].flip_limited == 0 || st[1].pe_accepted > 0 || st[1].alpha_sum > st[0].alpha_sum);
    if (!ok) fails++;
    fprintf(stderr, "  layer SLIM with progressive embedding: energy %.6g (plain %.6g), flip-limited %d / %d, repaired steps taken %d, "
                    "mean step %.4f (plain %.4f): %s\n", energy[1], energy[0], st[1].flip_limited, st[0].flip_limited, st[1].pe_accepted,
            st[1].iterations ? st[1].alpha_sum/st[1].iterations : 0, st[0].iterations ? st[0].alpha_sum/st[0].iterations : 0, ok ? "ok" : "FAIL");
    Arena_dispose(&arena);
    return fails;
}

/* (2026-10-29) the qualification's face-level overlap trim: chart 0 (an 8 x 8 unit grid) under chart 1 (a 3 x 3 grid laid
 * over its corner, 2 x 2 cells overlapping), joined to chart 2 through witnesses on chart 0's left column.  The trim must
 * remove chart 0's faces under chart 1 and nothing else, keep the witness faces, and leave no remaining overlap; with
 * chart 1 covering most of chart 0 the trim must be refused (the caller cuts the whole chart). */
/* a face as its sorted source-vertex triple (21 bits each), for the selftests' face-ownership comparisons */
static uint64_t ala_selftest_face_key(const int32_t *vid, const int32_t *f)
{
    uint64_t v[3] = {(uint32_t)vid[f[0]], (uint32_t)vid[f[1]], (uint32_t)vid[f[2]]}, s = 0;
    if (v[0] > v[1]) { s = v[0]; v[0] = v[1]; v[1] = s; }
    if (v[1] > v[2]) { s = v[1]; v[1] = v[2]; v[2] = s; }
    if (v[0] > v[1]) { s = v[0]; v[0] = v[1]; v[1] = s; }
    return v[0] << 42 | v[1] << 21 | v[2];
}

static int ala_selftest_overlap_trim(void)
{
    int fails = 0;
    for (int arm = 0; arm < 2; arm++) {
        Arena_T arena = Arena_new();
        int W0 = 8, W1 = arm ? 8 : 3; double o1 = arm ? .5 : 5.5;   /* chart 1's origin in the layout */
        AsmChart ch[3]; memset(ch, 0, sizeof ch);
        for (int c = 0; c < 3; c++) {
            int W = c == 0 ? W0 : c == 1 ? W1 : 2; double ox = c == 1 ? o1 : c == 2 ? -1.5 : 0, oy = c == 1 ? o1 : 0;
            AsmChart *C = ch+c; C->nv = (size_t)(W*W); C->nf = (size_t)(2*(W-1)*(W-1));
            C->xyz = ARENA_CALLOC(arena, 3*C->nv, sizeof *C->xyz); C->placed_uv = ARENA_ALLOC(arena, 2*C->nv*sizeof *C->placed_uv);
            C->uv = ARENA_CALLOC(arena, 2*C->nv, sizeof *C->uv); C->boundary = ARENA_CALLOC(arena, C->nv, 1);
            C->faces = ARENA_ALLOC(arena, 3*C->nf*sizeof *C->faces);
            C->vid = ARENA_ALLOC(arena, C->nv*sizeof *C->vid); C->nrm = ARENA_CALLOC(arena, 3*C->nv, sizeof *C->nrm);
            C->id = c; C->parent = -1;
            for (int j = 0; j < W; j++) for (int i = 0; i < W; i++) {
                size_t v = (size_t)(j*W+i); C->placed_uv[2*v] = ox+i; C->placed_uv[2*v+1] = oy+j; C->vid[v] = (int32_t)v;
                C->xyz[3*v+1] = (float)(oy+j); C->xyz[3*v+2] = (float)(ox+i); C->xyz[3*v] = (float)(10*c);
                C->boundary[v] = (uint8_t)(i == 0 || j == 0 || i == W-1 || j == W-1);
            }
            size_t f = 0;
            for (int j = 0; j+1 < W; j++) for (int i = 0; i+1 < W; i++) {
                int32_t a = j*W+i, b = a+1, cc = a+W+1, d = a+W, tri[2][3] = {{a, b, cc}, {a, cc, d}};
                for (int q = 0; q < 2; q++, f++) for (int k = 0; k < 3; k++) C->faces[3*f+(size_t)k] = tri[q][k];
            }
        }
        /* relation 0 joins chart 0 and chart 2: witnesses at chart 0's left column */
        AsmCorr corr[8]; memset(corr, 0, sizeof corr);
        for (int j = 0; j < W0; j++) { corr[j].va = j*W0; corr[j].vb = j < 2 ? j*2+1 : 1; }
        AsmRelation rel; memset(&rel, 0, sizeof rel); rel.a = 0; rel.b = 2; rel.corr_first = 0; rel.corr_count = W0;
        AsmRun run; memset(&run, 0, sizeof run); run.charts = ch; run.n_charts = 3; run.rels = &rel; run.n_rels = 1;
        run.corr = corr; run.n_corr = (size_t)W0;
        AlaTouch touch; ala_touch_build(arena, &run, &touch);
        uint8_t join[1] = {1};
        size_t nf0 = ch[0].nf, removed = 0; double removed_area = 0;
        Arena_T keep = Arena_new(); AlaShed got = {0, 0, 0, NULL};
        uint64_t *before = ARENA_ALLOC(keep, nf0*sizeof *before);   /* chart 0's faces, as sorted vertex triples */
        for (size_t t = 0; t < nf0; t++) before[t] = ala_selftest_face_key(ch[0].vid, ch[0].faces+3*t);
        qsort(before, nf0, sizeof *before, ala_u64_order);
        int rc = ala_trim_overlap(arena, &run, &touch, join, 0, 1, &removed, &removed_area, keep, &got, NULL);
        size_t left = 0, witness_kept = 1;
        for (size_t t = 0; t < ch[0].nf; t++) {
            double p[6]; const int32_t *f = ch[0].faces+3*t;
            for (int k = 0; k < 3; k++) { p[2*k] = ch[0].placed_uv[2*(size_t)f[k]]; p[2*k+1] = ch[0].placed_uv[2*(size_t)f[k]+1]; }
            for (size_t g = 0; g < ch[1].nf; g++) {
                double r[6]; const int32_t *h = ch[1].faces+3*g;
                for (int k = 0; k < 3; k++) { r[2*k] = ch[1].placed_uv[2*(size_t)h[k]]; r[2*k+1] = ch[1].placed_uv[2*(size_t)h[k]+1]; }
                if (ala_tri_overlap(p, r, 1e-3)) { left++; break; }
            }
        }
        for (int j = 0; j < W0; j++) {
            int has = 0; for (size_t t = 0; t < ch[0].nf; t++) has |= ch[0].faces[3*t] == j*W0 || ch[0].faces[3*t+1] == j*W0 || ch[0].faces[3*t+2] == j*W0;
            witness_kept &= (size_t)has;
        }
        int ok = arm ? rc == 1 && ch[0].nf == nf0 && !got.nf
                     : rc == 0 && removed == 8 && ch[0].nf == nf0-8 && left == 0 && witness_kept && fabs(removed_area-4) < 1e-6;
        /* (2026-10-29) the removed faces become one contact child of chart 0 at their glued layout; by source vertex the
         * parent's faces and the child's are chart 0's faces before the trim (the audit's face ownership) */
        int shed_ok = 1; size_t kids = 0, kid_faces = 0; double kid_area = 0;
        if (!arm) {
            run.arena = arena; run.cap_charts = run.n_charts;   /* a full array: the child grows it (ASM_GROW) */
            shed_ok = got.chart == 0 && got.nf == removed && !ala_shed_children(keep, &run, &got, 1, NULL, NULL, &kids, &kid_faces, &kid_area, NULL, 0, NULL) &&
                      kids == 1 && kid_faces == removed && run.n_charts == 4 && fabs(kid_area-removed_area) < 1e-9;
            if (shed_ok) {
                const AsmChart *P = run.charts, *K = run.charts+3;
                shed_ok = K->parent == 0 && (K->flags & ASM_CHART_CONTACT_CHILD) && K->id == 3 && K->nf == removed && K->placed_uv;
                for (size_t t = 0; t < K->nf && shed_ok; t++) for (int k = 0; k < 3; k++) {
                    int32_t w = K->faces[3*t+(size_t)k], v = K->vid[w];
                    shed_ok &= v == got.faces[3*t+(size_t)k] && !memcmp(K->placed_uv+2*(size_t)w, P->placed_uv+2*(size_t)v, 2*sizeof(double));
                }
                uint64_t *after = ARENA_ALLOC(keep, nf0*sizeof *after); size_t n_after = 0;
                for (size_t t = 0; t < P->nf && n_after < nf0; t++) after[n_after++] = ala_selftest_face_key(P->vid, P->faces+3*t);
                for (size_t t = 0; t < K->nf && n_after < nf0; t++) after[n_after++] = ala_selftest_face_key(K->vid, K->faces+3*t);
                qsort(after, n_after, sizeof *after, ala_u64_order);
                shed_ok &= P->nf+K->nf == nf0 && n_after == nf0 && !memcmp(before, after, nf0*sizeof *after);
            }
        }
        if (!ok || !shed_ok) fails++;
        fprintf(stderr, "  layer qualification overlap trim (%s): rc %d, %zu faces removed (%.2f vox^2), %zu overlapping left, witnesses kept %zu, "
                "%zu contact child (%zu faces), every original face owned once: %s\n",
                arm ? "chart swallowed: refused" : "corner overlap", rc, removed, removed_area, left, witness_kept, kids, kid_faces,
                ok && shed_ok ? "ok" : "FAIL");
        Arena_dispose(&keep); Arena_dispose(&arena);
    }
    return fails;
}

/* (2026-10-29) An overlap cannot-link takes the cheapest joins between its charts: two strongly joined quads bridged by
 * a 12-witness cross-wrap rejoin lose only the bridge (a second pair across the same bridge is then already apart); with
 * the bridge strong and chart 0 hanging on one 8-witness join, the overlap (0, 6) cuts chart 0 off instead; a pair
 * already apart cuts nothing. */
static int ala_selftest_mincut(void)
{
    enum { NC = 8, NR = 9 };
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch[NC]; memset(ch, 0, sizeof ch); float uv[2] = {0, 0};
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = NC;
    for (int c = 0; c < NC; c++) { ch[c].id = c; ch[c].parent = -1; ch[c].uv = uv; ch[c].nv = 1; ch[c].area3d = 100; }
    AsmCorr corr[64]; memset(corr, 0, sizeof corr); run.corr = corr; run.n_corr = 64;
    AsmRelation rel[NR]; memset(rel, 0, sizeof rel); run.rels = rel; run.n_rels = NR;
    int pairs[NR][2] = {{0, 1}, {1, 2}, {2, 3}, {0, 2}, {4, 5}, {5, 6}, {6, 7}, {4, 6}, {3, 4}};
    for (int i = 0; i < NR; i++) {
        rel[i].a = pairs[i][0]; rel[i].b = pairs[i][1]; rel[i].corr_first = 0; rel[i].corr_count = 20; rel[i].rms = .5;
        rel[i].continuity = ASM_CONT_SOURCE;
    }
    rel[8].flags = ASM_REL_CROSSWRAP; rel[8].corr_count = 12;
    uint8_t in_play[NC], allowed[NR]; memset(in_play, 1, sizeof in_play);
    if (ala_class(&run, rel+8, in_play) != 5 || ala_class(&run, rel, in_play) != 1) fails++;
    AlaTouch touch; ala_touch_build(arena, &run, &touch);
    int64_t extra[2] = {ala_pair_key(1, 6), ala_pair_key(2, 5)};
    size_t pairs_cut = 0, cut = 0; double price = 0;
    memset(allowed, 1, sizeof allowed);
    ala_cut_cannot_links(arena, &run, &touch, in_play, allowed, extra, 2, 1, &pairs_cut, &cut, &price);
    int bridge = pairs_cut == 2 && cut == 1 && !allowed[8] && fabs(price-.05*12/1.5) < 1e-3;   /* both pairs crossed it */
    for (int i = 0; i < 8; i++) bridge &= allowed[i];
    rel[8].flags = 0; rel[8].corr_count = 40; rel[0].corr_count = 8;
    memset(allowed, 1, sizeof allowed); allowed[3] = 0;
    extra[0] = ala_pair_key(0, 6); pairs_cut = cut = 0; price = 0;
    ala_cut_cannot_links(arena, &run, &touch, in_play, allowed, extra, 1, 1, &pairs_cut, &cut, &price);
    int hanging = pairs_cut == 1 && cut == 1 && !allowed[0] && allowed[8];
    pairs_cut = cut = 0; price = 0;
    ala_cut_cannot_links(arena, &run, &touch, in_play, allowed, extra, 1, 1, &pairs_cut, &cut, &price);
    int apart = pairs_cut == 0 && cut == 0;
    fails += !bridge+!hanging+!apart;
    fprintf(stderr, "  layer overlap minimum cut: weak cross-wrap bridge cut alone %s, hanging chart cut off %s, pair already apart %s\n",
            bridge ? "ok" : "FAIL", hanging ? "ok" : "FAIL", apart ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-11-16, lqa3, FIX_BAND10) ala_fix_chart_weights on the audit's two rules.  A chart of four faces: two inside the 10%
 * band (areas 80 + 10), one between the 10% and the margin band (1.15), one past the margin band (sigma 0.7, the 25% band's
 * refusal).  At 89% inside the 10% band the chart is refused, so with band10 the 1.15 face is weighed too; without band10,
 * or at 96% inside, or with a connection ratio (no 10% rule), only the face past the margin band is; exactly 90% passes. */
static int ala_selftest_fix_weights(void)
{
    const double W = ASM_LAYER_FIX_FACE_WEIGHT;
    double lo[4] = {1, .95, .85, .7}, hi[4] = {1, 1.05, 1.15, 1.3}, w[4];
    double refused[4] = {79, 10, 10, 1}, passing[4] = {86, 10, 3, 1}, edge[4] = {80, 10, 9, 1};
    int t = ala_fix_chart_weights(lo, hi, refused, 4, 0, 1, w);
    int ten = t == 1 && w[0] == 1 && w[1] == 1 && w[2] == W && w[3] == W;
    t = ala_fix_chart_weights(lo, hi, refused, 4, 0, 0, w);
    int off = t == 0 && w[0] == 1 && w[1] == 1 && w[2] == 1 && w[3] == W;
    t = ala_fix_chart_weights(lo, hi, passing, 4, 0, 1, w);
    int pass = t == 0 && w[2] == 1 && w[3] == W;
    t = ala_fix_chart_weights(lo, hi, refused, 4, ASM_CONNECTION_METRIC_RATIO, 1, w);
    int conn = t == 0 && w[2] == 1 && w[3] == W;
    int at90 = ala_fix_chart_weights(lo, hi, edge, 4, 0, 1, w) == 0;
    int on = ASM_LAYER_FIX_BAND10 && ASM_LAYER_FIX_ITERS > ASM_LAYER_POLISH_ITERS && ala_switch(NULL, ASM_LAYER_FIX_BAND10) &&
             !ala_switch("0", ASM_LAYER_FIX_BAND10) && !ASM_LAYER_FIX_BARRIER_AUDIT && ala_switch("1", ASM_LAYER_FIX_BARRIER_AUDIT);
    /* (lqa4) the barrier radius: a face inside the 10% band keeps the inner radius unless barrier_outer marks it; a face
     * between 10% and 25% has the outer radius either way; a face past 25% its own distortion */
    double bounds[6] = {.95, 1.05, .85, 1.15, .6, 1.4}; uint8_t outer[3] = {1, 1, 1};
    AlaSystem bs; memset(&bs, 0, sizeof bs); bs.nf = 3; bs.source_metric_bounds = bounds;
    double e = ASM_LAYER_SOURCE_BARRIER_ROUNDOFF_MULTIPLIER*ASM_METRIC_ROUNDOFF;
    int inner = fabs(ala_source_barrier_radius(&bs, 0)-(ASM_LAYER_SOURCE_BARRIER_INNER_RADIUS+e)) < 1e-12 &&
                fabs(ala_source_barrier_radius(&bs, 1)-(ASM_LAYER_SOURCE_BARRIER_OUTER_RADIUS+e)) < 1e-12 &&
                fabs(ala_source_barrier_radius(&bs, 2)-(.4+e)) < 1e-9;
    bs.barrier_outer = outer;
    int audit = fabs(ala_source_barrier_radius(&bs, 0)-(ASM_LAYER_SOURCE_BARRIER_OUTER_RADIUS+e)) < 1e-12 &&
                fabs(ala_source_barrier_radius(&bs, 1)-(ASM_LAYER_SOURCE_BARRIER_OUTER_RADIUS+e)) < 1e-12 &&
                fabs(ala_source_barrier_radius(&bs, 2)-(.4+e)) < 1e-9;
    int fails = !ten+!off+!pass+!conn+!at90+!on+!inner+!audit;
    fprintf(stderr, "  layer qualification weights on the audit's bands (2026-11-16, lqa3/4): a chart refused on its 10%% band weighs "
            "its faces past 10%% %s, without band10 only past the margin band %s, a passing chart %s, a connection-ratio chart %s, "
            "exactly 90%% passes %s, the barrier inner / outer / own radius %s, a refused chart's faces on the audit's 25%% barrier %s, "
            "band10 and FIX_ITERS above the polish cap on, the 25%% barrier off (lqa6, env 1 = on) by default %s\n", ten ? "ok" : "FAIL",
            off ? "ok" : "FAIL", pass ? "ok" : "FAIL", conn ? "ok" : "FAIL", at90 ? "ok" : "FAIL", inner ? "ok" : "FAIL",
            audit ? "ok" : "FAIL", on ? "ok" : "FAIL");
    return fails;
}

/* (2026-11-16, lqa5) ala_fix_relax on two unit right triangles (a unit square split by its diagonal): vertex 3 pushed out
 * to (1.6, 1.6) leaves face 1 at sigma (1, 2.2), outside the 25% band; the feasible local step brings it inside, face 0 stays
 * inside the band (its guard), and a layout already inside the band is left alone. */
static int ala_selftest_fix_relax(void)
{
    Arena_T arena = Arena_new(); int fails = 0;
    int32_t faces[6] = {0, 1, 2, 1, 3, 2}, labels[2] = {7, 7};
    AsmMetricFace metric[2] = {{1, 0, 1, .5}, {1, 1, 1, .5}};
    double uv[8] = {0, 0, 1, 0, 0, 1, 1.6, 1.6}, bounds[4];
    AlaSystem s; memset(&s, 0, sizeof s); s.nv = 4; s.nf = 2; s.faces = faces; s.metric = metric; s.preserve_source_metric = 1;
    s.source_metric_barrier = ASM_LAYER_SOURCE_BARRIER_WEIGHT; s.source_face_chart = labels;
    for (size_t t = 0; t < 2; t++) if (!ala_source_metric(&s, uv, t, bounds+2*t, bounds+2*t+1)) fails++;
    s.source_metric_bounds = bounds;
    size_t out[3]; size_t moves = ala_fix_relax(arena, &s, uv, 20, out);
    double lo0, hi0, lo1, hi1;
    int ok0 = ala_source_metric(&s, uv, 0, &lo0, &hi0) && AsmMetric_within25(lo0, hi0);
    int ok1 = ala_source_metric(&s, uv, 1, &lo1, &hi1) && AsmMetric_within25(lo1, hi1);
    int fixed = moves > 0 && out[0] == 1 && out[1] == 0 && ok0 && ok1 && fabs(bounds[3]-2.2) < 1e-9;
    size_t sweeps_used = out[2];
    double good[8] = {0, 0, 1, 0, 0, 1, 1, 1}, gb[4];
    for (size_t t = 0; t < 2; t++) if (!ala_source_metric(&s, good, t, gb+2*t, gb+2*t+1)) fails++;
    s.source_metric_bounds = gb;
    int idle = ala_fix_relax(arena, &s, good, 20, out) == 0 && out[0] == 0 && good[6] == 1 && good[7] == 1;
    /* (lqa6) face 1 at sigma (1, 1.2): inside the 25% band, outside the 10% band, its chart at 50% inside 10% -- moved in */
    double ten[8] = {0, 0, 1, 0, 0, 1, 1.1, 1.1}, tb[4], lo2 = 0, hi2 = 0;
    for (size_t t = 0; t < 2; t++) if (!ala_source_metric(&s, ten, t, tb+2*t, tb+2*t+1)) fails++;
    s.source_metric_bounds = tb;
    size_t moves10 = ala_fix_relax(arena, &s, ten, 20, out);
    int band10 = moves10 > 0 && out[0] == 0 && ala_source_metric(&s, ten, 1, &lo2, &hi2) && AsmMetric_within10(lo2, hi2) &&
                 fabs(tb[3]-1.2) < 1e-9 && ASM_LAYER_FIX_RELAX_BAND10 && ASM_LAYER_FIX_GROSS_STAYS && ASM_LAYER_FIX_CHILD_SOLVE && ASM_LAYER_FIX_CHILD_RETRY;
    fails += !fixed+!idle+!band10;
    fprintf(stderr, "  layer qualification feasible local step (2026-11-16, lqa5/6): a face at sigma (1, 2.2) brought inside the 25%% band "
            "with its neighbour kept inside %s (%zu moves, %zu sweeps; sigma %.3f..%.3f), a layout inside the band left alone %s, a "
            "chart at 50%% inside the 10%% band brought inside it %s (sigma %.3f..%.3f); gross stays gross, the 10%% target and the contact-child solve and retry on by "
            "default\n", fixed ? "ok" : "FAIL", moves, sweeps_used, lo1, hi1, idle ? "ok" : "FAIL", band10 ? "ok" : "FAIL", lo2, hi2);
    Arena_dispose(&arena); return fails;
}

/* (2026-11-16, lqa9) FOLLOW_MEASURE and FIX_PROGRESS.  ala_ov_drop: of the listed pairs (0,1) (2,3) (1,2) (4,5) (3,3), a
 * re-measured chart 1 takes (0,1) and (1,2) out and keeps the rest in order.  ala_fix_culprits on six charts, pieces
 * {0,1,2} {3} {4,5} with chart 5 cut: the overlapping pair (0,1) and the self pair (2,2) inside a piece count, a pair across
 * pieces (0,3), a pair with the cut chart (4,5) and a pair of zero area (1,2) do not; chart 1 outside the certificate counts,
 * chart 3 (alone) and chart 5 (cut) do not.  ala_fix_closing: the FIX_ROUNDS solve rounds always solve; past them a round
 * closes when its culprits did not fall, and the last allowed round always closes. */
static int ala_selftest_fix_progress(void)
{
    enum { NC = 6 };
    AsmChart ch[NC]; memset(ch, 0, sizeof ch);
    AsmRun run; memset(&run, 0, sizeof run); run.charts = ch; run.n_charts = NC;
    for (int c = 0; c < NC; c++) ch[c].area3d = 100;
    int64_t key[5] = {ala_pair_key(0, 1), ala_pair_key(2, 3), ala_pair_key(1, 2), ala_pair_key(4, 5), ala_pair_key(3, 3)};
    double area[5] = {1, 2, 3, 4, 5};
    uint8_t marked[NC] = {0, 1, 0, 0, 0, 0};
    size_t n = 5, left = ala_ov_drop(key, area, &n, marked, NC);
    int drop = left == 2 && n == 3 && key[0] == ala_pair_key(2, 3) && key[1] == ala_pair_key(4, 5) && key[2] == ala_pair_key(3, 3) &&
               area[0] == 2 && area[1] == 4 && area[2] == 5;
    size_t none = n; uint8_t clear[NC] = {0}; int keep = ala_ov_drop(key, area, &none, clear, NC) == 0 && none == 3;
    int64_t pairs[5] = {ala_pair_key(0, 1), ala_pair_key(0, 3), ala_pair_key(4, 5), ala_pair_key(2, 2), ala_pair_key(1, 2)};
    double pair_area[5] = {6.5, 3, 8, 1.5, 0};
    size_t comp_of[NC] = {0, 0, 0, 1, 2, 2}, counts[3] = {3, 1, 2};
    uint8_t bad[NC] = {0, 1, 0, 1, 0, 1}, cut[NC] = {0, 0, 0, 0, 0, 1};
    size_t culprits = ala_fix_culprits(&run, NC, pairs, pair_area, 5, bad, cut, comp_of, counts);
    int count = culprits == 3;
    int early = !ala_fix_closing(0, 100, SIZE_MAX) && !ala_fix_closing(ASM_LAYER_FIX_ROUNDS-1, 200, 100);
    int falling = !ala_fix_closing(ASM_LAYER_FIX_ROUNDS, 40, 50);
    int flat = ala_fix_closing(ASM_LAYER_FIX_ROUNDS, 50, 50) && ala_fix_closing(ASM_LAYER_FIX_ROUNDS+1, 60, 50);
    int last = ala_fix_closing(ASM_LAYER_FIX_ROUNDS_MAX-1, 1, 2) && ASM_LAYER_FIX_ROUNDS_MAX > ASM_LAYER_FIX_ROUNDS+1;
    int on = ASM_LAYER_FOLLOW_MEASURE && ASM_LAYER_FIX_PROGRESS && ala_switch(NULL, ASM_LAYER_FOLLOW_MEASURE) &&
             !ala_switch("0", ASM_LAYER_FOLLOW_MEASURE) && ala_switch(NULL, ASM_LAYER_FIX_PROGRESS) && !ala_switch("0", ASM_LAYER_FIX_PROGRESS);
    int fails = !drop+!keep+!count+!early+!falling+!flat+!last+!on;
    fprintf(stderr, "  layer qualification measurement and rounds (2026-11-16, lqa9): the follow-up's re-measured pairs leave the list %s, "
            "an unmarked list kept %s, culprits inside glued pieces only (%zu) %s, the first solve rounds always solve %s, a falling count "
            "solves on %s, a flat or rising count closes %s, the last allowed round closes %s, both on by default (env 0 = off) %s\n",
            drop ? "ok" : "FAIL", keep ? "ok" : "FAIL", culprits, count ? "ok" : "FAIL", early ? "ok" : "FAIL", falling ? "ok" : "FAIL",
            flat ? "ok" : "FAIL", last ? "ok" : "FAIL", on ? "ok" : "FAIL");
    return fails;
}

/* (2026-11-16, FIX_SEPARATE) Two pieces: 0-1 joined, 1-2 a crosswrap join (class 5, the cheapest), 2-3 joined; 4-5, 5-6
 * and 6-7 joined.  A pair the trim kept overlapping inside a piece (0, 3) is split at the crosswrap join alone; a pair the
 * trim resolved (4, 6), a pair with a cut chart (5, 7) and a self pair (2, 2) make no cannot-link; a kept pair already in
 * two pieces (0, 4) is a cannot-link that costs nothing.  Since lqa2 both switches and the follow-up polish are on by
 * default (the user, 2026-11-16: "Make the layer assembly pass"). */
static int ala_selftest_fix_separate(void)
{
    enum { NC = 8, NR = 6, NO = 5 };
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch[NC]; memset(ch, 0, sizeof ch); float uv[2] = {0, 0};
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = NC;
    for (int c = 0; c < NC; c++) { ch[c].id = c; ch[c].parent = -1; ch[c].uv = uv; ch[c].nv = 1; ch[c].area3d = 100; }
    AsmCorr corr[64]; memset(corr, 0, sizeof corr); run.corr = corr; run.n_corr = 64;
    AsmRelation rel[NR]; memset(rel, 0, sizeof rel); run.rels = rel; run.n_rels = NR;
    int ends[NR][2] = {{0, 1}, {1, 2}, {2, 3}, {4, 5}, {5, 6}, {6, 7}};
    for (int i = 0; i < NR; i++) {
        rel[i].a = ends[i][0]; rel[i].b = ends[i][1]; rel[i].corr_first = 0; rel[i].corr_count = 20; rel[i].rms = .5;
        rel[i].continuity = ASM_CONT_SOURCE;
    }
    rel[1].flags = ASM_REL_CROSSWRAP; rel[1].corr_count = 12;
    uint8_t in_play[NC], join[NR], cut[NC], unresolved[NO];
    memset(in_play, 1, sizeof in_play); memset(join, 1, sizeof join); memset(cut, 0, sizeof cut); cut[7] = 1;
    AlaTouch touch; ala_touch_build(arena, &run, &touch);
    int64_t ov[NO] = {ala_pair_key(0, 3), ala_pair_key(4, 6), ala_pair_key(5, 7), ala_pair_key(2, 2), ala_pair_key(0, 4)};
    uint8_t want[NO] = {1, 0, 1, 1, 1}; memcpy(unresolved, want, sizeof unresolved);
    size_t pairs = 0, rels = 0; double price = 0;
    size_t links = ala_fix_separate(arena, &run, &touch, in_play, join, ov, unresolved, NO, cut, &pairs, &rels, &price);
    int split = pairs == 1 && rels == 1 && !join[1] && fabs(price-.05*12/1.5) < 1e-3;
    int untouched = join[0] && join[2] && join[3] && join[4] && join[5];
    int skipped = links == 2;   /* (0, 3) and (0, 4): not the resolved, cut-chart or self pairs */
    size_t again = ala_fix_separate(arena, &run, &touch, in_play, join, ov, unresolved, 1, cut, &pairs, &rels, &price);
    int free_apart = again == 1 && pairs == 1 && rels == 1;   /* (0, 3) is apart now: a cannot-link, no cut */
    /* (lqa2) the user's order: slivers re-solved on the audit's own band, the separation and the follow-up polish, all on by
     * default; the switches still turn each off for an A/B */
    int on = ASM_LAYER_FIX_SLIVERS && ASM_LAYER_FIX_SEPARATE && ASM_LAYER_POLISH_ROUNDS > 0 && ala_polish_rounds(NULL) == ASM_LAYER_POLISH_ROUNDS &&
             ala_polish_rounds("0") == 0 && ala_polish_rounds("3") == 3 && ala_polish_rounds("12") == ASM_LAYER_POLISH_ROUNDS &&
             ala_polish_rounds("x") == ASM_LAYER_POLISH_ROUNDS && !ala_switch("0", ASM_LAYER_FIX_SLIVERS) && ala_switch(NULL, ASM_LAYER_FIX_SEPARATE);
    fails += !split+!untouched+!skipped+!free_apart+!on;
    fprintf(stderr, "  layer qualification separation (2026-11-16): a kept pair split at its crosswrap join alone %s, the other joins kept %s, "
            "resolved / cut-chart / self pairs make no cannot-link %s, a pair already apart costs nothing %s, slivers, separation and the "
            "follow-up polish on by default (env 0 = off) %s\n", split ? "ok" : "FAIL", untouched ? "ok" : "FAIL", skipped ? "ok" : "FAIL",
            free_apart ? "ok" : "FAIL", on ? "ok" : "FAIL");
    /* (2026-11-17, lqa13) FIX_FREE_SEPARATE on the same chain: a free solve's contact pair (0, 3) inside the piece 0-1-2-3 is
     * separated at the crosswrap join and kept; a self contact makes no cannot-link: nothing cut, join[] as it was, put back */
    uint8_t join2[NR]; memset(join2, 1, sizeof join2);
    size_t piece[4] = {0, 1, 2, 3}, fp = 0, fr = 0;
    int64_t con[1] = {ala_pair_key(0, 3)}, self[1] = {ala_pair_key(2, 2)};
    int sep = ala_free_separate(arena, &run, &touch, in_play, join2, con, 1, piece, 4, &fp, &fr);
    int sep_ok = sep && !join2[1] && join2[0] && join2[2] && fr == 1 && fp == 1;
    uint8_t join3[NR]; memset(join3, 1, sizeof join3);
    size_t gp = 0, gr = 0;
    int back = !ala_free_separate(arena, &run, &touch, in_play, join3, self, 1, piece, 4, &gp, &gr) && !gr && !gp &&
               join3[0] && join3[1] && join3[2] && join3[3] && join3[4] && join3[5];
    /* a self contact beside a separable pair: no cut fixes it -- put back, nothing cut; a pair already in two parts (a cut
     * before) is kept with no cut */
    uint8_t join4[NR]; memset(join4, 1, sizeof join4);
    int64_t mixed[2] = {ala_pair_key(0, 3), ala_pair_key(2, 2)};
    size_t hp = 0, hr = 0;
    int mixed_back = !ala_free_separate(arena, &run, &touch, in_play, join4, mixed, 2, piece, 4, &hp, &hr) && !hr && !hp &&
                     join4[0] && join4[1] && join4[2];
    uint8_t join5[NR]; memset(join5, 1, sizeof join5); join5[1] = 0;
    size_t ap = 0, ar = 0;
    int already = ala_free_separate(arena, &run, &touch, in_play, join5, con, 1, piece, 4, &ap, &ar) && !ar && !ap &&
                  join5[0] && !join5[1] && join5[2];
    /* FIX_LAST_CUT's undo: the cuts of a piece still out joined again, a kept piece's cuts stay */
    uint8_t ju[NR] = {1, 0, 1, 0, 0, 0}, dn[3] = {0, 1, 0};
    AlaCutRecord cr[4] = {{.rel = 1, .piece = 0, .kind = 1}, {.rel = 3, .piece = 0, .kind = 1}, {.rel = 4, .piece = 1, .kind = 1},
                          {.rel = 5, .piece = 0, .kind = 0, .kept = 1}};   /* a separation's cut (kind 0) is not the last resort's */
    size_t undone = ala_last_cut_undo(ju, NR, cr, 4, dn, 3);
    int undo_ok = undone == 2 && ju[1] && ju[3] && !ju[4] && ju[0] && ju[2] && !ju[5] && !cr[0].kept && !cr[1].kept && cr[2].kept &&
                  cr[3].kept;
    /* (lqa15/19) the last resort's plan on the chain 0-1-2-3 (relations 0, 1, 2).  One seam per chart outside, the one its
     * leaf fits worst (chart 1: relation 0, 3 vox); a seam two charts outside share is cut once (relation 1, 5 vox). */
    uint8_t jr[NR] = {1, 1, 1, 1, 1, 1}, mk[NC] = {0, 1, 1, 0, 0, 0, 0, 0}, cf[NC] = {1, 1, 1, 1, 1, 1, 1, 1};
    AlaFitSeam fa[2] = {{0, 0, 1, 0, 1, 3.0}, {1, 1, 2, 1, 0, 1.0}};
    AlaFitSeam fb[3] = {{0, 0, 1, 0, 1, 1.0}, {1, 1, 2, 1, 1, 5.0}, {2, 2, 3, 1, 0, 2.0}};
    AlaEndSeam ea[4] = {{0, 0, 1, 0.5, 1}, {1, 1, 2, 2.5, 1}, {4, 5, 6, 6.0, 0}, {3, 4, 5, 9.0, 0}};
    size_t o1[1] = {1}, o12[2] = {1, 2}; AlaPlannedCut pc[8]; int refit = 0;
    size_t n1 = ala_last_cut_plan(&run, &touch, jr, o1, 1, fa, 2, ea, 4, mk, cf, 0, pc, 8, &refit);
    int round_ok = n1 == 1 && pc[0].rel == 0 && pc[0].kind == 1 && pc[0].chart == 1 && fabs(pc[0].rms-3.0) < 1e-12 && !refit;
    size_t n2 = ala_last_cut_plan(&run, &touch, jr, o12, 2, fb, 3, ea, 4, mk, cf, 0, pc, 8, &refit);
    round_ok &= n2 == 1 && pc[0].rel == 1 && pc[0].kind == 1 && fabs(pc[0].rms-5.0) < 1e-12;
    /* (lqa18/19) still one seam at a time: a chart not fitted this round is fitted first (no cut); one with no certified
     * leaf loses the seam the solved layout fits worst (relation 1, 2.5 vox); one whose fitted seams are all cut but that is
     * still joined is freed (relation 1); with no chart outside, the ONE failing seam that fits worst is cut (relation 3,
     * 9 vox; once it is cut, relation 4); only the run-time bound frees a chart outright (relations 0 and 1) */
    mk[1] = 0;
    int plan18_ok = ala_last_cut_plan(&run, &touch, jr, o1, 1, fa, 2, ea, 4, mk, cf, 0, pc, 8, &refit) == 0 && refit == 1;
    cf[1] = 0;
    size_t n5 = ala_last_cut_plan(&run, &touch, jr, o1, 1, fa, 2, ea, 4, mk, cf, 0, pc, 8, &refit);
    plan18_ok &= n5 == 1 && pc[0].rel == 1 && pc[0].kind == 5 && pc[0].chart == 1 && fabs(pc[0].rms-2.5) < 1e-12 && !refit;
    mk[1] = 1; cf[1] = 1; jr[0] = 0;
    size_t n6 = ala_last_cut_plan(&run, &touch, jr, o1, 1, fa, 1, ea, 4, mk, cf, 0, pc, 8, &refit);
    plan18_ok &= n6 == 1 && pc[0].rel == 1 && pc[0].kind == 3;
    jr[0] = 1;
    size_t n7 = ala_last_cut_plan(&run, &touch, jr, NULL, 0, fa, 2, ea, 4, mk, cf, 0, pc, 8, &refit);
    plan18_ok &= n7 == 1 && pc[0].rel == 3 && pc[0].kind == 4 && pc[0].chart == -1 && fabs(pc[0].rms-9.0) < 1e-12;
    jr[3] = 0;
    n7 = ala_last_cut_plan(&run, &touch, jr, NULL, 0, fa, 2, ea, 4, mk, cf, 0, pc, 8, &refit);
    plan18_ok &= n7 == 1 && pc[0].rel == 4 && pc[0].kind == 4;
    jr[3] = 1;
    size_t n8 = ala_last_cut_plan(&run, &touch, jr, o1, 1, fa, 2, ea, 4, mk, cf, 1, pc, 8, &refit);
    plan18_ok &= n8 == 2 && pc[0].kind == 3 && pc[1].kind == 3 && pc[0].rel+pc[1].rel == 1 && fabs(pc[0].rms+pc[1].rms-4.0) < 1e-12;
    /* (lqa18) what passes: a reverted job's layout is judged as it stands; a chart outside that stands alone is the lone
     * stage's; a chart folded on itself and still joined is failed on; contact pairs in two parts need no cut */
    AlaJob jc; memset(&jc, 0, sizeof jc); jc.ok = 1; jc.reverted = 1;
    int pass18_ok = ala_job_clean(&jc);
    jc.n_bad = 1; pass18_ok &= !ala_job_clean(&jc); jc.n_bad = 0;
    jc.failing_seams = 1; pass18_ok &= !ala_job_clean(&jc); jc.failing_seams = 0;
    jc.n_contact = 1; pass18_ok &= !ala_job_clean(&jc); jc.n_contact = 0;
    jc.failed_solve = 1; pass18_ok &= !ala_job_clean(&jc); jc.failed_solve = 0;
    uint8_t jq[NR] = {0, 1, 1, 0, 1, 1};   /* 0 | 1-2-3 ; 4 | 5-6-7 */
    pass18_ok &= !ala_chart_joined(&run, &touch, jq, 0) && ala_chart_joined(&run, &touch, jq, 1) && !ala_chart_joined(&run, &touch, jq, 4);
    double badrows[10] = {1, .5, 2, .5, .5, 0, .5, 2, .5, .5};   /* charts 1 and 0 outside */
    int64_t cons[3] = {ala_pair_key(2, 2), ala_pair_key(4, 4), ala_pair_key(0, 3)};
    jc.bad = badrows; jc.n_bad = 2; jc.contact = cons; jc.n_contact = 3;
    size_t fo[5] = {9, 9, 9, 9, 9}, lone = 0;
    size_t nfo = ala_job_fails_on(&run, &touch, jq, &jc, fo, &lone);
    pass18_ok &= nfo == 2 && fo[0] == 1 && fo[1] == 2 && lone == 1;   /* chart 0 and the folded chart 4 stand alone */
    size_t piece4[4] = {0, 1, 2, 3};
    uint8_t ja[NR] = {1, 0, 1, 1, 1, 1};   /* 0-1 | 2-3 */
    int64_t c03[1] = {ala_pair_key(0, 3)}, c01[1] = {ala_pair_key(0, 1)}, c22[1] = {ala_pair_key(2, 2)};
    pass18_ok &= ala_contacts_apart(arena, &run, &touch, ja, piece4, 4, c03, 1) && !ala_contacts_apart(arena, &run, &touch, ja, piece4, 4, c01, 1) &&
                 !ala_contacts_apart(arena, &run, &touch, ja, piece4, 4, c22, 1);
    ja[2] = 0;   /* chart 2 stands alone: its fold is the lone stage's */
    pass18_ok &= ala_contacts_apart(arena, &run, &touch, ja, piece4, 4, c22, 1) && ala_contacts_apart(arena, &run, &touch, ja, piece4, 4, NULL, 0);
    /* the undo joins a freed chart's seams and a failing seam's cut again too (kinds 3 and 4) */
    uint8_t jk[NR] = {0, 0, 0, 1, 1, 1}, dk[1] = {0};
    AlaCutRecord ck[4] = {{.rel = 0, .piece = 0, .kind = 1}, {.rel = 1, .piece = 0, .kind = 3}, {.rel = 2, .piece = 0, .kind = 4},
                          {.rel = 3, .piece = 0, .kind = 5}};
    jk[3] = 0;
    pass18_ok &= ala_last_cut_undo(jk, NR, ck, 4, dk, 1) == 4 && jk[0] && jk[1] && jk[2] && jk[3];
    /* every last-resort kind that stays is a re-join candidate, the best-fitting first, never the worst */
    AlaCutRecord rk[3] = {{.rel = 0, .piece = 0, .kind = 3, .kept = 1, .rms = 2.0}, {.rel = 1, .piece = 0, .kind = 5, .kept = 1, .rms = 1.0},
                          {.rel = 2, .piece = 0, .kind = 4, .kept = 1, .rms = 7.0}};
    size_t rki[3] = {9, 9, 9};
    pass18_ok &= ala_rejoin_plan(rk, 3, 0, rki) == 2 && rki[0] == 1 && rki[1] == 0 && rki[2] == 2;
    pass18_ok &= ASM_LAYER_FIX_KEEP_REVERTED && ala_switch(NULL, ASM_LAYER_FIX_KEEP_REVERTED) && !ala_switch("0", ASM_LAYER_FIX_KEEP_REVERTED) &&
                 ASM_LAYER_LAST_CUT_FREE_ALL_ROUND >= 8 && ASM_LAYER_LAST_CUT_FREE_ALL_ROUND+2 <= ASM_LAYER_LAST_CUT_ROUNDS &&
                 ASM_LAYER_LAST_CUT_REJOIN_TRIALS >= 1;
    /* FIX_LAST_CUT's choice: the worst-fitting seam of a chart still outside at its fitted end -- not the piece's worst seam
     * (relation 0, 3 vox, at chart 0, which is inside), not a seam already cut, none when no outside chart was fitted */
    AlaFitSeam fs[3] = {{0, 0, 1, 1, 0, 3.0}, {1, 2, 3, 0, 1, 1.0}, {2, 3, 4, 1, 0, 2.0}};
    uint8_t jp[NR] = {1, 1, 1, 1, 1, 1};
    size_t out3[1] = {3}, out5[1] = {5}, out1[1] = {1}; double prms = 0; int32_t pch = -1;
    size_t pick1 = ala_last_cut_pick(fs, 3, out3, 1, jp, NR, &prms, &pch);
    int pick_ok = pick1 == 2 && fabs(prms-2.0) < 1e-12 && pch == 3;
    jp[2] = 0;
    size_t pick2 = ala_last_cut_pick(fs, 3, out3, 1, jp, NR, &prms, &pch);
    pick_ok &= pick2 == 1 && fabs(prms-1.0) < 1e-12 && pch == 3;
    pick_ok &= ala_last_cut_pick(fs, 3, out5, 1, jp, NR, &prms, &pch) == SIZE_MAX && pch == -1;
    pick_ok &= ala_last_cut_pick(fs, 3, out1, 1, jp, NR, &prms, &pch) == SIZE_MAX;   /* chart 1's end was not fitted */
    int targeted = ASM_LAYER_FIX_TARGETED_REFINE && ala_switch(NULL, ASM_LAYER_FIX_TARGETED_REFINE) &&
                   !ala_switch("0", ASM_LAYER_FIX_TARGETED_REFINE);
    /* (lqa16) the re-join plan: piece 0's kept last-resort cuts best-fitting first (1.0, 2.0), its worst (3.0) never tried;
     * a cut joined again for a piece still out, a separation's and another piece's are not in it; one cut: nothing to try */
    AlaCutRecord rj[6] = {{.rel = 0, .piece = 0, .kind = 1, .kept = 1, .rms = 3.0}, {.rel = 1, .piece = 0, .kind = 1, .kept = 1, .rms = 1.0},
                          {.rel = 2, .piece = 0, .kind = 1, .kept = 1, .rms = 2.0}, {.rel = 3, .piece = 0, .kind = 1, .kept = 0, .rms = 0.5},
                          {.rel = 4, .piece = 0, .kind = 0, .kept = 1, .rms = 0}, {.rel = 5, .piece = 1, .kind = 1, .kept = 1, .rms = 5.0}};
    size_t ri[6] = {0, 0, 0, 0, 0, 0};
    size_t rn0 = ala_rejoin_plan(rj, 6, 0, ri);
    int plan_ok = rn0 == 2 && ri[0] == 1 && ri[1] == 2 && ri[2] == 0;
    plan_ok &= ala_rejoin_plan(rj, 6, 1, ri) == 0;
    plan_ok &= ASM_LAYER_FIX_LAST_CUT_REJOIN && ala_switch(NULL, ASM_LAYER_FIX_LAST_CUT_REJOIN) && !ala_switch("0", ASM_LAYER_FIX_LAST_CUT_REJOIN);
    fails += !sep_ok+!back+!mixed_back+!already+!undo_ok+!pick_ok+!round_ok+!targeted+!plan_ok+!plan18_ok+!pass18_ok;
    fprintf(stderr, "  layer free separation (2026-11-17, lqa13): a free solve's contact pair separated at its crosswrap join and kept %s, a "
            "contact no cut can separate put back with join[] as it was %s, a self contact beside a separable pair put back with nothing "
            "cut %s, a pair already in two parts kept with no cut %s; the last resort's cuts for a piece still out joined again (%zu), a "
            "kept piece's stay %s; the last resort cuts the worst seam of a chart still outside at its fitted end, not the piece's worst, "
            "not a cut one, none without a fitted outside chart %s; (lqa15) a round cuts one seam per chart outside, a shared seam "
            "once %s, targeted refinement on by default (env 0 = off) %s; (lqa16) the re-join plan tries a kept piece's cuts "
            "best-fitting first, never its worst, nothing for one cut, on by default %s; (lqa19) the plan cuts one seam at a time: an "
            "unfitted chart is fitted first, a chart with no certified leaf loses the seam the solved layout fits worst, the one "
            "worst failing seam when no chart is outside, a chart freed outright only as the run-time bound %s, a reverted layout is "
            "judged as it stands, lone and folded charts, contact pairs in two parts, the undo and the re-join of every kind, on by "
            "default %s\n", sep_ok ? "ok" : "FAIL", back ? "ok" : "FAIL",
            mixed_back ? "ok" : "FAIL", already ? "ok" : "FAIL", undone, undo_ok ? "ok" : "FAIL", pick_ok ? "ok" : "FAIL",
            round_ok ? "ok" : "FAIL", targeted ? "ok" : "FAIL", plan_ok ? "ok" : "FAIL", plan18_ok ? "ok" : "FAIL", pass18_ok ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-10-29, pe12) Two 4 x 4 grids joined along an edge (chart 0's right column on chart 1's left, four witnesses):
 * the joined seam is measurable as the audit measures it; a witness that lost one side's trim, or a witness vertex left
 * on no face (its faces trimmed), makes it unmeasurable. */
static int ala_selftest_trim_seams(void)
{
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch[2]; memset(ch, 0, sizeof ch);
    for (int c = 0; c < 2; c++) {
        AsmChart *C = ch+c; C->id = c; C->parent = -1; C->nv = 16; C->nf = 18;
        C->xyz = ARENA_CALLOC(arena, 48, sizeof *C->xyz); C->faces = ARENA_ALLOC(arena, 54*sizeof *C->faces);
        C->boundary = ARENA_CALLOC(arena, 16, 1);
        for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
            size_t v = (size_t)(j*4+i); C->xyz[3*v] = (float)j; C->xyz[3*v+2] = (float)(i+3*c);
            C->boundary[v] = (uint8_t)(i == 0 || j == 0 || i == 3 || j == 3);
        }
        size_t f = 0;
        for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) {
            int32_t p = j*4+i, q = p+1, r = p+4, s = r+1, tri[2][3] = {{p, q, s}, {p, s, r}};
            for (int t = 0; t < 2; t++, f++) for (int k = 0; k < 3; k++) C->faces[3*f+(size_t)k] = tri[t][k];
        }
    }
    AsmCorr corr[4]; memset(corr, 0, sizeof corr);
    for (int j = 0; j < 4; j++) { corr[j].va = j*4+3; corr[j].vb = j*4; corr[j].valid = 3; }
    AsmRelation rel; memset(&rel, 0, sizeof rel); rel.a = 0; rel.b = 1; rel.corr_first = 0; rel.corr_count = 4;
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 2; run.rels = &rel; run.n_rels = 1;
    run.corr = corr; run.n_corr = 4;
    AlaTouch touch; ala_touch_build(arena, &run, &touch);
    uint8_t join[1] = {1};
    int whole = !ala_trim_breaks_seams(arena, &run, &touch, join, 0);
    corr[1].valid = 1;
    int lost_trim = ala_trim_breaks_seams(arena, &run, &touch, join, 0); corr[1].valid = 3;
    AlaTrimSave sv = {0, ch[0].nf, ch[0].area3d, NULL, NULL};   /* (pe14) chart 0 before its "trim" */
    sv.faces = ARENA_ALLOC(arena, 3*ch[0].nf*sizeof *sv.faces); memcpy(sv.faces, ch[0].faces, 3*ch[0].nf*sizeof *sv.faces);
    sv.boundary = ARENA_ALLOC(arena, 16); memcpy(sv.boundary, ch[0].boundary, 16);
    size_t m = 0;   /* chart 0 without the faces of witness vertex 7 */
    for (size_t t = 0; t < ch[0].nf; t++) {
        const int32_t *f = ch[0].faces+3*t; if (f[0] == 7 || f[1] == 7 || f[2] == 7) continue;
        memmove(ch[0].faces+3*m, f, 3*sizeof *f); m++;
    }
    ch[0].nf = m;
    int lost_face = ala_trim_breaks_seams(arena, &run, &touch, join, 0);
    /* (pe14) the verification restores it: its faces back from the save, the seam measurable again, its sheds dropped */
    uint8_t which[2] = {1, 0}, cut[2] = {0, 0}, revert[2] = {0, 0}; size_t faces_back = 0, n_sheds = 1; double area_back = 0;
    AlaShed sheds[1] = {{0, 3, 0, NULL}};
    long back = ala_trim_verify(arena, &run, &touch, join, which, cut, &sv, 1, sheds, &n_sheds, 0, 1, revert, &faces_back, &area_back);
    int restored = back == 1 && revert[0] && !revert[1] && ch[0].nf == 18 && faces_back == 18-m && n_sheds == 0 &&
                   !memcmp(ch[0].faces, sv.faces, 3*18*sizeof *sv.faces) && !ala_trim_breaks_seams(arena, &run, &touch, join, 0);
    join[0] = 0;
    int not_joined = !ala_trim_breaks_seams(arena, &run, &touch, join, 0);
    fails += !whole+!lost_trim+!lost_face+!restored+!not_joined;
    fprintf(stderr, "  layer trim seam check: intact seam measurable %s, a witness without a trim %s, a witness on no face %s, "
            "restored by the verification %s, an unjoined relation ignored %s\n", whole ? "ok" : "FAIL", lost_trim ? "ok" : "FAIL",
            lost_face ? "ok" : "FAIL", restored ? "ok" : "FAIL", not_joined ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-11-16, lqa11) FIX_GLUED_REFINE's mechanics on the trim test's two 4 x 4 grids joined along an edge: chart 0 refined
 * in place keeps every witness vertex; its witness trims rebuilt by AsmContinuity_retrim keep the joined seam measurable as
 * the audit measures it; the audit's proof holds; and putting chart 0 and its witness sides back restores every
 * correspondence field, chart 1's sides never touched. */
static int ala_selftest_glued_refine(void)
{
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch[2]; memset(ch, 0, sizeof ch);
    for (int c = 0; c < 2; c++) {
        AsmChart *C = ch+c; C->id = c; C->parent = -1; C->nv = 16; C->nf = 18; C->placed = 1; C->placement_state = ASM_PLACE_ROOT;
        C->xyz = ARENA_CALLOC(arena, 48, sizeof *C->xyz); C->nrm = ARENA_CALLOC(arena, 48, sizeof *C->nrm);
        C->faces = ARENA_ALLOC(arena, 54*sizeof *C->faces); C->boundary = ARENA_CALLOC(arena, 16, 1);
        C->vid = ARENA_ALLOC(arena, 16*sizeof *C->vid); C->uv = ARENA_ALLOC(arena, 32*sizeof *C->uv);
        C->placed_uv = ARENA_ALLOC(arena, 32*sizeof *C->placed_uv);
        for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
            size_t v = (size_t)(j*4+i); C->xyz[3*v] = (float)j; C->xyz[3*v+2] = (float)(i+3*c); C->nrm[3*v+1] = 1;
            C->boundary[v] = (uint8_t)(i == 0 || j == 0 || i == 3 || j == 3); C->vid[v] = (int32_t)v;
            C->uv[2*v] = (float)(i+3*c); C->uv[2*v+1] = (float)j; C->placed_uv[2*v] = i+3*c; C->placed_uv[2*v+1] = j;
        }
        size_t f = 0;
        for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) {
            int32_t p = j*4+i, q = p+1, r = p+4, s = r+1, tri[2][3] = {{p, q, s}, {p, s, r}};
            for (int t = 0; t < 2; t++, f++) for (int k = 0; k < 3; k++) C->faces[3*f+(size_t)k] = tri[t][k];
        }
    }
    AsmCorr corr[4]; memset(corr, 0, sizeof corr);
    for (int j = 0; j < 4; j++) { corr[j].va = j*4+3; corr[j].vb = j*4; corr[j].valid = 3; }
    AsmRelation rel; memset(&rel, 0, sizeof rel); rel.a = 0; rel.b = 1; rel.corr_first = 0; rel.corr_count = 4;
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 2; run.rels = &rel; run.n_rels = 1;
    run.corr = corr; run.n_corr = 4;
    AlaTouch touch; ala_touch_build(arena, &run, &touch);
    uint8_t join[1] = {1}, both[2] = {1, 1}; size_t retrims = 0;
    int prepared = !AsmContinuity_retrim(arena, &run, both, &retrims) && !ala_trim_breaks_seams(arena, &run, &touch, join, 0);
    AsmCorr saved[4]; memcpy(saved, corr, sizeof saved);
    AsmChart orig = ch[0], refined;
    int built = !AsmRefine_chart(arena, &orig, 1, &refined) && refined.nv > orig.nv;
    int kept_vertices = built && !memcmp(refined.xyz, orig.xyz, 3*orig.nv*sizeof *orig.xyz) && !memcmp(refined.vid, orig.vid, orig.nv*sizeof *orig.vid);
    if (built) ch[0] = refined;
    uint8_t changed[2] = {1, 0}; retrims = 0;
    int retrimmed = built && !AsmContinuity_retrim(arena, &run, changed, &retrims) && retrims > 0;
    int measurable = retrimmed && !ala_trim_breaks_seams(arena, &run, &touch, join, 0);
    int in_range = 1;
    for (int m = 0; m < 4; m++) in_range &= corr[m].trim_a.face >= 0 && (size_t)corr[m].trim_a.face < ch[0].nf;
    int proved = built && AsmRefine_verify(arena, ch, NULL, NULL, NULL);
    int other_side = 1;   /* chart 1 was not changed: its sides stand as they were */
    for (int m = 0; m < 4; m++) other_side &= !memcmp(&corr[m].trim_b, &saved[m].trim_b, sizeof saved[m].trim_b) &&
                                             !memcmp(corr[m].gap_b, saved[m].gap_b, sizeof saved[m].gap_b) && (corr[m].valid & 2u) == (saved[m].valid & 2u);
    ch[0] = orig;   /* put back, as a failed level does */
    for (int m = 0; m < 4; m++) {
        corr[m].trim_a = saved[m].trim_a; memcpy(corr[m].gap_a, saved[m].gap_a, sizeof corr[m].gap_a);
        corr[m].valid = (corr[m].valid & ~1u) | (saved[m].valid & 1u);
    }
    int back = 1;
    for (int m = 0; m < 4; m++) back &= !memcmp(&corr[m].trim_a, &saved[m].trim_a, sizeof saved[m].trim_a) && corr[m].valid == saved[m].valid &&
                                       !memcmp(corr[m].gap_a, saved[m].gap_a, sizeof saved[m].gap_a) && corr[m].va == saved[m].va && corr[m].vb == saved[m].vb;
    back &= !ala_trim_breaks_seams(arena, &run, &touch, join, 0);
    int on = ASM_LAYER_FIX_GLUED_REFINE && ala_switch(NULL, ASM_LAYER_FIX_GLUED_REFINE) && !ala_switch("0", ASM_LAYER_FIX_GLUED_REFINE);
    fails += !prepared+!built+!kept_vertices+!retrimmed+!measurable+!in_range+!proved+!other_side+!back+!on;
    fprintf(stderr, "  layer glued refinement in place (2026-11-16, lqa11): seam measurable before %s, chart 0 refined keeping its witness "
            "vertices %s, its witness trims rebuilt (%zu) %s, the joined seam measurable after %s, trims on refined faces %s, the audit's "
            "proof %s, chart 1's sides untouched %s, put back exactly %s, on by default (env 0 = off) %s\n", prepared ? "ok" : "FAIL",
            built && kept_vertices ? "ok" : "FAIL", retrims, retrimmed ? "ok" : "FAIL", measurable ? "ok" : "FAIL", in_range ? "ok" : "FAIL",
            proved ? "ok" : "FAIL", other_side ? "ok" : "FAIL", back ? "ok" : "FAIL", on ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-11-17, lqa12) FIX_RESEED in ala_job on two joined 4 x 10 grids (the glued refinement's fixture made tall enough for
 * the seam rule's six observations and mass 8; witnesses trimmed).  Mode 4, the control: the layout as glued, nothing
 * marked -- solved and kept, so the fixture's seam passes.  Chart 1's layout is then replaced by its leaf a quarter turn
 * round and moved away, and marked.  Mode 0: fitted back exactly (witness RMS ~0), solved free and kept on the free pieces'
 * rule with its seam closed.  Mode 1: the leaf mirrored -- the proper-rotation fit cannot unflip it, refused before any
 * solve.  Mode 2 (lqa13): the seam not joined -- the chart no active seam reaches keeps its leaf where it is (was: refused
 * unfitted).  Mode 3: both charts marked -- the largest (the first of equals) stays and the other is fitted.  (lqa13) Mode 5:
 * the leaf stretched 1.1x along the seam -- no rigid fit closes it: the job names that seam as the one its leaf fits worst;
 * mode 0 names it with ~0; on the control, the seam's witness RMS is 0 as glued and 2 with chart 1 moved 2 along it. */
static int ala_selftest_reseed(void)
{
    enum { W = 4, H = 10, NV = W*H, NF = 2*(W-1)*(H-1), MODES = 6 };
    Arena_T arena = Arena_new(); int fails = 0, threads = AsmField_threads(1);
    int pass[MODES] = {0}, rejoin_solve_ok = 0; double rms[MODES] = {0}, gap[MODES] = {0}, worst[MODES] = {0}, seam0 = -1, seam2 = -1;
    size_t fitted[MODES] = {0}, unfit[MODES] = {0}, flipped[MODES] = {0}, solves[MODES] = {0}, worst_rel[MODES] = {0};
    for (int mode = 0; mode < MODES; mode++) {
        AsmChart ch[2]; memset(ch, 0, sizeof ch);
        for (int c = 0; c < 2; c++) {
            AsmChart *C = ch+c; C->id = c; C->parent = -1; C->nv = NV; C->nf = NF; C->placed = 1; C->placement_state = ASM_PLACE_ROOT;
            C->area3d = (W-1)*(H-1);
            C->xyz = ARENA_CALLOC(arena, 3*NV, sizeof *C->xyz); C->nrm = ARENA_CALLOC(arena, 3*NV, sizeof *C->nrm);
            C->faces = ARENA_ALLOC(arena, 3*NF*sizeof *C->faces); C->boundary = ARENA_CALLOC(arena, NV, 1);
            C->vid = ARENA_ALLOC(arena, NV*sizeof *C->vid); C->uv = ARENA_ALLOC(arena, 2*NV*sizeof *C->uv);
            C->placed_uv = ARENA_ALLOC(arena, 2*NV*sizeof *C->placed_uv);
            for (int j = 0; j < H; j++) for (int i = 0; i < W; i++) {
                size_t v = (size_t)(j*W+i); C->xyz[3*v] = (float)j; C->xyz[3*v+2] = (float)(i+(W-1)*c); C->nrm[3*v+1] = 1;
                C->boundary[v] = (uint8_t)(i == 0 || j == 0 || i == W-1 || j == H-1); C->vid[v] = (int32_t)v;
                C->uv[2*v] = (float)(i+(W-1)*c); C->uv[2*v+1] = (float)j; C->placed_uv[2*v] = i+(W-1)*c; C->placed_uv[2*v+1] = j;
            }
            size_t f = 0;
            for (int j = 0; j < H-1; j++) for (int i = 0; i < W-1; i++) {
                int32_t p = j*W+i, q = p+1, r = p+W, s = r+1, tri[2][3] = {{p, q, s}, {p, s, r}};
                for (int t = 0; t < 2; t++, f++) for (int k = 0; k < 3; k++) C->faces[3*f+(size_t)k] = tri[t][k];
            }
        }
        AsmCorr corr[H]; memset(corr, 0, sizeof corr);
        for (int j = 0; j < H; j++) { corr[j].va = j*W+W-1; corr[j].vb = j*W; corr[j].valid = 3; }
        AsmRelation rel; memset(&rel, 0, sizeof rel); rel.a = 0; rel.b = 1; rel.corr_first = 0; rel.corr_count = H;
        rel.continuity = ASM_CONT_SOURCE;   /* a source seam, as the glue's joins are: the seam rule's source run */
        AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 2; run.rels = &rel; run.n_rels = 1;
        run.corr = corr; run.n_corr = H;
        AlaTouch touch; ala_touch_build(arena, &run, &touch);
        uint8_t both[2] = {1, 1}; size_t retrims = 0;
        if (AsmContinuity_retrim(arena, &run, both, &retrims)) { fails++; continue; }
        if (mode == 4) {   /* (lqa13) the seam's witness RMS on the control: 0 as glued, 2 with chart 1 moved 2 along the seam */
            uint8_t mem[2] = {1, 1};
            AsmField *fld = AsmField_new_local(arena, &run, mem, NULL);
            if (fld && fld->n_seams) {
                size_t s0 = 0;
                for (size_t s = 0; s < fld->n_seams; s++) if (fld->seams[s].relation == 0 && fld->seams[s].a != fld->seams[s].b) s0 = s;
                seam0 = ala_seam_rms(fld, s0);
                for (size_t v = 0; v < NV; v++) fld->uv[2*(fld->vertex_offset[1]+v)+1] += 2;
                seam2 = ala_seam_rms(fld, s0);
            }
        }
        if (mode != 4) for (size_t v = 0; v < NV; v++) {   /* chart 1's leaf: a quarter turn, moved by (10, 20); mode 1 mirrors it,
                                                             * mode 5 stretches it 1.1x along the seam */
            double u = ch[1].placed_uv[2*v], w = ch[1].placed_uv[2*v+1];
            ch[1].placed_uv[2*v] = mode == 1 ? w-10 : 10-(mode == 5 ? 1.1*w : w); ch[1].placed_uv[2*v+1] = 20+u;
        }
        uint8_t mark[2] = {(uint8_t)(mode == 3), (uint8_t)(mode != 4)}, join[1] = {(uint8_t)(mode != 2)}, drop[1] = {0}, detach[2] = {0, 0};
        size_t order[2] = {0, 1};
        AlaShared sh = {&run, order, join, drop, detach, &touch, mark};
        AlaJob job; memset(&job, 0, sizeof job);
        job.first = 0; job.count = 2; job.polish = 1; job.fix = 1; job.band10 = 1; job.free_solve = 1; job.reseed = mode != 4;
        ala_job(&sh, &job);
        fitted[mode] = job.reseeded; unfit[mode] = job.reseed_unfit; flipped[mode] = job.reseed_flipped; rms[mode] = job.reseed_rms;
        solves[mode] = job.free_rounds; worst[mode] = job.reseed_worst_rms; worst_rel[mode] = job.reseed_worst_rel;
        double g = 0;   /* the seam: chart 1's first column on chart 0's last */
        for (int j = 0; j < H; j++) g = fmax(g, hypot(ch[1].placed_uv[2*(size_t)(j*W)]-ch[0].placed_uv[2*(size_t)(j*W+W-1)],
                                                       ch[1].placed_uv[2*(size_t)(j*W)+1]-ch[0].placed_uv[2*(size_t)(j*W+W-1)+1]));
        gap[mode] = g;
        int kept = job.ok && !job.reverted && !job.failed_solve && !job.n_bad && !job.n_contact && !job.failing_seams;
        if (mode == 0 && kept) {   /* (lqa16) a re-join trial's solve: from the kept layout, no re-seed -- the piece still passes */
            AlaJob j2; memset(&j2, 0, sizeof j2);
            j2.first = 0; j2.count = 2; j2.polish = 1; j2.fix = 1; j2.band10 = 1; j2.free_solve = 1; j2.reseed = 0;
            ala_job(&sh, &j2);
            rejoin_solve_ok = j2.ok && !j2.reverted && !j2.failed_solve && !j2.n_bad && !j2.n_contact && !j2.failing_seams && !j2.reseeded &&
                              j2.reseed_worst_rel == SIZE_MAX && !j2.fit_seams;
            free(j2.contact); free(j2.contact_area); free(j2.contact_split); free(j2.contact_count); free(j2.bad); free(j2.fit_seams); free(j2.end_seams);
        }
        if (getenv("VESUVIUS_SELFTEST_RESEED_TRACE"))
            fprintf(stderr, "    [reseed mode %d] ok %d reverted %d failed_solve %d solved %d n_bad %zu n_contact %zu failing_seams %zu seams %zu rows %zu "
                    "retrims %zu\n", mode, job.ok, job.reverted, job.failed_solve, job.solved, job.n_bad, job.n_contact, job.failing_seams,
                    job.seams, job.rows, retrims);
        if (mode == 0 || mode == 3) pass[mode] = kept && job.reseeded == 1 && !job.reseed_unfit && !job.reseed_flipped && job.reseed_rms < 1e-6 && g < 1e-3 &&
                                                 job.reseed_worst_rel == 0 && job.reseed_worst_rms < 1e-6;
        else if (mode == 1) pass[mode] = job.failed_solve && job.reseed_flipped == NF && !job.free_rounds;
        else if (mode == 2) pass[mode] = kept && !job.reseed_unfit && !job.reseeded && job.reseed_worst_rel == SIZE_MAX &&
                                         fabs(ch[1].placed_uv[0]-10) < 1e-9 && fabs(ch[1].placed_uv[1]-23) < 1e-9;   /* (lqa13) the leaf stays:
                                                                                                         * vertex 0 (u 3, v 0) turned to (10, 23) */
        else if (mode == 5) pass[mode] = job.reseeded == 1 && job.reseed_worst_rel == 0 && job.reseed_worst_rms > .05 &&
                                         job.n_fit_seams == 1 && job.fit_seams && job.fit_seams[0].rel == 0 && job.fit_seams[0].fitted_b &&
                                         !job.fit_seams[0].fitted_a && fabs(job.fit_seams[0].rms-job.reseed_worst_rms) < 1e-12;
        else pass[mode] = kept && !job.reseeded && g < 1e-3;
        fails += !pass[mode];
        free(job.contact); free(job.contact_area); free(job.contact_split); free(job.contact_count); free(job.bad); free(job.fit_seams); free(job.end_seams);
    }
    AsmField_threads(threads);
    int on = ASM_LAYER_FIX_RESEED && ala_switch(NULL, ASM_LAYER_FIX_RESEED) && !ala_switch("0", ASM_LAYER_FIX_RESEED);
    fails += !on;
    fprintf(stderr, "  layer re-seed from the certified leaf (2026-11-17, lqa12): the glued control kept (seam gap %.2g) %s, a turned leaf fitted "
            "back (%zu fitted, RMS %.2g, seam gap %.2g, %zu free solves) and kept %s, a mirrored leaf refused before the solve (%zu faces "
            "flipped) %s, an unjoined chart keeps its leaf where it is and the job is kept (lqa13; %zu unfitted) %s, every chart marked: the largest stays "
            "(%zu fitted, seam gap %.2g) %s, on by default (env 0 = off) %s\n", gap[4], pass[4] ? "ok" : "FAIL", fitted[0], rms[0], gap[0],
            solves[0], pass[0] ? "ok" : "FAIL", flipped[1], pass[1] ? "ok" : "FAIL", unfit[2], pass[2] ? "ok" : "FAIL", fitted[3], gap[3],
            pass[3] ? "ok" : "FAIL", on ? "ok" : "FAIL");
    int rms_ok = fabs(seam0) < 1e-9 && fabs(seam2-2) < 1e-9;
    int on13 = ASM_LAYER_FIX_FREE_SEPARATE && ASM_LAYER_FIX_LAST_CUT && ASM_LAYER_LAST_CUT_ROUNDS >= 1 &&
               ala_switch(NULL, ASM_LAYER_FIX_FREE_SEPARATE) && !ala_switch("0", ASM_LAYER_FIX_FREE_SEPARATE) &&
               ala_switch(NULL, ASM_LAYER_FIX_LAST_CUT) && !ala_switch("0", ASM_LAYER_FIX_LAST_CUT);
    fails += !rms_ok+!on13+!rejoin_solve_ok;   /* (modes 0, 2 and 5 counted in the loop) */
    fprintf(stderr, "  layer last resort (2026-11-17, lqa13): a seam's witness RMS 0 as glued and %.3g moved 2 along it %s, an exact "
            "re-seed names its seam with RMS %.2g %s, a stretched leaf names the seam it fits worst (relation %zu, RMS %.3g) %s, an "
            "unfitted chart keeps its leaf %s, free separation and the last cut on by default (env 0 = off) %s; (lqa16) a re-join "
            "trial's solve from the kept layout, no re-seed, still passes %s\n", seam2,
            rms_ok ? "ok" : "FAIL", worst[0], pass[0] ? "ok" : "FAIL", worst_rel[5], worst[5], pass[5] ? "ok" : "FAIL",
            pass[2] ? "ok" : "FAIL", on13 ? "ok" : "FAIL", rejoin_solve_ok ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-10-29, pe12c) A trim keeps the boundary runs between joined-seam witnesses: chart 0 (6 x 7 grid) is joined to
 * chart 1 along its left column with witnesses at every second row; chart 2 lies over chart 0's second row of cells.
 * The trim removes the four overlapped faces away from the seam and keeps face (6,7,13) on the boundary path from
 * witness 0 to witness 12 (pe10 removed it: vertex 6 became a non-manifold boundary vertex and the seam unmeasurable). */
static int ala_selftest_trim_runs(void)
{
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch[3]; memset(ch, 0, sizeof ch);
    int nx[3] = {6, 6, 4}, nz[3] = {7, 7, 2}; double ox[3] = {0, -5, .3}, oy[3] = {0, 0, 1.2}, sx[3] = {1, 1, .8}, sy[3] = {1, 1, .6};
    for (int c = 0; c < 3; c++) {
        AsmChart *C = ch+c; C->id = c; C->parent = -1; C->nv = (size_t)(nx[c]*nz[c]); C->nf = (size_t)(2*(nx[c]-1)*(nz[c]-1));
        C->xyz = ARENA_CALLOC(arena, 3*C->nv, sizeof *C->xyz); C->faces = ARENA_ALLOC(arena, 3*C->nf*sizeof *C->faces);
        C->placed_uv = ARENA_ALLOC(arena, 2*C->nv*sizeof *C->placed_uv); C->boundary = ARENA_CALLOC(arena, C->nv, 1);
        for (int j = 0; j < nz[c]; j++) for (int i = 0; i < nx[c]; i++) {
            size_t v = (size_t)(j*nx[c]+i); double u = ox[c]+sx[c]*i, w = oy[c]+sy[c]*j;
            C->placed_uv[2*v] = u; C->placed_uv[2*v+1] = w; C->xyz[3*v] = (float)w; C->xyz[3*v+1] = (float)(10*(c == 2)); C->xyz[3*v+2] = (float)u;
            C->boundary[v] = (uint8_t)(i == 0 || j == 0 || i == nx[c]-1 || j == nz[c]-1);
        }
        size_t f = 0;
        for (int j = 0; j+1 < nz[c]; j++) for (int i = 0; i+1 < nx[c]; i++) {
            int32_t p = j*nx[c]+i, q = p+1, r = p+nx[c], s = r+1, tri[2][3] = {{p, q, s}, {p, s, r}};
            for (int t = 0; t < 2; t++, f++) for (int k = 0; k < 3; k++) C->faces[3*f+(size_t)k] = tri[t][k];
        }
    }
    AsmCorr corr[4]; memset(corr, 0, sizeof corr);
    for (int k = 0; k < 4; k++) { corr[k].va = 2*k*6; corr[k].vb = 2*k*6+5; corr[k].valid = 3; }
    AsmRelation rel; memset(&rel, 0, sizeof rel); rel.a = 0; rel.b = 1; rel.corr_first = 0; rel.corr_count = 4;
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 3; run.rels = &rel; run.n_rels = 1;
    run.corr = corr; run.n_corr = 4;
    AlaTouch touch; ala_touch_build(arena, &run, &touch);
    uint8_t join[1] = {1};
    int before = !ala_trim_breaks_seams(arena, &run, &touch, join, 0);
    size_t removed = 0, left = 0; double removed_area = 0;
    int rc = ala_trim_overlap(arena, &run, &touch, join, 0, 2, &removed, &removed_area, NULL, NULL, &left);
    int kept = 0;
    for (size_t t = 0; t < ch[0].nf; t++) {
        const int32_t *f = ch[0].faces+3*t; kept |= f[0] == 6 && f[1] == 7 && f[2] == 13;
    }
    int after = !ala_trim_breaks_seams(arena, &run, &touch, join, 0);
    int ok = before && rc == 0 && removed == 4 && kept && after && left >= 1;   /* (pe15) the kept path face: the partner's */
    if (!ok) fails++;
    fprintf(stderr, "  layer trim keeps witness runs: rc %d, %zu faces removed, path face kept %d, %zu protected faces left for the "
            "partner, seam measurable before %d after %d: %s\n", rc, removed, kept, left, before, after, ok ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-10-29, pe19c) A group dump keeps double UVs bit for bit (0.1 and 1/3 are not floats), with its header, faces,
 * chart labels and unmeasured pair; a field without cuts writes no material map. */
static int ala_selftest_dump(void)
{
    char dir[512], path[1024]; int fails = 0, ok = 0;
    if (ves_selftest_dir(dir, sizeof dir, "layer_dump")) { fprintf(stderr, "  layer group dump: FAIL (no scratch)\n"); return 1; }
    snprintf(path, sizeof path, "%s/layer_unmeasured_0.bin", dir);
    double uv[6] = {0.1, 1.0/3.0, 2.7182818284590452, -0.1, 1e-17, 123456.789012345678};
    float xyz[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    int32_t faces[3] = {0, 1, 2}, face_chart[1] = {7};
    AsmField field; memset(&field, 0, sizeof field);
    Arena_T arena = Arena_new(); field.arena = arena;
    field.nv = 3; field.nf = 1; field.uv = uv; field.xyz = xyz; field.faces = faces; field.face_chart = face_chart;
    size_t pair[2] = {0, 0};
    if (!ala_dump_group(&field, 1, pair, 1, path)) {
        FILE *fp = fopen(path, "rb"); char magic[8] = {0}; uint64_t head[5] = {0}, ab[2] = {9, 9}; double back[6] = {0};
        float xyz_back[9]; int32_t faces_back[3] = {0}, chart_back = 0;
        if (fp) {
            ok = fread(magic, 1, 8, fp) == 8 && fread(head, sizeof head, 1, fp) == 1 && fread(back, sizeof *back, 6, fp) == 6 &&
                 fread(xyz_back, sizeof *xyz_back, 9, fp) == 9 && fread(faces_back, sizeof *faces_back, 3, fp) == 3 &&
                 fread(&chart_back, sizeof chart_back, 1, fp) == 1 && fread(ab, sizeof *ab, 2, fp) == 2 && fgetc(fp) == EOF;
            fclose(fp);
        }
        ok = ok && !memcmp(magic, "ALAGRP02", 8) && head[0] == 3 && head[1] == 1 && head[2] == 1 && head[3] == 0 && head[4] == 1 &&
             !memcmp(back, uv, sizeof uv) && faces_back[2] == 2 && chart_back == 7 && ab[0] == 0 && ab[1] == 0;
    }
    fails += !ok;
    if (ok) ves_selftest_clean(dir);
    fprintf(stderr, "  layer group dump: double UVs bit for bit, header, faces, labels, unmeasured pair %s\n", ok ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-10-30, pe20y) The child-rejoin guard's cut: charts 0 and 3 joined by two paths, each through one rejoined contact
 * child (1-2 and 4-5): both rejoins are cut and nothing else; with a direct ordinary join 0-3 nothing is cut. */
static int ala_selftest_rejoin_guard(void)
{
    enum { NC = 6, NR = 7 };
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch[NC]; memset(ch, 0, sizeof ch); float uv[2] = {0, 0};
    for (int c = 0; c < NC; c++) { ch[c].id = c; ch[c].parent = -1; ch[c].uv = uv; ch[c].nv = 1; ch[c].area3d = 100; }
    ch[2].flags = ASM_CHART_CONTACT_CHILD; ch[2].parent = 1; ch[5].flags = ASM_CHART_CONTACT_CHILD; ch[5].parent = 4;
    AsmCorr corr[64]; memset(corr, 0, sizeof corr);
    AsmRelation rel[NR]; memset(rel, 0, sizeof rel);
    int ends[NR][2] = {{0, 1}, {1, 2}, {2, 3}, {0, 4}, {4, 5}, {5, 3}, {0, 3}};
    for (int i = 0; i < NR; i++) {
        rel[i].a = ends[i][0]; rel[i].b = ends[i][1]; rel[i].corr_first = 0; rel[i].corr_count = 20; rel[i].rms = .5;
        rel[i].continuity = ASM_CONT_SOURCE;
    }
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = NC; run.rels = rel; run.n_rels = NR;
    run.corr = corr; run.n_corr = 64;
    AlaTouch touch; ala_touch_build(arena, &run, &touch);
    uint8_t in_play[NC], join[NR]; memset(in_play, 1, sizeof in_play);
    memset(join, 1, sizeof join); join[6] = 0;
    size_t cut = ala_rejoin_separate(arena, &run, &touch, in_play, join, 0, 3);
    int both = cut == 2 && !join[1] && !join[4] && join[0] && join[2] && join[3] && join[5];
    memset(join, 1, sizeof join);
    int none = ala_rejoin_separate(arena, &run, &touch, in_play, join, 0, 3) == 0 && join[1] && join[4];
    fails += !both || !none;
    fprintf(stderr, "  layer child-rejoin guard: rejoin-only paths cut at their rejoins %s, an ordinary path keeps them %s\n",
            both ? "ok" : "FAIL", none ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-10-29, pe18) Rings around the axis: twelve charts on a circle about the axis, joined in turn.  With a weak join
 * closing the circle the cut takes exactly that join; with the circle open nothing is cut; with every join strong but
 * one in the middle of the band, that one goes.  The axis loader skips comments and the header. */
static int ala_selftest_winding_cut(void)
{
    enum { N = 12 };
    Arena_T arena = Arena_new(); int fails = 0;
    char dir[512], path[1024]; AlaAxis loaded; int load_ok = 0;
    if (!ves_selftest_dir(dir, sizeof dir, "layer_axis")) {
        snprintf(path, sizeof path, "%s/axis.csv", dir); FILE *fp = fopen(path, "wb");
        if (fp) { fputs("# a prior\nZ_l0,y_l0,x_l0\n-10,0,0\n10,1,2\n", fp); fclose(fp); }
        load_ok = !ala_axis_load(arena, path, &loaded) && loaded.n == 2 && fabs(loaded.z[1]-10) < 1e-12 && fabs(loaded.y[1]-1) < 1e-12 && fabs(loaded.x[1]-2) < 1e-12;
        if (load_ok) ves_selftest_clean(dir);
    }
    double az[2] = {-10, 10}, ay[2] = {0, 0}, axx[2] = {0, 0}; AlaAxis ax = {az, ay, axx, 2};
    AsmChart ch[N]; memset(ch, 0, sizeof ch); float uv[2] = {0, 0}, xyz[3*N];
    for (int c = 0; c < N; c++) {
        double t = 2*ALA_PI*c/N; xyz[3*c] = 0; xyz[3*c+1] = (float)(100*sin(t)); xyz[3*c+2] = (float)(100*cos(t));
        ch[c].id = c; ch[c].parent = -1; ch[c].uv = uv; ch[c].nv = 1; ch[c].xyz = xyz+3*c; ch[c].area3d = 100;
    }
    AsmCorr corr[64]; memset(corr, 0, sizeof corr);
    AsmRelation rel[N]; memset(rel, 0, sizeof rel);
    for (int i = 0; i < N; i++) {
        rel[i].a = i; rel[i].b = (i+1)%N; rel[i].corr_first = 0; rel[i].corr_count = i == N-1 ? 6 : 20; rel[i].rms = .5;
        rel[i].continuity = ASM_CONT_SOURCE;
    }
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = N; run.rels = rel; run.n_rels = N;
    run.corr = corr; run.n_corr = 64;
    AlaTouch touch; ala_touch_build(arena, &run, &touch);
    double theta[N]; uint8_t have[N], in_play[N], join[N]; memset(in_play, 1, sizeof in_play);
    ala_chart_angles(&run, &ax, theta, have, 1);
    int angles = 1; for (int c = 0; c < N; c++) angles &= have[c] && fabs(ala_wrap_angle(theta[c]-2*ALA_PI*c/N)) < 1e-6;
    size_t wound = 0, cut = 0; double price = 0;
    memset(join, 1, sizeof join);
    ala_cut_windings(arena, &run, &touch, in_play, join, theta, have, &wound, &cut, &price);
    int closing = wound == 1 && cut == 1 && !join[N-1]; for (int i = 0; i < N-1; i++) closing &= join[i];
    memset(join, 1, sizeof join); join[N-1] = 0; wound = cut = 0;
    ala_cut_windings(arena, &run, &touch, in_play, join, theta, have, &wound, &cut, &price);
    int open = wound == 0 && cut == 0;
    rel[N-1].corr_count = 20; rel[5].corr_count = 6; memset(join, 1, sizeof join); wound = cut = 0;
    ala_cut_windings(arena, &run, &touch, in_play, join, theta, have, &wound, &cut, &price);
    int middle = wound == 1 && cut == 1 && !join[5];
    fails += !load_ok+!angles+!closing+!open+!middle;
    fprintf(stderr, "  layer rings around the axis: axis file %s, chart angles %s, weak closing join cut alone %s, open band untouched %s, "
            "the weak join elsewhere cut %s\n", load_ok ? "ok" : "FAIL", angles ? "ok" : "FAIL", closing ? "ok" : "FAIL", open ? "ok" : "FAIL",
            middle ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-10-29) The layer assembly's pre-flight: an inventory without its sibling ledgers is refused, then with one, and
 * passes with both (their sizes recorded); a pile with an unreadable source mesh is refused, a readable one passes; the
 * input manifest names the schema and both ledgers. */
static int ala_selftest_inputs(void)
{
    int fails = 0; char dir[512], path[1024], inv[1024];
    if (ves_selftest_dir(dir, sizeof dir, "layer_inputs")) return 1;
    const char *saved[2] = {getenv("VESUVIUS_LAYER_ALLOW_MISSING_LEDGERS"), getenv("VESUVIUS_LAYER_ALLOW_MISSING_SOURCES")};
    if (saved[0] || saved[1]) { fprintf(stderr, "  layer inputs pre-flight: skipped (an ALLOW override is set)\n"); return 0; }
    snprintf(inv, sizeof inv, "%s/stage4_inventory.asr", dir);
    FILE *fp = fopen(inv, "wb"); if (fp) { fputs("inventory", fp); fclose(fp); }
    AlaInputs in; memset(&in, 0, sizeof in);
    int none = ala_check_ledgers(inv, &in) == -1 && !in.ledger_present[0] && !in.ledger_present[1];
    snprintf(path, sizeof path, "%s/stage2_pairs.csv", dir); fp = fopen(path, "wb"); if (fp) { fputs("a,b\n", fp); fclose(fp); }
    int one = ala_check_ledgers(inv, &in) == -1 && in.ledger_present[0] && !in.ledger_present[1];
    snprintf(path, sizeof path, "%s/stage2_layer_hits.csv", dir); fp = fopen(path, "wb"); if (fp) { fputs("hits\n", fp); fclose(fp); }
    int both = ala_check_ledgers(inv, &in) == 0 && in.ledger_bytes[0] == 4 && in.ledger_bytes[1] == 5;
    MeshPileEntry pile[2]; memset(pile, 0, sizeof pile);
    snprintf(pile[0].path, sizeof pile[0].path, "%s", inv); snprintf(pile[1].path, sizeof pile[1].path, "%s/no_such_cube.vmesh", dir);
    AsmRun run; memset(&run, 0, sizeof run); run.pile = pile; run.n_cubes = 2;
    int unreadable = ala_check_sources(&run, &in) == -1 && in.sources_missing == 1 && !strcmp(in.first_missing, pile[1].path);
    snprintf(pile[1].path, sizeof pile[1].path, "%s", inv);
    int readable = ala_check_sources(&run, &in) == 0 && in.sources_missing == 0 && in.cubes == 2;
    int manifest = !ala_write_inputs(dir, inv, &in);
    if (manifest) {
        char text[4096] = {0}; snprintf(path, sizeof path, "%s/layer_inputs.json", dir); fp = fopen(path, "rb");
        if (fp) { size_t n = fread(text, 1, sizeof text-1, fp); text[n] = 0; fclose(fp); }
        manifest = strstr(text, "layer-assembly-inputs-v1") && strstr(text, "\"stage2_pairs.csv\":{\"present\":true,\"bytes\":4") &&
                   strstr(text, "\"stage2_layer_hits.csv\":{\"present\":true,\"bytes\":5") && strstr(text, "\"missing\":0");
    }
    int ok = none && one && both && unreadable && readable && manifest;
    if (!ok) fails++; else ves_selftest_clean(dir);
    fprintf(stderr, "  layer inputs pre-flight: no ledgers refused %s, one refused %s, both pass %s, unreadable source refused %s, "
            "readable sources pass %s, manifest %s\n", none ? "ok" : "FAIL", one ? "ok" : "FAIL", both ? "ok" : "FAIL",
            unreadable ? "ok" : "FAIL", readable ? "ok" : "FAIL", manifest ? "ok" : "FAIL");
    return fails;
}

/* (2026-10-29, pe11) Three charts hanging on one join each (1, 2, 3 on hub 0) overlap three charts of another layer
 * (6, 7, 8) reached over a two-join bridge (0-4, 0-5): cut pair by pair each pair's cheapest cut is its own hanging
 * chart (three cut off); cut jointly, the 2-coloured layers part at the bridge and the hub keeps its charts. */
static int ala_selftest_mincut_joint(void)
{
    enum { NC = 9, NR = 10 };
    int fails = 0, ok[2] = {0, 0};
    for (int joint = 0; joint < 2; joint++) {
        Arena_T arena = Arena_new();
        AsmChart ch[NC]; memset(ch, 0, sizeof ch); float uv[2] = {0, 0};
        AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = NC;
        for (int c = 0; c < NC; c++) { ch[c].id = c; ch[c].parent = -1; ch[c].uv = uv; ch[c].nv = 1; ch[c].area3d = 100; }
        AsmCorr corr[64]; memset(corr, 0, sizeof corr); run.corr = corr; run.n_corr = 64;
        AsmRelation rel[NR]; memset(rel, 0, sizeof rel); run.rels = rel; run.n_rels = NR;
        int pairs[NR][2] = {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {4, 5}, {4, 6}, {5, 7}, {6, 8}, {7, 8}};
        for (int i = 0; i < NR; i++) {
            rel[i].a = pairs[i][0]; rel[i].b = pairs[i][1]; rel[i].corr_first = 0; rel[i].corr_count = i >= 5 ? 40 : 20;
            rel[i].rms = .5; rel[i].continuity = ASM_CONT_SOURCE;
        }
        uint8_t in_play[NC], allowed[NR]; memset(in_play, 1, sizeof in_play); memset(allowed, 1, sizeof allowed);
        AlaTouch touch; ala_touch_build(arena, &run, &touch);
        int64_t extra[3] = {ala_pair_key(1, 6), ala_pair_key(2, 7), ala_pair_key(3, 8)};
        size_t pairs_cut = 0, cut = 0; double price = 0;
        ala_cut_cannot_links(arena, &run, &touch, in_play, allowed, extra, 3, joint, &pairs_cut, &cut, &price);
        ok[joint] = pairs_cut == 3 && (joint ? cut == 2 && allowed[0] && allowed[1] && allowed[2] && !allowed[3] && !allowed[4]
                                             : cut == 3 && !allowed[0] && !allowed[1] && !allowed[2] && allowed[3] && allowed[4]);
        if (!ok[joint]) fails++;
        Arena_dispose(&arena);
    }
    fprintf(stderr, "  layer overlap joint cut: pair by pair three hanging charts cut off %s, jointly the bridge cut and the hub kept %s\n",
            ok[0] ? "ok" : "FAIL", ok[1] ? "ok" : "FAIL");
    return fails;
}

/* (2026-10-31, pe23) The final fused-wall cut.  Charts 0 and 2 lie a wall apart (a layer pair) and are joined without a turn
 * through hub 1 -- an ordinary join 0-1 and a weaker rejoin 1-2 -- in a group glued before any round saw the rejoin: out
 * of play, the round's cut judges nothing.  The final pass judges every leaf and cuts the rejoin alone, then a second pass
 * finds nothing; group 3-4-5 turns once between its own wall pair (the normal turns half a turn inside 3 and inside 4)
 * and keeps both joins.  (pe23b) Group 6-7-8: its wall pair 6-8 is joined without a turn through 7 (6-7, a weaker 7-8)
 * and also directly by a join whose seam fails (6-8, lifted a whole turn).  Over the joins the spanning tree takes 6-8 and
 * reads a turn: nothing cut.  In the winding audit's view (passing seams only) it is a fused wall: the failing join and the
 * weaker 7-8 are cut.  Run again, the pass cuts nothing.  The certificate is built by hand. */
static int ala_selftest_final_fused_cut(void)
{
    enum { NC = 9, NR = 7 };
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch[NC]; memset(ch, 0, sizeof ch); float uv[2] = {0, 0};
    for (int c = 0; c < NC; c++) { ch[c].id = c; ch[c].parent = -1; ch[c].uv = uv; ch[c].nv = 1; ch[c].area3d = 100; }
    AsmCorr corr[64]; memset(corr, 0, sizeof corr);
    AsmRelation rel[NR]; memset(rel, 0, sizeof rel);
    int ends[NR][2] = {{0, 1}, {1, 2}, {3, 4}, {4, 5}, {6, 7}, {7, 8}, {6, 8}}, witnesses[NR] = {20, 6, 20, 20, 20, 6, 20};
    for (int i = 0; i < NR; i++) {
        rel[i].a = ends[i][0]; rel[i].b = ends[i][1]; rel[i].corr_first = 0; rel[i].corr_count = witnesses[i]; rel[i].rms = .5;
        rel[i].continuity = ASM_CONT_SOURCE;
    }
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = NC; run.rels = rel; run.n_rels = NR;
    run.corr = corr; run.n_corr = 64;
    AsmWindingCross cross[NR]; memset(cross, 0, sizeof cross);
    for (int i = 0; i < NR; i++) { cross[i].valid = 1; cross[i].lift_a = i == 2 || i == 3 ? (float)ALA_PI : i == 6 ? (float)(2*ALA_PI) : 0.0f; }
    AsmWindingPair pair[3]; memset(pair, 0, sizeof pair);
    pair[0].a = 0; pair[0].b = 2; pair[1].a = 3; pair[1].b = 5; pair[2].a = 6; pair[2].b = 8;
    for (int k = 0; k < 3; k++) { pair[k].d_median = 15; pair[k].valid = 1; pair[k].wall = 1; pair[k].via = -1; }
    size_t pair_first[NC+1] = {0, 1, 1, 2, 3, 3, 4, 5, 5, 6}, pair_list[6] = {0, 0, 1, 1, 2, 2};
    AsmWinding w; memset(&w, 0, sizeof w);
    w.n_charts = NC; w.n_rels = NR; w.n_pairs = 3; w.cross = cross; w.pair = pair; w.pair_first = pair_first; w.pair_list = pair_list;
    AlaTouch touch; ala_touch_build(arena, &run, &touch);
    uint8_t leaf[NC], in_play[NC], join[NR], pass[NR]; memset(leaf, 1, sizeof leaf); memset(join, 1, sizeof join);
    memset(in_play, 0, sizeof in_play); memset(pass, 1, sizeof pass); pass[6] = 0;
    size_t judged = 0, walls = 0, audit = 0, sep = 0, cut = 0; double price = 0; int passes = 0;
    ala_cut_fused_walls(arena, &run, &touch, in_play, join, &w, &judged, &walls, &sep, &cut, &price);
    int unseen = !judged && !walls && !cut && join[0] && join[1] && join[2] && join[3];
    ala_final_fused_cut(arena, &run, &touch, leaf, in_play, join, NULL, &w, &judged, &walls, &audit, &sep, &cut, &price, &passes);
    int final = judged == 3 && walls == 1 && !audit && sep == 1 && cut == 1 && price > 0 && passes == 2 && join[0] && !join[1];
    int kept = join[2] && join[3] && join[4] && join[5] && join[6];
    memset(join, 1, sizeof join); judged = walls = audit = sep = cut = 0; price = 0; passes = 0;
    ala_final_fused_cut(arena, &run, &touch, leaf, in_play, join, pass, &w, &judged, &walls, &audit, &sep, &cut, &price, &passes);
    int audit_view = judged == 3 && walls == 1 && audit == 1 && sep == 2 && cut == 3 && passes == 2 && !join[1] && join[4] && !join[5] &&
                     !join[6] && join[0] && join[2] && join[3];
    size_t judged2 = 0, walls2 = 0, audit2 = 0, sep2 = 0, cut2 = 0; double price2 = 0; int passes2 = 0;
    ala_final_fused_cut(arena, &run, &touch, leaf, in_play, join, pass, &w, &judged2, &walls2, &audit2, &sep2, &cut2, &price2, &passes2);
    int stable = judged2 == 3 && !walls2 && !audit2 && !cut2 && passes2 == 1;
    fails += !unseen+!final+!kept+!audit_view+!stable;
    fprintf(stderr, "  layer final fused-wall cut: a glued group unseen by the round %s, the final pass cuts the weaker rejoin alone %s, "
            "groups that turn over their joins keep them %s, the audit's view cuts the failing join and the weaker link %s, a second "
            "run cuts nothing %s\n", unseen ? "ok" : "FAIL", final ? "ok" : "FAIL", kept ? "ok" : "FAIL", audit_view ? "ok" : "FAIL",
            stable ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-11-02) The final fused-wall cut over a stored proposal (ala_stored_fused_cut), on the final cut's fixture: the joins
 * are the present charts' required or passing seams (the failing 6-8 is required, so it joins, and the audit's view leaves
 * it out); the cut separates the walls of 0-1-2 and 6-7-8 by the weaker links (1-2; 7-8 and the failing 6-8), each recorded
 * as a fused-wrap bridge and a tear (no longer required); the owners split 3 pieces into 5, each named by its lowest chart;
 * a second run over the cut proposal (the pack moved its cut seams apart) cuts nothing; an absent chart joins nothing and
 * names itself; an empty run is a no-op. */
static int ala_selftest_stored_fused_cut(void)
{
    enum { NC = 9, NR = 7 };
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch[NC]; memset(ch, 0, sizeof ch); float uv[2] = {0, 0};
    for (int c = 0; c < NC; c++) { ch[c].id = c; ch[c].parent = -1; ch[c].uv = uv; ch[c].nv = 1; ch[c].area3d = 100; }
    AsmCorr corr[64]; memset(corr, 0, sizeof corr);
    AsmRelation rel[NR]; memset(rel, 0, sizeof rel);
    int ends[NR][2] = {{0, 1}, {1, 2}, {3, 4}, {4, 5}, {6, 7}, {7, 8}, {6, 8}}, witnesses[NR] = {20, 6, 20, 20, 20, 6, 20};
    for (int i = 0; i < NR; i++) {
        rel[i].a = ends[i][0]; rel[i].b = ends[i][1]; rel[i].corr_first = 0; rel[i].corr_count = witnesses[i]; rel[i].rms = .5;
        rel[i].continuity = ASM_CONT_SOURCE;
    }
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = NC; run.rels = rel; run.n_rels = NR;
    run.corr = corr; run.n_corr = 64;
    AsmWindingCross cross[NR]; memset(cross, 0, sizeof cross);
    for (int i = 0; i < NR; i++) { cross[i].valid = 1; cross[i].lift_a = i == 2 || i == 3 ? (float)ALA_PI : i == 6 ? (float)(2*ALA_PI) : 0.0f; }
    AsmWindingPair pair[3]; memset(pair, 0, sizeof pair);
    pair[0].a = 0; pair[0].b = 2; pair[1].a = 3; pair[1].b = 5; pair[2].a = 6; pair[2].b = 8;
    for (int k = 0; k < 3; k++) { pair[k].d_median = 15; pair[k].valid = 1; pair[k].wall = 1; pair[k].via = -1; }
    size_t pair_first[NC+1] = {0, 1, 1, 2, 3, 3, 4, 5, 5, 6}, pair_list[6] = {0, 0, 1, 1, 2, 2};
    AsmWinding w; memset(&w, 0, sizeof w);
    w.n_charts = NC; w.n_rels = NR; w.n_pairs = 3; w.cross = cross; w.pair = pair; w.pair_first = pair_first; w.pair_list = pair_list;
    uint8_t present[NC], pass[NR], join[NR]; size_t owner[NC];
    memset(present, 1, sizeof present); memset(pass, 1, sizeof pass); pass[6] = 0;
    AlaStoredCut rep;
    ala_stored_fused_cut(arena, &run, &w, present, pass, join, owner, &rep);
    const uint32_t bridge = ASM_REL_TORN | ASM_REL_LAYER_CUT | ASM_REL_DROPPED;
    int cut = rep.pieces_before == 3 && rep.judged == 3 && rep.fused == 1 && rep.audit_fused == 1 && rep.pairs_cut == 2 &&
              rep.rels_cut == 3 && rep.required_cut == 3 && rep.passes == 2 && rep.pieces_after == 5 && rep.price > 0 &&
              join[0] && !join[1] && join[2] && join[3] && join[4] && !join[5] && !join[6];
    int flagged = rel[1].flags == bridge && rel[5].flags == bridge && rel[6].flags == bridge && !rel[0].flags && !rel[2].flags &&
                  !rel[3].flags && !rel[4].flags && !AsmField_relation_required(rel+1) && !AsmField_relation_required(rel+5) &&
                  !AsmField_relation_required(rel+6) && AsmField_relation_required(rel+0);
    const size_t want[NC] = {0, 0, 2, 3, 3, 3, 6, 6, 8};
    int owners = !memcmp(owner, want, sizeof want);
    pass[1] = pass[5] = 0;
    ala_stored_fused_cut(arena, &run, &w, present, pass, join, owner, &rep);
    int stable = rep.pieces_before == 5 && !rep.rels_cut && rep.pieces_after == 5 && !memcmp(owner, want, sizeof want);
    present[8] = 0;
    ala_stored_fused_cut(arena, &run, &w, present, pass, join, owner, &rep);
    int absent = owner[8] == 8 && rep.pieces_after == 4 && !join[5] && !join[6];
    AsmRun empty; memset(&empty, 0, sizeof empty); empty.arena = arena;
    ala_stored_fused_cut(arena, &empty, &w, present, pass, join, owner, &rep);
    int trivial = !rep.pieces_before && !rep.pieces_after && !rep.rels_cut;
    /* its record's paths are JSON strings: a Windows path's backslashes and a quote escaped (11-02: "\v" broke the first) */
    int json = 0; char dir[512], path[1024], text[128] = {0};
    if (!ves_selftest_dir(dir, sizeof dir, "layer_stored_cut")) {
        snprintf(path, sizeof path, "%s/path.json", dir);
        FILE *fp = fopen(path, "wb");
        if (fp) { (void)ala_json_string(fp, "C:\\examples\\a\"b/proposal.asr"); fclose(fp); }
        fp = fopen(path, "rb");
        if (fp) { json = fread(text, 1, sizeof text - 1, fp) > 0; fclose(fp); }
        json = json && !strcmp(text, "\"C:\\\\examples\\\\a\\\"b/proposal.asr\"");
        if (json) ves_selftest_clean(dir);
    }
    fails += !cut+!flagged+!owners+!stable+!absent+!trivial+!json;
    fprintf(stderr, "  layer stored fused-wall cut: the weaker links cut %s, recorded as fused-wrap bridges and tears %s, pieces named "
            "by their lowest charts %s, a second run cuts nothing %s, an absent chart joins nothing %s, an empty run %s, its "
            "record's paths escaped %s\n", cut ? "ok" : "FAIL", flagged ? "ok" : "FAIL", owners ? "ok" : "FAIL", stable ? "ok" : "FAIL",
            absent ? "ok" : "FAIL", trivial ? "ok" : "FAIL", json ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-10-30, pe22) The switches: unset keeps the default; "1" on; "0" (or anything else) off -- and the approved
 * pipeline (pe20z) is the default: contact children rejoin, every fused wall is cut; (pe23) the final fused-wall cut is an
 * experiment, off by default. */
static int ala_selftest_switches(void)
{
    int fails = ala_switch(NULL, 1) != 1 || ala_switch(NULL, 0) != 0 || ala_switch("1", 0) != 1 || ala_switch("0", 1) != 0 ||
                ala_switch("", 1) != 0 || ala_switch("yes", 1) != 0 || !ASM_LAYER_CHILD_REJOIN || !ASM_LAYER_FUSED_CUT ||
                ASM_LAYER_FINAL_FUSED_CUT || ASM_LAYER_EJECT != 4 || !(ASM_LAYER_EJECT_FRACTION > 0) || ASM_LAYER_EJECT_PASSES < 1 ||
                ala_eject_mode(NULL, 0) != 0 || ala_eject_mode(NULL, 2) != 2 || ala_eject_mode("1", 0) != 1 || ala_eject_mode("2", 0) != 2 ||
                ala_eject_mode("3", 0) != 3 || ala_eject_mode("0", 2) != 0 || ala_eject_mode("4", 0) != 4 || ala_eject_mode("5", 0) != 0 ||
                ala_eject_mode("12", 0) != 0 || ala_eject_mode(NULL, ASM_LAYER_EJECT) != 4 || ala_eject_mode("0", ASM_LAYER_EJECT) != 0 ||
                !(ASM_LAYER_EJECT_HIER_FRACTION >= 0 && ASM_LAYER_EJECT_HIER_FRACTION <= 1) ||
                ala_hier_fraction(NULL) != ASM_LAYER_EJECT_HIER_FRACTION || ala_hier_fraction("0.25") != 0.25 ||
                ala_hier_fraction("2") != ASM_LAYER_EJECT_HIER_FRACTION || ala_hier_fraction("x") != ASM_LAYER_EJECT_HIER_FRACTION;
    fprintf(stderr, "  layer assembly switches (unset = default, 1 on, else off; pe20z's rejoin and fused-wall cut on by default, "
            "pe23's final fused-wall cut off; (2026-11-25) the hierarchy ejection, mode 4, the default, 0 = the veto): %s\n",
            fails ? "FAIL" : "ok");
    return fails;
}

/* (2026-11-16, lqa10) fixtures: two of PHerc0358 42^3 slab a's lone charts SLIM could not bring inside the certificate on
 * lqa8 (pass 1), their meshes and lqa8's layouts (centred).  632568: a 9 vox^2 ring of sub-voxel triangles; 257853: a
 * patch with a 50-degree cone point. */
static const float ala_fx632568_xyz[105] = {9344.0f,6399.07617f,5091.69043f,9344.06738f,6399.14209f,5091.99463f,9344.0f,6399.25049f,5091.85352f,9344.0f,6399.27393f,5092.04492f,9344.0f,6397.93262f,5091.97314f,9344.10156f,6399.13965f,5092.38965f,9344.0f,6398.96191f,5092.13477f,9344.0f,6399.01416f,5091.87939f,9344.0f,6399.33057f,5092.40234f,9344.0f,6397.61328f,5092.29395f,9344.4541f,6398.59082f,5092.99609f,9344.0f,6399.33008f,5092.55225f,9344.0f,6397.5f,5092.24658f,9344.38477f,6397.71045f,5092.58496f,9344.26758f,6398.8999f,5093.31787f,9344.0f,6399.37842f,5093.36865f,9344.52832f,6398.47949f,5093.44287f,9344.0f,6399.37207f,5093.67871f,9344.12402f,6396.87695f,5092.82861f,9344.51074f,6398.49072f,5094.42285f,9344.0f,6399.38086f,5094.45068f,9344.77832f,6398.0791f,5094.01465f,9344.49121f,6396.81104f,5093.35791f,9344.75586f,6397.39648f,5093.24463f,9345.23633f,6398.02734f,5092.92383f,9344.70215f,6398.16455f,5094.78223f,9344.55859f,6396.40332f,5093.78857f,9344.79883f,6396.90332f,5093.68555f,9344.4668f,6396.5542f,5093.53516f,9344.93359f,6397.81738f,5094.4292f,9344.6748f,6395.89209f,5094.44873f,9345.15723f,6396.23486f,5094.79932f,9344.77637f,6396.38574f,5094.10889f,9345.10449f,6397.5415f,5094.68896f,9344.94434f,6397.73926f,5095.44434f};
static const int32_t ala_fx632568_faces[126] = {0,1,2,2,1,3,4,5,6,7,1,0,1,5,8,1,8,3,9,10,4,4,10,5,5,1,7,5,7,6,5,11,8,12,13,10,12,10,9,10,14,5,5,14,15,5,15,11,13,16,10,10,16,14,14,17,15,18,16,13,16,19,14,14,19,20,14,20,17,16,21,19,22,23,18,16,24,21,21,25,19,26,27,28,28,27,22,22,21,23,23,16,18,21,29,25,30,31,32,32,29,26,26,29,27,27,21,22,21,27,29,29,33,25,31,33,32,32,33,29,33,34,25,31,34,33};
static const double ala_fx632568_uv[70] = {0.16229610884329304,2.0370559796574526,0.3111701876623556,1.7601563841162715,0.37949184433091432,1.9351923079811968,0.46638953796355054,1.7678956325398758,-0.85362308891490102,1.3193192566104699,0.43497743224725127,1.3737525058095343,0.16655199183151126,1.5733595192432404,0.14326141693163663,1.8372134063683916,0.63135378842707723,1.4675731304450892,-1.0686501575401053,0.91090263694059104,0.15968076849821955,0.50745390623342246,0.69673345133196563,1.3375209564110264,-1.1950152292847633,0.89649745696806349,-0.81590641301590949,0.45432064885972068,0.60683646245161071,0.43674919797922485,1.0930533537757583,0.7071143634384498,0.29967185447458178,0.05970595360849984,1.2683633692795411,0.45396306834300049,-1.4662287282408215,-0.22261552323470823,0.99375592591241002,-0.65641489278641529,1.7901255763717927,-0.12299431874998845,0.37933072540909052,-0.70636506006121635,-1.091486964316573,-0.97378957597538829,-0.62141348089789972,-0.54079892925801687,-0.67019261769019067,-0.12743585449061356,1.0199385227751918,-1.2001831202360336,-1.1029709232971072,-1.6353202083264478,-0.70837051968555897,-1.236301228083903,-1.1938775579910725,-1.3072692406421993,0.48043703439179808,-1.2606205531919841,-1.063104908214882,-2.5374557374743745,-0.39178121025906876,-2.6308232152659912,-0.8503507967106998,-1.9482410427590366,0.4588134215446189,-1.6703137380536646,1.1507398224784993,-2.0588040722359437};
static const float ala_fx257853_xyz[150] = {7994.50195f,2531.0022f,1792.0f,7994.68115f,2532.68799f,1790.61499f,7993.16016f,2532.09326f,1792.0f,7995.14551f,2530.38916f,1792.0f,7996.83691f,2530.33716f,1790.8374f,7996.33252f,2529.39331f,1792.0f,7996.60156f,2529.03442f,1792.0f,7996.8916f,2528.80273f,1792.0f,7998.7207f,2530.33569f,1789.66589f,7997.65234f,2528.21021f,1792.0f,7999.69385f,2525.78247f,1792.0f,8000.12988f,2524.54907f,1792.0f,8001.26074f,2524.7749f,1787.56775f,8001.48877f,2528.46191f,1786.54846f,8001.69531f,2532.396f,1785.19263f,7999.3877f,2534.29272f,1788.87402f,7999.97949f,2538.74512f,1782.54272f,8005.26904f,2526.97632f,1784.06348f,7999.36084f,2539.46997f,1787.4751f,7999.59717f,2539.54517f,1783.50476f,8004.16455f,2522.6333f,1785.72266f,8007.60791f,2523.16162f,1786.08752f,8007.11475f,2521.45874f,1787.71118f,8009.43359f,2529.41553f,1779.41992f,8003.79688f,2533.54004f,1780.57056f,8009.13867f,2519.04297f,1789.42944f,8006.65869f,2519.74146f,1792.0f,8007.24951f,2519.27832f,1792.0f,8009.52002f,2524.52734f,1784.52417f,8010.32715f,2527.22119f,1781.2251f,8010.09521f,2517.41943f,1792.0f,8007.45166f,2532.45532f,1777.47583f,8005.27246f,2534.25854f,1777.32507f,7999.55615f,2539.54321f,1779.51038f,8010.92529f,2517.30713f,1791.27393f,8010.44336f,2517.23877f,1792.0f,8010.37695f,2518.35791f,1789.47681f,8003.85938f,2536.89722f,1775.10522f,7998.64648f,2540.64551f,1778.55139f,7998.86035f,2541.96387f,1774.74561f,8012.39648f,2516.14502f,1792.0f,8014.97119f,2514.88867f,1791.60291f,8014.92871f,2514.48535f,1792.0f,8002.27637f,2540.25415f,1772.3385f,7999.71289f,2541.78296f,1773.66785f,8016.96582f,2512.69946f,1792.0f,8018.01514f,2512.10498f,1791.70691f,8017.71484f,2512.00464f,1792.0f,8018.47705f,2511.15405f,1792.0f,8000.9043f,2524.11426f,1792.0f};
static const int32_t ala_fx257853_faces[162] = {0,1,2,3,4,1,3,1,0,5,4,3,4,5,6,4,6,7,4,7,8,9,8,7,8,9,10,8,10,11,8,11,12,12,13,8,14,15,8,15,14,16,17,13,12,14,8,13,16,18,15,16,19,18,17,20,21,21,20,22,17,23,24,25,22,26,25,26,27,21,28,17,16,14,24,17,28,29,14,13,17,30,25,27,29,23,17,23,31,24,24,14,17,24,31,32,24,33,16,34,25,30,34,30,35,25,34,36,24,32,33,33,32,37,38,33,37,37,39,38,40,41,34,40,34,35,42,41,40,39,43,44,43,39,37,45,46,41,45,41,42,47,46,45,48,46,47,12,20,17,22,49,26,22,20,12,12,11,49,12,49,22};
static const double ala_fx257853_uv[100] = {-1.1112866929324809,11.531363057263661,1.0464101881952956,11.932898512372049,-0.70165019732667133,13.201898812985746,-1.3752549206838012,10.695444199765916,-0.27395474165678024,8.9392498904489912,-1.8446867276215926,9.2924309548106976,-2.0616022013127804,8.9253474336001091,-2.1867687329067849,8.5951922217791434,0.81123172340448946,6.8959892903949367,-2.5556432283192407,7.7233871314965654,-4.3121106749458704,5.0446335772430757,-5.2920490737014916,4.0491040366468951,-1.8255746129725594,1.297714033498778,1.817837470152881,2.295153775557992,5.7755465412628837,3.6371352573623881,4.5234139864041936,8.3142809109413065,12.095228053047322,6.9559237909707008,3.0952107237535529,-2.6168581003585132,9.1244741430855356,10.991341042230488,12.001668073848123,8.2590748999209609,-1.5140193386760075,-2.7980806345876772,-1.0686331438191701,-6.014097962382948,-4.1706382079864852,-5.3144898822793039,8.4242713284038473,-6.5671082523622317,10.059016786370194,0.48237258034350816,-7.3961297240457498,-7.0486544083541958,-8.5925888537894934,-3.6509607917396352,-8.979641254292801,-4.2305482282390585,1.3179181117156986,-7.5618762225203682,5.6932685455540195,-7.835888375993818,-10.553263864421751,-7.1417805268865777,11.779102576867444,-4.214798839049763,13.006706769694574,-1.7245789139560657,15.088232962443726,6.0241493950161384,-10.333385326724965,-8.2259508558927337,-10.75435355323134,-7.4567169913498219,-8.1281368208583444,-8.2571068193210522,16.509509448136669,-0.50156527043145616,16.643332140956772,6.7662515138654271,20.44717587516061,5.4275214739755029,-12.172092719993088,-9.0438842087896774,-13.859598556155106,-11.423579224196146,-14.344597067451105,-11.128800714039244,20.904762705380563,0.93865091769839637,21.08688517936389,4.1989641227846732,-16.637802520330297,-12.578384686727077,-17.44292341338587,-13.539816137854359,-17.512771579204127,-13.111003576326766,-18.539132246602094,-13.605721313811955,-5.7109133391059004,3.1767781028902391};

/* One fixture as a run of one placed chart (no relations), its boundary flags from the faces. */
static void ala_refine_fixture(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf, const double *uv,
                               AsmRun *run, AsmChart *ch)
{
    memset(run, 0, sizeof *run); memset(ch, 0, sizeof *ch);
    float *x = ARENA_ALLOC(arena, 3*nv*sizeof *x); memcpy(x, xyz, 3*nv*sizeof *x);
    int32_t *f = ARENA_ALLOC(arena, 3*nf*sizeof *f); memcpy(f, faces, 3*nf*sizeof *f);
    int32_t *vid = ARENA_ALLOC(arena, nv*sizeof *vid); for (size_t v = 0; v < nv; v++) vid[v] = (int32_t)v;
    double *p = ARENA_ALLOC(arena, 2*nv*sizeof *p); memcpy(p, uv, 2*nv*sizeof *p);
    float *u = ARENA_ALLOC(arena, 2*nv*sizeof *u); for (size_t k = 0; k < 2*nv; k++) u[k] = (float)uv[k];
    uint8_t *b = ARENA_CALLOC(arena, nv, 1);
    for (size_t t = 0; t < nf; t++) for (int k = 0; k < 3; k++) {   /* an edge no other face uses: both ends on the boundary */
        int32_t a = f[3*t+(size_t)k], c = f[3*t+(size_t)((k+1)%3)]; int other = 0;
        for (size_t s = 0; s < nf && !other; s++) if (s != t)
            for (int q = 0; q < 3; q++) { int32_t a2 = f[3*s+(size_t)q], c2 = f[3*s+(size_t)((q+1)%3)]; if ((a2 == a && c2 == c) || (a2 == c && c2 == a)) other = 1; }
        if (!other) b[a] = b[c] = 1;
    }
    double area = 0;
    for (size_t t = 0; t < nf; t++) {
        double e1[3], e2[3], cr[3];
        for (int d = 0; d < 3; d++) { e1[d] = (double)x[3*(size_t)f[3*t+1]+(size_t)d]-x[3*(size_t)f[3*t]+(size_t)d]; e2[d] = (double)x[3*(size_t)f[3*t+2]+(size_t)d]-x[3*(size_t)f[3*t]+(size_t)d]; }
        cr[0] = e1[1]*e2[2]-e1[2]*e2[1]; cr[1] = e1[2]*e2[0]-e1[0]*e2[2]; cr[2] = e1[0]*e2[1]-e1[1]*e2[0];
        area += .5*sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
    }
    ch->id = 0; ch->cube = 0; ch->parent = -1; ch->component = 0; ch->placed = 1; ch->placement_state = ASM_PLACE_ROOT;
    ch->nv = nv; ch->nf = nf; ch->xyz = x; ch->faces = f; ch->vid = vid; ch->placed_uv = p; ch->uv = u; ch->boundary = b; ch->area3d = area;
    run->arena = arena; run->charts = ch; run->n_charts = 1;
}

/* (2026-11-16, lqa10) FIX_REFINE on the fixtures: each must come inside the certificate at some level; a refined one must
 * pass the audit's proof (AsmRefine_verify) with its source faces back; and a chart the pass may not touch (refined
 * already) is left exactly as it was. */
static int ala_selftest_refine(void)
{
    Arena_T arena = Arena_new(); int fails = 0;
    struct { const float *xyz; size_t nv; const int32_t *faces; size_t nf; const double *uv; long id; } fx[2] = {
        {ala_fx632568_xyz, 35, ala_fx632568_faces, 42, ala_fx632568_uv, 632568},
        {ala_fx257853_xyz, 50, ala_fx257853_faces, 54, ala_fx257853_uv, 257853}};
    int level[2] = {-3, -3}, proved[2] = {0, 0}; size_t faces[2] = {0, 0}, rounds[2] = {0, 0};
    int threads = AsmField_threads(1);
    for (int k = 0; k < 2; k++) {
        AsmRun run; AsmChart ch;
        ala_refine_fixture(arena, fx[k].xyz, fx[k].nv, fx[k].faces, fx[k].nf, fx[k].uv, &run, &ch);
        uint8_t join[1] = {0}, drop[1] = {0}, detach[1] = {0}; size_t added = 0;
        level[k] = ala_refine_one(arena, &run, 0, join, drop, detach, &added, rounds+k, ASM_LAYER_REFINE_LEVELS);
        faces[k] = run.charts[0].nf;
        if (level[k] > 0) {
            size_t nv0 = 0, nf0 = 0; int32_t *f0 = NULL;
            proved[k] = AsmRefine_verify(arena, run.charts, &nv0, &nf0, &f0) && nv0 == fx[k].nv && nf0 == fx[k].nf &&
                        !memcmp(f0, fx[k].faces, 3*fx[k].nf*sizeof *f0) && added == faces[k]-fx[k].nf;
        } else proved[k] = level[k] == 0;
        if (level[k] < 0 || !proved[k]) fails++;
    }
    int untouched = 0;
    {   /* a refined chart is no candidate: refused, nothing changed */
        AsmRun run; AsmChart ch, r;
        ala_refine_fixture(arena, ala_fx632568_xyz, 35, ala_fx632568_faces, 42, ala_fx632568_uv, &run, &ch);
        if (!AsmRefine_chart(arena, &ch, 1, &r)) {
            AsmChart keep = r; run.charts = &r; run.n_charts = 1;
            uint8_t z1[1] = {0}, z2[1] = {0}, z3[1] = {0}; size_t added = 0, nr = 0;
            untouched = ala_refine_one(arena, &run, 0, z1, z2, z3, &added, &nr, ASM_LAYER_REFINE_LEVELS) == -1 && !memcmp(&keep, &r, sizeof r) && !nr;
        }
        if (!untouched) fails++;
    }
    AsmField_threads(threads);
    int on = ASM_LAYER_FIX_REFINE && ala_switch(NULL, ASM_LAYER_FIX_REFINE) && !ala_switch("0", ASM_LAYER_FIX_REFINE) &&
             ASM_LAYER_REFINE_LEVELS == ASM_REFINE_MAX_LEVELS && ASM_LAYER_FIX_FREE_PIECES && ala_switch(NULL, ASM_LAYER_FIX_FREE_PIECES) &&
             !ala_switch("0", ASM_LAYER_FIX_FREE_PIECES);
    if (!on) fails++;
    fprintf(stderr, "  layer refinement of pieces outside the certificate (2026-11-16, lqa10): slab a's ring 632568 inside at level %d "
            "(%zu faces, %zu free solves) %s, its cone 257853 at level %d (%zu faces, %zu free solves) %s, a refined chart left alone %s, "
            "refinement and free piece solves on by default (env 0 = off) %s\n", level[0], faces[0], rounds[0], level[0] >= 0 && proved[0] ? "ok" : "FAIL", level[1], faces[1],
            rounds[1], level[1] >= 0 && proved[1] ? "ok" : "FAIL", untouched ? "ok" : "FAIL", on ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-11-17, lqa17) ala_cone_slit on a raised hexagonal fan (apex defect 2 pi - 6 acos(3/4) = 1.9467 rad; the slit is one
 * edge to the ring) and on a two-ring disc with the same raised centre (the slit passes an interior ring vertex, whose fan
 * the path splits in two); a flat fan has no cone.  The slit keeps every face's source vertex ids, copies the path vertices
 * but the cone with their ids, and gives both sides of the path faces; the switches are on by default. */
static int ala_selftest_cone_slit(void)
{
    Arena_T arena = Arena_new(); int fails = 0;
    int ok[3] = {0, 0, 0}; double defect_seen = 0; size_t edges_seen[2] = {0, 0};
    for (int mode = 0; mode < 3; mode++) {   /* 0: one ring raised, 1: the same flat, 2: two rings raised */
        int two = mode == 2; size_t nv = two ? 19 : 7, nf = two ? 24 : 6;
        float *xyz = ARENA_CALLOC(arena, 3*nv, sizeof *xyz); int32_t *faces = ARENA_ALLOC(arena, 3*nf*sizeof *faces), *vid = ARENA_ALLOC(arena, nv*sizeof *vid);
        uint8_t *bnd = ARENA_CALLOC(arena, nv, 1); double *puv = ARENA_ALLOC(arena, 2*nv*sizeof *puv);
        xyz[2] = mode == 1 ? 0.0f : 1.0f;   /* the centre */
        for (int k = 0; k < 6; k++) { xyz[3*(1+k)] = (float)cos(k*ALA_PI/3); xyz[3*(1+k)+1] = (float)sin(k*ALA_PI/3); bnd[1+k] = (uint8_t)!two; }
        if (two) for (int j = 0; j < 12; j++) { xyz[3*(7+j)] = (float)(2*cos(j*ALA_PI/6)); xyz[3*(7+j)+1] = (float)(2*sin(j*ALA_PI/6)); bnd[7+j] = 1; }
        for (size_t v = 0; v < nv; v++) { vid[v] = (int32_t)(100+v); puv[2*v] = xyz[3*v]; puv[2*v+1] = xyz[3*v+1]; }
        size_t t = 0;
        for (int k = 0; k < 6; k++) { faces[3*t] = 0; faces[3*t+1] = 1+k; faces[3*t+2] = 1+(k+1)%6; t++; }
        if (two) for (int k = 0; k < 6; k++) {
            int32_t ik = 1+k, ik1 = 1+(k+1)%6, o0 = 7+2*k, o1 = 7+2*k+1, o2 = 7+(2*k+2)%12;
            int32_t tri[3][3] = {{ik, o0, o1}, {ik, o1, ik1}, {ik1, o1, o2}};
            for (int q = 0; q < 3; q++, t++) for (int x = 0; x < 3; x++) faces[3*t+(size_t)x] = tri[q][x];
        }
        AsmChart C; memset(&C, 0, sizeof C); C.nv = nv; C.nf = nf; C.xyz = xyz; C.faces = faces; C.vid = vid; C.boundary = bnd; C.placed_uv = puv;
        AsmChart out; size_t cone = 0, edges = 0; double defect = 0, len = 0;
        int rc = ala_cone_slit(arena, &C, ASM_LAYER_CONE_SLIT_RAD, &out, &cone, &defect, &edges, &len);
        if (mode == 1) { ok[1] = rc == 1; continue; }
        int good = rc == 0 && cone == 0 && fabs(defect-(2*ALA_PI-6*acos(0.75))) < 1e-5 && out.nf == nf && out.nv == nv+edges &&
                   edges == (size_t)(two ? 2 : 1) && fabs(len-(two ? sqrt(2.0)+1 : sqrt(2.0))) < 1e-5 && out.boundary[0];
        for (size_t f = 0; f < nf && good; f++) {   /* every face keeps its source vertex ids */
            int32_t a[3], b[3];
            for (int x = 0; x < 3; x++) { a[x] = vid[faces[3*f+(size_t)x]]; b[x] = out.vid[out.faces[3*f+(size_t)x]]; }
            good = a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
        }
        for (size_t d = nv; d < out.nv && good; d++) {   /* each copy is used, its original still is too, both on the boundary */
            size_t orig = SIZE_MAX, uses_d = 0, uses_o = 0;
            for (size_t v = 0; v < nv; v++) if (vid[v] == out.vid[d]) orig = v;
            for (size_t x = 0; x < 3*nf; x++) { uses_d += (size_t)out.faces[x] == d; uses_o += (size_t)out.faces[x] == orig; }
            good = orig != SIZE_MAX && uses_d > 0 && uses_o > 0 && out.boundary[d] && out.boundary[orig] && out.placed_uv[2*d] == out.placed_uv[2*orig];
        }
        ok[mode] = good; if (!mode) defect_seen = defect; edges_seen[two] = edges;
    }
    int on = ASM_LAYER_FIX_CONE_SLIT && ASM_LAYER_FIX_LONE_RECHECK && ala_switch(NULL, ASM_LAYER_FIX_CONE_SLIT) &&
             !ala_switch("0", ASM_LAYER_FIX_CONE_SLIT) && ala_switch(NULL, ASM_LAYER_FIX_LONE_RECHECK) && !ala_switch("0", ASM_LAYER_FIX_LONE_RECHECK);
    fails += !ok[0]+!ok[1]+!ok[2]+!on;
    fprintf(stderr, "  layer cone slit (2026-11-17, lqa17): a raised fan's apex found as the cone (defect %.4f rad) and slit to the ring "
            "(%zu edge), faces and source ids kept %s; a flat fan has no cone %s; through an interior vertex of a two-ring disc (%zu "
            "edges), its fan split in two %s; the cone slit and the lone recheck on by default (env 0 = off) %s\n", defect_seen, edges_seen[0],
            ok[0] ? "ok" : "FAIL", ok[1] ? "ok" : "FAIL", edges_seen[1], ok[2] ? "ok" : "FAIL", on ? "ok" : "FAIL");
    Arena_dispose(&arena); return fails;
}

/* (2026-11-18, lqa20) FIX_CHILD_SEED and FIX_PACK_VALID.  A flat 5x5 grid sheds its 2x2 corner cells (8 faces); the parent
 * is then turned half a turn about its middle the way a solve moves it -- only the vertices its remaining faces use --
 * so the child's faces straddle moved and unmoved vertices.  Inherited as it stands (arm 0, the fix off) the child holds
 * faces with no valid map.  With the fix it takes the parent's leaf layout (arm 1; arm 2: a mirrored chart and its
 * mirrored leaf), or with no leaf its own source map (arm 3; arm 4: a mirrored chart, whose unmirrored source map is
 * taken mirrored), every face valid.  Then the pack check: of two joined charts the one with a flipped face is left out
 * of the layout and its join cut; the other stays placed. */
static int ala_selftest_child_seed(void)
{
    int fails = 0, refined_ok = 1; size_t arm_invalid[5] = {0, 0, 0, 0, 0}, arm_left[5] = {0, 0, 0, 0, 0};
    for (int arm = 0; arm < 5; arm++) {
        Arena_T arena = Arena_new(); int W = 5, mirror = arm == 2 || arm == 4; double sign = mirror ? -1 : 1;
        AsmChart ch[1]; memset(ch, 0, sizeof ch); AsmChart *C = ch;
        C->nv = (size_t)(W*W); C->nf = (size_t)(2*(W-1)*(W-1));
        C->xyz = ARENA_CALLOC(arena, 3*C->nv, sizeof *C->xyz); C->placed_uv = ARENA_ALLOC(arena, 2*C->nv*sizeof *C->placed_uv);
        C->uv = ARENA_CALLOC(arena, 2*C->nv, sizeof *C->uv); C->boundary = ARENA_CALLOC(arena, C->nv, 1);
        C->faces = ARENA_ALLOC(arena, 3*C->nf*sizeof *C->faces); C->vid = ARENA_ALLOC(arena, C->nv*sizeof *C->vid);
        C->nrm = ARENA_CALLOC(arena, 3*C->nv, sizeof *C->nrm); C->id = 0; C->parent = -1; C->placed = 1; C->placement_state = ASM_PLACE_ROOT;
        if (mirror) C->flags |= ASM_CHART_MIRROR;
        if (arm == 3) C->flags |= (uint32_t)1 << ASM_CHART_REFINED_SHIFT;   /* (lqa21) a parent refined since its trim */
        double *leaf = ARENA_ALLOC(arena, 2*C->nv*sizeof *leaf);
        for (int j = 0; j < W; j++) for (int i = 0; i < W; i++) {
            size_t v = (size_t)(j*W+i); C->vid[v] = (int32_t)v;
            C->xyz[3*v] = (float)i; C->xyz[3*v+1] = (float)j;      /* flat */
            C->uv[2*v] = (float)i; C->uv[2*v+1] = (float)j;        /* the source map, never mirrored */
            leaf[2*v] = sign*i; leaf[2*v+1] = j;                   /* the leaf, in the chart's parity */
        }
        int32_t *gone = ARENA_ALLOC(arena, 3*8*sizeof *gone); size_t kept = 0, n_gone = 0;
        for (int j = 0; j+1 < W; j++) for (int i = 0; i+1 < W; i++) {
            int32_t a = j*W+i, b = a+1, cc = a+W+1, d = a+W, tri[2][3] = {{a, b, cc}, {a, cc, d}};
            for (int q = 0; q < 2; q++) {
                int32_t *to = i < 2 && j < 2 ? gone+3*n_gone++ : C->faces+3*kept++;
                for (int k = 0; k < 3; k++) to[k] = tri[q][k];
            }
        }
        C->nf = kept; C->area3d = .5*(double)kept;
        /* the solve since the trim: half a turn about (2, 2) for the vertices the parent's faces use, the rest as they were */
        uint8_t *used = ARENA_CALLOC(arena, C->nv, 1);
        for (size_t t = 0; t < 3*C->nf; t++) used[C->faces[t]] = 1;
        for (int j = 0; j < W; j++) for (int i = 0; i < W; i++) {
            size_t v = (size_t)(j*W+i);
            C->placed_uv[2*v] = used[v] ? sign*(4-i) : sign*i; C->placed_uv[2*v+1] = used[v] ? 4-j : j;
        }
        AsmRun run; memset(&run, 0, sizeof run); run.charts = ch; run.n_charts = 1; run.arena = arena; run.cap_charts = 1;
        AlaShed shed = {0, n_gone, 0, gone}; uint8_t certified[1] = {0}; double *leaves[1] = {leaf};
        AlaChildSeed seed; memset(&seed, 0, sizeof seed);
        size_t kids = 0, kid_faces = 0; double kid_area = 0;
        int parent_ok = kept == 24 && n_gone == 8 && !ala_layout_invalid(arena, C, C->placed_uv);
        int rc = ala_shed_children(arena, &run, &shed, 1, arm >= 3 ? NULL : leaves, arm >= 3 ? NULL : certified, &kids, &kid_faces, &kid_area,
                                   NULL, 0, arm ? &seed : NULL);
        int ok = parent_ok && !rc && kids == 1 && kid_faces == 8 && run.n_charts == 2;
        if (ok) {
            AsmChart *K = run.charts+1; size_t left = ala_layout_invalid(arena, K, K->placed_uv);
            arm_left[arm] = left; arm_invalid[arm] = seed.invalid_faces;
            if (AsmRefine_level(K) || AsmRefine_level(run.charts) != (arm == 3)) ok = 0;   /* (lqa21) never the parent's level */
            refined_ok &= !AsmRefine_level(K);
            if (!ok) {}
            else if (!arm) ok = left > 0 && left != SIZE_MAX;   /* the bug: flipped faces inherited */
            else {
                ok = !left && seed.invalid == 1 && seed.invalid_faces > 0 && !seed.left && !seed.forced &&
                     (arm < 3 ? seed.from_leaf == 1 && !seed.from_source : seed.from_source == 1 && !seed.from_leaf);
                for (size_t w = 0; w < K->nv && ok; w++) {   /* the seed's coordinates exactly */
                    int v = K->vid[w], i = v%W, j = v/W;
                    ok = K->placed_uv[2*w] == sign*i && K->placed_uv[2*w+1] == j;
                }
            }
        }
        if (!ok) fails++;
        Arena_dispose(&arena);
    }
    /* the pack check: two unit quads joined by relation 0; chart 1's layout swaps two corners (one face flipped) */
    Arena_T arena = Arena_new(); int check_ok = 0;
    {
        AsmChart ch[2]; memset(ch, 0, sizeof ch);
        for (int c = 0; c < 2; c++) {
            AsmChart *C = ch+c; C->nv = 4; C->nf = 2; C->id = c; C->parent = -1; C->placed = 1; C->placement_state = ASM_PLACE_ROOT; C->area3d = 1;
            C->xyz = ARENA_CALLOC(arena, 12, sizeof *C->xyz); C->uv = ARENA_CALLOC(arena, 8, sizeof *C->uv);
            C->placed_uv = ARENA_ALLOC(arena, 8*sizeof *C->placed_uv); C->faces = ARENA_ALLOC(arena, 6*sizeof *C->faces);
            C->vid = ARENA_ALLOC(arena, 4*sizeof *C->vid);
            static const int32_t quad[6] = {0, 1, 2, 0, 2, 3}; static const double corner[8] = {0, 0, 1, 0, 1, 1, 0, 1};
            memcpy(C->faces, quad, sizeof quad);
            for (size_t v = 0; v < 4; v++) {
                C->vid[v] = (int32_t)v; C->xyz[3*v] = (float)corner[2*v]; C->xyz[3*v+1] = (float)corner[2*v+1]; C->xyz[3*v+2] = (float)(3*c);
                C->uv[2*v] = (float)corner[2*v]; C->uv[2*v+1] = (float)corner[2*v+1];
                C->placed_uv[2*v] = corner[2*v]+2*c; C->placed_uv[2*v+1] = corner[2*v+1];
            }
        }
        double keep[2] = {ch[1].placed_uv[2], ch[1].placed_uv[3]};   /* chart 1: corners 1 and 3 change places */
        ch[1].placed_uv[2] = ch[1].placed_uv[6]; ch[1].placed_uv[3] = ch[1].placed_uv[7]; ch[1].placed_uv[6] = keep[0]; ch[1].placed_uv[7] = keep[1];
        AsmRelation rel; memset(&rel, 0, sizeof rel); rel.a = 0; rel.b = 1; rel.corr_first = -1;
        AsmRun run; memset(&run, 0, sizeof run); run.charts = ch; run.n_charts = 2; run.rels = &rel; run.n_rels = 1;
        uint8_t join[1] = {1}; AlaUnplaced list[4]; size_t cut = 0; double area = 0;
        size_t n = ala_unplace_invalid(arena, &run, join, 1, 1, NULL, list, 4, &cut, &area);
        check_ok = n == 1 && list[0].chart == 1 && list[0].invalid == 2 && list[0].joins == 1 && !list[0].where && cut == 1 &&
                   fabs(area-1) < 1e-12 && !join[0] && AsmChart_registered(ch) && !AsmChart_registered(ch+1) && !ch[1].placed_uv &&
                   ch[0].placed_uv && ch[1].nf == 2;
        /* a second pass finds nothing more */
        n = ala_unplace_invalid(arena, &run, join, 1, 1, NULL, list, 4, &cut, &area);
        check_ok = check_ok && n == 0 && cut == 1;
    }
    Arena_dispose(&arena);
    if (!check_ok) fails++;
    fprintf(stderr, "  layer contact child seed (2026-11-18, lqa20): a child of a parent turned since its trim inherits %zu faces with no valid "
            "map (fix off); seeded from the leaf %zu left, the mirrored leaf %zu, its source map %zu, the mirrored source map %zu (of %zu, "
            "%zu, %zu, %zu invalid); (lqa21) a refined parent's child is not a refined chart %s; the pack check leaves the flipped chart "
            "out and cuts its join %s: %s\n", arm_left[0], arm_left[1],
            arm_left[2], arm_left[3], arm_left[4], arm_invalid[1], arm_invalid[2], arm_invalid[3], arm_invalid[4], refined_ok ? "ok" : "FAIL",
            check_ok ? "ok" : "FAIL", fails ? "FAIL" : "ok");
    return fails;
}

/* (2026-11-18, lqa22) a chart of unit cells of a 4x4 grid (5x5 source vertices, source vertex id = 5*j+i), two faces a cell */
static void ala_selftest_cells_chart(Arena_T arena, AsmChart *C, const int *cells, size_t n, int id, int parent, uint32_t flags)
{
    memset(C, 0, sizeof *C);
    int32_t local[25]; for (int v = 0; v < 25; v++) local[v] = -1;
    C->faces = ARENA_ALLOC(arena, 6*n*sizeof *C->faces); C->nf = 2*n;
    C->xyz = ARENA_CALLOC(arena, 3*25, sizeof *C->xyz); C->vid = ARENA_ALLOC(arena, 25*sizeof *C->vid);
    C->uv = ARENA_CALLOC(arena, 2*25, sizeof *C->uv); C->placed_uv = ARENA_CALLOC(arena, 2*25, sizeof *C->placed_uv);
    C->boundary = ARENA_CALLOC(arena, 25, 1);
    for (size_t q = 0; q < n; q++) {
        int i = cells[2*q], j = cells[2*q+1], corner[4] = {5*j+i, 5*j+i+1, 5*(j+1)+i+1, 5*(j+1)+i}, tri[2][3] = {{0, 1, 2}, {0, 2, 3}};
        for (int k = 0; k < 4; k++) if (local[corner[k]] < 0) {
            int32_t w = (int32_t)C->nv++; local[corner[k]] = w; C->vid[w] = corner[k];
            C->xyz[3*w] = (float)(corner[k]%5); C->xyz[3*w+1] = (float)(corner[k]/5);
            C->uv[2*w] = C->xyz[3*w]; C->uv[2*w+1] = C->xyz[3*w+1]; C->placed_uv[2*w] = C->xyz[3*w]; C->placed_uv[2*w+1] = C->xyz[3*w+1];
        }
        for (int t = 0; t < 2; t++) for (int k = 0; k < 3; k++) C->faces[6*q+3*(size_t)t+(size_t)k] = local[corner[tri[t][k]]];
    }
    C->id = id; C->parent = parent; C->flags = flags; C->placed = 1; C->placement_state = ASM_PLACE_ROOT; C->area3d = (double)n;
}

/* (2026-11-18, lqa22) The split ledger.  A 4x4 grid in four charts: the parent (column 2 and the upper half of column 3), a
 * contact-split child beside it (column 1: 4 unit edges of cut), a second contact-split child that does not touch the
 * parent (column 0: no cut with it), and a trim child (the lower half of column 3: 3 unit edges of cut).  The first
 * child's status follows its pair relation: joined, a recorded tear, a seam no relation requires (the audit's
 * contact_split_open), a gate's rejection, in its parent's piece by other joins, not placed; a stored run (no join array)
 * reads a required relation as closed.  The second child has no relation; the trim child is always its own piece. */
static int ala_selftest_split_ledger(void)
{
    Arena_T arena = Arena_new(); int fails = 0;
    static const int parent_cells[12] = {2,0, 2,1, 2,2, 2,3, 3,2, 3,3}, a_cells[8] = {1,0, 1,1, 1,2, 1,3}, b_cells[8] = {0,0, 0,1, 0,2, 0,3},
                     trim_cells[4] = {3,0, 3,1};
    AsmChart ch[4];
    ala_selftest_cells_chart(arena, ch+0, parent_cells, 6, 0, -1, 0);
    ala_selftest_cells_chart(arena, ch+1, a_cells, 4, 1, 0, ASM_CHART_CONTACT_CHILD);
    ala_selftest_cells_chart(arena, ch+2, b_cells, 4, 2, 0, ASM_CHART_CONTACT_CHILD);
    ala_selftest_cells_chart(arena, ch+3, trim_cells, 2, 3, 0, ASM_CHART_CONTACT_CHILD);
    AsmRelation rel; memset(&rel, 0, sizeof rel); rel.a = 0; rel.b = 1; rel.corr_first = -1; rel.continuity = ASM_CONT_SOURCE; rel.seam_len = 4;
    AsmRun run; memset(&run, 0, sizeof run); run.charts = ch; run.n_charts = 4; run.rels = &rel; run.n_rels = 1;
    size_t root[4] = {0, 1, 2, 3}; uint8_t closed[1] = {1}; AlaSplitLedger s;
    /* joined */
    int rc = ala_split_ledger(arena, &run, closed, root, 3, NULL, &s);
    int geometry = !rc && s.split_children == 2 && s.trim_children == 1 && fabs(s.split_closed_cut-4) < 1e-9 && fabs(s.trim_cut-3) < 1e-9 &&
                   fabs(s.split_open_no_relation_cut) < 1e-12 && s.cut_edges == 7 && fabs(s.trim_area-2) < 1e-12;
    int joined = !rc && s.split_rejoined == 1 && s.split_open_no_relation == 1 && !s.split_open_torn && !s.split_open_unrequired &&
                 !s.split_open_gate && !s.split_same_piece && !s.split_unplaced && !s.trim_unplaced;
    /* a recorded tear */
    closed[0] = 0; rel.flags = ASM_REL_TORN; rel.continuity = ASM_CONT_SOURCE | ASM_CONT_REQUIRED;
    rc = ala_split_ledger(arena, &run, closed, root, 3, NULL, &s);
    int torn = !rc && s.split_open_torn == 1 && fabs(s.split_open_torn_cut-4) < 1e-9 && !s.split_rejoined && s.split_open_no_relation == 1;
    /* a seam no relation requires: the seam-length gate rejected it */
    rel.flags = ASM_REL_SHORT; rel.continuity = ASM_CONT_SOURCE;
    rc = ala_split_ledger(arena, &run, closed, root, 3, NULL, &s);
    int unrequired = !rc && s.split_open_unrequired == 1 && fabs(s.split_open_unrequired_cut-4) < 1e-9 && !s.split_open_torn &&
                     fabs(s.split_open_area-8) < 1e-12;
    /* ... and the same pair in one piece by other joins */
    root[1] = 0; rc = ala_split_ledger(arena, &run, closed, root, 3, NULL, &s); root[1] = 1;
    int same = !rc && s.split_same_piece == 1 && !s.split_open_unrequired && fabs(s.split_closed_cut-4) < 1e-9;
    /* the tangency gate's rejection holds no field seam */
    rel.flags = ASM_REL_CONTACT; rc = ala_split_ledger(arena, &run, closed, root, 3, NULL, &s);
    int gate = !rc && s.split_open_gate == 1 && !s.split_open_unrequired;
    /* a stored run: no join array, a required relation is closed */
    rel.flags = 0; rel.continuity = ASM_CONT_SOURCE | ASM_CONT_REQUIRED; rc = ala_split_ledger(arena, &run, NULL, root, 3, NULL, &s);
    int stored = !rc && s.split_rejoined == 1;
    /* a child that is not placed; a trim child that is not placed */
    ch[1].placed = 0; ch[3].placement_state = ASM_PLACE_NONE; rc = ala_split_ledger(arena, &run, NULL, root, 3, NULL, &s);
    int unplaced = !rc && s.split_unplaced == 1 && s.trim_unplaced == 1 && s.trim_children == 1 && !s.split_rejoined;
    /* with every chart of the inventory, no trim child; (lqa23) a flagged trim child is one wherever it stands */
    ch[1].placed = 1; ch[3].placement_state = ASM_PLACE_ROOT; rc = ala_split_ledger(arena, &run, NULL, root, 4, NULL, &s);
    int count = !rc && s.split_children == 3 && !s.trim_children;
    ch[3].flags |= ASM_CHART_TRIM_CHILD; rc = ala_split_ledger(arena, &run, NULL, root, 4, NULL, &s);
    int flagged = !rc && s.split_children == 2 && s.trim_children == 1 && fabs(s.trim_cut-3) < 1e-9;
    if (!geometry || !joined || !torn || !unrequired || !same || !gate || !stored || !unplaced || !count || !flagged) fails++;
    fprintf(stderr, "  layer split ledger (2026-11-18, lqa22): cuts of 4, 0 and 3 unit edges measured %s; a contact-split child joined %s, a "
            "recorded tear %s, a seam no relation requires %s, in one piece by other joins %s, a gate's rejection %s, a stored run %s, not "
            "placed %s, the inventory's count %s, (lqa23) a flagged trim child %s: %s\n", geometry ? "ok" : "FAIL", joined ? "ok" : "FAIL",
            torn ? "ok" : "FAIL", unrequired ? "ok" : "FAIL", same ? "ok" : "FAIL", gate ? "ok" : "FAIL", stored ? "ok" : "FAIL",
            unplaced ? "ok" : "FAIL", count ? "ok" : "FAIL", flagged ? "ok" : "FAIL", fails ? "FAIL" : "ok");
    Arena_dispose(&arena);
    return fails;
}

#include "asm_layer_group_parallel_test.inc"
#include "asm_layer_ordinary_test.inc"
#include "asm_layer_regroup_test.inc"
#include "asm_layer_place_test.inc"
#include "asm_layer_outward_test.inc"
#include "asm_layer_names_test.inc"
#include "asm_layer_pose_test.inc"
#include "asm_layer_blocks_test.inc"
#include "asm_layer_level_test.inc"
#include "asm_layer_climb_test.inc"
#include "asm_layer_self_test.inc"
#include "asm_layer_rejoin_test.inc"

static int ala_panel_selftest(void)
{
#if ALA_ASSEMBLY_LEND
    Arena_T arena=Arena_new();
    int fail=0;
    int32_t faces[]={0,1,2, 3,4,5, 6,7,8, 6,8,9};
    int32_t labels[]={0,3,6,6};
    double uv[]={0,0,1,0,0,1, 2,0,3,0,2,1, 0,0,1,0,1,1,0,1};
    double delta[20]={0}, trial[20], rest[12], bounds[8];
    AsmMetricFace metric[4]={{1,0,1,.5},{1,0,1,.5},{1,1,1,.5},{1.4142135623730951,.7071067811865475,.7071067811865475,.5}};
    AlaSystem s={0};
    s.faces=faces;s.nf=4;s.nv=10;s.metric=metric;s.work_chart=labels;
    s.source_metric_bounds=bounds;s.source_metric_barrier=.05;s.preserve_source_metric=1;
    for(int i=0;i<4;++i) {
        bounds[2*i]=bounds[2*i+1]=1;
        rest[3*i]=metric[i].length;rest[3*i+2]=metric[i].height;rest[3*i+1]=metric[i].along;
    }
    AlaPanel p={0}; size_t hint=0;
    if (!ala_partition(arena,&s,&p) || p.n!=3 || p.chart[1].vfirst!=3 ||
        p.chart[2].end!=4 || p.chart[2].vend!=10) ++fail;
    /* A flipped face alone is not a refusal. A second isolated,
       strictly positive triangle past its barrier proves refusal. */
    delta[2]=-2;
    if (!fail && ala_before_pe(&p,&s,trial,uv,delta,1,rest,1.e-4,0)) ++fail;
    delta[8]=.8;
    if (!fail && !ala_before_pe(&p,&s,trial,uv,delta,1,rest,1.e-4,0)) ++fail;
    if (!fail && !ala_before_energy(&p,&s,trial,uv,delta,1,&hint)) ++fail;
    if (!fail && (ala_before_pe(&p,&s,trial,uv,delta,.01,rest,1.e-4,0) ||
                  ala_before_energy(&p,&s,trial,uv,delta,.01,&hint))) ++fail;
    /* If the offending triangle can be part of a repair, fall through. */
    labels[1]=0; AlaPanel r={0};
    if (!ala_partition(arena,&s,&r) || ala_before_pe(&r,&s,trial,uv,delta,1,rest,1.e-4,0)) ++fail;
    labels[1]=3; faces[3]=2;
    if (ala_partition(arena,&s,&r)) ++fail;
    faces[3]=3;labels[1]=7;
    if (ala_partition(arena,&s,&r)) ++fail;
    labels[1]=3; s.preserve_source_metric=0;
    if (ala_before_pe(&p,&s,trial,uv,delta,1,rest,1.e-4,0)) ++fail;
    Arena_dispose(&arena);
    fprintf(stderr,"  layer isolated chart rejection and fallbacks: %d failures\n",fail);
    return fail;
#else
    return 0;
#endif
}

/* Exercise the actual pool and the comparison against the scalar kernels.
 * Alternating a successful repair with failed trials also tests that the
 * next serial trial cannot inherit marks that a different worker issued. */
static int ala_sweep_selftest(void)
{
#if ALA_ASSEMBLY_LEND
    int fail=0,old=VesPool_cores();
    VesPool_configure(4);
    VesPool_job_enter();
    Arena_T arena=Arena_new_sized(2048*1024);
    enum {N=4103,F=8*N,V=9*N};
    int32_t *f=ARENA_ALLOC(arena,3*F*sizeof *f), *labels=ARENA_ALLOC(arena,F*sizeof *labels);
    double *ref=ARENA_ALLOC(arena,2*V*sizeof *ref), *trial=ARENA_ALLOC(arena,2*V*sizeof *trial);
    AsmMetricFace *metric=ARENA_CALLOC(arena,F,sizeof *metric);
    double *rest=ARENA_ALLOC(arena,3*F*sizeof *rest), *bounds=ARENA_ALLOC(arena,2*F*sizeof *bounds);
    static const int x[]={1,1,0,-1,-1,-1,0,1}, y[]={0,1,1,1,0,-1,-1,-1};
    for (int c=0;c<N;++c) {
        int v=9*c;
        ref[2*v]=.003*(c%8);ref[2*v+1]=0;
        for (int q=0;q<8;++q) {
            int j=(q+1)%8,t=8*c+q;
            ref[2*(v+q+1)]=x[q];ref[2*(v+q+1)+1]=y[q];
            labels[t]=c;
            f[3*t]=v;f[3*t+1]=v+q+1;f[3*t+2]=v+j+1;
            double r=hypot(x[q],y[q]);
            metric[t].length=rest[3*t]=r;
            metric[t].along=rest[3*t+1]=(x[q]*x[j]+y[q]*y[j])/r;
            metric[t].height=rest[3*t+2]=1/r;
            metric[t].area=.5;
            bounds[2*t]=bounds[2*t+1]=1;
        }
    }
    AlaSystem s={0};
    s.metric=metric;s.nf=F;s.nv=V;s.faces=f;s.work_chart=s.source_face_chart=labels;
    s.source_metric_bounds=bounds;s.preserve_source_metric=1;s.source_metric_barrier=.04;
    AlaPanel p={0};
    p.observe=1;
    ProgEmbedMesh m=ProgEmbed_mesh_new(arena,f,F,V);
    if (!m || !ala_partition(arena,&s,&p) || p.n!=N) ++fail;
    if (!fail && (!isfinite(ala_swept_energy(&p,&s,ref)) || !ala_swept_area(&p,&s,bounds,ref))) ++fail;
    if (!fail) {
        memcpy(trial,ref,2*V*sizeof *trial);
        trial[2*(V-9)]=.48;
        if (isfinite(ala_swept_energy(&p,&s,trial)) || ala_swept_area(&p,&s,bounds,trial)) ++fail;
        /* The final chart lies beyond either small fixed probe. A new step
           can be invalid at the old position or completely valid. Check
           decreasing steps in both directions and a missing source guard. */
        double *dir=ARENA_CALLOC(arena,2*V,sizeof *dir);
        dir[2*(V-9)]=.48-ref[2*(V-9)];
        size_t hint=p.bad_face;
        if (hint<F-8 || hint>=F || p.bad_end!=N ||
            !ala_before_energy(&p,&s,trial,ref,dir,1,&hint)) ++fail;
        for (int k=-1;k<=1;++k) {
            for (int h=0;h<13;++h) {
                double step=ldexp((double)k,-h);
                memset(trial,0,2*V*sizeof *trial);
                int refused=ala_area_again(&p,&s,bounds,trial,ref,dir,step);
                ala_make_trial(trial,ref,dir,step,0,2*V);
                int full=!ala_source_preserved(&s,bounds,trial);
                if (refused!=full || (!h && k && !refused) || (h>8 && refused)) ++fail;
            }
        }
        double work=0;
        s.work_used=&work;
        if (ala_area_again(&p,&s,bounds,trial,ref,dir,1)) ++fail;
        s.work_used=NULL;
        if (ala_area_again(&p,&s,NULL,trial,ref,dir,1)) ++fail;
        s.source_face_chart=NULL;
        if (ala_area_again(&p,&s,bounds,trial,ref,dir,1)) ++fail;
        s.source_face_chart=labels;
        fprintf(stderr,"  current trial at previous refusal: %d failures (39 directions and scales)\n",fail);
        memcpy(trial,ref,2*V*sizeof *trial);
        trial[2*(V-9)]=.48;

        s.preserve_source_metric=0;
        if (!isfinite(ala_swept_energy(&p,&s,trial))) ++fail;
        trial[0]=2;
        if (isfinite(ala_swept_energy(&p,&s,trial))) ++fail;
    }
    if (!fail) {
        for (int run=0;run<8;++run) {
            memcpy(trial,ref,2*V*sizeof *trial);
            if (run%4!=3)
                for (int c=run;c<N;c+=29) trial[18*c]=1.08;
            ProgEmbedParams par; ProgEmbed_default_params(&par);
            par.tlc_first=run>=4;
            if (run%4==1) par.max_patch_faces=1;
            ProgEmbedStats stats;
            int rc=ala_swept_pe(&p,&s,arena,m,rest,trial,&par,&stats);
            if (rc!=(run%4==1) || (run%4==0 && !stats.patches)) ++fail;
        }
        if (p.pe_batches!=8 || p.pe_passed!=6 || p.energy_batches!=4 || p.area_batches!=2) ++fail;
    }
    Arena_dispose(&arena);
    VesPool_job_leave();
    VesPool_configure(old);
    fprintf(stderr,"  independent chart sweeps: %d failures (energy %zu, area %zu, patches %zu/%zu)\n",
            fail,p.energy_batches,p.area_batches,p.pe_passed,p.pe_batches);
    return fail;
#else
    return 0;
#endif
}

static int ala_selftest(void)
{ if (getenv("VESUVIUS_SELFTEST_ONLY") && !strcmp(getenv("VESUVIUS_SELFTEST_ONLY"), "rejoin")) return ala_selftest_rejoin(); if (getenv("VESUVIUS_SELFTEST_ONLY") && !strcmp(getenv("VESUVIUS_SELFTEST_ONLY"), "place")) return ala_selftest_outward()+ala_selftest_place()+ala_selftest_names(); return ala_selftest_rejoin()+ala_selftest_self()+ala_selftest_climb()+ala_selftest_pose()+ala_selftest_firm()+ala_selftest_blocks()+ala_selftest_level()+ala_selftest_steps()+ala_selftest_trim_share()+ala_selftest_outward()+ala_selftest_place()+ala_selftest_names()+ala_selftest_regroup()+ala_selftest_gate()+ala_selftest_ordinary()+ala_panel_selftest()+ala_sweep_selftest()+ala_selftest_split_ledger()+ala_selftest_child_seed()+ala_selftest_cone_slit()+ala_selftest_switches()+ala_selftest_fix_weights()+ala_selftest_fix_relax()+ala_selftest_fix_progress()+ala_selftest_refine()+ala_selftest_fix_separate()+ala_selftest_final_fused_cut()+ala_selftest_stored_fused_cut()+ala_selftest_rejoin_guard()+ala_selftest_dump()+ala_selftest_winding_cut()+ala_selftest_inputs()+ala_selftest_overlap_trim()+ala_selftest_trim_seams()+ala_selftest_glued_refine()+ala_selftest_reseed()+ala_selftest_trim_runs()+ala_selftest_mincut()+ala_selftest_mincut_joint()+ala_selftest_pair_index()+ala_selftest_union_local()+ala_selftest_evictable_local()+ala_selftest_slim()+ala_selftest_anderson()+ala_selftest_solo()+ala_selftest_group()+ala_selftest_eject()+ala_selftest_hier()+ala_selftest_parallel_group()+ala_selftest_factor()+ala_selftest_fix_rules()+ala_selftest_classes()+ala_selftest_source_metric()+ala_selftest_qualification()+ala_selftest_translated_jacobian()+ala_selftest_source_proposal()+ala_selftest_progressive_embedding(); }
