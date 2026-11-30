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

/* (EJECT) VESUVIUS_LAYER_EJECT: unset = dflt; "1" eject (the cheaper-chart cover), "2" relax (only a fused or duplicated pair
 * refuses: cycles, unreached and untested pairs do not), "3" no certificate veto at the grouping (fused walls are left to the
 * rounds' minimum cut); anything else 0, the all-or-nothing veto. */
static int ala_eject_mode(const char *env, int dflt)
{
    if (!env) return dflt;
    return env[0] >= '1' && env[0] <= '3' && !env[1] ? env[0]-'0' : 0;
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
typedef struct AlaTouch { size_t *first, *list; size_t n_charts, n_rels; } AlaTouch;
static void ala_touch_build(Arena_T arena, const AsmRun *run, AlaTouch *t)
{
    size_t nc = run->n_charts, nr = run->n_rels; t->n_charts = nc; t->n_rels = nr;
    t->first = ARENA_CALLOC(arena, nc+1, sizeof *t->first);
    for (size_t i = 0; i < nr; i++) {
        int32_t a = run->rels[i].a, b = run->rels[i].b;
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
typedef struct AlaStack { size_t *first, *other; size_t pairs; } AlaStack;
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

/* 1 when some member of root `small` cannot share a group with some member of `big`. */
static int ala_stacked(AlaUnion *u, const AlaStack *st, size_t small, size_t big)
{
    for (size_t m = small; m != SIZE_MAX; m = u->next[m])
        for (size_t k = st->first[m]; k < st->first[m+1]; k++)
            if (ala_find(u, st->other[k], NULL) == big) return 1;
    return 0;
}

typedef struct AlaGroupStats {
    size_t candidates[6], joined[6], refused_stack, refused_parity, cycles, stacked_pairs;
    size_t certified_folds, certified_fused;   /* stacked unions the certificate let through / found fusing two wraps */
    size_t eject_unions, eject_refused, ejected_new;   /* (EJECT) unions let through by ejecting / refused on layer loss / charts ejected */
    double ejected_area;                               /* (EJECT) their area */
} AlaGroupStats;

/* (2026-10-27, vesuvius-c-22) The certificate's run-sized scratch, made once per grouping: every candidate union used
 * to allocate four chart-sized arrays and scan every relation twice (PHerc0306B 32^3 pass 1: 804 s of serial grouping
 * over ~6e4 certificates).  Between calls owner[] and pos[] hold SIZE_MAX and in[] 0 at every chart; first[] is
 * written at the union's charts only (AsmWinding_union reads it nowhere else); adj[] lists each chart's relations
 * between two distinct charts in relation order -- so each chart's joined relations inside the union come out in the
 * order the two global scans gave them, and the verdict is the scans' (ala_selftest_union_local). */
typedef struct AlaCert { size_t *owner, *pos, *first, *adj_first, *adj; uint8_t *in; } AlaCert;

static void ala_cert_build(Arena_T arena, const AsmRun *run, AlaCert *x)
{
    size_t nc = run->n_charts, nr = run->n_rels;
    x->owner = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *x->owner); x->pos = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *x->pos);
    x->first = ARENA_ALLOC(arena, (nc+1)*sizeof *x->first); x->in = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    x->adj_first = ARENA_CALLOC(arena, nc+1, sizeof *x->adj_first);
    for (size_t c = 0; c < nc; c++) x->owner[c] = x->pos[c] = SIZE_MAX;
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

/* Greedy grouping over the charts of mask[], from the candidate relations
 * (allowed[] narrows them when not NULL).  join[rel] is written for every
 * candidate: 1 inside a group (tree or consistent cycle), else 0; mirror[c]
 * is the chart's parity relative to its root root_of[c]. */
static void ala_group(Arena_T arena, const AsmRun *run, const uint8_t *mask, const uint8_t *allowed,
                      const int64_t *extra, size_t n_extra, uint8_t *join, uint8_t *mirror,
                      size_t *root_of, AlaGroupStats *gs, uint8_t *decision, const AsmWinding *w, uint8_t *eject, int eject_mode)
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
    qsort(cand, n, sizeof *cand, ala_cand_order);
    Arena_Mark cert_mark = Arena_save(arena); AlaCert cert; memset(&cert, 0, sizeof cert);
    if (w && ASM_LAYER_STACK_CERTIFICATE) ala_cert_build(arena, run, &cert);
    double *carea = NULL;   /* (EJECT 1, 2) every chart's area, for the cover and the sides */
    if ((eject_mode == 1 || eject_mode == 2) && w && ASM_LAYER_STACK_CERTIFICATE) {
        carea = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *carea);
        for (size_t c = 0; c < nc; c++) carea[c] = isfinite(run->charts[c].area3d) && run->charts[c].area3d > 0 ? run->charts[c].area3d : 0;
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
    int preserve_source_metric;   /* original source triangles, not a coarse grow proxy: enforce every face's band */
    double source_metric_barrier; /* steer toward the band interior before the hard face guard limits a step */
    const double *source_metric_bounds; /* solve-start singular values, set only by ala_slim */
    const int32_t *source_face_chart; /* source-order chart labels for the unchanged 95%-within-10% certificate */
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
    /* (2026-11-04, the user: "Fix both issues with the record engine") a work cap is not a convergence condition.
     * converged_blocks: a certificate refused on a converged energy gets this many more certificate blocks, then the
     * solve ends converged-unqualified (0 = blocks until the budget, the old rule).  extend_budget: a solve still
     * decreasing above the tolerance at its budget continues, a budget at a time, up to extend_budget budgets more
     * (0 = stop at the budget, the old rule).  Set by the layer assembly's group solves only. */
    int converged_blocks, extend_budget;
    int layer_group_solve;   /* 1 on the layer assembly's group solves: the env switches above apply to them only */
    /* (2026-11-04, the tolerance study) the settled test's other two parts, 0 = off: the accepted step's largest vertex
     * move (layout units) and the proxy's predicted full-step decrease relative to the energy above the isometric floor */
    double move_tol, predicted_tol;
} AlaSystem;

#define ALA_HALF_PI 1.5707963267948966

static int ala_key_order(const void *x, const void *y)
{ uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y; return (a > b)-(a < b); }
static uint64_t ala_key(int32_t i, int32_t j)
{ uint32_t lo = (uint32_t)(i < j ? i : j), hi = (uint32_t)(i < j ? j : i); return (uint64_t)lo << 32 | hi; }
static size_t ala_pair(const AlaSystem *s, int32_t i, int32_t j)
{
    uint64_t k = ala_key(i, j); size_t lo = 0, hi = s->n_pairs;
    while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (s->key[mid] < k) lo = mid+1; else hi = mid; }
    return lo < s->n_pairs && s->key[lo] == k ? lo : SIZE_MAX;
}

/* The lower-triangle CCS over interleaved (u,v) unknowns, from every vertex
 * pair a face or a witness row couples, with each pair's value positions. */
static int ala_system_new(Arena_T arena, AlaSystem *s)
{
    size_t keys = s->nv+3*s->nf+6*s->rows;
    if (2*s->nv > (size_t)INT32_MAX/4) return -1;
    uint64_t *key = ARENA_ALLOC(arena, (keys ? keys : 1)*sizeof *key); size_t n = 0;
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
    size_t u = 0; for (size_t k = 0; k < n; k++) if (!u || key[k] != key[u-1]) key[u++] = key[k];
    s->key = key; s->n_pairs = u;
    size_t nnz = 0;
    for (size_t k = 0; k < u; k++) nnz += (key[k] >> 32) == (key[k] & 0xffffffffu) ? 3 : 4;
    if (nnz > (size_t)INT32_MAX) return -1;
    size_t nu = 2*s->nv;
    s->colptr = ARENA_ALLOC(arena, (nu+1)*sizeof *s->colptr); s->rowind = ARENA_ALLOC(arena, nnz*sizeof *s->rowind);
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
         * the independent chart guard remains the final area certificate. */
        if(AsmMetric_within10(lo,hi))radius=ASM_LAYER_SOURCE_BARRIER_INNER_RADIUS;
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
            if(chart>=0 && after_good<fmin(.95*area,before_good)-32*DBL_EPSILON*area)return 0;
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
    if(chart>=0 && after_good<fmin(.95*area,before_good)-32*DBL_EPSILON*area)return 0;
    return 1;
}

/* Largest step in [0, 1] along d that no face's determinant reaches zero on,
 * times 0.8 (the flip-avoiding line search of SLIM). */
static double ala_max_step(const AlaSystem *s, const double *uv, const double *d)
{
    double best = 1.25;
    for (size_t t = 0; t < s->nf; t++) {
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
    return fmin(1, .8*best);
}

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
} AlaSlimStats;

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

/* Joint SLIM of a group's local field over its active witness rows. */
static int ala_slim(Arena_T arena, AlaSystem *s, double *uv, int iterations, double tolerance, AlaSlimStats *st)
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
    if (ala_system_new(arena, s)) return -1;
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
    SparseFactor_T *factor=ARENA_CALLOC(arena,1,sizeof *factor);int rc=-1,next_qualification_check=0;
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
    TRY
    for (int it = 0; it < limit; it++) {
        double clock = ves_clock_sec(), clock_it = clock;
        if (s->work_limit > 0 && s->work_used && *s->work_used >= s->work_limit) { st->work_expired = 1; break; }
        memset(s->values, 0, (size_t)s->colptr[nu]*sizeof *s->values); memset(s->b, 0, nu*sizeof *s->b);
        for (size_t t = 0; t < s->nf; t++) {
            const int32_t *f = s->faces+3*t; double gx[3], gy[3], j[4];
            ala_gradients(s->metric+t, gx, gy); ala_jacobian(uv, f, gx, gy, j);
            double E = .5*(j[0]+j[3]), F = .5*(j[0]-j[3]), G = .5*(j[2]+j[1]), H = .5*(j[2]-j[1]);
            double Q = hypot(E, H), R = hypot(F, G), s1 = Q+R, s2 = Q-R;
            if (!(s2 > 0)) goto done;   /* the line search keeps every face oriented */
            double a1 = atan2(G, F), a2 = atan2(H, E), phi = .5*(a2+a1);
            double cp = cos(phi), sp = sin(phi), ct = cos(a2), sn = sin(a2);
            double m1 = (s1+1)*(s1*s1+1)/(s1*s1*s1), m2 = (s2+1)*(s2*s2+1)/(s2*s2*s2);
            if(source_bounds && s->source_metric_barrier>0) {
                double b1,b2,radius=ala_source_barrier_radius(s,t);
                ala_source_barrier(radius,s1,&b1);ala_source_barrier(radius,s2,&b2);
                if(!isfinite(b1) || !isfinite(b2))goto done;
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
        double now = ves_clock_sec(); st->assemble_s += now-clock; clock = now;
        if (!*factor) {
            if (Sparse_factor_spd_ccs((int)nu, s->colptr, s->rowind, s->values, factor)) goto done;
            now = ves_clock_sec(); st->first_factor_s += now-clock;
        } else {
            if (Sparse_factor_refactor_ccs(*factor, s->values)) goto done;
            now = ves_clock_sec(); st->factor_s += now-clock;
        }
        clock = now;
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
        double alpha_flip = ala_max_step(s, uv, dir), alpha = alpha_flip, next = INFINITY;
        st->alpha_flip_sum += alpha_flip; st->flip_limited += alpha_flip < 1;
        int pe_taken = 0;
        if (pe_mesh && alpha_flip < 1) {
            /* (2026-10-29, the user: "implementing ... Shen et al. 'progressive embedding'") a face would invert before
             * the full step: take the longer step and repair the inverted faces in local patches, halving only while the
             * repaired map is no energy decrease inside the band -- rather than holding the whole group to the step of
             * its single tightest face */
            for (int halving = 0; halving < ASM_LAYER_PE_HALVINGS; halving++) {
                double a = ldexp(1.0, -halving);
                if (!(a > alpha_flip)) break;
                for (size_t j = 0; j < nu; j++) trial[j] = uv[j]+a*dir[j];
                ProgEmbedStats ps; st->pe_tries++;
                int repaired = ProgEmbed_repair(arena, pe_mesh, pe_rest, trial, NULL, NULL, &pe_params, &ps);
                st->pe_patches += ps.patches; st->pe_collapses += ps.collapses; st->pe_failed += ps.patches_failed;
                st->pe_tlc += ps.tlc_repaired; st->pe_seconds += ps.seconds;
                if (repaired != 0) continue;
                double e2 = ala_energy(s, trial);
                if (s->work_used) *s->work_used += (double)s->nf;
                st->evaluations++;
                if (e2 < energy && source_bounds && !ala_source_preserved(s, source_bounds, trial)) {
                    st->source_metric_backtracks++; st->band_rejects++; continue;
                }
                if (!(e2 < energy)) { st->energy_rejects++; continue; }
                next = e2; alpha = a; pe_taken = 1; st->pe_accepted++; break;
            }
        }
        if (!pe_taken) for (int halving = 0; halving < 30; halving++, alpha *= .5) {
            for (size_t j = 0; j < nu; j++) trial[j] = uv[j]+alpha*dir[j];
            next = ala_energy(s, trial);
            if (s->work_used) *s->work_used += (double)s->nf;
            st->evaluations++;
            if (next < energy && source_bounds && !ala_source_preserved(s,source_bounds,trial)) {
                st->source_metric_backtracks++; st->band_rejects++; next = INFINITY;
            } else if (!(next < energy)) st->energy_rejects++;
            if (next < energy) break;
        }
        st->search_s += ves_clock_sec()-clock; st->alpha_sum += next < energy ? alpha : 0;
        st->iterations = it+1;
        if (!(next < energy)) { st->converged = 1; break; }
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
    }
    st->extended=st->iterations>iterations?st->iterations-iterations:0;
    if(st->iterations>=limit && !st->converged && !st->source_qualified_stop && !st->work_expired && !st->pace_stopped)st->cap_stopped=1;
    rc = 0;
done:
        ;
    FINALLY
        if(*factor) {Sparse_factor_free(factor);st->factor_released=!*factor;}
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
    if (s->nv >= ASM_LAYER_SLIM_LOG_VERTICES && st->iterations)
        fprintf(stderr, "[layer slim] %zu vertices, %zu faces: %d iterations (converged %d), %d flip-limited (mean flip bound %.4f), "
                "mean step %.4f; progressive embedding %s: %d of %d tries taken, %zu patches (%zu by TLC), %zu collapses, %zu failed, "
                "%.1f s; rejections band %zu, energy %zu; E/E_iso %.4f -> %.4f; predicted decrease %.3g -> %.3g; last step max move %.3g (settled %d); %.1f s\n",
                s->nv, s->nf, st->iterations, st->converged, st->flip_limited, st->alpha_flip_sum/st->iterations,
                st->alpha_sum/st->iterations, pe_mesh ? (pe_params.tlc_first ? "on (TLC first)" : "on") : "off", st->pe_accepted,
                st->pe_tries, st->pe_patches, st->pe_tlc, st->pe_collapses, st->pe_failed, st->pe_seconds, st->band_rejects, st->energy_rejects,
                st->energy_before/fmax(isometric, 1e-300), st->energy_after/fmax(isometric, 1e-300), st->predicted_first,
                st->predicted_last, st->max_move_last, st->settled, st->seconds);
    return rc;
}

/* ---- one group ---------------------------------------------------------------- */

typedef struct AlaJob {
    size_t first, count;          /* charts: order[first .. first+count) */
    int polish;                   /* 1 = the follow-up pass on a glued group: no seed, converge, evict */
    int solo;                     /* 1 = a lone chart outside the metric certificate: SLIM alone, its intra-chart cuts its seams */
    int fix;                      /* with polish: the qualification pass's solve, which only measures (the case cuts out) */
    size_t released_rows;         /* fix: witness rows released at faces outside the margin band */
    /* results */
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
} AlaShared;

/* (2026-10-29) experiment-only group layouts, "ALAGRP02" (the user: "make the UV dumps write doubles"; ALAGRP01 wrote
 * f32 UVs): u64 nv, u64 nf, u64 charts in the group, u64 has_material, u64 n_unmeasured; then f64 uv[nv][2], f32 xyz[nv][3],
 * i32 faces[nf][3], i32 face_chart[nf]; i32 material[nv] when has_material (the vertex map the field's contact query uses,
 * AsmField_contact_material); u64 unmeasured faces[n_unmeasured][2].  0, or -1 on an I/O error. */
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
    return seams>0 && (double)failing<=ASM_LAYER_SOURCE_WARM_SEAM_FAIL*(double)seams;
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
 * band, or under 95% of the area within 10%), the out-of-band faces' 3-D shape (smallest altitude of the rest triangle)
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
        if (bad || good < .95*area) charts_bad++;
        if (!bad && good < .95*area) charts_w10++;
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
    fprintf(stderr, "[layer source refusal] %zu charts, %zu vertices: %zu charts fail (%zu only on the 95%%-within-10%% rule); %zu faces "
            "outside the 25%% band (%.4f%% of the area; %zu touch a chart boundary, %zu have a 3-D altitude under 0.25 vox; altitude "
            "p10/p50/p90 %.3f/%.3f/%.3f vox); %zu of %zu active seams fail\n", q->count, f->nv, charts_bad, charts_w10, out,
            100*out_area/fmax(total_area, 1e-300), out_boundary, out_sliver, p10, p50, p90, seams_bad, seams);
}

static int ala_source_solve(Arena_T arena,AlaSystem *system,double *uv,int iterations,double tolerance,
                            const AlaQualification *qualification,AlaSlimStats *stats)
{
    double *before=ARENA_ALLOC(arena,2*system->nv*sizeof *before);memcpy(before,uv,2*system->nv*sizeof *before);
    Arena_Mark mark=Arena_save(arena);AlaSystem ordinary=*system;AlaSlimStats proposed;
    ordinary.preserve_source_metric=0;ordinary.source_metric_barrier=0;ordinary.source_metric_bounds=NULL;
    ordinary.source_face_chart=NULL;ordinary.source_qualified=NULL;ordinary.source_qualification_context=NULL;
    int result=ala_slim(arena,&ordinary,uv,ASM_LAYER_SLIM_ITERS,tolerance,&proposed);
    int accepted=!result && ala_group_source_qualified(qualification);
    if(!result && !accepted && system->nv>=ASM_LAYER_SLIM_LOG_VERTICES)ala_refusal_report(qualification);
    Arena_restore(arena,mark); /* no sparse pointers or source writes escape the private probe */
    if(accepted) {*stats=proposed;stats->source_ordinary_tried=stats->source_ordinary_accepted=1;return 0;}
    /* (2026-10-29, measured on PHerc0306B 32^3: the refused ordinary proposals of the large groups had EVERY active seam
     * passing and 1-113 faces -- 0.0000-0.02% of the area, nearly all on a chart boundary -- outside the 25% band; the
     * guarded solve restarted from the glued layout then stopped unconverged at its cap with the seams open, and the
     * open seams were dropped as tears.  The user's rule: an iterative method starts from a good point and reuses a
     * validated prior solution.)  ASM_LAYER_SOURCE_WARM_START: the guarded solve starts from the ordinary proposal; its
     * per-face bounds are taken there (no face may get worse than the proposal left it). */
    const char *warm_env=getenv("VESUVIUS_LAYER_WARM");   /* experiment-only: "0" restarts from the glued layout */
    int warm=ASM_LAYER_SOURCE_WARM_START && !result && !(warm_env && warm_env[0]=='0') && ala_group_source_near(qualification);
    if(!warm)memcpy(uv,before,2*system->nv*sizeof *before);
    else if(system->nv>=ASM_LAYER_SLIM_LOG_VERTICES)
        fprintf(stderr,"[layer source warm start] %zu charts, %zu vertices: the guarded solve starts from the ordinary proposal\n",
                qualification->count,system->nv);
    result=ala_slim(arena,system,uv,iterations,tolerance,stats);
    stats->source_warm_start=warm;
    stats->source_ordinary_tried=1;return result;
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
static size_t ala_fit_points(const AsmField *f, const uint8_t *active, const uint8_t *placed, size_t c, double *src, double *dst)
{
    size_t n = 0;
    for (size_t s = 0; s < f->n_seams; s++) {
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

static void ala_job(AlaShared *sh, AlaJob *job)
{
    double started = ves_clock_sec(); AsmRun *run = sh->run; size_t nc = run->n_charts;
    Arena_T arena = Arena_new(); job->ok = 0; job->solved = 0; job->failed_solve = 0;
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
    if (!job->polish) {   /* rigid seed: the largest chart stays; Procrustes along the active seams, then sweeps.
         * After an earlier round the charts already share a layout and every fit is ~identity. */
        uint8_t *placed = ARENA_CALLOC(arena, nc, 1); size_t root = sh->order[job->first];
        for (size_t k = 1; k < job->count; k++) { size_t c = sh->order[job->first+k]; if (run->charts[c].area3d > run->charts[root].area3d) root = c; }
        placed[root] = 1;
        size_t cap = 4*rows+8; double *src = ARENA_ALLOC(arena, cap*sizeof *src), *dst = ARENA_ALLOC(arena, cap*sizeof *dst);
        for (int pass = 0, grew = 1; grew && pass < (int)job->count; pass++) {
            grew = 0;
            for (size_t k = 0; k < job->count; k++) {
                size_t c = sh->order[job->first+k]; if (placed[c]) continue;
                size_t n = ala_fit_points(f, active, placed, c, src, dst); if (n < 3) continue;
                ala_fit_apply(f, c, src, dst, n); placed[c] = 1; grew = 1;
            }
        }
        for (int sweep = 0; sweep < ASM_LAYER_POSE_SWEEPS; sweep++)
            for (size_t k = 0; k < job->count; k++) {
                size_t c = sh->order[job->first+k]; if (c == root || !placed[c]) continue;
                size_t n = ala_fit_points(f, active, placed, c, src, dst); if (n >= 3) ala_fit_apply(f, c, src, dst, n);
            }
        /* a chart no active seam reaches (its joins' witnesses are incomplete in
         * this field) cannot share the frame: it leaves the group */
        for (size_t k = 0; k < job->count; k++) { size_t c = sh->order[job->first+k]; if (!placed[c]) { sh->detach[c] = 1; job->unseated++; } }
    }
    if (rows || job->solo) {
        AlaSystem sys; memset(&sys, 0, sizeof sys);
        sys.nv = f->nv; sys.nf = f->nf; sys.faces = f->faces; sys.metric = f->metric; sys.seam_weight = ASM_LAYER_SEAM_WEIGHT;
        sys.preserve_source_metric = 1;
        sys.source_metric_barrier = ASM_LAYER_SOURCE_BARRIER_WEIGHT;
        sys.source_face_chart = f->face_chart;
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
        if (job->fix) {   /* the qualification solve: faces outside the margin band weigh FIX_FACE_WEIGHT times their area */
            double *w = ARENA_ALLOC(arena, (f->nf ? f->nf : 1)*sizeof *w);
            for (size_t t = 0; t < f->nf; t++) {
                double jj[4], l, h, det; AsmField_face(f, t, f->uv, jj, &l, &h, &det);
                w[t] = l >= 1-ASM_LAYER_FIX_FACE_BAND && h <= 1+ASM_LAYER_FIX_FACE_BAND ? 1 : ASM_LAYER_FIX_FACE_WEIGHT;
            }
            sys.weight = w;
        }
        /* Bounded source solves can need shorter steps near their initial
         * metric limits. Let them converge before treating residual seams or
         * overlaps as evidence to split; the factor pattern is reused. */
        int iterations=job->polish?ASM_LAYER_POLISH_ITERS:job->solo?ASM_LAYER_SOLO_ITERS:ASM_LAYER_SOURCE_SLIM_ITERS;
        sys.converged_blocks=ASM_LAYER_SOURCE_CONVERGED_BLOCKS;sys.extend_budget=ASM_LAYER_SLIM_EXTEND;sys.move_tol=ASM_LAYER_SLIM_MOVE_TOL;sys.predicted_tol=ASM_LAYER_SLIM_PREDICTED_TOL;sys.layer_group_solve=1;   /* (2026-11-04) the stopping rules */
        double tolerance=job->polish?ASM_LAYER_POLISH_TOLERANCE:job->solo?ASM_LAYER_SOLO_TOLERANCE:ASM_LAYER_SLIM_TOLERANCE;
        int solve_result=job->polish || job->solo?ala_slim(arena,&sys,f->uv,iterations,tolerance,&job->slim):
            ala_source_solve(arena,&sys,f->uv,iterations,tolerance,&qualification,&job->slim);
        if (solve_result) {
            if (!job->polish) { job->failed_solve = 1; goto done; }
            memcpy(f->uv, before, 2*f->nv*sizeof *before); job->reverted = 1;   /* the glued layout stands */
        } else job->solved = 1;
        if (job->polish && !job->reverted) {   /* the polish never opens a seam the glue closed */
            for (size_t s = 0; s < f->n_seams && !job->reverted; s++) if (active[s]) {
                AsmSeamMeasure m; AsmField_seam(f, s, f->uv, &m);
                if (!m.pass) { memcpy(f->uv, before, 2*f->nv*sizeof *before); job->reverted = 1; }
            }
        }
    }
    /* the glue: every joined seam the audit's own witness test passes */
    for (size_t s = 0; s < f->n_seams; s++) if (active[s]) {
        AsmSeamMeasure m; AsmField_seam(f, s, f->uv, &m);
        if (!m.pass) { job->failing_seams++; if (!job->polish && f->seams[s].a != f->seams[s].b) sh->drop_rel[f->seams[s].relation] = 1; }
    }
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
    /* material contacts: two charts on top of each other are stacked material and
     * split the group; self-contacts and small overlaps wait for the follow-up pass */
    if (!AsmField_build_contacts(f)) {
        AlaContactCtx ctx; memset(&ctx, 0, sizeof ctx); ctx.f = f;
        AsmContactStats cs; memset(&cs, 0, sizeof cs);
        int crc = AsmContacts_measure(f->contacts, f->uv, NULL, ala_contact, &ctx, &cs);
        job->contact_pairs = ctx.pairs;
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
        if (ctx.n) {
            AlaKeyArea *ka = malloc(ctx.n*sizeof *ka);
            if (ka) {
                for (size_t i = 0; i < ctx.n; i++) { ka[i].key = ctx.keys[i]; ka[i].area = ctx.area[i]; }
                qsort(ka, ctx.n, sizeof *ka, ala_key_area_order);
                size_t pairs = 0; for (size_t i = 0; i < ctx.n; i++) pairs += !i || ka[i].key != ka[i-1].key;
                job->contact = malloc(pairs*sizeof *job->contact); job->contact_area = malloc(pairs*sizeof *job->contact_area);
                job->contact_split = malloc(pairs); job->contact_count = malloc(pairs*sizeof *job->contact_count);
                if (job->contact && job->contact_area && job->contact_split && job->contact_count) {
                    for (size_t i = 0; i < ctx.n;) {
                        size_t e = i; double area = 0; while (e < ctx.n && ka[e].key == ka[i].key) area += ka[e++].area;
                        size_t a = (size_t)(ka[i].key >> 32), b = (size_t)(ka[i].key & 0xffffffff), q = job->n_contact++;
                        double small = fmin(run->charts[a].area3d, run->charts[b].area3d);
                        uint8_t split = a != b && area >= fmax(ASM_LAYER_OVERLAP_VOX, ASM_LAYER_OVERLAP_FRACTION*small);
                        job->contact[q] = ka[i].key; job->contact_area[q] = area; job->contact_split[q] = split; job->contact_count[q] = e-i;
                        if (a == b) { job->self_pairs++; job->self_area += area; }
                        else if (split) { job->split_pairs++; job->split_area += area; }
                        else { job->deferred_pairs++; job->deferred_area += area; }
                        i = e;
                    }
                } else job->failed_solve = 1;
                free(ka);
            } else job->failed_solve = 1;
        }
        free(ctx.keys); free(ctx.area);
    } else job->failed_solve = 1;
    if (job->polish && job->fix) job->ok = !job->failed_solve;
    else if (job->polish) {
        /* eviction: a small chart still on top of a neighbour, or still outside the metric band
         * after convergence, leaves the group when the group stays in one piece without it */
        uint8_t *candidate = ARENA_CALLOC(arena, nc, 1);
        for (size_t q = 0; q < job->n_contact; q++) {
            size_t a = (size_t)(job->contact[q] >> 32), b = (size_t)(job->contact[q] & 0xffffffff);
            candidate[run->charts[a].area3d <= run->charts[b].area3d ? a : b] = 1;
        }
        for (size_t q = 0; q < job->n_bad; q++) if (job->bad[5*q+4] < .99) candidate[(size_t)job->bad[5*q]] = 1;
        for (size_t k = 0; k < job->count; k++) {
            size_t c = sh->order[job->first+k];
            if (!candidate[c] || run->charts[c].area3d > ASM_LAYER_EVICT_AREA) continue;
            if (ala_evictable(arena, run, sh->join, member, sh->order+job->first, job->count, c, sh->touch)) { sh->detach[c] = 1; job->evicted++; }
        }
        job->ok = !job->failed_solve;
    } else
    job->ok = !job->failed_solve && !job->failing_seams && !job->unseated && !job->split_pairs;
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
    job->seconds = ves_clock_sec()-started; Arena_dispose(&arena);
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
                                const uint8_t *role, size_t seed, int32_t *local, size_t *queue, size_t *rels_cut, double *capacity)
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
    for (size_t q = 0; q < tail; q++) local[queue[q]] = -1;
    return made;
}

/* (2026-10-29, the user: tear only where it is needed, and place it by a principled strategy) The overlap cannot-links
 * still joined through allowed[] -- the contested charts' surviving joins -- are separated by MINIMUM cuts over those
 * joins (ala_mincut_component), each join priced by ala_mincut_weight, whatever order the grouping met them in.
 * pe10 cut each pair alone, and the cheapest cut for one pair is often a chart hanging on one or two joins: PHerc0306B
 * 32^3 line81 lay in a round-0 group fusing several wraps (overlap partners 500-1,300 vox away in z, hundreds of vox
 * nearer the axis), and its box rows were cut off one by one.  pe11 (ASM_LAYER_MINCUT_JOINT) first cuts them TOGETHER:
 * the overlap pairs of a group, as a graph on their charts, are 2-coloured -- the two layers that land on each other --
 * and one cut separates every chart of one colour from every chart of the other, so a cheap bridge between the layers
 * wins over isolating each hanging chart.  A pair the colouring cannot split (an odd cycle: three or more layers) and a
 * pair still joined after the joint cuts take the pairwise cut.  allowed[] loses the cut joins; a pair already apart
 * costs nothing.  joint = 0 cuts pair by pair only (pe10).  Counts: pairs separated (joined at entry, apart at exit),
 * joins cut, their summed price (score units). */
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
                                                                     rels_cut, capacity);
            for (size_t q = 0; q < ns; q++) role[term_s[q]] = 0;
            for (size_t q = 0; q < nt; q++) role[term_t[q]] = 0;
        }
    }
    /* each pair still joined: its own cut */
    for (size_t k = 0; k < n_extra; k++) {
        if (!live[k]) continue;
        size_t s = (size_t)(extra[k] >> 32), t = (size_t)(extra[k] & 0xffffffff);
        role[s] = 1; role[t] = 2;
        ala_mincut_component(arena, run, touch, in_play, allowed, role, s, local, queue, rels_cut, capacity);
        role[s] = role[t] = 0;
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

typedef struct AlaReport {
    size_t charts, leaves, uncertified_leaves, leaf_failed, groups, singles, rounds, solves, failed_solves, dropped_rels, detached, split_links;
    size_t joins_required, torn, metric_charts, deferred_pairs, self_pairs, polished, polish_reverted, evicted;
    size_t solo_solved, solo_kept, solo_metric;   /* lone charts outside the metric certificate, solved alone */
    size_t fix_rounds, fix_cut, fix_solved, fix_reverted, fix_left_metric, fix_left_pairs, fix_released_rows;   /* the qualification pass */
    double fix_cut_area, fix_left_overlap, fix_seconds;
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

/* (2026-10-29, the user: "we are tearing perfectly good pieces for no good reason" -- the qualification cut a whole
 * chart, median 2.5% overlapped, for any overlap) the faces of chart c that overlap chart o in their shared layout are
 * removed instead of the chart: a uniform grid over o's faces, the separating-axis test; a face holding a witness vertex
 * of a JOINED relation of c is kept, so no joined seam loses its evidence (an overlap confined to those faces is the
 * seam's own double coverage and stays).  The largest connected part of what remains is kept; when that holds under
 * ASM_LAYER_FIX_TRIM_KEEP of c's area the trim is refused (1) and the caller cuts the whole chart as before; when a
 * face protected for a joined seam would leave with a smaller part it is refused for the seam (2, pe13).  0: c
 * trimmed (or nothing to trim), its faces, boundary flags and area updated.  With shed_arena, *shed receives the
 * removed faces (allocated there) for their contact child; nothing is shed when nothing was removed.  (pe15)
 * *protected_left (nullable) counts c's protected faces that still overlap o -- an overlap only o can lose. */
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
    if (best < 0 || part[best] < ASM_LAYER_FIX_TRIM_KEEP*total) { Arena_restore(arena, mark); return 1; }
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

/* The trims' shed faces become contact children (asm_contact_split.h): one child per trimmed chart holding every face
 * its trims took, at the layout the glue gave them, with no relation -- its own piece.  No source face leaves the
 * assembly; the parent keeps the rest (a contact child leaves its parent a leaf: the audit's face ownership).  The
 * children are appended after every chart of the run, in chart order.  (pe12) A child of a certified leaf (leaf_uv,
 * certified: nullable) takes that leaf's layout -- in the band by its certificate -- not the glue's, which can be out of
 * it; the child is alone either way.  0, or -1 when a child cannot be built. */
static int ala_shed_children(Arena_T arena, AsmRun *run, AlaShed *shed, size_t n, double *const *leaf_uv, const uint8_t *certified,
                             size_t *children, size_t *faces, double *area)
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
        AsmRun_push_chart(run, &child);
        (*children)++; *faces += nf; *area += child.area3d;
    }
    return 0;
}

/* The qualification pass's cut rules: a gross metric failure, a gross overlap (ASM_LAYER_FIX_*). */
static int ala_fix_gross_metric(double within10, double within25)
{ return within25 < ASM_LAYER_FIX_W25 || within10 < ASM_LAYER_FIX_W10; }
static int ala_fix_gross_overlap(double area, double area_a, double area_b)
{ return area > ASM_LAYER_FIX_OVERLAP_VOX && area >= ASM_LAYER_FIX_OVERLAP_FRACTION*fmin(area_a, area_b); }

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

/* (2026-10-31, pe23; experiment-only VESUVIUS_LAYER_FINAL_FUSED_CUT=1, ASM_LAYER_FINAL_FUSED_CUT off -- the user: "we'll fix
 * the final fused-wall cut (for these two only!)") The rounds judge only the groups in play.  PHerc0211 32^3's pe20z first
 * pass found 6,172 / 1 / 0 / 0 / 0 fused walls at the tops of its rounds, yet its winding audit found one: charts 506414 and
 * 506869, joined without a turn through chart 57735 (a class-2 join and a class-5 rejoin) in a group glued in that round and
 * never in play again.  So after the qualification, with the joins the pieces keep, every leaf is in play once more and each
 * piece is judged over its joins (ala_cut_fused_walls) and, with pass[] (pe23b), as the winding audit will judge it
 * (ala_cut_fused_walls_audit); rounds repeat while they cut (a cut changes a piece's spanning tree).  Each part keeps its
 * solved layout; a chart left alone goes to the lone pass.  in_play is scratch; first-round counts: pieces judged, fused
 * walls over the joins and in the audit's view; then pairs separated, joins cut, their price, rounds. */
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
    AlaInputs inputs; memset(&inputs, 0, sizeof inputs);
    ves_mkdir(dir);
    if (ala_check_ledgers(input, &inputs)) goto done;   /* before any work: the inventory's ledgers, then its source meshes */
    {   /* contact children rejoining their parents (pe22 default), decided before the grouping reads ala_class */
        ala_child_rejoin = ala_switch(getenv("VESUVIUS_LAYER_CHILD_REJOIN"), ASM_LAYER_CHILD_REJOIN);
        fprintf(stderr, "[layer assembly] contact children %s their parents (class 5; VESUVIUS_LAYER_CHILD_REJOIN)\n",
                ala_child_rejoin ? "may rejoin" : "never rejoin");
    }
    if (AsmStore_read_run(input, &run) || !run.continuity_ready) { fprintf(stderr, "[layer assembly] cannot read inventory %s\n", input); goto done; }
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
    for (int pass = 0; ; pass++) {
        Arena_Mark group_mark = Arena_save(scratch);
        ala_group(scratch, &run, leaf, NULL, NULL, 0, join, mirror, root_of, &gs, decision, wp, eject, eject_mode);
        ej_passes++; ej_charts += gs.ejected_new; ej_unions += gs.eject_unions; ej_refused += gs.eject_refused; ej_area += gs.ejected_area;
        if (!eject_on || !gs.ejected_new || pass+1 >= ASM_LAYER_EJECT_PASSES) break;
        Arena_restore(scratch, group_mark);
    }
    if (eject_on) fprintf(stderr, "[layer assembly] ejection (VESUVIUS_LAYER_EJECT=1): %zu grouping pass(es), %zu charts ejected (%.0f vox^2) by %zu "
                          "unions, %zu unions refused on layer loss\n", ej_passes, ej_charts, ej_area, ej_unions, ej_refused);
    else if (eject_mode == 2) fprintf(stderr, "[layer assembly] ejection (VESUVIUS_LAYER_EJECT=2, relax): only a fused or duplicated pair refuses a "
                                      "stacked union (%zu refused); cycles, unreached and untested pairs pass\n", ej_refused);
    else if (eject_mode == 3) fprintf(stderr, "[layer assembly] ejection (VESUVIUS_LAYER_EJECT=3): no certificate veto at the grouping; fused walls "
                                      "are left to the rounds' minimum cut\n");
    else fprintf(stderr, "[layer assembly] ejection (VESUVIUS_LAYER_EJECT): off, the certificate refuses a stacked union whole\n");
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
    for (int round = 0; round < ASM_LAYER_ROUNDS; round++) {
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
            ala_cut_fused_walls(scratch, &run, &touch, in_play, join, wp, &judged, &walls, &sep, &cut_f, &price_f);
            rep.fused_cut_walls += walls; rep.fused_cut_pairs += sep; rep.fused_cut_rels += cut_f; rep.fused_cut_price += price_f;
            rep.dropped_rels += cut_f;
            fprintf(stderr, "[layer assembly] round %d: fused-wall cut: %zu groups judged, %zu fused walls, %zu separated by %zu joins cut "
                    "(price %.1f)\n", round, judged, walls, sep, cut_f, price_f);
        }
        size_t n = ala_components(scratch, &run, join, in_play, order, starts, counts), live = 0;
        for (size_t g = 0; g < n; g++) {
            if (counts[g] == 1) { in_play[order[starts[g]]] = 0; if (!round) rep.singles++; continue; }
            AlaJob *j = jobs+live++; memset(j, 0, sizeof *j); j->first = starts[g]; j->count = counts[g];
        }
        if (!round) rep.groups = n;
        if (!live) break;
        rep.rounds++;
        qsort(jobs, live, sizeof *jobs, ala_job_order);   /* largest first */
        AlaShared sh = {&run, order, join, drop_rel, detach, &touch};
        memset(drop_rel, 0, nr ? nr : 1); memset(detach, 0, nc ? nc : 1);
        int total = (int)live, i = 0;
        AsmProgress gp;
        AsmProgress_begin(&gp, "layer assembly: group solves (largest first)", (size_t)total);
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
        for (i = 0; i < total; i++) { ala_job(&sh, jobs+i); AsmProgress_step(&gp, 1); }
        AsmProgress_end(&gp);
        size_t ok = 0, failed = 0, split_now = 0;
        Arena_Mark ix_mark = Arena_save(scratch);
        AlaPairIndex rel_ix, lay_ix; ala_pair_index_init(scratch, &rel_ix, nr); ala_pair_index_init(scratch, &lay_ix, run.n_layers);
        for (size_t i2 = 0; i2 < nr; i2++) ala_pair_index_put(&rel_ix, run.rels[i2].a, run.rels[i2].b, i2);
        for (size_t i2 = 0; i2 < run.n_layers; i2++) ala_pair_index_put(&lay_ix, run.layers[i2].a, run.layers[i2].b, i2);
        for (size_t k = 0; k < live; k++) {
            AlaJob *j = jobs+k;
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
                if (j->contact_split[q]) {   /* a new cannot-link for the regrouping */
                    if (n_extra == cap_extra) {
                        size_t cap = cap_extra ? 2*cap_extra : 64; int64_t *grown = realloc(extra, cap*sizeof *grown);
                        if (!grown) goto done; extra = grown; cap_extra = cap;
                    }
                    extra[n_extra++] = key; split_now++;
                } else if (j->ok) {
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
                if (j->ok) { metric_bad[c] = needs_polish[c] = 1; fix_w10[c] = row[3]; fix_w25[c] = row[4]; }
            }
            gio &= fprintf(groups_csv, "%d,%zu,%zu,%.17g,%zu,%zu,%d,%d,%d,%zu,%zu,%zu,%zu,%zu,%.9g,%zu,%.9g,%zu,%.9g,%d,%d,%.17g,%.17g,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%d,%d,%d,%d,%.6g,%d\n",
                round, k, j->count, j->area, j->rows, j->seams, j->ok, j->solved, j->failed_solve, j->failing_seams, j->unseated, j->bad_charts,
                j->contact_pairs, j->split_pairs, j->split_area, j->deferred_pairs, j->deferred_area, j->self_pairs, j->self_area,
                j->slim.iterations, j->slim.converged, j->slim.energy_before, j->slim.energy_after, j->slim.unknowns, j->slim.nonzeros,
                j->slim.seconds, j->seconds, j->slim.setup_s, j->slim.assemble_s, j->slim.first_factor_s, j->slim.factor_s, j->slim.solve_s,
                j->slim.search_s, j->slim.iterations ? j->slim.alpha_sum/j->slim.iterations : 0,
                j->slim.extended, j->slim.cap_stopped, j->slim.converged_unqualified, j->slim.certificate_blocks, j->slim.max_move_last, j->slim.settled) >= 0;
            if (j->ok && (j->n_contact || j->n_bad)) {
                /* the follow-up's eviction, straight from this measurement: a small chart still on top of a
                 * neighbour, or with under 99% of its area in the 25% band, leaves the glued group where the
                 * group stays one piece without it.  Removing a chart leaves the rest's layout valid: no re-solve. */
                for (size_t q = 0; q < j->count; q++) member[order[j->first+q]] = 1;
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
                    if (evict[c] || run.charts[c].area3d > ASM_LAYER_EVICT_AREA) continue;
                    if (ala_evictable(scratch, &run, join, member, order+j->first, j->count, c, &touch)) { evict[c] = 1; member[c] = 0; }
                }
                for (size_t q = 0; q < j->count; q++) member[order[j->first+q]] = 0;
            }
            free(j->contact); free(j->contact_area); free(j->contact_split); free(j->contact_count); free(j->bad);
            j->contact = NULL; j->contact_area = NULL; j->contact_split = NULL; j->contact_count = NULL; j->bad = NULL;
            rep.solves += j->solved; rep.failed_solves += j->failed_solve; rep.unmeasured_pairs += j->unmeasured;
            if (j->seconds > rep.largest_group_seconds) rep.largest_group_seconds = j->seconds;
            if (j->ok) {
                ok++; rep.deferred_pairs += j->deferred_pairs; rep.deferred_area += j->deferred_area;
                rep.self_pairs += j->self_pairs; rep.self_area += j->self_area;
                for (size_t q = 0; q < j->count; q++) in_play[order[j->first+q]] = 0;
            } else {
                failed++;
                /* a numerical failure leaves no layout to regroup from: its charts stand alone */
                if (j->failed_solve) for (size_t q = 0; q < j->count; q++) detach[order[j->first+q]] = 1;
            }
        }
        Arena_restore(scratch, ix_mark);
        rep.split_links += split_now;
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
        fprintf(stderr, "[layer assembly] round %d: %zu groups solved jointly, %zu glued, %zu regrouped (%zu new cannot-links, %zu relations dropped, "
                "%zu charts detached, %zu small charts evicted so far) %.1f s\n",
                round, live, ok, failed, split_now, rep.dropped_rels, rep.detached, rep.evicted, ves_clock_sec()-solving);
        if (rep.unmeasured_pairs)
            fprintf(stderr, "[layer assembly] round %d: %zu triangle pairs so far whose material test could not finish (their groups' contacts a "
                    "lower bound, never a failed solve)\n", round, rep.unmeasured_pairs);
        if (!failed) break;
        if (round+1 == ASM_LAYER_ROUNDS) {   /* out of rounds: what is still contested stands alone */
            for (size_t c = 0; c < nc; c++) if (in_play[c]) {
                for (size_t tj = touch.first[c]; tj < touch.first[c+1]; tj++) { size_t i2 = touch.list[tj]; if (join[i2] && (run.rels[i2].a == (int32_t)c || run.rels[i2].b == (int32_t)c)) { join[i2] = 0; rep.dropped_rels++; } }
                memcpy(run.charts[c].placed_uv, leaf_uv[c], 2*run.charts[c].nv*sizeof(double)); in_play[c] = 0; rep.detached++;
            }
            break;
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
            ala_group(scratch, &run, in_play, allowed, extra, n_extra, join, mirror, root_of, &rg, NULL, wp, eject, eject_mode);
            ej_charts += rg.ejected_new; ej_unions += rg.eject_unions; ej_refused += rg.eject_refused; ej_area += rg.ejected_area;
            if (!eject_on || !rg.ejected_new || pass+1 >= ASM_LAYER_EJECT_PASSES) break;
            Arena_restore(scratch, group_mark);
        }
    }
    rep.solve_seconds = ves_clock_sec()-solving;
    /* the follow-up pass (the user, 2026-10-20: "fix the distortion afterwards ... if there are things like
     * overlaps that SLIM will also evict in a follow-up pass, we can also just plan on having that follow-up
     * pass"): every glued group holding a chart outside the metric certificate or in contact is solved again
     * from its own layout to convergence; a small chart still on top of a neighbour or still out of band
     * leaves the group where the group stays whole without it, and that group is solved again */
    double polishing = ves_clock_sec();
    uint8_t *changed = ARENA_CALLOC(arena, nc ? nc : 1, 1);   /* charts whose group lost an evicted chart */
    for (int round = 0; round < ASM_LAYER_POLISH_ROUNDS; round++) {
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
        AsmProgress_begin(&gp, "layer assembly: group solves (largest first)", (size_t)total);
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
        for (i = 0; i < total; i++) { ala_job(&sh, jobs+i); AsmProgress_step(&gp, 1); }
        AsmProgress_end(&gp);
        size_t evicted_now = 0;
        for (size_t k = 0; k < live; k++) {
            AlaJob *j = jobs+k;
            for (size_t q = 0; q < j->count; q++) { size_t c = order[j->first+q]; needs_polish[c] = 0; metric_bad[c] = 0; }
            for (size_t q = 0; q < j->n_contact; q++) {
                size_t a = (size_t)(j->contact[q] >> 32), b = (size_t)(j->contact[q] & 0xffffffff);
                needs_polish[a] = needs_polish[b] = 1;
                gio &= fprintf(contacts_csv, "%d,%zu,%zu,%zu,%zu,%.9g,%d,%d,%d,%.17g,%.17g,-1,0,0,0,0\n", 100+round, k, a, b, j->contact_count[q],
                    j->contact_area[q], 0, run.charts[a].cube, run.charts[b].cube, run.charts[a].area3d, run.charts[b].area3d) >= 0;
            }
            for (size_t q = 0; q < j->n_bad; q++) {
                const double *row = j->bad+5*q; size_t c = (size_t)row[0]; metric_bad[c] = needs_polish[c] = 1;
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
            free(j->contact); free(j->contact_area); free(j->contact_split); free(j->contact_count); free(j->bad);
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
        fprintf(stderr, "[layer assembly] follow-up pass %d: %zu glued groups solved to convergence, %zu small charts evicted (%zu reverted to the glued layout) %.1f s\n",
                round, live, evicted_now, rep.polish_reverted, ves_clock_sec()-polishing);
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
        size_t *comp_of = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *comp_of);
        const char *fix_env = getenv("VESUVIUS_LAYER_FIX_SOLVE");   /* experiment-only: "1" = the weighted re-solves */
        int fix_solve = ASM_LAYER_FIX_SOLVE || (fix_env && fix_env[0] == '1');
        for (int round = 0; round < ASM_LAYER_FIX_ROUNDS; round++) {
            for (size_t c = 0; c < nc; c++) in_play[c] = leaf[c];
            size_t n = ala_components(scratch, &run, join, in_play, order, starts, counts), chosen = 0, failing = 0;
            for (size_t c = 0; c < nc; c++) comp_of[c] = SIZE_MAX;
            for (size_t g = 0; g < n; g++) for (size_t q = 0; q < counts[g]; q++) comp_of[order[starts[g]+q]] = g;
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
                if (trim_on && a != b && ov_area[k] < ASM_LAYER_FIX_TRIM_MAX_FRACTION*fmin(run.charts[a].area3d, run.charts[b].area3d)) {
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
                        else kept_pairs++;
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
            /* (2026-10-29, pe14; the user: "once we have sufficient evidence to remove an overlap, we should do so") an overlap
             * a seam kept from its chart's trim -- refused for a protected face, or rolled back by the check -- is removed from
             * the PARTNER instead when the partner can lose its own overlapping faces seam-safely: they go to the partner's
             * contact child, and the partner's joined seams are checked the same way.  Only an overlap neither side can lose
             * without breaking a seam stays (no hole, no torn seam). */
            size_t partner_trimmed = 0, partner_reverted = 0, n_partners = 0;
            if (seam_keep && trim_on) {
                uint8_t *trimmed2 = ARENA_CALLOC(scratch, nc ? nc : 1, 1); size_t first2 = n_sheds;
                for (size_t k = 0; k < n_ov; k++) {
                    if (!pending[k]) continue;
                    size_t a = (size_t)(ov_key[k] >> 32), b = (size_t)(ov_key[k] & 0xffffffff), c = pick[k], o = c == a ? b : a;
                    if (o == c || o >= nc || cut[o] || cut[c] || trimmed[o]) { kept_pairs++; seam_kept++; pending[k] = 0; continue; }
                    if (verify_on && save_at[o] == UINT32_MAX && n_saves < cap_saves) {   /* the partner before its first trim */
                        const AsmChart *P = run.charts+o; AlaTrimSave *sv = saves+n_saves;
                        sv->chart = o; sv->nf = P->nf; sv->area3d = P->area3d;
                        sv->faces = ARENA_ALLOC(scratch, (3*P->nf ? 3*P->nf : 1)*sizeof *sv->faces);
                        memcpy(sv->faces, P->faces, 3*P->nf*sizeof *sv->faces);
                        sv->boundary = P->boundary ? ARENA_ALLOC(scratch, P->nv ? P->nv : 1) : NULL;
                        if (sv->boundary) memcpy(sv->boundary, P->boundary, P->nv);
                        save_at[o] = (uint32_t)n_saves++;
                    }
                    if (verify_on && save_at[o] == UINT32_MAX) { kept_pairs++; seam_kept++; pending[k] = 0; continue; }
                    size_t removed = 0; double removed_area = 0; AlaShed got = {0, 0, 0, NULL};
                    int trc = ala_trim_overlap(scratch, &run, &touch, join, o, c, &removed, &removed_area, shed_on ? arena : NULL, &got, NULL);
                    if (trc || !removed) { kept_pairs++; seam_kept++; pending[k] = 0; continue; }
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
                            if (revert2[o]) { partner_trimmed--; kept_pairs++; seam_kept++; }
                        }
                        for (size_t c = 0; c < nc; c++) if (revert2[c]) { trimmed2[c] = 0; n_partners--; }
                    }
                }
                n_trimmed += n_partners;
            }
            if (trim_on)
                fprintf(stderr, "[layer assembly] qualification round %d: %zu charts trimmed instead of cut (%zu faces, %.0f vox^2 %s); "
                        "%zu trims rolled back for a joined seam; %zu overlaps removed from the partner instead (%zu partner trims rolled "
                        "back); %zu overlaps left at joined-seam witnesses (%zu of them kept for a seam: neither side could lose them); "
                        "%zu trims refused (cut whole)\n", round, n_trimmed, trim_faces, trim_area,
                        shed_on ? "kept for their contact children" : "removed", reverted, partner_trimmed, partner_reverted, kept_pairs,
                        seam_kept, trim_refused);
            for (size_t c = 0; c < nc; c++) {
                if (!metric_bad[c] || cut[c] || comp_of[c] == SIZE_MAX || counts[comp_of[c]] < 2) continue;
                if (!ala_fix_gross_metric(fix_w10[c], fix_w25[c])) continue;   /* a few faces past the band: the follow-up's */
                touched[c] = 1; failing++;
                if (round >= ASM_LAYER_FIX_METRIC_ROUND || !fix_solve) { cut[c] = 2; chosen++; }   /* the weighted solves first */
            }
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
            if (!fix_solve) {   /* the rest of each piece keeps its layout: nothing to solve or measure again */
                fprintf(stderr, "[layer assembly] qualification round %d: %zu gross failures, %zu charts cut out (%.0f vox^2), no re-solve\n",
                        round, failing, chosen, rep.fix_cut_area);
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
            AsmProgress_begin(&gp, "layer assembly: fix-round group solves", (size_t)total);
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
            for (i = 0; i < total; i++) { ala_job(&sh, jobs+i); AsmProgress_step(&gp, 1); }
            AsmProgress_end(&gp);
            for (size_t k = 0; k < live; k++) {
                AlaJob *j = jobs+k;
                rep.fix_solved++; rep.fix_reverted += (size_t)j->reverted; rep.fix_released_rows += j->released_rows;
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
                free(j->contact); free(j->contact_area); free(j->contact_split); free(j->contact_count); free(j->bad);
                j->contact = NULL; j->contact_area = NULL; j->contact_split = NULL; j->contact_count = NULL; j->bad = NULL;
            }
            fprintf(stderr, "[layer assembly] qualification round %d: %zu failing charts and pairs, %zu charts cut out (%.0f vox^2 so far), "
                    "%zu pieces solved again (%zu witness rows released so far), %.1f s\n", round, failing, chosen, rep.fix_cut_area, live,
                    rep.fix_released_rows, ves_clock_sec()-fixing);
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
    fprintf(stderr, "[layer assembly] qualification: %zu rounds, %zu charts cut out (%.0f vox^2), %zu piece solves (%zu reverted to the glued layout); "
            "left inside glued pieces for the follow-up: %zu charts with a face outside the 25%% band, %zu overlapping pairs (%.0f vox^2); %.1f s\n",
            rep.fix_rounds, rep.fix_cut, rep.fix_cut_area, rep.fix_solved, rep.fix_reverted, rep.fix_left_metric, rep.fix_left_pairs,
            rep.fix_left_overlap, rep.fix_seconds);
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
    }
    {
        for (size_t c = 0; c < nc; c++) in_play[c] = leaf[c];
        size_t n = ala_components(scratch, &run, join, in_play, order, starts, counts), live = 0;
        for (size_t g = 0; g < n; g++) {
            size_t c = order[starts[g]]; if (counts[g] != 1 || certified_leaf[c]) continue;
            AlaJob *j = jobs+live++; memset(j, 0, sizeof *j); j->first = starts[g]; j->count = 1; j->solo = 1; j->area = run.charts[c].area3d;
        }
        qsort(jobs, live, sizeof *jobs, ala_job_area_order);   /* the longest solves start first */
        AlaShared sh = {&run, order, join, drop_rel, detach, &touch};
        memset(drop_rel, 0, nr ? nr : 1); memset(detach, 0, nc ? nc : 1);
        int total = (int)live, i = 0;
        AsmProgress gp;
        AsmProgress_begin(&gp, "layer assembly: group solves (largest first)", (size_t)total);
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
        for (i = 0; i < total; i++) { ala_job(&sh, jobs+i); AsmProgress_step(&gp, 1); }
        AsmProgress_end(&gp);
        for (size_t k = 0; k < live; k++) {
            AlaJob *j = jobs+k; size_t c = order[j->first];
            if (j->ok) {
                rep.solo_solved++; rep.self_pairs += j->self_pairs; rep.self_area += j->self_area; rep.solo_self_area += j->self_area;
                metric_bad[c] = (uint8_t)(j->n_bad > 0);
            } else {
                memcpy(run.charts[c].placed_uv, leaf_uv[c], 2*run.charts[c].nv*sizeof(double)); rep.solo_kept++; metric_bad[c] = 1;
            }
            rep.solo_metric += metric_bad[c];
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
            free(j->contact); free(j->contact_area); free(j->contact_split); free(j->contact_count); free(j->bad);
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
    if (n_sheds) {
        if (ala_shed_children(arena, &run, sheds, n_sheds, leaf_uv, certified_leaf, &rep.shed_children, &rep.shed_faces, &rep.shed_area)) {
            fprintf(stderr, "[layer assembly] a trimmed chart's contact child could not be built\n"); goto done;
        }
        fprintf(stderr, "[layer assembly] %zu trimmed charts shed %zu faces (%.0f vox^2) into contact children, each its own piece; "
                "charts %zu -> %zu\n", rep.shed_children, rep.shed_faces, rep.shed_area, nc, run.n_charts);
        nc = run.n_charts;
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
    /* the contact split plan (asm_contact_split.h): the charts of refused joins that cross a contact, for the next
     * inventory to split */
    if (ASM_CONTACT_SPLIT) {
        size_t *croot = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *croot);
        for (size_t c = 0; c < nc; c++) croot[c] = apr_root(piece, c);
        if (AsmContactSplit_plan(scratch, &run, decision, croot, dir) < 0) goto done;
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
        for (size_t c = 0; c < nc; c++) first[c] = SIZE_MAX;
        for (size_t c = 0; c < nc; c++) {
            frame[c] = c; if (!AsmChart_registered(run.charts+c)) continue;
            size_t r = apr_root(piece, c); if (first[r] == SIZE_MAX) first[r] = c; frame[c] = first[r];
        }
        double **own = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *own);
        for (size_t c = 0; c < nc; c++) own[c] = run.charts[c].placed_uv;
        size_t faces = 0; for (size_t c = 0; c < nc; c++) faces += run.charts[c].nf;
        double pack_seconds = fmax(60, ASM_REPAIR_HIERARCHY_PACK_SEC_PER_MFACE*(double)faces/1e6);
        Arena_T pack = Arena_new(); AsmField *packed = AsmField_new_pack(pack, &run); AnpStats ps; memset(&ps, 0, sizeof ps); ps.first_bad_chart = -1;
        int packed_ok = packed && apf_pack_mode_until(&run, packed, dir, !fibre_report.requested, ves_clock_sec()+pack_seconds, frame, &ps);
        for (size_t c = 0; c < nc; c++) {
            AsmChart *ch = run.charts+c; if (!ch->placed_uv || ch->placed_uv == own[c]) continue;
            if (own[c]) memcpy(own[c], ch->placed_uv, 2*ch->nv*sizeof *own[c]); else packed_ok = 0;
            ch->placed_uv = own[c];
        }
        Arena_dispose(&pack);
        if (!packed_ok) { fprintf(stderr, "[layer assembly] the pack refused the layout (%s, chart %d)\n", ps.reason ? ps.reason : "?", ps.first_bad_chart); goto done; }
    }
    /* Measure the exact packed coordinates before the diagnostic checkpoint.
     * This pass cannot rotate or otherwise change any source UV. */
    if(afa_final(&run,piece,dir,workers,raw,fibre,axis_path,&fibre_report))goto done;
    run.repair_resume = NULL; run.repair_resume_size = 0;
    snprintf(path, sizeof path, "%s/proposal.asr", dir); if (AsmStore_write_run(path, &run)) goto done;
    AsmAuditStats audit; memset(&audit, 0, sizeof audit);
    if (AsmAudit_checkpoint(&run, dir, &audit)) goto done;
    rep.finalize_seconds = ves_clock_sec()-finalizing; rep.wall_seconds = ves_clock_sec()-started;
    snprintf(path, sizeof path, "%s/layer_assembly.json", dir); FILE *js = fopen(path, "wb"); if (!js) goto done;
    char input_json[2048]; size_t wrote_at = 0;   /* a Windows path is not a valid JSON string as it stands */
    for (const char *q = input; *q && wrote_at+3 < sizeof input_json; q++) { if (*q == '\\' || *q == '"') input_json[wrote_at++] = '\\'; input_json[wrote_at++] = *q; }
    input_json[wrote_at] = 0;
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
    okay &= fputs("  \"largest_pieces\":[", js) >= 0;
    for (size_t k = 0; k < n_pieces && k < 40; k++) okay &= fprintf(js, "%s%.1f", k ? "," : "", pieces[k].area) >= 0;
    okay &= fprintf(js, "],\n  \"after_glue\":{\"metric_charts\":%zu,\"overlap_pairs\":%zu,\"overlap_area\":%.6g,\"self_overlap_pairs\":%zu,\"self_overlap_area\":%.6g},\n"
        "  \"uncertified_leaves\":%zu,\n  \"follow_up\":{\"groups_polished\":%zu,\"reverted_to_glue\":%zu,\"charts_evicted\":%zu,\"metric_charts_left\":%zu},\n"
        "  \"lone_charts\":{\"solved_alone\":%zu,\"kept_leaf\":%zu,\"outside_metric_band\":%zu,\"self_overlap_area\":%.6g},\n"
        "  \"overlap_min_cuts\":{\"pairs_separated\":%zu,\"joins_cut\":%zu,\"price\":%.6g},\n"
        "  \"winding_cuts\":{\"groups\":%zu,\"joins_cut\":%zu,\"price\":%.6g},\n  \"unmeasured_contact_pairs\":%zu,\n"
        "  \"child_rejoin\":{\"on\":%d,\"guard_fused_walls\":%zu,\"guard_rejoin_dependent\":%zu,\"guard_rejoins_cut\":%zu},\n"
        "  \"fused_wall_cut\":{\"fused_walls\":%zu,\"pairs_separated\":%zu,\"joins_cut\":%zu,\"price\":%.6g},\n"
        "  \"final_fused_cut\":{\"on\":%d,\"pieces_judged\":%zu,\"fused_walls\":%zu,\"audit_view_fused_walls\":%zu,\"pairs_separated\":%zu,\"joins_cut\":%zu,\"price\":%.6g,\"passes\":%d},\n"
        "  \"trim_children\":{\"children\":%zu,\"faces\":%zu,\"area\":%.6g},\n"
        "  \"qualification\":{\"rounds\":%zu,\"charts_cut_out\":%zu,\"area_cut_out\":%.6g,\"piece_solves\":%zu,\"reverted\":%zu,\"left_metric_charts\":%zu,\"left_overlap_pairs\":%zu,\"left_overlap_area\":%.6g},\n"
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
        audit.continuity_components, audit.largest_connected_area, audit.source_area > 0 ? audit.represented_area/audit.source_area : 0,
        audit.strict_bad_faces, audit.bad_metric_charts, audit.overlapping_pairs, audit.overlap_area, audit.unresolved_present_repair_seams,
        audit.geometry_qualified ? "true" : "false", rep.prepare_seconds, rep.group_seconds, rep.solve_seconds, rep.polish_seconds,
        rep.fix_seconds, rep.solo_seconds, rep.largest_group_seconds, rep.finalize_seconds, rep.wall_seconds, ASM_LAYER_STACK_HITS, (double)ASM_LAYER_STACK_VOX,
        (double)ASM_LAYER_OVERLAP_VOX, (double)ASM_LAYER_OVERLAP_FRACTION, (double)ASM_LAYER_SEAM_WEIGHT, ASM_LAYER_SLIM_ITERS,
        (double)ASM_LAYER_SLIM_TOLERANCE, (double)ASM_LAYER_PROXIMAL, ASM_LAYER_POSE_SWEEPS, ASM_LAYER_ROUNDS, ASM_LAYER_POLISH_ROUNDS,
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
    free(extra); free(ov_key); free(ov_area); free(sheds);
    if (scratch) Arena_dispose(&scratch); if (arena) Arena_dispose(&arena); return rc;
}

int AsmRepair_layer_assembly_case(const char *input, const char *dir, int workers)
{ return ala_assembly_case(input, dir, workers, 0,NULL,NULL,NULL); }

int AsmRepair_layer_assembly_proposal_case(const char *input, const char *dir, int workers)
{ return ala_assembly_case(input, dir, workers, 1,NULL,NULL,NULL); }

int AsmRepair_layer_assembly_evidence_case(const char *input,const char *dir,int workers,int proposal_only,
                                           const char *raw,const char *fibre,const char *axis)
{ return ala_assembly_case(input,dir,workers,proposal_only,raw,fibre,axis); }

/* ---- the stacked refusals under the stacked-layer certificate (diagnostics) ---- */

/* 2026-10-20 (the user: "start on it" -- are the layer assembly's stacked refusals folds of one wrap or two wraps
 * meeting?).  For every relation between two different final pieces of `run_dir` that the first grouping refused as
 * stacked, the union of the two pieces over their joined seams plus that relation is judged by the bottom-up's
 * stacked-layer certificate (AsmWinding_union): <out>_relations.csv one row per relation (verdict counts), and
 * <out>_pairs.txt the judged layer pairs ("R,relation,a,b,piece_a,piece_b" headers, then the certificate's own rows
 * pair,a,b,side_b,d_median,wall,turn,cancelled,via).  The run's preparation is replayed so relation indices match its
 * layer_relations.csv; a row whose charts disagree with the replayed relation is skipped and counted. */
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
    ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, NULL, NULL, NULL, 0);
    /* 0-1 and 1-2 join; 2-3 would stack 3 over 0: refused; 0-2 contradicts parity: refused */
    if (!join[0] || !join[1] || join[2] || join[3] || gs.refused_stack != 1 || gs.refused_parity != 1) fails++;
    if (root[0] != root[1] || root[1] != root[2] || root[3] == root[0]) fails++;
    {   /* (EJECT) an ejected chart joins nothing: chart 3's relation is no candidate, so nothing is refused as stacked */
        uint8_t ejected[4] = {0, 0, 0, 1}; uint8_t decision[4] = {9, 9, 9, 9};
        ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, decision, NULL, ejected, 1);
        if (!join[0] || !join[1] || join[2] || join[3] || gs.refused_stack != 0 || gs.refused_parity != 1 || decision[2] != 0 ||
            gs.candidates[1]+gs.candidates[0]+gs.candidates[2]+gs.candidates[3]+gs.candidates[4]+gs.candidates[5] != 3 ||
            root[3] != 3 || root[0] != root[2]) fails++;
        uint8_t none[4] = {0, 0, 0, 0};   /* no ejection and no certificate: the veto's own result */
        ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, NULL, NULL, none, 1);
        if (!join[0] || !join[1] || join[2] || join[3] || gs.refused_stack != 1 || gs.refused_parity != 1) fails++;
        ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, NULL, NULL, NULL, 3);   /* (EJECT 3) a stacked pair no longer vetoes */
        if (!join[0] || !join[1] || !join[2] || join[3] || gs.refused_stack != 0 || gs.refused_parity != 1 || root[3] != root[0]) fails++;
        ala_group(arena, &run, leaf, NULL, NULL, 0, join, mirror, root, &gs, NULL, NULL, none, 0);   /* the veto again, for the test below */
        if (!join[0] || !join[1] || join[2] || join[3] || gs.refused_stack != 1 || gs.refused_parity != 1) fails++;
    }
    /* an overlap cannot-link between 0 and 2, regrouping along the surviving joins only:
     * 1-2 (the weaker link here, by index) must give way and 2 leaves 0's group */
    {
        uint8_t allowed[4]; memcpy(allowed, join, sizeof allowed);
        int64_t extra[1] = {ala_pair_key(0, 2)};
        rel[1].rms = 1.0;   /* make 1-2 weaker than 0-1 */
        ala_group(arena, &run, leaf, allowed, extra, 1, join, mirror, root, &gs, NULL, NULL, NULL, 0);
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
            shed_ok = got.chart == 0 && got.nf == removed && !ala_shed_children(keep, &run, &got, 1, NULL, NULL, &kids, &kid_faces, &kid_area) &&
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
        if (fp) { (void)ala_json_string(fp, "C:\\vesuvius\\a\"b/proposal.asr"); fclose(fp); }
        fp = fopen(path, "rb");
        if (fp) { json = fread(text, 1, sizeof text - 1, fp) > 0; fclose(fp); }
        json = json && !strcmp(text, "\"C:\\\\vesuvius\\\\a\\\"b/proposal.asr\"");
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
                ASM_LAYER_FINAL_FUSED_CUT || ASM_LAYER_EJECT || !(ASM_LAYER_EJECT_FRACTION > 0) || ASM_LAYER_EJECT_PASSES < 1 ||
                ala_eject_mode(NULL, 0) != 0 || ala_eject_mode(NULL, 2) != 2 || ala_eject_mode("1", 0) != 1 || ala_eject_mode("2", 0) != 2 ||
                ala_eject_mode("3", 0) != 3 || ala_eject_mode("0", 2) != 0 || ala_eject_mode("4", 0) != 0 || ala_eject_mode("12", 0) != 0;
    fprintf(stderr, "  layer assembly switches (unset = default, 1 on, else off; pe20z's rejoin and fused-wall cut on by default, "
            "pe23's final fused-wall cut and the Big Sheet ejection off): %s\n", fails ? "FAIL" : "ok");
    return fails;
}

static int ala_selftest(void)
{ return ala_selftest_switches()+ala_selftest_final_fused_cut()+ala_selftest_stored_fused_cut()+ala_selftest_rejoin_guard()+ala_selftest_dump()+ala_selftest_winding_cut()+ala_selftest_inputs()+ala_selftest_overlap_trim()+ala_selftest_trim_seams()+ala_selftest_trim_runs()+ala_selftest_mincut()+ala_selftest_mincut_joint()+ala_selftest_pair_index()+ala_selftest_union_local()+ala_selftest_evictable_local()+ala_selftest_slim()+ala_selftest_solo()+ala_selftest_group()+ala_selftest_eject()+ala_selftest_factor()+ala_selftest_fix_rules()+ala_selftest_classes()+ala_selftest_source_metric()+ala_selftest_qualification()+ala_selftest_translated_jacobian()+ala_selftest_source_proposal()+ala_selftest_progressive_embedding(); }
