


















#include <assert.h>

typedef struct AlaRecut {
    size_t passes, taken, cut, glued, charts;       /* pairs of groups taken together / cut anew / glued; charts that changed side */
    double before, after, size_before, size_after;  /* the refused joins' price (score units); area-weighted size of the groups */
    double seconds;
} AlaRecut;

typedef struct AlaRecutState {
    const AsmRun *run; AlaTouch touch; AlaStack st;
    uint8_t *cand; int64_t *price;                   /* per relation: a candidate, and what refusing it costs */
    size_t *label, *head, *next, *size;              /* the groups: a member's id, and their member lists */
    uint8_t *flip, *touched; int32_t *local;         /* parity in its group; in a group that changed; scratch, -1 outside a step */
} AlaRecutState;

typedef struct AlaRecutPair { size_t a, b; int64_t price; } AlaRecutPair;
static int ala_recut_by_pair(const void *x, const void *y)
{
    const AlaRecutPair *p = x, *q = y;
    return p->a != q->a ? (p->a < q->a ? -1 : 1) : p->b != q->b ? (p->b < q->b ? -1 : 1) : 0;
}
static int ala_recut_by_price(const void *x, const void *y)
{
    const AlaRecutPair *p = x, *q = y;
    return p->price != q->price ? (p->price > q->price ? -1 : 1) : ala_recut_by_pair(x, y);
}

/* 0 when the join agrees with the two charts' parities in their groups, 1 when it asks for a flip between them */
static int ala_recut_odd(const AlaRecutState *s, const AsmRelation *r)
{ return s->flip[r->a] ^ s->flip[r->b] ^ ((r->flags & ASM_REL_PARITY) ? 1 : 0); }

/* The area-weighted size of groups given by a label a chart (a chart id), over the charts of mask[]. */
static double ala_group_size(Arena_T arena, const AsmRun *run, const uint8_t *mask, const size_t *label)
{
    Arena_Mark mark = Arena_save(arena); size_t nc = run->n_charts; double sum = 0, square = 0;
    double *area = ARENA_CALLOC(arena, nc ? nc : 1, sizeof *area);
    for (size_t c = 0; c < nc; c++) if (mask[c] && isfinite(run->charts[c].area3d) && run->charts[c].area3d > 0) area[label[c]] += run->charts[c].area3d;
    for (size_t c = 0; c < nc; c++) { sum += area[c]; square += area[c]*area[c]; }
    Arena_restore(arena, mark); return sum > 0 ? square/sum : 0;
}

/* One pair of groups taken together.  1 when it was divided anew (or glued), 0 when the old division stands. */
static int ala_recut_pair(Arena_T arena, AlaRecutState *s, size_t A, size_t B, AlaRecut *out)
{
    const AsmRun *run = s->run; const AlaTouch *t = &s->touch; Arena_Mark mark = Arena_save(arena);
    size_t na = s->size[A], n = na+s->size[B], at = 0, joins = 0; int changed = 0;
    size_t *chart = ARENA_ALLOC(arena, n*sizeof *chart);
    for (int side = 0; side < 2; side++)
        for (size_t c = s->head[side ? B : A]; c != SIZE_MAX; c = s->next[c]) { s->local[c] = (int32_t)at; chart[at++] = c; }
    assert(at == n && n <= INT32_MAX);
    int64_t vote[2] = {0, 0}, total = 1;             /* what the refused joins between the two say about b's flip against a */
    for (size_t k = 0; k < na; k++) for (size_t j = t->first[chart[k]]; j < t->first[chart[k]+1]; j++) {
        size_t i = t->list[j]; const AsmRelation *r = run->rels+i; if (!s->cand[i]) continue;
        size_t o = (size_t)(r->a == (int32_t)chart[k] ? r->b : r->a);
        if (s->local[o] >= 0 && (size_t)s->local[o] >= na) vote[ala_recut_odd(s, r)] += s->price[i];
        joins++;
    }
    int turn = vote[1] > vote[0]; int64_t now = vote[turn];
    if (now <= 0) goto out;
    out->taken++;
    Maxflow_T mf = Maxflow_new(arena, (int32_t)n, 2*joins+16);
    for (size_t k = 0; k < n; k++) for (size_t j = t->first[chart[k]]; j < t->first[chart[k]+1]; j++) {   /* each join once, from its a side */
        size_t i = t->list[j]; const AsmRelation *r = run->rels+i;
        if (!s->cand[i] || r->a != (int32_t)chart[k] || s->local[r->b] < 0) continue;
        int across = (k < na) != ((size_t)s->local[r->b] < na);
        if (ala_recut_odd(s, r) != (across ? turn : 0)) continue;
        Maxflow_add_edge(mf, (int32_t)k, s->local[r->b], s->price[i], s->price[i]); total += s->price[i];
    }
    uint8_t *tied = ARENA_CALLOC(arena, n, 1); size_t ties = 0;
    size_t from = na <= n-na ? 0 : na, to = na <= n-na ? na : n;   /* the layer pairs between the two, seen from the smaller */
    for (size_t k = from; k < to; k++) for (size_t j = s->st.first[chart[k]]; j < s->st.first[chart[k]+1]; j++) {
        int32_t o = s->local[s->st.other[j]];
        if (o >= 0 && (k < na) != ((size_t)o < na)) { tied[k] = tied[o] = 1; ties++; }
    }
    for (size_t k = 0; k < n; k++) if (tied[k]) Maxflow_add_terminal(mf, (int32_t)k, k < na ? total : 0, k < na ? 0 : total);
    if (Maxflow_solve(mf) >= now) goto out;
    changed = 1; if (ties) out->cut++; else out->glued++;
    uint8_t *side = ARENA_ALLOC(arena, n); size_t *queue = ARENA_ALLOC(arena, n*sizeof *queue);
    for (size_t k = 0; k < n; k++) {
        side[k] = (uint8_t)(Maxflow_in_source_side(mf, (int32_t)k) != 0);
        if (ties && side[k] != (k < na)) out->charts++;
        if (k >= na) s->flip[chart[k]] ^= (uint8_t)turn;
        s->label[chart[k]] = SIZE_MAX; s->touched[chart[k]] = 1;
    }
    s->head[A] = s->head[B] = SIZE_MAX; s->size[A] = s->size[B] = 0;
    for (size_t k0 = 0; k0 < n; k0++) {              /* each side's parts, named after their smallest chart */
        if (s->label[chart[k0]] != SIZE_MAX) continue;
        size_t head = 0, tail = 0, name = chart[k0]; queue[tail++] = k0; s->label[chart[k0]] = 0;
        while (head < tail) {
            size_t k = queue[head++], c = chart[k]; if (c < name) name = c;
            for (size_t j = t->first[c]; j < t->first[c+1]; j++) {
                size_t i = t->list[j]; const AsmRelation *r = run->rels+i; if (!s->cand[i]) continue;
                size_t o = (size_t)(r->a == (int32_t)c ? r->b : r->a);
                if (s->local[o] < 0 || s->label[o] != SIZE_MAX || side[s->local[o]] != side[k] || ala_recut_odd(s, r)) continue;
                s->label[o] = 0; queue[tail++] = (size_t)s->local[o];
            }
        }
        for (size_t q = tail; q-- > 0; ) { size_t c = chart[queue[q]]; s->label[c] = name; s->next[c] = s->head[name]; s->head[name] = c; }
        s->size[name] = tail;
    }
out:
    for (size_t k = 0; k < n; k++) s->local[chart[k]] = -1;
    Arena_restore(arena, mark); return changed;
}

/* The refused joins' price, and (pairs, when not NULL) the pairs of groups they lie between, the most expensive first.  A join
 * inside one group is refused when its parity disagrees. */
static double ala_recut_refused(const AlaRecutState *s, AlaRecutPair *pairs, size_t *n_pairs)
{
    double price = 0; size_t n = 0, m = 0;
    for (size_t i = 0; i < s->run->n_rels; i++) {
        const AsmRelation *r = s->run->rels+i; if (!s->cand[i]) continue;
        size_t a = s->label[r->a], b = s->label[r->b];
        if (a == b ? !ala_recut_odd(s, r) : 0) continue;
        price += (double)s->price[i]/ASM_LAYER_MINCUT_SCALE;
        if (pairs && a != b) pairs[n++] = (AlaRecutPair){a < b ? a : b, a < b ? b : a, s->price[i]};
    }
    if (pairs) {
        qsort(pairs, n, sizeof *pairs, ala_recut_by_pair);
        for (size_t k = 0; k < n; k++) {
            if (m && pairs[m-1].a == pairs[k].a && pairs[m-1].b == pairs[k].b) pairs[m-1].price += pairs[k].price;
            else pairs[m++] = pairs[k];
        }
        qsort(pairs, m, sizeof *pairs, ala_recut_by_price); *n_pairs = m;
    }
    return price;
}

/* The first grouping's groups (join, mirror, root_of, decision, gs: as ala_group left them) after at most `passes` passes over
 * the pairs of groups.  Only what lies in a group that changed is rewritten. */
static void ala_recut(Arena_T arena, const AsmRun *run, const uint8_t *mask, const uint8_t *allowed, int passes, uint8_t *join, uint8_t *mirror,
                      size_t *root_of, uint8_t *decision, AlaGroupStats *gs, AlaRecut *out)
{
    size_t nc = run->n_charts, nr = run->n_rels, any = 0; double began = ves_clock_sec(); memset(out, 0, sizeof *out);
    if (passes < 1 || !nc || !nr) return;
    Arena_Mark mark = Arena_save(arena); AlaRecutState s; memset(&s, 0, sizeof s); s.run = run;
    ala_touch_build(arena, run, &s.touch); ala_stack_build(arena, run, mask, NULL, 0, &s.st, 1);
    s.cand = ARENA_CALLOC(arena, nr, 1); s.price = ARENA_CALLOC(arena, nr, sizeof *s.price);
    s.label = ARENA_ALLOC(arena, nc*sizeof *s.label); s.head = ARENA_ALLOC(arena, nc*sizeof *s.head); s.next = ARENA_ALLOC(arena, nc*sizeof *s.next);
    s.size = ARENA_CALLOC(arena, nc, sizeof *s.size); s.flip = ARENA_CALLOC(arena, nc, 1); s.touched = ARENA_CALLOC(arena, nc, 1);
    s.local = ARENA_ALLOC(arena, nc*sizeof *s.local); int *cls = ARENA_ALLOC(arena, nr*sizeof *cls); size_t n_cand = 0;
    for (size_t i = 0; i < nr; i++) {
        cls[i] = allowed && !allowed[i] ? -1 : ala_class(run, run->rels+i, mask); if (cls[i] < 0) continue;
        s.cand[i] = 1; s.price[i] = ala_mincut_weight(run, run->rels+i, mask); n_cand++;
    }
    for (size_t c = 0; c < nc; c++) { s.head[c] = s.next[c] = SIZE_MAX; s.local[c] = -1; s.label[c] = c; }
    for (size_t c = nc; c-- > 0; ) if (mask[c]) {    /* each group's members in chart order */
        size_t g = root_of[c]; s.label[c] = g; s.flip[c] = mirror[c]; s.next[c] = s.head[g]; s.head[g] = c; s.size[g]++;
    }
    out->size_before = ala_group_size(arena, run, mask, s.label);
    AlaRecutPair *pairs = ARENA_ALLOC(arena, (n_cand ? n_cand : 1)*sizeof *pairs); size_t n_pairs = 0;
    for (int pass = 0; pass < passes; pass++) {
        size_t made = 0; double price = ala_recut_refused(&s, pairs, &n_pairs); if (!pass) out->before = price;
        for (size_t k = 0; k < n_pairs; k++) {       /* judged as they are now: an earlier step may have changed either */
            if (s.head[pairs[k].a] == SIZE_MAX || s.head[pairs[k].b] == SIZE_MAX) continue;
            made += (size_t)ala_recut_pair(arena, &s, pairs[k].a, pairs[k].b, out);
        }
        any += made; out->passes++; if (!made) break;
    }
    out->after = ala_recut_refused(&s, NULL, NULL); out->size_after = ala_group_size(arena, run, mask, s.label);
    if (any) {                                       /* the groups that changed, built again from their joins in the grouping's order */
        AlaUnion u; u.parent = ARENA_ALLOC(arena, nc*sizeof *u.parent); u.size = ARENA_ALLOC(arena, nc*sizeof *u.size);
        u.next = ARENA_ALLOC(arena, nc*sizeof *u.next); u.tail = ARENA_ALLOC(arena, nc*sizeof *u.tail); u.parity = ARENA_CALLOC(arena, nc, 1);
        for (size_t c = 0; c < nc; c++) { u.parent[c] = c; u.size[c] = 1; u.next[c] = SIZE_MAX; u.tail[c] = c; }
        AlaCand *cand = ARENA_ALLOC(arena, (n_cand ? n_cand : 1)*sizeof *cand); size_t n = 0;
        for (size_t i = 0; i < nr; i++) {
            const AsmRelation *r = run->rels+i; if (!s.cand[i] || !s.touched[r->a] || !s.touched[r->b]) continue;
            cand[n++] = (AlaCand){i, cls[i], (double)r->corr_count/(1.0+(isfinite(r->rms) ? r->rms : 1e9))};
        }
        ala_sort_candidates(run, cand, n);
        for (size_t k = 0; k < n; k++) {
            size_t i = cand[k].rel; const AsmRelation *r = run->rels+i; int same = s.label[r->a] == s.label[r->b], odd = same && ala_recut_odd(&s, r);
            if (join[i]) { gs->joined[cls[i]]--; if (decision[i] == 2) gs->cycles--; } else if (decision[i] == 4) gs->refused_parity--; else gs->refused_stack--;
            join[i] = (uint8_t)(same && !odd); decision[i] = !same ? 3 : odd ? 4 : ala_find(&u, (size_t)r->a, NULL) == ala_find(&u, (size_t)r->b, NULL) ? 2 : 1;
            if (join[i]) { gs->joined[cls[i]]++; if (decision[i] == 2) gs->cycles++; } else if (decision[i] == 4) gs->refused_parity++; else gs->refused_stack++;
            if (decision[i] == 1) ala_link(&u, (size_t)r->a, (size_t)r->b, (r->flags & ASM_REL_PARITY) ? 1 : 0);
        }
        for (size_t c = 0; c < nc; c++) if (mask[c] && s.touched[c]) { uint8_t p = 0; root_of[c] = ala_find(&u, c, &p); mirror[c] = p; }
    }
    Arena_restore(arena, mark); out->seconds = ves_clock_sec()-began;
}
