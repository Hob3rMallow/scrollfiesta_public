/* (2026-12-26, vesuvius-c-a0) THE STRIP WHERE TWO GROUPS MEET.
 *
 * A rigid join's contact transaction (agj_pair_eval_tx) asks one question: once b is moved by t, does a face of b lie on a
 * face of a?  It built its search tree and its boundary index over every face of both groups' local charts.  A piece's fill
 * and growth are one chart each a round, as wide as the piece, so at full size nearly every transaction indexed whole sheets:
 * on PHerc0139's 42-cube box the trees took 91% of the transactions' time (round 4: 33,770 of 37,017 CPU seconds for 105,196
 * transactions, a third of a second each; round 0, before any fill, 4 ms).
 *
 * Here the transaction takes the faces near the other group and nothing else.  What a contact depends on besides its two
 * faces -- the component each lies in, whether that component is strict, the original boundary edges within half the
 * tolerance -- is worked out on each WHOLE chart once a join step and kept (AgkChart), so the strip's own rim is never taken
 * for a boundary (asm_contacts_part.inc) and the answer is the whole transaction's.  Which faces: every b face within
 * `reach` of an a face, box to box, then every a face within reach of one of those (or the other way round, the smaller side
 * first), found on tiles; so both faces of any contact are there, and so is every face with a boundary edge near it.
 *
 * Only pairs BETWEEN the groups count, where b lies once moved.  Pairs inside b need no walk before the move: a rigid motion
 * keeps them, they were never new and never worse.  That also spares the whole transaction's one false refusal: its tree is
 * built where the groups lie BEFORE the move, each in its own frame, and where those places coincide its leaves mix both
 * groups, so once b moves off the walk runs over its budget and an innocent join is refused as unmeasured.  (And a pair
 * inside b that sits exactly on the tolerance may read as new only because the motion rounds: refused there, not here.)
 *
 * VESUVIUS_GJ_STRIP: 0 (the default) the whole charts, 1 the strip, 2 both, compared: the whole transaction decides, and
 * every difference is counted and printed (a whole transaction that could not finish, and one that counts a pair INSIDE the
 * moved group as new, are counted apart). */
#define AGK_RUN 256                     /* consecutive faces under one kept box */
#define AGK_TILE_VOX 8.0
#define AGK_TILES ((size_t)1 << 22)     /* at most this many tiles: the tile doubles until they fit */

typedef struct AgkChart {
    const int32_t *faces; size_t nv, nf;    /* the faces this was worked out on (a trim changes nf: then anew) */
    uint8_t *edge;                          /* [nf] bits 0 1 2: the edge (0,1) (1,2) (2,0) is original boundary; bit 3: a strict component */
    int32_t *component; size_t components;  /* [nf], NULL when the chart is one component */
    double *box; int boxed;                 /* [4 a run of AGK_RUN faces] u_lo u_hi v_lo v_hi as the chart lies; boxed 0 after a move */
} AgkChart;
typedef struct AgkThread {                  /* zeroed maps, cleaned after each use: chart vertex -> strip vertex + 1, component -> strip's + 1 */
    uint32_t *vertex, *component; size_t vertices, components;
    double t_topology, t_select, t_whole, t_strip; size_t made, made_faces, taken, faces, used, compared, differ, unfinished, rounded, empty;
    char pad[64];
} AgkThread;
static struct { int mode; AgkChart *chart; size_t n; size_t *zero; AgkThread *thread; int threads; } agk;

static int agk_mode(const char *v) { return v && !strcmp(v, "1") ? 1 : v && !strcmp(v, "2") ? 2 : 0; }

static void agk_drop(AgkChart *k) { free(k->edge); free(k->component); free(k->box); memset(k, 0, sizeof *k); }

static void agk_end(int round)
{
    if (!agk.mode) return;
    AgkThread s; memset(&s, 0, sizeof s);
    for (int i = 0; agk.thread && i < agk.threads; i++) {
        const AgkThread *w = agk.thread+i;
        s.t_topology += w->t_topology; s.t_select += w->t_select; s.t_whole += w->t_whole; s.t_strip += w->t_strip; s.made += w->made;
        s.made_faces += w->made_faces; s.taken += w->taken; s.faces += w->faces; s.used += w->used; s.compared += w->compared; s.differ += w->differ; s.unfinished += w->unfinished; s.rounded += w->rounded; s.empty += w->empty;
        free(w->vertex); free(w->component);
    }
    if (round >= 0) {
        fprintf(stderr, "[grow join] round %d: strips: %zu transactions over %zu of their charts' %zu faces (%zu found nothing near), %.1f CPU s: borders of %zu charts "
                        "(%zu faces) %.1f s, choosing %.1f s\n", round, s.used, s.taken, s.faces, s.empty, s.t_strip, s.made, s.made_faces, s.t_topology, s.t_select);
        if (s.compared) fprintf(stderr, "[grow join] round %d: strips against whole charts: %zu transactions both ways, %zu differ, %zu more the whole charts could not finish, %zu more counted a pair inside the moved group as new; whole charts %.1f CPU s, strips %.1f\n",
                                round, s.compared, s.differ, s.unfinished, s.rounded, s.t_whole, s.t_strip);
    }
    for (size_t c = 0; agk.chart && c < agk.n; c++) if (agk.chart[c].faces) agk_drop(agk.chart+c);
    free(agk.chart); free(agk.zero); free(agk.thread); memset(&agk, 0, sizeof agk);
}

/* one join step's: the charts' slots (made as they are asked for) and the workers' maps */
static int agk_begin(size_t n, int mode, int threads)
{
    memset(&agk, 0, sizeof agk); if (!mode) return 0;
    agk.mode = mode; agk.n = n; agk.threads = threads > 0 ? threads : 1;
    agk.chart = calloc(n ? n : 1, sizeof *agk.chart); agk.zero = calloc(n ? n : 1, sizeof *agk.zero); agk.thread = calloc((size_t)agk.threads, sizeof *agk.thread);
    if (agk.chart && agk.zero && agk.thread) return 0;
    agk_end(-1); return -1;
}

static void agk_moved(size_t chart) { if (agk.chart && chart < agk.n) agk.chart[chart].boxed = 0; }

static int agk_key_order(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x > y)-(x < y); }
static int32_t agk_root(int32_t *up, int32_t x) { while (up[x] != x) { up[x] = up[up[x]]; x = up[x]; } return x; }

/* acm_construct's rules on one whole chart: an edge of one face is boundary, faces sharing an edge are one component, a
 * component with an edge of three faces or of two that run the same way, or with no boundary at all, is strict; the
 * vertices of a cut inside the chart count as one (alias).  -1 as acm_construct fails: a collapsed or invalid face. */
static int agk_borders(const AsmChart *ch, const int32_t *alias, AgkChart *k)
{
    size_t nv = ch->nv, nf = ch->nf; int rc = -1;
    if (!nf || !nv || nf >= ((size_t)1 << 29) || nv > INT32_MAX) return -1;
    size_t *at = calloc(nv+1, sizeof *at), *fill = calloc(nv, sizeof *fill), n_comp = 0; uint64_t *key = malloc(3*nf*sizeof *key); int32_t *up = malloc(nf*sizeof *up);
    uint8_t *strict = NULL, *seen = NULL;
    k->edge = calloc(nf, 1);
    if (!at || !fill || !key || !up || !k->edge) goto done;
    for (size_t f = 0; f < nf; f++) {
        up[f] = (int32_t)f;
        for (size_t c = 0; c < 3; c++) {
            int32_t a = ch->faces[3*f+c], b = ch->faces[3*f+(c+1)%3];
            if (a < 0 || b < 0 || (size_t)a >= nv || (size_t)b >= nv) goto done;
            if (alias) { a = alias[a]; b = alias[b]; }
            if (a == b) goto done;
            at[(size_t)(a < b ? a : b)+1]++;
        }
    }
    for (size_t v = 0; v < nv; v++) at[v+1] += at[v];
    for (size_t f = 0; f < nf; f++) for (size_t c = 0; c < 3; c++) {
        int32_t a = ch->faces[3*f+c], b = ch->faces[3*f+(c+1)%3];
        if (alias) { a = alias[a]; b = alias[b]; }
        int32_t lo = a < b ? a : b, hi = a < b ? b : a;
        key[at[lo]+fill[lo]++] = ((uint64_t)(uint32_t)hi << 32) | ((uint64_t)f << 3) | ((uint64_t)c << 1) | (uint64_t)(a < b);
    }
    for (int pass = 0; pass < 2; pass++) {                         /* the components first, then what each edge says of them */
        for (size_t v = 0; v < nv; v++) {
            uint64_t *e = key+at[v]; size_t n = at[v+1]-at[v];
            if (!pass) {
                if (n < 32) { for (size_t i = 1; i < n; i++) { uint64_t x = e[i]; size_t j = i; while (j && e[j-1] > x) { e[j] = e[j-1]; j--; } e[j] = x; } }
                else qsort(e, n, sizeof *e, agk_key_order);
            }
            for (size_t i = 0; i < n;) {
                size_t j = i+1; while (j < n && (e[j] >> 32) == (e[i] >> 32)) j++;
                size_t f0 = (size_t)((uint32_t)e[i] >> 3);
                if (!pass) {
                    if (j-i == 1) k->edge[f0] |= (uint8_t)(1u << (((uint32_t)e[i] >> 1) & 3u));
                    for (size_t q = i+1; q < j; q++) { int32_t x = agk_root(up, (int32_t)f0), y = agk_root(up, (int32_t)((uint32_t)e[q] >> 3)); if (x != y) up[x > y ? x : y] = x > y ? y : x; }
                } else if (j-i > 2 || (j-i == 2 && (e[i] & 1) == (e[i+1] & 1))) strict[up[f0]] = 1;
                i = j;
            }
        }
        if (!pass) {                                               /* a root is its component's first face: dense labels in place */
            for (size_t f = 0; f < nf; f++) up[f] = agk_root(up, (int32_t)f);
            for (size_t f = 0; f < nf; f++) up[f] = (size_t)up[f] == f ? (int32_t)n_comp++ : up[up[f]];
            strict = calloc(n_comp, 1); seen = calloc(n_comp, 1); if (!strict || !seen) goto done;
        }
    }
    for (size_t f = 0; f < nf; f++) if (k->edge[f]) seen[up[f]] = 1;
    for (size_t f = 0; f < nf; f++) if (strict[up[f]] || !seen[up[f]]) k->edge[f] |= 8;
    if (n_comp > 1) { k->component = up; up = NULL; }
    k->components = n_comp; rc = 0;
done:
    free(at); free(fill); free(key); free(up); free(strict); free(seen); return rc;
}

/* a chart's slot, made or renewed when its faces have changed, with its runs' boxes as it lies now; NULL on failure */
static AgkChart *agk_chart(Arena_T arena, const AsmRun *run, size_t id, const AgjContactOpt *opt, AgkThread *w)
{
    AgkChart *k = agk.chart+id; const AsmChart *ch = run->charts+id;
    if (!ch->nf || !ch->faces || !ch->placed_uv) return NULL;
    if (k->faces != ch->faces || k->nf != ch->nf || k->nv != ch->nv) {
        agk_drop(k); int32_t *alias = NULL; Arena_Mark mark = Arena_save(arena);
        if (opt && opt->cut_start && opt->cut_start[id+1] > opt->cut_start[id] &&
            AsmField_material_map_rels(arena, run, agk.zero, ch->nv, opt->cut_list+opt->cut_start[id], opt->cut_start[id+1]-opt->cut_start[id], &alias)) return NULL;
        int bad = agk_borders(ch, alias, k); Arena_restore(arena, mark);
        k->box = malloc(4*((ch->nf+AGK_RUN-1)/AGK_RUN)*sizeof *k->box);
        if (bad || !k->box) { agk_drop(k); return NULL; }
        k->faces = ch->faces; k->nf = ch->nf; k->nv = ch->nv; w->made++; w->made_faces += ch->nf;
    }
    if (!k->boxed) {
        for (size_t f = 0, r = 0; f < k->nf; r++) {
            double *b = k->box+4*r; b[0] = b[2] = INFINITY; b[1] = b[3] = -INFINITY;
            for (size_t end = f+AGK_RUN < k->nf ? f+AGK_RUN : k->nf; f < end; f++) for (size_t c = 0; c < 3; c++) {
                const double *p = ch->placed_uv+2*(size_t)ch->faces[3*f+c];
                b[0] = p[0] < b[0] ? p[0] : b[0]; b[1] = p[0] > b[1] ? p[0] : b[1]; b[2] = p[1] < b[2] ? p[1] : b[2]; b[3] = p[1] > b[3] ? p[1] : b[3];
            }
        }
        k->boxed = 1;
    }
    return k;
}

typedef struct AgkMap { double lo[2], hi[2], tile, reach; size_t w, h; } AgkMap;   /* the region both groups can reach, in tiles */
typedef struct AgkSide {
    const size_t *list; size_t n; const AgjMotion *t; AgkChart **chart; uint32_t *face; size_t *first, count, near_faces; uint8_t *on;   /* first [n+1]: each chart's part of face */
} AgkSide;

/* a box moved by t: its corners' hull */
static void agk_hull(const AgjMotion *t, const double in[4], double out[4])
{
    if (!t) { memcpy(out, in, 4*sizeof *out); return; }
    out[0] = out[2] = INFINITY; out[1] = out[3] = -INFINITY;
    for (int c = 0; c < 4; c++) {
        double p[2] = {in[c&1], in[2+(c>>1)]}, q[2]; agj_apply(t, p, q);
        out[0] = fmin(out[0], q[0]); out[1] = fmax(out[1], q[0]); out[2] = fmin(out[2], q[1]); out[3] = fmax(out[3], q[1]);
    }
}

/* the tiles under a box grown by `by`, within the region: 0 = none */
static int agk_tiles(const AgkMap *m, const double b[4], double by, size_t at[4])
{
    double lo[2] = {b[0]-by, b[2]-by}, hi[2] = {b[1]+by, b[3]+by};
    for (int d = 0; d < 2; d++) {
        if (!(lo[d] <= m->hi[d] && hi[d] >= m->lo[d])) return 0;
        double a = (fmax(lo[d], m->lo[d])-m->lo[d])/m->tile, z = (fmin(hi[d], m->hi[d])-m->lo[d])/m->tile; size_t last = (d ? m->h : m->w)-1;
        at[2*d] = (size_t)a < last ? (size_t)a : last; at[2*d+1] = (size_t)z < last ? (size_t)z : last;
    }
    return 1;
}

/* one side's faces past the region's edge test: marked on `mark` (grown by the reach), or chosen where they touch a tile of
 * `other` (then marked too, if mark); in the order of the list and of each chart's faces */
static void agk_pass(const AsmRun *run, const AgkMap *m, AgkSide *s, const uint8_t *other, uint8_t *mark)
{
    size_t n = 0;
    for (size_t k = 0; k < s->n; k++) {
        const AsmChart *ch = run->charts+s->list[k]; const AgkChart *c = s->chart[k];
        if (other) s->first[k] = n;
        for (size_t f = 0, r = 0; f < c->nf; r++) {
            size_t end = f+AGK_RUN < c->nf ? f+AGK_RUN : c->nf, at[4]; double box[4]; agk_hull(s->t, c->box+4*r, box);
            if (!agk_tiles(m, box, m->reach, at)) { f = end; continue; }
            for (; f < end; f++) {
                double b[4] = {INFINITY, -INFINITY, INFINITY, -INFINITY};
                for (size_t q = 0; q < 3; q++) {
                    const double *p = ch->placed_uv+2*(size_t)ch->faces[3*f+q]; double x[2] = {p[0], p[1]};
                    if (s->t) agj_apply(s->t, p, x);
                    b[0] = x[0] < b[0] ? x[0] : b[0]; b[1] = x[0] > b[1] ? x[0] : b[1]; b[2] = x[1] < b[2] ? x[1] : b[2]; b[3] = x[1] > b[3] ? x[1] : b[3];
                }
                if (other) {
                    int hit = 0; if (!agk_tiles(m, b, 0, at)) continue;
                    for (size_t j = at[2]; j <= at[3] && !hit; j++) for (size_t i = at[0]; i <= at[1] && !hit; i++) hit = other[j*m->w+i];
                    if (!hit) continue;
                    s->face[n++] = (uint32_t)f;
                }
                if (mark && agk_tiles(m, b, m->reach, at)) for (size_t j = at[2]; j <= at[3]; j++) for (size_t i = at[0]; i <= at[1]; i++) mark[j*m->w+i] = 1;
            }
        }
    }
    if (other) { s->first[s->n] = n; s->count = n; }
}

/* the faces of a side's runs that reach the region: what the passes will read, at most what they can choose */
static size_t agk_near(const AgkMap *m, const AgkSide *s)
{
    size_t n = 0, at[4]; double box[4];
    for (size_t k = 0; k < s->n; k++) for (size_t f = 0, r = 0; f < s->chart[k]->nf; f += AGK_RUN, r++) {
        agk_hull(s->t, s->chart[k]->box+4*r, box);
        if (agk_tiles(m, box, m->reach, at)) n += f+AGK_RUN < s->chart[k]->nf ? AGK_RUN : s->chart[k]->nf-f;
    }
    return n;
}

static int agk_room(uint32_t **map, size_t *have, size_t want)
{
    if (want <= *have) return 0;
    uint32_t *x = calloc(want, sizeof *x); if (!x) return -1;
    free(*map); *map = x; *have = want; return 0;
}

/* the contacts between the groups; the pairs inside one of them are no business of a rigid join */
typedef struct AgkCount { const int32_t *side; size_t n; double area; } AgkCount;
static void agk_count(void *context, size_t a, size_t b, double area) { AgkCount *c = context; if (c->side[a] != c->side[b]) { c->n++; c->area += area; } }

/* A rigid join's contact transaction (b moved by t, a still) over the strip: s as agj_contact_check fills it (no pair between
 * the groups existed before the join, so every one of them is new), the parts' times in out; 0, or -1 as that one. */
static int agk_contact(Arena_T arena, const AsmRun *run, const size_t *one, size_t n_one, const size_t *two, size_t n_two, const AgjMotion *t,
                       const double *chart_box, const AgjContactOpt *opt, AgjContactTransfer *out, AgjContactStats *stats)
{
    int me = omp_get_thread_num(); if (!agk.thread || me >= agk.threads) return -1;
    AgkThread *w = agk.thread+me; double t0 = ves_clock_sec(), began = t0;
    memset(out, 0, sizeof *out); memset(stats, 0, sizeof *stats); out->arena = arena; w->used++;
    AgkSide side[2] = {{one, n_one, NULL, NULL, NULL, NULL, 0, 0, NULL}, {two, n_two, t, NULL, NULL, NULL, 0, 0, NULL}}; double span[2][4];
    for (int q = 0; q < 2; q++) {
        AgkSide *s = side+q; double *b = span[q]; b[0] = b[2] = INFINITY; b[1] = b[3] = -INFINITY;
        s->chart = ARENA_ALLOC(arena, (s->n ? s->n : 1)*sizeof *s->chart); s->first = ARENA_ALLOC(arena, (s->n+1)*sizeof *s->first);
        size_t *list = ARENA_ALLOC(arena, (s->n ? s->n : 1)*sizeof *list), held = 0;
        for (size_t k = 0; k < s->n; k++) {
            size_t id = s->list[k]; if (id >= run->n_charts || id >= agk.n || !AsmChart_registered(run->charts+id)) return -1;
            if (!run->charts[id].nf) continue;                       /* a chart a trim left empty */
            double box[4]; agk_hull(s->t, chart_box+4*id, box); w->faces += run->charts[id].nf; list[held++] = id;
            b[0] = fmin(b[0], box[0]); b[1] = fmax(b[1], box[1]); b[2] = fmin(b[2], box[2]); b[3] = fmax(b[3], box[3]);
        }
        s->list = list; s->n = held;
    }
    AgkMap m; m.reach = .5*AsmContacts_material_tolerance()+1; m.tile = AGK_TILE_VOX;
    for (int d = 0; d < 2; d++) { m.lo[d] = fmax(span[0][2*d], span[1][2*d])-m.reach; m.hi[d] = fmin(span[0][2*d+1], span[1][2*d+1])+m.reach; }
    if (!side[0].n || !side[1].n || !(m.lo[0] <= m.hi[0]) || !(m.lo[1] <= m.hi[1])) { w->empty++; w->t_strip += ves_clock_sec()-began; return 0; }
    for (;;) {
        double x = floor((m.hi[0]-m.lo[0])/m.tile)+1, y = floor((m.hi[1]-m.lo[1])/m.tile)+1; if (!isfinite(x*y)) return -1;
        if (x*y <= (double)AGK_TILES) { m.w = (size_t)x; m.h = (size_t)y; break; }
        m.tile *= 2;
    }
    for (int q = 0; q < 2; q++) for (size_t k = 0; k < side[q].n; k++) if (!(side[q].chart[k] = agk_chart(arena, run, side[q].list[k], opt, w))) return -1;
    double t1 = ves_clock_sec(); w->t_topology += t1-t0;
    for (int q = 0; q < 2; q++) { side[q].near_faces = agk_near(&m, side+q); side[q].face = ARENA_ALLOC(arena, (side[q].near_faces ? side[q].near_faces : 1)*sizeof *side[q].face); side[q].on = ARENA_CALLOC(arena, m.w*m.h, 1); }
    AgkSide *few = side+(side[1].near_faces < side[0].near_faces), *many = side+(few == side);
    if (few->near_faces) {
        agk_pass(run, &m, few, NULL, few->on); agk_pass(run, &m, many, few->on, many->on);
        if (many->count) agk_pass(run, &m, few, many->on, NULL);
    }
    size_t nf = few->count && many->count ? few->count+many->count : 0; w->taken += nf;
    if (!nf) { w->empty++; w->t_select += ves_clock_sec()-t1; w->t_strip += ves_clock_sec()-began; return 0; }
    if (nf > INT32_MAX/2) return -1;
    size_t most_v = 1, most_c = 1;
    for (int q = 0; q < 2; q++) for (size_t k = 0; k < side[q].n; k++) if (side[q].first[k+1] > side[q].first[k]) { most_v = side[q].chart[k]->nv > most_v ? side[q].chart[k]->nv : most_v; most_c = side[q].chart[k]->components > most_c ? side[q].chart[k]->components : most_c; }
    if (agk_room(&w->vertex, &w->vertices, most_v) || agk_room(&w->component, &w->components, most_c)) return -1;
    out->nf = nf; out->faces = ARENA_ALLOC(arena, 3*nf*sizeof *out->faces); out->frames = ARENA_ALLOC(arena, nf*sizeof *out->frames); out->moving = ARENA_ALLOC(arena, nf);
    double *trial = ARENA_ALLOC(arena, 6*nf*sizeof *trial);        /* at most three vertices a face */
    int32_t *component = ARENA_ALLOC(arena, nf*sizeof *component), *edge_vertex = ARENA_ALLOC(arena, 6*nf*sizeof *edge_vertex); size_t *edge_face = ARENA_ALLOC(arena, 3*nf*sizeof *edge_face);
    uint8_t *strict = ARENA_ALLOC(arena, nf); size_t at = 0, nv = 0, edges = 0, comps = 0, whole = 0;
    for (int q = 0; q < 2; q++) for (size_t k = 0; k < side[q].n; k++) {
        const AsmChart *ch = run->charts+side[q].list[k]; const AgkChart *c = side[q].chart[k]; whole += ch->nf; size_t from = at;
        for (size_t i = side[q].first[k]; i < side[q].first[k+1]; i++, at++) {
            size_t f = side[q].face[i]; int32_t v[3]; uint32_t *cm = w->component+(c->component ? (size_t)c->component[f] : 0);
            out->frames[at] = q; out->moving[at] = (uint8_t)q;
            if (!*cm) { strict[comps] = c->edge[f] >> 3 & 1; *cm = (uint32_t)++comps; }
            component[at] = (int32_t)(*cm-1);
            for (size_t d = 0; d < 3; d++) {
                size_t p = (size_t)ch->faces[3*f+d];               /* agk_borders checked the range */
                if (!w->vertex[p]) {
                    double x[2] = {ch->placed_uv[2*p], ch->placed_uv[2*p+1]}, y[2] = {x[0], x[1]}; if (side[q].t) agj_apply(side[q].t, x, y);
                    trial[2*nv] = y[0]; trial[2*nv+1] = y[1]; w->vertex[p] = (uint32_t)++nv;
                }
                v[d] = (int32_t)(w->vertex[p]-1);
            }
            for (size_t d = 0; d < 3; d++) {
                out->faces[3*at+d] = v[(ch->flags & ASM_CHART_MIRROR) && d ? 3-d : d];
                if (c->edge[f] >> d & 1) {                         /* the ends in the order acm_construct lists them: the chart's lower vertex first */
                    size_t e = (d+1)%3; int low = ch->faces[3*f+d] < ch->faces[3*f+e];
                    edge_vertex[2*edges] = v[low ? d : e]; edge_vertex[2*edges+1] = v[low ? e : d]; edge_face[edges++] = at;
                }
            }
        }
        for (size_t i = side[q].first[k], g = from; i < side[q].first[k+1]; i++, g++) {   /* the maps as they were */
            size_t f = side[q].face[i]; w->component[c->component ? (size_t)c->component[f] : 0] = 0;
            for (size_t d = 0; d < 3; d++) w->vertex[ch->faces[3*f+d]] = 0;
        }
    }
    if (at != nf || nv > INT32_MAX) return -1;
    out->nv = nv; out->trial = trial; double t2 = ves_clock_sec(); w->t_select += t2-t1; out->t_copy = t2-t0;
    AsmContactPart part = {component, comps, strict, edge_vertex, edge_face, edges, whole};
    out->query = AsmContacts_new_part(arena, nv, out->faces, nf, trial, AsmContacts_material_tolerance(), opt && opt->threads > 1 ? opt->threads : 1, &part);
    if (!out->query) return -1;
    out->t_tree = ves_clock_sec()-t2; t2 = ves_clock_sec();
    AsmContacts_no_memo(out->query); AsmContacts_active_faces(out->query, out->moving);
    AsmContactStats after; AgkCount found = {out->frames, 0, 0};
    int result = AsmContacts_measure(out->query, trial, NULL, agk_count, &found, &after);
    stats->after = stats->new_pairs = found.n; stats->area_after = found.area; stats->unmeasured = after.unmeasured;
    stats->invalid = result != 0 || !after.complete || after.unmeasured != 0;
    out->t_base = ves_clock_sec()-t2; w->t_strip += ves_clock_sec()-began;
    return 0;
}

static int agk_refuses(const AgjContactStats *s) { return s->invalid || s->new_pairs; }

/* the whole transaction's new pairs inside one group (called only where the two answers differ) */
typedef struct AgkInside { const AgjContactTransfer *c; size_t n; } AgkInside;
static void agk_inside(void *context, size_t a, size_t b, double area)
{
    AgkInside *x = context; const AgjContactTransfer *c = x->c; (void)area; if (a > b) { size_t swap = a; a = b; b = swap; }
    if (c->frames[a] != c->frames[b]) return;
    size_t lo = 0, hi = c->n_hits; while (lo < hi) { size_t m = lo+(hi-lo)/2; const AgjContactHit *h = c->hits+m; if (h->a < a || (h->a == a && h->b < b)) lo = m+1; else hi = m; }
    x->n += lo == c->n_hits || c->hits[lo].a != a || c->hits[lo].b != b;
}
static size_t agk_rounded(AgjContactTransfer *whole)
{
    AgkInside x = {whole, 0}; AsmContactStats st; return whole->query && !AsmContacts_measure(whole->query, whole->trial, NULL, agk_inside, &x, &st) ? x.n : 0;
}

/* mode 2: the whole transaction beside the strip's answer (refused, s): it replaces both; -1 on failure */
static int agk_compare(Arena_T arena, const AsmRun *run, const size_t *one, size_t n_one, const size_t *two, size_t n_two, const AgjMotion *t, size_t n_source,
                       const AgjContactOpt *opt, size_t ga, size_t gb, int *refused, AgjContactStats *s)
{
    AgkThread *w = agk.thread+omp_get_thread_num(); double t0 = ves_clock_sec(); AgjContactTransfer whole; AgjContactStats h; Arena_Mark mark = Arena_save(arena);
    if (agj_contact_new_opt(arena, run, one, n_one, two, n_two, opt, &whole)) { Arena_restore(arena, mark); return -1; }
    if (whole.query) { agj_contact_group(&whole, run, one, n_one, n_source, 0, NULL, NULL); agj_contact_group(&whole, run, two, n_two, n_source, 0, t, NULL); }
    int full = agj_contact_check(&whole, &h); w->t_whole += ves_clock_sec()-t0; w->compared++;
    if (h.invalid && !s->invalid) w->unfinished++;
    else if (!!full != !!*refused || h.new_pairs != s->new_pairs || h.invalid != s->invalid) {
        size_t inside = agk_rounded(&whole); int same = !h.invalid && !s->invalid && h.new_pairs == s->new_pairs+inside && (inside || h.worsened);
        if (same) w->rounded++; else w->differ++;
#pragma omp critical(agj_fine_log)
        fprintf(stderr, "[grow join] strip and whole charts %s, groups %zu and %zu: whole %s (%zu new, %zu of them inside a group, %zu worse, %zu unmeasured, invalid %d), strip %s (%zu new, %zu unmeasured, invalid %d)\n",
                same ? "part over a pair inside the moved group" : "DIFFER", ga, gb, full ? "refused" : "clear", h.new_pairs, inside, h.worsened, h.unmeasured, h.invalid, *refused ? "refused" : "clear", s->new_pairs, s->unmeasured, s->invalid);
    }
    Arena_restore(arena, mark);
    *refused = full; *s = h; return 0;
}
