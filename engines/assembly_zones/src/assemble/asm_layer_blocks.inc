




























static double ala_blocks_min = 0, ala_blocks_size = ASM_LAYER_BLOCKS_SIZE, ala_blocks_free_min = 0;   /* read once per case */
typedef struct AlaBlocksTotal { size_t groups, again, unfinished, failed, passes, blocks, free_stood, along, kept, charts_along; double seconds; } AlaBlocksTotal;
static AlaBlocksTotal ala_blocks_total;

static void ala_blocks_read(const char *env)
{
    double m = 0, size = 0, least = 0; int end = 0, more = 0;
    ala_blocks_min = ala_blocks_free_min = 0; ala_blocks_size = ASM_LAYER_BLOCKS_SIZE;
    if (!env) return;
    int got = sscanf(env, "%lf%n", &m, &end); if (got == 1 && env[end] == ',') got += sscanf(env+end+1, "%lf%n", &size, &more);
    if (got == 2 && env[end+1+more] == ',') got += sscanf(env+end+2+more, "%lf", &least);
    if (got < 1 || !(m > 0) || !isfinite(m) || (got >= 2 && (!(size >= 1) || !isfinite(size))) || (got == 3 && (!(least > 0) || !isfinite(least)))) return;
    ala_blocks_min = m; ala_blocks_free_min = got == 3 ? least : m; if (got >= 2) ala_blocks_size = size;
}
static int ala_blocks_use(size_t vertices) { return ala_blocks_min > 0 && (double)vertices >= ala_blocks_min; }
static int ala_blocks_free_use(size_t vertices) { return ala_blocks_free_min > 0 && (double)vertices >= ala_blocks_free_min; }

/* the rows first .. first+count-1 couple the charts at places a <= b of the group */
typedef struct AlaLink { size_t first, count; int32_t a, b; } AlaLink;

/* state: 1 the free solve stands, 2 it stands but for `along` charts that kept their shape, 0 the layout before stands */
typedef struct AlaBlockOut { int state, steps, rounds, skipped; size_t vertices, held, along; double drop, moved, seconds, excess; } AlaBlockOut;

typedef struct AlaBlocks {
    const AlaSystem *sys; AsmField *f; const size_t *chart; size_t n;        /* the group: its solve, its field, its charts */
    int firming; double mean, *firm;                                         /* every face's weight now, by the field's faces, and whether it may grow */
    const uint8_t *hot;                                                      /* by place: only blocks that hold a marked chart are solved; NULL = all */
    int32_t *place;                                                          /* run chart -> its place in the group, -1 = none */
    AlaLink *link; size_t links, *link_first, *link_of;                      /* the rows by pairs of charts; each chart's links */
    int32_t *of; size_t *local, blocks, *first, *member;                     /* this pass: a chart's block and first vertex there; a block's charts */
    size_t colours, *colour_first, *by_colour; const size_t *now;            /* the blocks by colour; those being solved */
    AlaBlockOut *out; AlaLevel level;                                        /* the pull on the height (asm_layer_level.inc), weight 0 = none */
} AlaBlocks;

static size_t ala_block_nv(const AlaBlocks *B, size_t i) { return B->f->run->charts[B->chart[i]].nv; }
static size_t ala_block_nf(const AlaBlocks *B, size_t i) { return B->f->run->charts[B->chart[i]].nf; }

/* ---- the group ----------------------------------------------------------------- */

static int ala_blocks_open(Arena_T arena, AlaBlocks *B)
{
    const AlaSystem *s = B->sys; const AsmField *f = B->f; size_t nc = f->run->n_charts, n = B->n;
    if (!n || n > (size_t)INT32_MAX || s->fib_w || s->pin_w || s->lev_w || !f->vertex_chart) return -1;
    B->place = ARENA_ALLOC(arena, nc*sizeof *B->place); for (size_t c = 0; c < nc; c++) B->place[c] = -1;
    for (size_t i = 0; i < n; i++) {
        size_t c = B->chart[i]; if (c >= nc || (i && c <= B->chart[i-1]) || f->vertex_offset[c] == SIZE_MAX || f->face_offset[c] == SIZE_MAX) return -1;
        B->place[c] = (int32_t)i;
    }
    for (int fill = 0; fill < 2; fill++) {
        int32_t was_a = -1, was_b = -1; size_t k = 0;
        for (size_t r = 0; r < s->rows; r++) {
            const AlaRow *w = s->row+r; int32_t a = B->place[f->vertex_chart[w->v[0]]], b = a;
            for (int q = 1; q < 4; q++) { int32_t c = B->place[f->vertex_chart[w->v[q]]]; if (c == a || c == b) continue; if (b != a) return -1; b = c; }
            if (a < 0 || b < 0) return -1;
            if (a > b) { int32_t t = a; a = b; b = t; }
            if (a != was_a || b != was_b) { if (fill) { B->link[k].first = r; B->link[k].count = 0; B->link[k].a = a; B->link[k].b = b; } k++; was_a = a; was_b = b; }
            if (fill) B->link[k-1].count++;
        }
        if (!fill) { B->links = k; B->link = ARENA_ALLOC(arena, (k ? k : 1)*sizeof *B->link); }
    }
    B->link_first = ARENA_CALLOC(arena, n+2, sizeof *B->link_first);
    for (size_t k = 0; k < B->links; k++) { B->link_first[(size_t)B->link[k].a+2]++; if (B->link[k].b != B->link[k].a) B->link_first[(size_t)B->link[k].b+2]++; }
    for (size_t i = 0; i < n; i++) B->link_first[i+2] += B->link_first[i+1];
    B->link_of = ARENA_ALLOC(arena, (B->link_first[n+1] ? B->link_first[n+1] : 1)*sizeof *B->link_of);
    for (size_t k = 0; k < B->links; k++) { B->link_of[B->link_first[(size_t)B->link[k].a+1]++] = k; if (B->link[k].b != B->link[k].a) B->link_of[B->link_first[(size_t)B->link[k].b+1]++] = k; }
    B->of = ARENA_ALLOC(arena, n*sizeof *B->of); B->local = ARENA_ALLOC(arena, n*sizeof *B->local);
    return 0;
}

/* ---- the division -------------------------------------------------------------- */

typedef struct AlaBlockKey { double x; size_t i; } AlaBlockKey;
static int ala_block_key_order(const void *x, const void *y)
{
    const AlaBlockKey *a = x, *b = y; int c = (a->x > b->x)-(a->x < b->x);
    return c ? c : (a->i > b->i)-(a->i < b->i);
}

/* list[0 .. n) into `parts` blocks of like weight, cut across the longer side.  The cut lies at .34 to .66 of the weight, elsewhere in every
 * pass and at every depth: always at the middle, the middle of the group would be a border for ever. */
static void ala_blocks_split(const double *xy, const double *weight, AlaBlockKey *key, size_t *list, size_t n, size_t parts, int pass, int depth, int32_t *of, size_t *blocks)
{
    if (parts <= 1 || n <= 1) { for (size_t k = 0; k < n; k++) of[list[k]] = (int32_t)*blocks; (*blocks)++; return; }
    double lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY}, total = 0, sum = 0;
    for (size_t k = 0; k < n; k++) { for (size_t d = 0; d < 2; d++) { lo[d] = fmin(lo[d], xy[2*list[k]+d]); hi[d] = fmax(hi[d], xy[2*list[k]+d]); } total += weight[list[k]]; }
    size_t d = hi[1]-lo[1] > hi[0]-lo[0];
    for (size_t k = 0; k < n; k++) { key[k].x = xy[2*list[k]+d]; key[k].i = list[k]; }
    qsort(key, n, sizeof *key, ala_block_key_order);
    for (size_t k = 0; k < n; k++) list[k] = key[k].i;
    double turn = pass*.6180339887498949+depth*.3819660112501051, at = .34+.32*(turn-floor(turn));
    size_t left = (size_t)floor((double)parts*at+.5); if (left < 1) left = 1; if (left > parts-1) left = parts-1;
    double want = total*(parts == 2 ? at : (double)left/(double)parts); size_t cut = 0;
    while (cut < n-1 && (!cut || sum+.5*weight[list[cut]] <= want)) sum += weight[list[cut++]];
    ala_blocks_split(xy, weight, key, list, cut, left, pass, depth+1, of, blocks);
    ala_blocks_split(xy, weight, key, list+cut, n-cut, parts-left, pass, depth+1, of, blocks);
}

/* The blocks of this pass from where the charts lie now, and their colours: the smallest one no touching block of lower number has. */
static void ala_blocks_divide(Arena_T arena, AlaBlocks *B, int pass)
{
    size_t n = B->n; double angle = pass*.6180339887498949*1.5707963267948966, co = cos(angle), si = sin(angle), total = 0;
    double *xy = ARENA_ALLOC(arena, 2*n*sizeof *xy), *weight = ARENA_ALLOC(arena, n*sizeof *weight); size_t *list = ARENA_ALLOC(arena, n*sizeof *list);
    for (size_t i = 0; i < n; i++) {
        size_t nv = ala_block_nv(B, i); const double *uv = B->f->uv+2*B->f->vertex_offset[B->chart[i]]; double x = 0, y = 0;
        for (size_t v = 0; v < nv; v++) { x += uv[2*v]; y += uv[2*v+1]; }
        if (nv) { x /= (double)nv; y /= (double)nv; }
        xy[2*i] = co*x+si*y; xy[2*i+1] = co*y-si*x; weight[i] = (double)nv; total += weight[i]; list[i] = i;
    }
    size_t parts = (size_t)floor(total/ala_blocks_size+.5); if (parts < 1) parts = 1; if (parts > n) parts = n;
    B->blocks = 0; ala_blocks_split(xy, weight, ARENA_ALLOC(arena, n*sizeof(AlaBlockKey)), list, n, parts, pass, 0, B->of, &B->blocks);
    B->first = ARENA_CALLOC(arena, B->blocks+2, sizeof *B->first); B->member = ARENA_ALLOC(arena, n*sizeof *B->member);
    for (size_t i = 0; i < n; i++) B->first[(size_t)B->of[i]+2]++;
    for (size_t b = 0; b < B->blocks; b++) B->first[b+2] += B->first[b+1];
    for (size_t i = 0; i < n; i++) B->member[B->first[(size_t)B->of[i]+1]++] = i;   /* ascending within a block */
    uint64_t *pair = ARENA_ALLOC(arena, (B->links ? B->links : 1)*sizeof *pair); size_t pairs = 0, u = 0;
    for (size_t k = 0; k < B->links; k++) { int32_t p = B->of[B->link[k].a], q = B->of[B->link[k].b]; if (p != q) pair[pairs++] = ala_key(p, q); }
    qsort(pair, pairs, sizeof *pair, ala_key_order);
    for (size_t k = 0; k < pairs; k++) if (!u || pair[k] != pair[u-1]) pair[u++] = pair[k];
    size_t *touch_first = ARENA_CALLOC(arena, B->blocks+2, sizeof *touch_first), *touch = ARENA_ALLOC(arena, (u ? u : 1)*sizeof *touch);   /* the touching blocks of lower number */
    for (size_t k = 0; k < u; k++) touch_first[(size_t)(pair[k] & 0xffffffffu)+2]++;
    for (size_t b = 0; b < B->blocks; b++) touch_first[b+2] += touch_first[b+1];
    for (size_t k = 0; k < u; k++) touch[touch_first[(size_t)(pair[k] & 0xffffffffu)+1]++] = (size_t)(pair[k] >> 32);
    size_t *colour = ARENA_ALLOC(arena, B->blocks*sizeof *colour), *mark = ARENA_CALLOC(arena, B->blocks+1, sizeof *mark); B->colours = 0;
    for (size_t b = 0; b < B->blocks; b++) {
        for (size_t t = touch_first[b]; t < touch_first[b+1]; t++) mark[colour[touch[t]]] = b+1;
        size_t c = 0; while (mark[c] == b+1) c++;
        colour[b] = c; if (c+1 > B->colours) B->colours = c+1;
    }
    B->colour_first = ARENA_CALLOC(arena, B->colours+2, sizeof *B->colour_first); B->by_colour = ARENA_ALLOC(arena, B->blocks*sizeof *B->by_colour);
    for (size_t b = 0; b < B->blocks; b++) B->colour_first[colour[b]+2]++;
    for (size_t c = 0; c < B->colours; c++) B->colour_first[c+2] += B->colour_first[c+1];
    for (size_t b = 0; b < B->blocks; b++) B->by_colour[B->colour_first[colour[b]+1]++] = b;
    B->out = ARENA_CALLOC(arena, B->blocks, sizeof *B->out);
}

/* ---- one block ----------------------------------------------------------------- */

static void ala_block_put(const AlaBlocks *B, size_t b, const double *uv)
{
    for (size_t m = B->first[b]; m < B->first[b+1]; m++) {
        size_t i = B->member[m]; memcpy(B->f->uv+2*B->f->vertex_offset[B->chart[i]], uv+2*B->local[i], 2*ala_block_nv(B, i)*sizeof *uv);
    }
}
/* to[] = the shape was[] (n vertices), turned and shifted to where to[] lies */
static void ala_block_along(const double *was, double *to, size_t n)
{
    double p[2] = {0, 0}, q[2] = {0, 0}, dot = 0, cross = 0;
    for (size_t v = 0; v < n; v++) for (size_t d = 0; d < 2; d++) { p[d] += was[2*v+d]/(double)n; q[d] += to[2*v+d]/(double)n; }
    for (size_t v = 0; v < n; v++) { double a = was[2*v]-p[0], b = was[2*v+1]-p[1], e = to[2*v]-q[0], g = to[2*v+1]-q[1]; dot += a*e+b*g; cross += a*g-b*e; }
    double turn = atan2(cross, dot), co = cos(turn), si = sin(turn);
    for (size_t v = 0; v < n; v++) { double a = was[2*v]-p[0], b = was[2*v+1]-p[1]; to[2*v] = co*a-si*b+q[0]; to[2*v+1] = si*a+co*b+q[1]; }
}

/* how much of chart c's area is outside what its certificate asks for */
static double ala_block_outside(const AsmField *f, size_t c)
{
    size_t t0 = f->face_offset[c]; double total = 0, good = 0, out = 0, j[4], lo, hi, det;
    for (size_t t = t0; t < t0+f->run->charts[c].nf; t++) { double a = f->metric[t].area; AsmField_face(f, t, f->uv, j, &lo, &hi, &det); total += a; if (AsmMetric_within10(lo, hi)) good += a; if (!AsmMetric_within25(lo, hi)) out += a; }
    return out+fmax(0, ASM_CHART_WITHIN10_MIN_FRACTION*total-good);
}

/* The free solve, in rounds until every chart of the block passes its certificate; a chart that will not keeps the shape it had (a chart that did not pass
 * before either: unless the new one is better). */
static void ala_block_fit(Arena_T arena, AlaBlocks *B, size_t b, AlaSystem *s, double *uv, SparseFactor_T *owner, AlaBlockOut *o)
{
    size_t nu = 2*s->nv; double *before = ARENA_ALLOC(arena, nu*sizeof *before); memcpy(before, uv, nu*sizeof *uv);
    AlaSystem plain = *s; plain.preserve_source_metric = 0; plain.source_metric_barrier = 0; plain.source_metric_bounds = NULL; plain.source_face_chart = NULL;
    AlaSlimStats st; int rc = -1; size_t first = B->first[b], last = B->first[b+1];
    double *weight = ARENA_ALLOC(arena, s->nf*sizeof *weight), *shy = ARENA_ALLOC(arena, (last-first)*sizeof *shy); plain.weight = weight;
    for (size_t m = first; m < last; m++) { size_t c = B->chart[B->member[m]]; shy[m-first] = apa_chart_metric(B->f, c) ? 0 : ala_block_outside(B->f, c); }
    Arena_Mark mark = Arena_save(arena); size_t fewest = SIZE_MAX; int stall = 0;
    for (;;) {
        size_t t = 0, out = 0; for (size_t m = first; m < last; m++) { size_t i = B->member[m], n = ala_block_nf(B, i); memcpy(weight+t, B->firm+B->f->face_offset[B->chart[i]], n*sizeof *weight); t += n; }
        rc = ala_slim_work(arena, &plain, uv, ASM_LAYER_SLIM_ITERS, ASM_LAYER_SLIM_TOLERANCE, &st, owner); Arena_restore(arena, mark); o->steps += st.iterations; o->rounds++;
        if (rc) { ala_block_put(B, b, before); break; }
        ala_block_put(B, b, uv); for (size_t m = first; m < last; m++) { size_t c = B->chart[B->member[m]]; out += B->firming ? ala_firm_chart(B->f, c, B->mean, B->firm) : !apa_chart_metric(B->f, c); }
        if (!out) { o->state = 1; break; }
        if (out < fewest) { fewest = out; stall = 0; } else stall++;
        if (B->firming && stall < 3 && o->rounds < ASM_LAYER_REFINE_ROUNDS) continue;
        for (size_t m = first; m < last; m++) {
            size_t i = B->member[m], c = B->chart[i], v0 = B->f->vertex_offset[c]; if (apa_chart_metric(B->f, c) || (shy[m-first] > 0 && ala_block_outside(B->f, c) < shy[m-first])) continue;
            ala_block_along(before+2*B->local[i], B->f->uv+2*v0, ala_block_nv(B, i)); memcpy(uv+2*B->local[i], B->f->uv+2*v0, 2*ala_block_nv(B, i)*sizeof *uv); o->along++;
        }
        o->state = 2; break;
    }
    if (rc && *owner) Sparse_factor_free(owner);
    if (!o->state) return;
    double after = ala_energy(&plain, uv); o->drop = ala_energy(&plain, before)-after; o->excess = after;
    for (size_t t = 0; t < s->nf; t++) o->excess -= 4*s->metric[t].area*weight[t];
    for (size_t v = 0; v < o->vertices; v++) o->moved = fmax(o->moved, hypot(uv[2*v]-before[2*v], uv[2*v+1]-before[2*v+1]));
}

static void ala_block_solve(Arena_T arena, AlaBlocks *B, size_t b, AlaBlockOut *o)
{
    const AlaSystem *g = B->sys; const AsmField *f = B->f; size_t nv = 0, nf = 0, rows = 0, held = 0, first = B->first[b], last = B->first[b+1];
    for (size_t m = first; m < last; m++) { size_t i = B->member[m]; B->local[i] = nv; nv += ala_block_nv(B, i); nf += ala_block_nf(B, i); }
    for (size_t m = first; m < last; m++) for (size_t k = B->link_first[B->member[m]]; k < B->link_first[B->member[m]+1]; k++) {
        const AlaLink *l = B->link+B->link_of[k]; int inside = B->of[l->a] == B->of[l->b];
        if (inside && (size_t)l->a != B->member[m]) continue;   /* taken with its first chart */
        rows += l->count; held += inside ? 0 : l->count;
    }
    size_t all = nv+held; o->vertices = nv; o->held = held; if (!nf || all > (size_t)INT32_MAX/2) return;
    int32_t *faces = ARENA_ALLOC(arena, 3*nf*sizeof *faces), *label = ARENA_ALLOC(arena, nf*sizeof *label); AsmMetricFace *metric = ARENA_ALLOC(arena, nf*sizeof *metric);
    double *uv = ARENA_ALLOC(arena, 2*all*sizeof *uv), *pin_w = held ? ARENA_CALLOC(arena, all, sizeof *pin_w) : NULL, *pin_uv = held ? ARENA_CALLOC(arena, 2*all, sizeof *pin_uv) : NULL;
    AlaRow *row = ARENA_ALLOC(arena, (rows ? rows : 1)*sizeof *row); size_t t = 0, r = 0, h = nv;
    for (size_t m = first; m < last; m++) {
        size_t i = B->member[m], c = B->chart[i], v0 = f->vertex_offset[c], t0 = f->face_offset[c], n = ala_block_nf(B, i);
        memcpy(uv+2*B->local[i], f->uv+2*v0, 2*ala_block_nv(B, i)*sizeof *uv); memcpy(metric+t, g->metric+t0, n*sizeof *metric);
        for (size_t k = 0; k < n; k++, t++) { label[t] = (int32_t)(m-first); for (size_t q = 0; q < 3; q++) faces[3*t+q] = (int32_t)((size_t)g->faces[3*(t0+k)+q]-v0+B->local[i]); }
        for (size_t k = B->link_first[i]; k < B->link_first[i+1]; k++) {
            const AlaLink *l = B->link+B->link_of[k]; if (B->of[l->a] == B->of[l->b] && (size_t)l->a != i) continue;
            for (size_t j = l->first; j < l->first+l->count; j++) {
                const AlaRow *w = g->row+j; AlaRow *x = row+r++; int q = 0, out = 0; double seen[2] = {0, 0}; x->w = w->w;
                for (int e = 0; e < 4; e++) {
                    size_t v = (size_t)w->v[e], p = (size_t)B->place[f->vertex_chart[v]];
                    if (B->of[p] == (int32_t)b) { x->v[q] = (int32_t)(v-f->vertex_offset[B->chart[p]]+B->local[p]); x->c[q++] = w->c[e]; }
                    else { out = 1; for (size_t d = 0; d < 2; d++) seen[d] += w->c[e]*f->uv[2*v+d]; }
                }
                if (out) {
                    x->v[q] = (int32_t)h; x->c[q++] = 1; pin_w[h] = ASM_LAYER_BLOCKS_HOLD*g->seam_weight*(w->w > 0 ? w->w : 1);
                    for (size_t d = 0; d < 2; d++) uv[2*h+d] = pin_uv[2*h+d] = seen[d];
                    h++;
                }
                for (; q < 4; q++) { x->v[q] = x->v[q-1]; x->c[q] = 0; }
            }
        }
    }
    AlaSystem s = *g; s.nv = all; s.nf = nf; s.rows = rows; s.faces = faces; s.metric = metric; s.row = row; s.weight = NULL; s.barrier_outer = NULL;   /* the weights: ala_block_fit */
    if (B->level.weight > 0) {   /* the pull on the height, for the vertices but not for the points outside */
        const AlaLevel *L = &B->level; double *w = ARENA_CALLOC(arena, all, sizeof *w), *to = ARENA_CALLOC(arena, all, sizeof *to); s.lev_w = w; s.lev_to = to; s.lev_up[0] = L->up[0]; s.lev_up[1] = L->up[1];
        for (size_t m = first; m < last; m++) {
            size_t i = B->member[m], v0 = f->vertex_offset[B->chart[i]]; for (size_t v = 0; v < ala_block_nv(B, i); v++) { w[B->local[i]+v] = L->weight*f->mass[v0+v]; to[B->local[i]+v] = ala_level_at(L, f->xyz[3*(v0+v)]); }
        }
    }
    s.pin_w = pin_w; s.pin_uv = pin_uv; s.source_metric_bounds = NULL; s.source_face_chart = s.work_chart = label; s.source_qualified = NULL; s.source_qualification_context = NULL;
    if (ala_system_new(arena, &s)) return;
    SparseFactor_T *owner = ARENA_CALLOC(arena, 1, sizeof *owner);
    TRY
        ala_block_fit(arena, B, b, &s, uv, owner, o);
    FINALLY
        if (*owner) Sparse_factor_free(owner);
    END_TRY;
}

static void ala_block_chunk(void *context, size_t begin, size_t end, int slot)
{
    AlaBlocks *B = context; ArcJob *job = arc_active; (void)slot;
    arc_active = NULL;   /* no checkpoints and no phase lines of a part: the group's own stand for it */
    for (size_t k = begin; k < end; k++) {
        size_t b = B->now[k], m = B->first[b]; while (B->hot && m < B->first[b+1] && !B->hot[B->member[m]]) m++;
        if (B->hot && m == B->first[b+1]) { B->out[b].skipped = 1; continue; }
        Arena_T arena = Arena_new(); double start = ves_clock_sec();
        ala_block_solve(arena, B, b, B->out+b); Arena_dispose(&arena); B->out[b].seconds = ves_clock_sec()-start;
    }
    arc_active = job;
}

/* ---- the group's energy -------------------------------------------------------- */

/* the free solve's energy with the faces' weights as they are now */
static AlaSystem ala_blocks_plain(const AlaBlocks *B)
{ AlaSystem s = *B->sys; s.preserve_source_metric = 0; s.source_metric_barrier = 0; if (B->firm) s.weight = B->firm; return s; }
/* that energy of a layout without any distortion */
static double ala_blocks_isometric(const AlaBlocks *B)
{ const double *w = B->firm ? B->firm : B->sys->weight; double e = 0; for (size_t t = 0; t < B->sys->nf; t++) e += 4*B->sys->metric[t].area*(w ? w[t] : 1); return e; }

typedef struct AlaBlocksSum { const AlaBlocks *B; AlaSystem plain; double *chart, *link; } AlaBlocksSum;
static void ala_blocks_chart_energy(void *context, size_t begin, size_t end, int slot)
{
    AlaBlocksSum *x = context; const AlaBlocks *B = x->B; (void)slot;
    for (size_t i = begin; i < end; i++) {
        size_t t0 = B->f->face_offset[B->chart[i]], n = ala_block_nf(B, i); double e = 0;
        for (size_t t = t0; t < t0+n && isfinite(e); t++) e += ala_face_energy(&x->plain, B->f->uv, t);
        if (B->level.weight > 0) e += B->level.weight*ala_level_chart(&B->level, B->f, B->chart[i]);
        x->chart[i] = e;
    }
}
static void ala_blocks_link_energy(void *context, size_t begin, size_t end, int slot)
{
    AlaBlocksSum *x = context; const AlaBlocks *B = x->B; (void)slot;
    for (size_t k = begin; k < end; k++) {
        double e = 0; for (size_t r = B->link[k].first; r < B->link[k].first+B->link[k].count; r++) e += ala_row_energy(&x->plain, B->f->uv, r);
        x->link[k] = e;
    }
}
/* The free energy of the whole layout, with the pull on the height.  gap: the rms gap (vox) of the rows across this pass's borders and of the others. */
static double ala_blocks_energy(Arena_T arena, const AlaBlocks *B, double gap[2])
{
    Arena_Mark mark = Arena_save(arena); AlaBlocksSum x; x.B = B; x.plain = ala_blocks_plain(B);
    x.chart = ARENA_ALLOC(arena, B->n*sizeof *x.chart); x.link = ARENA_ALLOC(arena, (B->links ? B->links : 1)*sizeof *x.link);
    VesPool_run(B->n, 16, ala_blocks_chart_energy, &x, VesPool_share()); VesPool_run(B->links, 64, ala_blocks_link_energy, &x, VesPool_share());
    double e = 0, sum[2] = {0, 0}, mass[2] = {0, 0};
    for (size_t i = 0; i < B->n; i++) e += x.chart[i];
    for (size_t k = 0; k < B->links; k++) {
        e += x.link[k]; if (!gap) continue;
        int inside = B->of[B->link[k].a] == B->of[B->link[k].b]; sum[inside] += x.link[k];
        for (size_t r = B->link[k].first; r < B->link[k].first+B->link[k].count; r++) mass[inside] += B->sys->seam_weight*B->sys->row[r].w;
    }
    for (int d = 0; gap && d < 2; d++) gap[d] = mass[d] > 0 ? sqrt(sum[d]/mass[d]) : 0;
    Arena_restore(arena, mark); return isfinite(e) ? e : INFINITY;
}

/* ---- the smooth step over the whole group ---------------------------------------- */

/* The displacement at a vertex is the bilinear one of its cell's four nodes.  A node has a pair of unknowns for every piece of the group that hangs together
 * within its four cells, so wraps that lie on each other in the layout do not drag each other along.  The matrix is the free solve's own (its proxy at the present
 * layout), carried to these unknowns.  With the pull on the height the energy's second derivatives take its place (ala_bend_face): a slow bend is all turning, and
 * the proxy lets the papyrus turn only a little in a step. */
typedef struct AlaBend {
    const AlaBlocks *B; AlaSystem plain; double h, x0, y0, alpha;
    int32_t *low, *wide;                          /* [2 n] a chart's first node along both axes, and how many */
    size_t *at, *link_at, *pair_at, most;         /* a chart's first entry in unknown[]; a link's in link_unknown[]; the first block of a chart, then of a link; the longest list */
    int32_t *unknown, *link_unknown, *link_slot;  /* the unknowns of a chart's nodes, row by row; those of a link; where a chart's nodes stand in the link's list */
    size_t *slot_at, unknowns; double *block, *side, *link_side, *was, *way; uint8_t *certified, *stiff;
} AlaBend;

typedef struct AlaBendNode { uint64_t node; size_t chart, entry; } AlaBendNode;
static int ala_bend_turns = 1;   /* 0: the proxy with the pull as well, to show the difference (the unit test) */
static int ala_bend_node_order(const void *x, const void *y)
{ const AlaBendNode *a = x, *b = y; return a->node != b->node ? (a->node > b->node)-(a->node < b->node) : (a->chart > b->chart)-(a->chart < b->chart); }
typedef struct AlaBendKey { uint64_t key; size_t i; } AlaBendKey;
static int ala_bend_key_order(const void *x, const void *y)
{ const AlaBendKey *a = x, *b = y; return a->key != b->key ? (a->key > b->key)-(a->key < b->key) : (a->i > b->i)-(a->i < b->i); }

static size_t ala_bend_root(size_t *up, size_t i) { while (up[i] != i) { up[i] = up[up[i]]; i = up[i]; } return i; }

/* the four nodes about a point, as places in chart i's list, and their weights */
static void ala_bend_nodes(const AlaBend *x, size_t i, const double *p, size_t node[4], double weight[4])
{
    double fx = (p[0]-x->x0)/x->h, fy = (p[1]-x->y0)/x->h, cx = floor(fx), cy = floor(fy); fx -= cx; fy -= cy;
    size_t a = (size_t)((int32_t)cx-x->low[2*i]), b = (size_t)((int32_t)cy-x->low[2*i+1]), w = (size_t)x->wide[2*i];
    node[0] = a+b*w; node[1] = node[0]+1; node[2] = node[0]+w; node[3] = node[2]+1;
    weight[0] = (1-fx)*(1-fy); weight[1] = fx*(1-fy); weight[2] = (1-fx)*fy; weight[3] = fx*fy;
}

static int ala_bend_open(Arena_T arena, AlaBend *x, const AlaBlocks *B)
{
    const AsmField *f = B->f; size_t n = B->n; double area = 0; memset(x, 0, sizeof *x);
    x->B = B; x->plain = ala_blocks_plain(B);
    for (size_t i = 0; i < n; i++) area += f->run->charts[B->chart[i]].area3d;
    x->h = .25*sqrt(area/(double)B->sys->nv*ala_blocks_size); if (!(x->h > 0) || !isfinite(x->h)) return -1;
    double *box = ARENA_ALLOC(arena, 4*n*sizeof *box), lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY};
    for (size_t i = 0; i < n; i++) {
        const double *uv = f->uv+2*f->vertex_offset[B->chart[i]]; size_t nv = ala_block_nv(B, i); double *b = box+4*i; b[0] = b[1] = INFINITY; b[2] = b[3] = -INFINITY;
        for (size_t v = 0; v < nv; v++) for (size_t d = 0; d < 2; d++) { b[d] = fmin(b[d], uv[2*v+d]); b[2+d] = fmax(b[2+d], uv[2*v+d]); }
        for (size_t d = 0; d < 2; d++) { if (!isfinite(b[d]) || !isfinite(b[2+d])) return -1; lo[d] = fmin(lo[d], b[d]); hi[d] = fmax(hi[d], b[2+d]); }
    }
    if (!((hi[0]-lo[0])/x->h < 1e8) || !((hi[1]-lo[1])/x->h < 1e8)) return -1;
    x->x0 = lo[0]-.5*x->h; x->y0 = lo[1]-.5*x->h; uint64_t across = (uint64_t)((hi[0]-x->x0)/x->h)+3;
    x->low = ARENA_ALLOC(arena, 2*n*sizeof *x->low); x->wide = ARENA_ALLOC(arena, 2*n*sizeof *x->wide); x->at = ARENA_ALLOC(arena, (n+1)*sizeof *x->at); x->at[0] = 0;
    for (size_t i = 0; i < n; i++) {
        for (size_t d = 0; d < 2; d++) { double o = d ? x->y0 : x->x0; x->low[2*i+d] = (int32_t)floor((box[4*i+d]-o)/x->h); x->wide[2*i+d] = (int32_t)floor((box[4*i+2+d]-o)/x->h)-x->low[2*i+d]+2; }
        size_t m = (size_t)x->wide[2*i]*(size_t)x->wide[2*i+1]; x->at[i+1] = x->at[i]+m; if (m > x->most) x->most = m;
    }
    /* the pieces that hang together about each node */
    size_t total = x->at[n]; AlaBendNode *node = ARENA_ALLOC(arena, total*sizeof *node); size_t *up = ARENA_ALLOC(arena, n*sizeof *up); int32_t *name = ARENA_ALLOC(arena, n*sizeof *name);
    uint64_t *here = ARENA_CALLOC(arena, n, sizeof *here); x->unknown = ARENA_ALLOC(arena, total*sizeof *x->unknown);
    for (size_t i = 0; i < n; i++) for (size_t e = x->at[i]; e < x->at[i+1]; e++) {
        size_t k = e-x->at[i], w = (size_t)x->wide[2*i]; node[e].chart = i; node[e].entry = e;
        node[e].node = ((uint64_t)x->low[2*i+1]+(uint64_t)(k/w))*across+(uint64_t)x->low[2*i]+(uint64_t)(k%w);
    }
    qsort(node, total, sizeof *node, ala_bend_node_order);
    for (size_t e = 0, end = 0, stamp = 1; e < total; e = end, stamp++) {
        for (end = e; end < total && node[end].node == node[e].node; end++) { here[node[end].chart] = stamp; up[node[end].chart] = node[end].chart; name[node[end].chart] = -1; }
        for (size_t q = e; q < end; q++) for (size_t t = B->link_first[node[q].chart]; t < B->link_first[node[q].chart+1]; t++) {
            const AlaLink *l = B->link+B->link_of[t]; if (here[l->a] != stamp || here[l->b] != stamp) continue;
            size_t a = ala_bend_root(up, (size_t)l->a), b = ala_bend_root(up, (size_t)l->b); if (a < b) up[b] = a; else up[a] = b;
        }
        for (size_t q = e; q < end; q++) { size_t r = ala_bend_root(up, node[q].chart); if (name[r] < 0) name[r] = (int32_t)x->unknowns++; x->unknown[node[q].entry] = name[r]; }
    }
    if (x->unknowns > (size_t)INT32_MAX/4) return -1;
    /* the unknowns either side of a link, each once */
    x->link_at = ARENA_ALLOC(arena, (B->links+1)*sizeof *x->link_at); x->slot_at = ARENA_ALLOC(arena, (B->links+1)*sizeof *x->slot_at); x->link_at[0] = x->slot_at[0] = 0; size_t slots = 0;
    for (size_t k = 0; k < B->links; k++) { size_t a = (size_t)B->link[k].a, b = (size_t)B->link[k].b; slots += x->at[a+1]-x->at[a]+(a != b ? x->at[b+1]-x->at[b] : 0); x->slot_at[k+1] = slots; }
    x->link_unknown = ARENA_ALLOC(arena, (slots ? slots : 1)*sizeof *x->link_unknown); x->link_slot = ARENA_ALLOC(arena, (slots ? slots : 1)*sizeof *x->link_slot);
    for (size_t k = 0; k < B->links; k++) {
        int32_t *list = x->link_unknown+x->link_at[k], *slot = x->link_slot+x->slot_at[k]; size_t m = 0, s = 0;
        for (int side = 0; side < (B->link[k].a != B->link[k].b ? 2 : 1); side++) {
            size_t c = (size_t)(side ? B->link[k].b : B->link[k].a), had = m;
            for (size_t e = x->at[c]; e < x->at[c+1]; e++, s++) { size_t q = 0; if (side) while (q < had && list[q] != x->unknown[e]) q++; else q = had; if (q == had) { q = m; list[m++] = x->unknown[e]; } slot[s] = (int32_t)q; }
        }
        x->link_at[k+1] = x->link_at[k]+m; if (m > x->most) x->most = m;
    }
    x->pair_at = ARENA_ALLOC(arena, (n+B->links+1)*sizeof *x->pair_at); x->pair_at[0] = 0;
    for (size_t k = 0; k < n+B->links; k++) { size_t m = k < n ? x->at[k+1]-x->at[k] : x->link_at[k-n+1]-x->link_at[k-n]; x->pair_at[k+1] = x->pair_at[k]+m*(m+1)/2; }
    x->block = ARENA_CALLOC(arena, 4*x->pair_at[n+B->links], sizeof *x->block);   /* a block's rows belong to the later place in the list */ x->side = ARENA_CALLOC(arena, 2*total, sizeof *x->side);
    x->link_side = ARENA_CALLOC(arena, 2*(x->link_at[B->links] ? x->link_at[B->links] : 1), sizeof *x->link_side);
    x->certified = ARENA_ALLOC(arena, n); x->stiff = ARENA_ALLOC(arena, n); x->was = ARENA_ALLOC(arena, 2*f->nv*sizeof *x->was); x->way = ARENA_ALLOC(arena, 2*f->nv*sizeof *x->way);
    return 0;
}

/* the blocks of a chart: its faces' proxies, as ala_scatter_range sets them up for the free solve */
static void ala_bend_charts(void *context, size_t begin, size_t end, int slot)
{
    AlaBend *x = context; const AlaBlocks *B = x->B; const AsmField *f = B->f; const AlaSystem *s = &x->plain; (void)slot;
    for (size_t i = begin; i < end; i++) {
        size_t c = B->chart[i], t0 = f->face_offset[c], nf = ala_block_nf(B, i); double *block = x->block+4*x->pair_at[i], *side = x->side+2*x->at[i];
        const AlaLevel *L = B->level.weight > 0 ? &B->level : NULL;
        x->certified[i] = (uint8_t)(apa_chart_metric(f, c) != 0);
        for (size_t t = t0; t < t0+nf; t++) {
            const int32_t *v = s->faces+3*t; double gx[3], gy[3], j[4], g[12][2]; size_t who[12], m = 0; ala_gradients(s->metric+t, gx, gy); ala_jacobian(f->uv, v, gx, gy, j);
            double E = .5*(j[0]+j[3]), F = .5*(j[0]-j[3]), G = .5*(j[2]+j[1]), H = .5*(j[2]-j[1]), Q = hypot(E, H), R = hypot(F, G), s1 = Q+R, s2 = Q-R; if (!(s2 > 0)) continue;
            double a1 = atan2(G, F), a2 = atan2(H, E), phi = .5*(a2+a1), cp = cos(phi), sp = sin(phi), ct = cos(a2), sn = sin(a2);
            double m1 = (s1+1)*(s1*s1+1)/(s1*s1*s1), m2 = (s2+1)*(s2*s2+1)/(s2*s2*s2), A = s->metric[t].area*(s->weight ? s->weight[t] : 1);
            double M[3] = {A*(cp*cp*m1+sp*sp*m2), A*cp*sp*(m1-m2), A*(sp*sp*m1+cp*cp*m2)}, off[2][2] = {{ct-j[0], -sn-j[1]}, {sn-j[2], ct-j[3]}};
            double pull[2][2] = {{M[0]*off[0][0]+M[1]*off[1][0], M[0]*off[0][1]+M[1]*off[1][1]}, {M[1]*off[0][0]+M[2]*off[1][0], M[1]*off[0][1]+M[2]*off[1][1]}};
            for (int k = 0; k < 3; k++) {
                size_t node[4]; double weight[4]; ala_bend_nodes(x, i, f->uv+2*(size_t)v[k], node, weight);
                for (int e = 0; e < 4; e++) { size_t q = 0; while (q < m && who[q] != node[e]) q++; if (q == m) { who[m] = node[e]; g[m][0] = g[m][1] = 0; m++; } g[q][0] += weight[e]*gx[k]; g[q][1] += weight[e]*gy[k]; }
            }
            AlaBendFace z; if (L && ala_bend_turns && !ala_bend_face(j, A, &z)) {
                double at[12][2];
                for (size_t p = 0; p < m; p++) {
                    ala_bend_axes(&z, g[p], at[p]); ala_bend_pull(&z, at[p], side+2*who[p]);
                    for (size_t q = 0; q <= p; q++) { size_t hi = who[p] > who[q] ? p : q, lo = p+q-hi; ala_bend_pair(&z, at[hi], at[lo], block+4*(who[hi]*(who[hi]+1)/2+who[lo])); }
                }
                continue;
            }
            for (size_t p = 0; p < m; p++) {
                for (size_t d = 0; d < 2; d++) side[2*who[p]+d] += g[p][0]*pull[d][0]+g[p][1]*pull[d][1];
                for (size_t q = 0; q <= p; q++) {
                    size_t hi = who[p] > who[q] ? who[p] : who[q], lo = who[p] > who[q] ? who[q] : who[p]; double dot = g[p][0]*g[q][0]+g[p][1]*g[q][1], *to = block+4*(hi*(hi+1)/2+lo);
                    to[0] += dot*M[0]; to[1] += dot*M[1]; to[2] += dot*M[1]; to[3] += dot*M[2];
                }
            }
        }
        for (size_t v = f->vertex_offset[c], last = v+ala_block_nv(B, i); L && v < last; v++) {
            size_t node[4]; double weight[4], a = L->weight*f->mass[v], r = L->up[0]*f->uv[2*v]+L->up[1]*f->uv[2*v+1]-ala_level_at(L, f->xyz[3*v]); ala_bend_nodes(x, i, f->uv+2*v, node, weight);
            for (int p = 0; p < 4; p++) {
                for (size_t d = 0; d < 2; d++) side[2*node[p]+d] -= a*r*weight[p]*L->up[d];
                for (int q = 0; q < 4; q++) if (node[q] <= node[p]) { double *to = block+4*(node[p]*(node[p]+1)/2+node[q]), s1 = a*weight[p]*weight[q]; for (int d = 0; d < 4; d++) to[d] += s1*L->up[d/2]*L->up[d%2]; }
            }
        }
    }
}

/* the blocks of a link: its rows */
static void ala_bend_links(void *context, size_t begin, size_t end, int slot)
{
    AlaBend *x = context; const AlaBlocks *B = x->B; const AsmField *f = B->f; double *sum = malloc((x->most ? x->most : 1)*sizeof *sum); (void)slot;
    if (!sum) return;   /* the step then only knows less; its energy decides */
    for (size_t k = begin; k < end; k++) {
        const AlaLink *l = B->link+k; size_t m = x->link_at[k+1]-x->link_at[k], first = x->at[l->a+1]-x->at[l->a]; double *block = x->block+4*x->pair_at[B->n+k], *side = x->link_side+2*x->link_at[k];
        for (size_t r = l->first; r < l->first+l->count; r++) {
            const AlaRow *w = B->sys->row+r; double off[2] = {0, 0}, h = B->sys->seam_weight*w->w; for (size_t q = 0; q < m; q++) sum[q] = 0;
            for (int e = 0; e < 4; e++) {
                size_t v = (size_t)w->v[e], i = (size_t)B->place[f->vertex_chart[v]], node[4]; double weight[4]; if (w->c[e] == 0) continue;
                const int32_t *slots = x->link_slot+x->slot_at[k]+(i == (size_t)l->a ? 0 : first); ala_bend_nodes(x, i, f->uv+2*v, node, weight);
                for (int q = 0; q < 4; q++) sum[slots[node[q]]] += w->c[e]*weight[q];
                for (size_t d = 0; d < 2; d++) off[d] += w->c[e]*f->uv[2*v+d];
            }
            for (size_t p = 0; p < m; p++) if (sum[p] != 0) {
                for (size_t d = 0; d < 2; d++) side[2*p+d] -= h*sum[p]*off[d];
                for (size_t q = 0; q <= p; q++) { double z = h*sum[p]*sum[q], *b = block+4*(p*(p+1)/2+q); b[0] += z; b[3] += z; }
            }
        }
    }
    free(sum);
}

static void ala_bend_way(void *context, size_t begin, size_t end, int slot)   /* the displacement of every vertex; side[] holds the solution at the nodes */
{
    AlaBend *x = context; const AlaBlocks *B = x->B; const AsmField *f = B->f; (void)slot;
    for (size_t i = begin; i < end; i++) for (size_t v = f->vertex_offset[B->chart[i]], last = v+ala_block_nv(B, i); v < last; v++) {
        size_t node[4]; double weight[4]; ala_bend_nodes(x, i, f->uv+2*v, node, weight); x->way[2*v] = x->way[2*v+1] = 0; x->was[2*v] = f->uv[2*v]; x->was[2*v+1] = f->uv[2*v+1];
        for (int q = 0; q < 4; q++) for (size_t d = 0; d < 2; d++) x->way[2*v+d] += weight[q]*x->side[2*(x->at[i]+node[q])+d];
    }
}

/* alpha of the way.  A chart that would lose its certificate keeps its shape and only goes along, turned and shifted. */
static void ala_bend_try(void *context, size_t begin, size_t end, int slot)
{
    AlaBend *x = context; const AlaBlocks *B = x->B; AsmField *f = B->f; (void)slot;
    for (size_t i = begin; i < end; i++) {
        size_t c = B->chart[i], v0 = f->vertex_offset[c], nv = ala_block_nv(B, i); double *uv = f->uv+2*v0; const double *was = x->was+2*v0, *way = x->way+2*v0; x->stiff[i] = 0;
        for (size_t v = 0; v < 2*nv; v++) uv[v] = was[v]+x->alpha*way[v];
        if (!x->certified[i] || apa_chart_metric(f, c)) continue;
        x->stiff[i] = 1; ala_block_along(was, uv, nv);
    }
}

typedef struct AlaBendStats { size_t unknowns, stiff; double alpha, seconds; } AlaBendStats;
/* One step.  Returns the energy after it: lower, or as it was with the layout untouched. */
static double ala_blocks_bend(Arena_T arena, const AlaBlocks *B, double energy, AlaBendStats *st)
{
    Arena_Mark mark = Arena_save(arena); double begin = ves_clock_sec(); AlaBend x; memset(st, 0, sizeof *st);
    if (ala_bend_open(arena, &x, B)) { Arena_restore(arena, mark); return energy; }
    VesPool_run(B->n, 4, ala_bend_charts, &x, VesPool_share()); VesPool_run(B->links, 16, ala_bend_links, &x, VesPool_share());
    size_t n = x.unknowns, entries = x.pair_at[B->n+B->links], u = 0; AlaBendKey *key = ARENA_ALLOC(arena, (entries ? entries : 1)*sizeof *key);
    for (size_t k = 0, e = 0; k < B->n+B->links; k++) {
        const int32_t *list = k < B->n ? x.unknown+x.at[k] : x.link_unknown+x.link_at[k-B->n]; size_t m = k < B->n ? x.at[k+1]-x.at[k] : x.link_at[k-B->n+1]-x.link_at[k-B->n];
        for (size_t p = 0; p < m; p++) for (size_t q = 0; q <= p; q++, e++) { key[e].key = ala_key(list[p], list[q]); key[e].i = 2*e+(list[p] < list[q]); }   /* odd: its rows are the matrix's columns */
    }
    qsort(key, entries, sizeof *key, ala_bend_key_order);
    for (size_t e = 0; e < entries; e++) u += !e || key[e].key != key[e-1].key;
    int *row = ARENA_ALLOC(arena, (4*u+1)*sizeof *row), *col = ARENA_ALLOC(arena, (4*u+1)*sizeof *col); double *value = ARENA_ALLOC(arena, (4*u+1)*sizeof *value), *b = ARENA_CALLOC(arena, 2*n+1, sizeof *b), *at = ARENA_CALLOC(arena, 2*n+1, sizeof *at), mean = 0;
    size_t nt = 0;
    for (size_t e = 0; e < entries; ) {
        double z[4] = {0, 0, 0, 0}; uint64_t k = key[e].key; int lo = (int)(k >> 32), hi = (int)(k & 0xffffffffu);
        for (; e < entries && key[e].key == k; e++) { const double *from = x.block+4*(key[e].i/2); size_t odd = key[e].i%2; z[0] += from[0]; z[1] += from[1+odd]; z[2] += from[2-odd]; z[3] += from[3]; }
        if (lo == hi) mean += z[0]+z[3];
        for (int d = 0; d < 2; d++) for (int g = 0; g < 2; g++) if (lo != hi || d >= g) { row[nt] = 2*hi+d; col[nt] = 2*lo+g; value[nt++] = z[2*d+g]; }
    }
    mean /= (double)(2*n ? 2*n : 1); for (size_t k = 0; k < nt; k++) if (row[k] == col[k]) value[k] += ASM_LAYER_PROXIMAL*mean+1e-300;
    for (size_t e = 0; e < x.at[B->n]; e++) for (size_t d = 0; d < 2; d++) b[2*(size_t)x.unknown[e]+d] += x.side[2*e+d];
    for (size_t e = 0; e < x.link_at[B->links]; e++) for (size_t d = 0; d < 2; d++) b[2*(size_t)x.link_unknown[e]+d] += x.link_side[2*e+d];
    SparseRepeat_T cache = NULL; int bad = !n || nt > (size_t)INT32_MAX || Sparse_repeat_solve(&cache, (int)(2*n), (int)nt, row, col, value, b, at); Sparse_repeat_free(&cache);
    for (size_t j = 0; !bad && j < 2*n; j++) bad = !isfinite(at[j]);
    st->unknowns = 2*n;
    if (!bad) {
        for (size_t e = 0; e < x.at[B->n]; e++) for (size_t d = 0; d < 2; d++) x.side[2*e+d] = at[2*(size_t)x.unknown[e]+d];
        VesPool_run(B->n, 4, ala_bend_way, &x, VesPool_share()); double was = energy; x.alpha = 1;
        for (int halving = 0; halving < 6; halving++, x.alpha *= .5) {
            VesPool_run(B->n, 4, ala_bend_try, &x, VesPool_share()); energy = ala_blocks_energy(arena, B, NULL);
            if (energy < was) { st->alpha = x.alpha; for (size_t i = 0; i < B->n; i++) st->stiff += x.stiff[i]; break; }
            energy = was;
        }
        if (!(st->alpha > 0)) for (size_t i = 0; i < B->n; i++) { size_t v0 = B->f->vertex_offset[B->chart[i]]; memcpy(B->f->uv+2*v0, x.was+2*v0, 2*ala_block_nv(B, i)*sizeof(double)); }
    }
    st->seconds = ves_clock_sec()-begin; Arena_restore(arena, mark); return energy;
}

/* every face's singular values now: the limits of the qualification's local step (ala_fix_relax); NULL when a face cannot be measured */
static double *ala_blocks_bounds(Arena_T arena, const AlaSystem *s, const double *uv)
{
    double *bounds = ARENA_ALLOC(arena, (s->nf ? 2*s->nf : 1)*sizeof *bounds);
    for (size_t t = 0; t < s->nf; t++) if (!ala_source_metric(s, uv, t, bounds+2*t, bounds+2*t+1)) return NULL;
    return bounds;
}

/* The layout of f's charts under sys, f->uv in place; again: they had settled before.  hot[] (by place in chart[]; NULL = all): only the neighbourhoods of marked
 * charts are solved, without a smooth step over the group, until a pass takes less than TOLERANCE of what those still hold.  0, or -1 with the layout as it was. */
static int ala_blocks_solve_hot(Arena_T arena, const AlaSystem *sys, AsmField *f, const size_t *chart, size_t n, int again, const uint8_t *hot, AlaSlimStats *st)
{
    double started = ves_clock_sec(); memset(st, 0, sizeof *st); st->unknowns = 2*sys->nv;
    AlaBlocks B; memset(&B, 0, sizeof B); B.sys = sys; B.f = f; B.chart = chart; B.n = n; B.firming = again; B.hot = hot;
    size_t hots = 0; for (size_t i = 0; hot && i < n; i++) hots += hot[i] != 0;
    if (ala_blocks_open(arena, &B)) return -1;
    double *fit = NULL, papyrus = 0, high[2] = {0, 0};   /* the pull on the height: scratch for its heights, and how far off they are */
    if (!hot && ala_level_weight > 0 && !ala_level_open(arena, &B.level, f, chart, n, ala_level_weight)) {
        fit = ARENA_ALLOC(arena, 7*B.level.n*sizeof *fit); ala_level_fit(&B.level, f, chart, n, fit); for (size_t v = 0; v < f->nv; v++) papyrus += f->mass[v];
        for (size_t i = 0; i < n; i++) high[0] += ala_level_chart(&B.level, f, chart[i]);
    }
    double energy = ala_blocks_energy(arena, &B, NULL); if (!isfinite(energy)) return -1;
    st->isometric = ala_blocks_isometric(&B); st->energy_before = energy; size_t states[3] = {0, 0, 0}, solved = 0, along = 0; int loud = sys->nv >= ASM_LAYER_SLIM_LOG_VERTICES, settled = again && !hot;   /* a chart that starts afresh lies as far off as in a first pass */
    if (hot && !hots) { st->energy_after = energy; st->converged = st->settled = 1; return 0; }   /* nothing to do */
    B.mean = ala_firm_mean(f); B.firm = ARENA_ALLOC(arena, (f->nf ? f->nf : 1)*sizeof *B.firm);
    for (int pass = 0; pass < ASM_LAYER_BLOCKS_PASSES && !st->converged; pass++) {
        Arena_Mark mark = Arena_save(arena); double begin = ves_clock_sec(), gap[2], moved = 0, work = 0, drop = 0; size_t in[3] = {0, 0, 0}, steps = 0, rounds = 0, rigid = 0;
        AlaBendStats bend; memset(&bend, 0, sizeof bend); double smooth = 0;
        if (!pass || !settled) {
            for (size_t t = 0; t < f->nf; t++) B.firm[t] = sys->weight ? sys->weight[t] : 1;
            if (pass) energy = ala_blocks_energy(arena, &B, NULL);
        }
        if (fit && pass) {   /* smooth steps as long as they bring much, each with the heights that fit best.  Not in the first pass: a rough start would bend the charts out of shape */
            double from = energy, most = 0; ala_level_fit(&B.level, f, chart, n, fit); energy = ala_blocks_energy(arena, &B, NULL);
            for (int k = 0; k < ASM_LAYER_LEVEL_STEPS; k++) {
                double was = energy; energy = ala_blocks_bend(arena, &B, energy, &bend); ala_level_fit(&B.level, f, chart, n, fit); energy = ala_blocks_energy(arena, &B, NULL);
                if (!(was-energy > ASM_LAYER_LEVEL_GAIN*most)) break; most = fmax(most, was-energy);
            }
            drop = smooth = from-energy;
        } else
        if (pass && !hot) drop = smooth = energy-ala_blocks_bend(arena, &B, energy, &bend);
        ala_blocks_divide(arena, &B, pass); if (B.blocks == 1) B.firming = 1;   /* no border to blame */
        for (size_t c = 0; c < B.colours; c++) {
            B.now = B.by_colour+B.colour_first[c]; size_t count = B.colour_first[c+1]-B.colour_first[c];
            VesPool_run(count, 1, ala_block_chunk, &B, VesPool_share());
            if (sys->nv >= 500000) arc_mark_at("blocks", pass+1, ASM_LAYER_BLOCKS_PASSES);
        }
        size_t skipped = 0; double held = 0;
        for (size_t b = 0; b < B.blocks; b++) {   /* each block counts what it gained with the weights it ended with: the sum is what the group gained */
            const AlaBlockOut *o = B.out+b; if (o->skipped) { skipped++; continue; }
            held += o->excess; in[o->state]++; states[o->state]++; steps += (size_t)o->steps; rounds += (size_t)o->rounds; rigid += o->along; moved = fmax(moved, o->moved); work += o->seconds; drop += o->drop;
        }
        solved += B.blocks-skipped; along += rigid; energy = ala_blocks_energy(arena, &B, gap); double isometric = ala_blocks_isometric(&B), excess = fmax(hot ? held : energy-isometric, 0);
        st->iterations = pass+1; st->max_move_last = moved; st->converged = drop <= ASM_LAYER_BLOCKS_TOLERANCE*excess && (B.firming || !(rigid+bend.stiff)) && (!fit || pass); int grew = B.firming;
        if (fit) { high[1] = 0; for (size_t i = 0; i < n; i++) high[1] += ala_level_chart(&B.level, f, chart[i]); }
        settled |= drop <= ASM_LAYER_BLOCKS_SETTLED*excess; if (rigid+bend.stiff && (gap[0] <= ASM_LAYER_BLOCKS_NEAR_VOX || settled)) B.firming = 1;
        if (loud) fprintf(stderr, "[layer blocks] %zu charts, %zu vertices%s, pass %d%s: %zu blocks in %zu colours, %zu solved, %zu with charts that kept their shape (%zu), %zu left as they were; %zu rounds, %zu steps; "
                          "E/E_iso %.6f, the excess fell by %.3g of itself (%.3g in the smooth step: %zu unknowns, %.3g of the way, %zu charts rigid, %.1f s), farthest %.3g vox; rms gap %.3f across the borders, %.3f inside; "
                          "%.1f s (%.1f s of work)\n", n, sys->nv, hot ? " around the charts that are outside" : again ? " again" : "", pass+1, grew ? " (firm)" : "", B.blocks, B.colours, in[1], in[2], rigid, in[0], rounds, steps, energy/fmax(isometric, 1e-300), excess > 0 ? drop/excess : 0,
                          excess > 0 ? smooth/excess : 0, bend.unknowns, bend.alpha, bend.stiff, bend.seconds, moved, gap[0], gap[1], ves_clock_sec()-begin, work);
        if (loud && fit) fprintf(stderr, "[layer level] the height is off by %.1f vox (rms), %.1f before the first pass\n", sqrt(high[1]/papyrus), sqrt(high[0]/papyrus));
        Arena_restore(arena, mark);
    }
    B.firm = NULL; energy = ala_blocks_energy(arena, &B, NULL);   /* as if nothing had been made firmer: comparable with energy_before */
    st->energy_after = energy; st->cap_stopped = !st->converged; st->settled = st->converged; st->seconds = ves_clock_sec()-started; st->source_ordinary_tried = !again;
#pragma omp critical(ala_blocks)
    {
        AlaBlocksTotal *z = &ala_blocks_total; z->groups++; z->again += again != 0; z->unfinished += !st->converged; z->failed += states[0] == solved; z->passes += (size_t)st->iterations; z->blocks += solved;
        if (fit) { ala_level_total.groups++; ala_level_total.area += papyrus; ala_level_total.before += high[0]; ala_level_total.after += high[1]; }
        z->free_stood += states[1]; z->along += states[2]; z->kept += states[0]; z->charts_along += along; z->seconds += st->seconds;
    }
    return states[0] == solved ? -1 : 0;
}
static int ala_blocks_solve(Arena_T arena, const AlaSystem *sys, AsmField *f, const size_t *chart, size_t n, int again, AlaSlimStats *st)
{ return ala_blocks_solve_hot(arena, sys, f, chart, n, again, NULL, st); }

typedef struct AlaBlocksMark { const AsmField *f; const size_t *chart; uint8_t *hot; } AlaBlocksMark;
static void ala_blocks_mark(void *context, size_t begin, size_t end, int slot)
{ AlaBlocksMark *x = context; (void)slot; for (size_t i = begin; i < end; i++) x->hot[i] = (uint8_t)!apa_chart_metric(x->f, x->chart[i]); }

/* The free stage's solve of a large piece: around the charts that are outside their certificate, those marked in fresh[] (by chart; they start from their own leaf
 * again) and both charts of every joined seam that fails.  The rule for faces outside is the free solve's: they weigh more after every round. */
static int ala_blocks_free(Arena_T arena, const AlaSystem *sys, AsmField *f, const uint8_t *active, const size_t *chart, size_t n, const uint8_t *fresh, AlaSlimStats *st)
{
    size_t nc = f->run->n_charts, *at = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *at); uint8_t *hot = ARENA_CALLOC(arena, n ? n : 1, 1); AlaBlocksMark x = {f, chart, hot};
    for (size_t c = 0; c < nc; c++) at[c] = SIZE_MAX;
    for (size_t i = 0; i < n; i++) if (chart[i] < nc) at[chart[i]] = i; else return -1;
    VesPool_run(n, 16, ala_blocks_mark, &x, VesPool_share());
    for (size_t i = 0; fresh && i < n; i++) hot[i] |= fresh[chart[i]] != 0;
    for (size_t s = 0; s < f->n_seams; s++) if (active[s]) {
        AsmSeamMeasure m; AsmField_seam(f, s, f->uv, &m); size_t a = at[f->seams[s].a], b = at[f->seams[s].b]; if (m.pass) continue;
        if (a != SIZE_MAX) hot[a] = 1;
        if (b != SIZE_MAX) hot[b] = 1;
    }
    AlaSystem plain = *sys; plain.weight = NULL;   /* as in the engine's free solve every face starts with its own area, not with the qualification's weights */
    return ala_blocks_solve_hot(arena, &plain, f, chart, n, 1, hot, st);
}

/* (2026-12-25, vesuvius-c-a0; EXPERIMENT, off) VESUVIUS_LAYER_FINISH=<file>: from the moment this file exists the case begins no further round of the qualification
 * (the one it is about to begin is the closing one) and no further attempt on a piece outside the certificate, and writes its layout as it stands.  It ends a long
 * run without losing it; what is left undone is counted as always. */
static int ala_finish_asked(const char *instead)
{
    const char *path = getenv("VESUVIUS_LAYER_FINISH"); FILE *fp = path && path[0] ? fopen(path, "rb") : NULL; if (!fp) return 0;
    fclose(fp); fprintf(stderr, "[layer assembly] asked to finish (VESUVIUS_LAYER_FINISH): %s\n", instead); return 1;
}
