/* asm_layer_outward.inc -- (2026-12-26, vesuvius-c-a0; EXPERIMENT, off by default) which side of a patch is its outer one; part of asm_layer_place.inc.
 *
 * PLACE reads the outer side of a patch off its own normal: the side that faces away from the scroll's axis (o = the mean of normal . direction from the axis).  A scroll that was
 * crushed flat has no such side where its sheets run towards the axis, and the wrong one where a fold leans over; the layer pairs there say nothing, or the opposite of what is.
 * PHerc0211's test box: 23% of the pairs without an outer side, and of all pairs 4.1% in the wrong order even in the best numbering.
 *
 * VESUVIUS_LAYER_OUTWARD="u[,w]" hands the side on along the sheets.  One linear least-squares solve for a value x a patch, which then takes o's place (its sign: the outer side, its size: how surely):
 *     sum over joins (x_a - s x_b)^2  +  w * sum over pairs h (x_a - s x_b)^2  +  u * sum over patches g (x_c - o_c)^2  ->  least
 * s = whether the two normals agree (a join: at its matched points; a pair: as relate found it), h = its hits over 50 up to 1, g = the patch's area over the mean area.  (.02,.03) on the same box:
 * 5% of the pairs without a side, 0.4% in the wrong order, joins the numbering refuses 1,489 -> 1,243.  Where the sheets lie squarely around the axis (PHerc0139) nothing changes.
 *
 * The matrix is diagonally dominant with couplings of either sign.  Solved by conjugate gradients from x = o, preconditioned by one W-cycle of aggregation multigrid: patches are put together by their
 * strongest coupling, turned to one side as they are (twice a level), coarse matrices are Galerkin's, damped Jacobi before and after, TAUCS at the coarsest.  The same bytes for any number of workers. */

#define ALA_OUTWARD_PAIRS .03          /* w unless given */
#define ALA_OUTWARD_LEVELS 40
#define ALA_OUTWARD_COARSE 2000        /* unknowns that go straight to TAUCS */
#define ALA_OUTWARD_DAMP .6            /* of the Jacobi sweeps; under 1 for a diagonally dominant matrix */
#define ALA_OUTWARD_TOLERANCE 1e-9     /* residual over right-hand side */
#define ALA_OUTWARD_STEPS 1000         /* more is a failure, never a result */
#define ALA_OUTWARD_BLOCK 4096         /* rows that are summed together, whatever the workers */
#define ALA_OUTWARD_HITS 50.0
typedef struct AlaOutward { double u, w; size_t patches, turned, unsure, now_unsure, pairs; double area, turned_area, seconds; int levels, steps; } AlaOutward;   /* the settings; then the last solve: patches that face the other way than the radius says; pairs without an outer side by the radius, and now */
static AlaOutward ala_outward;

/* "u" or "u,w": u over 0 up to 100, w 0 to 100; "0" or nothing: off.  0, or -1 (and off) for anything else */
static int ala_outward_read(const char *env)
{
    char *end = NULL; memset(&ala_outward, 0, sizeof ala_outward); if (!env || !*env) return 0;
    double u = strtod(env, &end), w = ALA_OUTWARD_PAIRS; if (end == env || !(u >= 0) || u > 100) return -1;
    if (*end == ',') { const char *next = end+1; w = strtod(next, &end); if (end == next || !(w >= 0) || w > 100) return -1; }
    if (*end) return -1;
    ala_outward.u = u; ala_outward.w = w; return 0;
}

/* a symmetric matrix: diag, and off its diagonal -val[k] at (i, col[k]), k from row[i] to row[i+1]; up/turn: the unknown of the next level a row goes into, and whether it is turned over there */
typedef struct AlaOutwardLevel { size_t n; size_t *row; int32_t *col; double *val, *diag, *b, *x, *r; int32_t *up; int8_t *turn; } AlaOutwardLevel;
typedef struct AlaOutwardGrid { int levels, workers; AlaOutwardLevel at[ALA_OUTWARD_LEVELS]; SparseFactor_T last; } AlaOutwardGrid;

static void ala_outward_room(Arena_T arena, AlaOutwardLevel *L, size_t n, size_t entries)
{
    memset(L, 0, sizeof *L); L->n = n; L->row = ARENA_CALLOC(arena, n+2, sizeof *L->row); L->col = ARENA_ALLOC(arena, (entries+1)*sizeof *L->col); L->val = ARENA_ALLOC(arena, (entries+1)*sizeof *L->val); L->diag = ARENA_CALLOC(arena, n+1, sizeof *L->diag);
    L->b = ARENA_CALLOC(arena, n+1, sizeof *L->b); L->x = ARENA_CALLOC(arena, n+1, sizeof *L->x); L->r = ARENA_CALLOC(arena, n+1, sizeof *L->r); L->up = ARENA_ALLOC(arena, (n+1)*sizeof *L->up); L->turn = ARENA_ALLOC(arena, n+1);
}

/* r = b - A x */
static void ala_outward_rest(const AlaOutwardLevel *L, const double *b, const double *x, double *r, int workers)
{
    int n = (int)L->n, i = 0;
#pragma omp parallel for schedule(static) num_threads(workers) if (n > ALA_OUTWARD_BLOCK)
    for (i = 0; i < n; i++) { double s = b[i]-L->diag[i]*x[i]; for (size_t k = L->row[i]; k < L->row[i+1]; k++) s += L->val[k]*x[L->col[k]]; r[i] = s; }
}
static double ala_outward_dot(size_t n, const double *a, const double *b, double *part, int workers)
{
    int blocks = (int)((n+ALA_OUTWARD_BLOCK-1)/ALA_OUTWARD_BLOCK), k = 0; double sum = 0;
#pragma omp parallel for schedule(static) num_threads(workers) if (blocks > 1)
    for (k = 0; k < blocks; k++) { double s = 0; size_t to = ((size_t)k+1)*ALA_OUTWARD_BLOCK; if (to > n) to = n; for (size_t i = (size_t)k*ALA_OUTWARD_BLOCK; i < to; i++) s += a[i]*b[i]; part[k] = s; }
    for (k = 0; k < blocks; k++) sum += part[k];
    return sum;
}

/* the rows of L two by two, each with the free neighbour it is coupled to most strongly: L->up, L->turn; returns how many there are then */
static size_t ala_outward_match(AlaOutwardLevel *L)
{
    size_t next = 0; for (size_t i = 0; i < L->n; i++) L->up[i] = -1;
    for (size_t i = 0; i < L->n; i++) {
        if (L->up[i] >= 0) continue;
        int32_t mate = -1; double most = 0, sign = 1;
        for (size_t k = L->row[i]; k < L->row[i+1]; k++) { int32_t j = L->col[k]; double v = fabs(L->val[k]); if ((size_t)j != i && L->up[j] < 0 && (v > most || (mate >= 0 && !(v < most) && j < mate))) { most = v; mate = j; sign = L->val[k]; } }
        L->up[i] = (int32_t)next; L->turn[i] = 1; if (mate >= 0) { L->up[mate] = (int32_t)next; L->turn[mate] = (int8_t)(sign < 0 ? -1 : 1); }
        next++;
    }
    return next;
}

/* C = P' L P for the rows as ala_outward_match put them together */
static void ala_outward_coarse(Arena_T arena, const AlaOutwardLevel *L, size_t n, AlaOutwardLevel *C)
{
    ala_outward_room(arena, C, n, L->row[L->n]); Arena_Mark mark = Arena_save(arena); size_t *first = ARENA_CALLOC(arena, n+2, sizeof *first), *seen = ARENA_CALLOC(arena, n+1, sizeof *seen), at = 0; int32_t *order = ARENA_ALLOC(arena, (L->n+1)*sizeof *order);
    for (size_t i = 0; i < L->n; i++) first[L->up[i]+1]++;
    for (size_t c = 0; c < n; c++) first[c+1] += first[c];
    for (size_t i = 0; i < L->n; i++) order[first[L->up[i]]++] = (int32_t)i;
    for (size_t c = n; c > 0; c--) first[c] = first[c-1];
    first[0] = 0;
    for (size_t c = 0; c < n; c++) {
        C->row[c] = at;
        for (size_t q = first[c]; q < first[c+1]; q++) {
            size_t i = (size_t)order[q]; C->diag[c] += L->diag[i];
            for (size_t k = L->row[i]; k < L->row[i+1]; k++) {
                size_t j = (size_t)L->col[k], d = (size_t)L->up[j]; double v = L->val[k]*L->turn[i]*L->turn[j];
                if (d == c) { C->diag[c] -= v; continue; }                                                /* both halves of an inner coupling come by, so this takes it off twice */
                if (seen[d] > C->row[c]) C->val[seen[d]-1] += v; else { C->col[at] = (int32_t)d; C->val[at++] = v; seen[d] = at; }
            }
        }
    }
    C->row[n] = at; Arena_restore(arena, mark);
}

/* all levels below G->at[0], and the factor of the last.  0, or -1 when TAUCS refused it */
static int ala_outward_build(Arena_T arena, AlaOutwardGrid *G)
{
    for (G->levels = 1; G->at[G->levels-1].n > ALA_OUTWARD_COARSE && G->levels < ALA_OUTWARD_LEVELS; G->levels++) {
        AlaOutwardLevel *L = G->at+G->levels-1, half, C; size_t n = ala_outward_match(L); ala_outward_coarse(arena, L, n, &half); n = ala_outward_match(&half);
        if (n*10 > L->n*9) break;                                                                         /* hardly a coupling left: sparse enough for TAUCS */
        ala_outward_coarse(arena, &half, n, &C); G->at[G->levels] = C;
        for (size_t i = 0; i < L->n; i++) { L->turn[i] = (int8_t)(L->turn[i]*half.turn[L->up[i]]); L->up[i] = half.up[L->up[i]]; }
    }
    const AlaOutwardLevel *L = G->at+G->levels-1; Arena_Mark mark = Arena_save(arena); size_t nt = 0, room = L->n+L->row[L->n]+1; int *r = ARENA_ALLOC(arena, room*sizeof *r), *c = ARENA_ALLOC(arena, room*sizeof *c); double *v = ARENA_ALLOC(arena, room*sizeof *v);
    for (size_t i = 0; i < L->n; i++) { r[nt] = c[nt] = (int)i; v[nt++] = L->diag[i]; for (size_t k = L->row[i]; k < L->row[i+1]; k++) if ((size_t)L->col[k] < i) { r[nt] = (int)i; c[nt] = L->col[k]; v[nt++] = -L->val[k]; } }
    int rc = Sparse_factor_spd((int)L->n, (int)nt, r, c, v, &G->last); Arena_restore(arena, mark); return rc ? -1 : 0;
}

/* at[k].x = one W-cycle for A x = at[k].b, from nothing.  0, or -1 */
static int ala_outward_cycle(AlaOutwardGrid *G, int k)
{
    AlaOutwardLevel *L = G->at+k; int n = (int)L->n, i = 0, workers = G->workers; if (k == G->levels-1) return Sparse_factor_solve(G->last, L->b, L->x) ? -1 : 0;
#pragma omp parallel for schedule(static) num_threads(workers) if (n > ALA_OUTWARD_BLOCK)
    for (i = 0; i < n; i++) L->x[i] = ALA_OUTWARD_DAMP*L->b[i]/L->diag[i];
    AlaOutwardLevel *C = L+1;
    for (int visit = 0; visit < 2; visit++) {
        ala_outward_rest(L, L->b, L->x, L->r, workers); memset(C->b, 0, C->n*sizeof *C->b);
        for (i = 0; i < n; i++) C->b[L->up[i]] += L->turn[i]*L->r[i];
        if (ala_outward_cycle(G, k+1)) return -1;
#pragma omp parallel for schedule(static) num_threads(workers) if (n > ALA_OUTWARD_BLOCK)
        for (i = 0; i < n; i++) L->x[i] += L->turn[i]*C->x[L->up[i]];
        if (k+1 == G->levels-1) break;                                                                    /* solved exactly: nothing left to visit it for */
    }
    ala_outward_rest(L, L->b, L->x, L->r, workers);
#pragma omp parallel for schedule(static) num_threads(workers) if (n > ALA_OUTWARD_BLOCK)
    for (i = 0; i < n; i++) L->x[i] += ALA_OUTWARD_DAMP*L->r[i]/L->diag[i];
    return 0;
}

/* x (in: a start) of  sum_e |w_e| (x_a - sign(w_e) x_b)^2 + sum_c g_c (x_c - o_c)^2 -> least; g > 0.  0, or -1: no such solution within ALA_OUTWARD_STEPS */
static int ala_outward_solve(Arena_T arena, size_t n, size_t m, const int32_t *a, const int32_t *b, const double *w, const double *g, const double *o, double *x, int workers, int *levels, int *steps)
{
    *levels = *steps = 0; if (!n) return 0;
    if (n > INT32_MAX/2 || m > INT32_MAX/4) return -1;
    Arena_Mark mark = Arena_save(arena); AlaOutwardGrid *G = ARENA_CALLOC(arena, 1, sizeof *G); G->workers = workers > 0 ? workers : 1; AlaOutwardLevel *L = G->at; ala_outward_room(arena, L, n, 2*m); int rc = 0;
    for (size_t e = 0; e < m; e++) if (a[e] != b[e]) { L->row[a[e]+1]++; L->row[b[e]+1]++; L->diag[a[e]] += fabs(w[e]); L->diag[b[e]] += fabs(w[e]); }
    for (size_t i = 0; i < n; i++) { L->row[i+1] += L->row[i]; L->diag[i] += g[i]; }
    size_t *at = ARENA_ALLOC(arena, (n+1)*sizeof *at); memcpy(at, L->row, n*sizeof *at);
    for (size_t e = 0; e < m; e++) if (a[e] != b[e]) { L->col[at[a[e]]] = b[e]; L->val[at[a[e]]++] = w[e]; L->col[at[b[e]]] = a[e]; L->val[at[b[e]]++] = w[e]; }
    double *rhs = ARENA_ALLOC(arena, (n+1)*sizeof *rhs), *r = ARENA_ALLOC(arena, (n+1)*sizeof *r), *p = ARENA_CALLOC(arena, n+1, sizeof *p), *q = ARENA_ALLOC(arena, (n+1)*sizeof *q), *part = ARENA_ALLOC(arena, (n/ALA_OUTWARD_BLOCK+2)*sizeof *part), *none = ARENA_CALLOC(arena, n+1, sizeof *none);
    for (size_t i = 0; i < n; i++) rhs[i] = g[i]*o[i];
    rc = ala_outward_build(arena, G); *levels = G->levels; workers = G->workers;
    double whole = ala_outward_dot(n, rhs, rhs, part, workers), rz = 0; if (!rc) ala_outward_rest(L, rhs, x, r, workers);
    while (!rc && ala_outward_dot(n, r, r, part, workers) > ALA_OUTWARD_TOLERANCE*ALA_OUTWARD_TOLERANCE*whole) {
        if (++*steps > ALA_OUTWARD_STEPS) { rc = -1; break; }
        memcpy(L->b, r, n*sizeof *r); if (ala_outward_cycle(G, 0)) { rc = -1; break; }
        double now = ala_outward_dot(n, r, L->x, part, workers), beta = *steps > 1 ? now/rz : 0; rz = now; if (!(rz > 0)) { rc = -1; break; }
        for (size_t i = 0; i < n; i++) p[i] = L->x[i]+beta*p[i];
        ala_outward_rest(L, none, p, q, workers); double curve = -ala_outward_dot(n, p, q, part, workers); if (!(curve > 0)) { rc = -1; break; }   /* q = -A p */
        for (size_t i = 0; i < n; i++) { x[i] += rz/curve*p[i]; r[i] += rz/curve*q[i]; }
    }
    if (G->last) Sparse_factor_free(&G->last);
    Arena_restore(arena, mark); return rc;
}

/* out[] of every patch, in: by the radius, out: handed on.  0, or -1 (out as it was) */
static int ala_outward_hand_on(Arena_T arena, const AsmRun *run, const uint8_t *mask, const uint8_t *allowed, int workers, double *out)
{
    double started = ves_clock_sec(); size_t nc = run->n_charts, m = 0; Arena_Mark mark = Arena_save(arena); AlaOutward *st = &ala_outward; double u = st->u, w = st->w; memset(st, 0, sizeof *st); st->u = u; st->w = w;
    int32_t *a = ARENA_ALLOC(arena, (run->n_rels+run->n_layers+1)*sizeof *a), *b = ARENA_ALLOC(arena, (run->n_rels+run->n_layers+1)*sizeof *b); double *weight = ARENA_ALLOC(arena, (run->n_rels+run->n_layers+1)*sizeof *weight), *g = ARENA_ALLOC(arena, (nc+1)*sizeof *g), *x = ARENA_ALLOC(arena, (nc+1)*sizeof *x);
    for (size_t i = 0; i < run->n_rels; i++) {
        const AsmRelation *r = run->rels+i; if ((allowed && !allowed[i]) || ala_class(run, r, mask) < 0) continue;
        const AsmChart *A = run->charts+r->a, *B = run->charts+r->b; const AsmCorr *c = run->corr+r->corr_first; double sum = 0; if (!A->nrm || !B->nrm) continue;
        for (int32_t k = 0; k < r->corr_count; k += (r->corr_count+7)/8) if (c[k].va >= 0 && c[k].vb >= 0 && (size_t)c[k].va < A->nv && (size_t)c[k].vb < B->nv) { const float *p = A->nrm+3*c[k].va, *q = B->nrm+3*c[k].vb; sum += (double)p[0]*q[0]+(double)p[1]*q[1]+(double)p[2]*q[2]; }
        if (sum > 0 || sum < 0) { a[m] = r->a; b[m] = r->b; weight[m++] = sum < 0 ? -1 : 1; }
    }
    if (w > 0) for (size_t i = 0; i < run->n_layers; i++) {
        const AsmLayerPair *l = run->layers+i; if (!ala_stack_pair(run, l, mask) || l->count < 5 || !l->nsign) continue;
        a[m] = l->a; b[m] = l->b; weight[m++] = (l->nsign < 0 ? -1 : 1)*w*(l->count < ALA_OUTWARD_HITS ? l->count/ALA_OUTWARD_HITS : 1);
    }
    for (size_t c = 0; c < nc; c++) if (mask[c]) { st->area += run->charts[c].area3d; st->patches++; }
    double mean = st->patches && st->area > 0 ? st->area/(double)st->patches : 1;
    for (size_t c = 0; c < nc; c++) { double s = mask[c] ? run->charts[c].area3d/mean : 1; g[c] = u*(s > 1e-3 ? s : 1e-3); x[c] = out[c]; }
    int rc = ala_outward_solve(arena, nc, m, a, b, weight, g, out, x, workers, &st->levels, &st->steps);
    for (size_t i = 0; !rc && i < run->n_layers; i++) {
        const AsmLayerPair *l = run->layers+i; if (!ala_stack_pair(run, l, mask)) continue;
        double t = l->nsign < 0 ? -1 : 1, was = l->nsign ? (out[l->a]+t*out[l->b])/2 : out[l->a], is = l->nsign ? (x[l->a]+t*x[l->b])/2 : x[l->a]; st->pairs++; st->unsure += !(fabs(was) >= ALA_PLACE_SURE_SIDE); st->now_unsure += !(fabs(is) >= ALA_PLACE_SURE_SIDE);
    }
    if (!rc) for (size_t c = 0; c < nc; c++) { if (mask[c] && x[c]*out[c] < 0) { st->turned++; st->turned_area += run->charts[c].area3d; } out[c] = x[c]; }
    Arena_restore(arena, mark); st->seconds = ves_clock_sec()-started; return rc;
}
