/* asm_grow_windows.inc -- the grow-join keeps the windows of one sheet apart.
 * (2026-12-25, vesuvius-c-a0; EXPERIMENT, only after asm_sheet_windows.inc has cut a sheet)
 *
 * The windows of a large sheet lie edge to edge, so every join test would pass and the rounds would put the sheet together again, whole and
 * bent.  The rule: two windows of one sheet are never in one group, neither by a join of their own nor through a third piece.  Which pieces
 * are windows of one sheet follows from the joins marked ASM_REL_WINDOW alone, so a run resumed from a checkpoint knows it too.  A window
 * may take in any other piece, and the windows of two sheets that continue each other may join.
 * Without a marked join nothing here does anything. */

typedef struct AgwMarks {
    int32_t *sheet, *next, *head, *tail;   /* a piece: its sheet (-1: no window) and the next window of its group; a group: its first and last */
    size_t windows;                        /* pieces that are windows; 0: nothing marked, no arrays */
    /* the whole sheet behind a window (agw_frames); NULL: the windows are only kept apart */
    AgjMotion *base;                       /* a window: from its piece's own frame, where `motion` starts, into its sheet's frame */
    int32_t *first, *peer; uint8_t *framed;   /* a sheet: its first window; a window: the sheet's next one, and whether base holds */
    double *box;                           /* a group with windows: its source cells' box u0 u1 v0 v1 in its current frame, vox */
    const AgjCells *src; AgjCells *own;    /* the source cells by group: the join step's, or this pass's own */
    const AgjMotion *motion; const size_t *group;
    size_t n_pieces, merges;               /* merges: how often a group with windows has changed */
} AgwMarks;

static size_t agw_refused;                 /* pairs refused by the rule, over the rounds of a run */
static size_t agw_covered;                 /* ... and because the sheet shows the place in another window */

static void agw_free(AgwMarks *w)
{
    if (w->own) for (size_t g = 0; g < w->n_pieces; g++) free(w->own[g].k);
    free(w->own); free(w->base); free(w->first); free(w->framed); free(w->box); free(w->sheet); memset(w, 0, sizeof *w);
}

static void agw_append(AgwMarks *w, size_t group, int32_t first, int32_t last)
{
    if (first < 0) return;
    if (w->head[group] < 0) w->head[group] = first; else w->next[w->tail[group]] = first;
    w->tail[group] = last;
}

static int agw_marks(const AsmRun *run, const int32_t *piece_of, size_t n_pieces, const size_t *group, AgwMarks *w)
{
    memset(w, 0, sizeof *w); size_t first = 0; while (first < run->n_rels && !(run->rels[first].flags & ASM_REL_WINDOW)) first++;
    if (first == run->n_rels || !n_pieces || n_pieces > (size_t)INT32_MAX) return 0;
    size_t *root = malloc(n_pieces*sizeof *root); w->sheet = malloc(4*n_pieces*sizeof *w->sheet);
    if (!root || !w->sheet) { free(root); agw_free(w); return -1; }
    w->next = w->sheet+n_pieces; w->head = w->next+n_pieces; w->tail = w->head+n_pieces;
    for (size_t p = 0; p < n_pieces; p++) { root[p] = p; w->sheet[p] = w->next[p] = w->head[p] = w->tail[p] = -1; }
    for (size_t i = first; i < run->n_rels; i++) {
        const AsmRelation *r = run->rels+i; if (!(r->flags & ASM_REL_WINDOW)) continue;
        int32_t a = piece_of[r->a], b = piece_of[r->b]; if (a < 0 || b < 0 || a == b) continue;
        size_t x = apr_root(root, (size_t)a), y = apr_root(root, (size_t)b); if (x != y) root[x > y ? x : y] = x < y ? x : y;
        w->sheet[a] = w->sheet[b] = 0;
    }
    for (size_t p = 0; p < n_pieces; p++) if (w->sheet[p] >= 0) {
        w->sheet[p] = (int32_t)apr_root(root, p); w->windows++; agw_append(w, group[p], (int32_t)p, (int32_t)p);
    }
    free(root); if (!w->windows) agw_free(w);
    return 0;
}

/* 1 when the groups ga and gb hold windows of one sheet */
static int agw_same_sheet(const AgwMarks *w, size_t ga, size_t gb)
{
    if (!w || !w->windows) return 0;
    for (int32_t a = w->head[ga]; a >= 0; a = w->next[a]) for (int32_t b = w->head[gb]; b >= 0; b = w->next[b]) if (w->sheet[a] == w->sheet[b]) return 1;
    return 0;
}

/* group `gone` has gone into group `kept` */
static void agw_merge(AgwMarks *w, size_t kept, size_t gone)
{
    if (!w->windows) return;
    w->merges += w->head[kept] >= 0 || w->head[gone] >= 0;
    if (w->head[gone] < 0) return;
    agw_append(w, kept, w->head[gone], w->tail[gone]); w->head[gone] = w->tail[gone] = -1;
}

/* How many groups hold two windows of one sheet (none, by the rule) */
static size_t agw_broken(const AgwMarks *w, size_t n_pieces)
{
    size_t broken = 0;
    for (size_t g = 0; w->windows && g < n_pieces; g++) {
        int two = 0;
        for (int32_t a = w->head[g]; a >= 0 && !two; a = w->next[a]) for (int32_t b = w->next[a]; b >= 0 && !two; b = w->next[b]) two = w->sheet[a] == w->sheet[b];
        broken += (size_t)two;
    }
    return broken;
}

/* ---- THE WHOLE SHEET BEHIND A WINDOW -----------------------------------------------------------------------------------------
 * A cut sheet loses what kept wrong pieces away from it: the overlap test.  A piece of the next layer that fits a window's rim would have
 * lain over another part of the whole sheet, and the test refused it; the window alone knows nothing of that part.  Measured with the answer
 * key on an 8^3 box of PHerc0139: 3.9% of the papyrus on a neighbouring turn when the sheets grow whole, 16.0% when they grow as windows and
 * are put together again (five windows joined to windows of the next layer, and hundreds of small pieces lying on the next window's papyrus).
 * So the join of a group with windows is also tested against its sheets' other windows.  Where they lie follows from the cut itself: its
 * joins hold the same points on both sides, and one rigid motion per window brings all of a sheet's cuts together (least squares, begun from
 * the tree of the longest cuts).  The other group's source cells, moved there, may cover the sheet's by no more than the join's own overlap
 * bound.  A cell counts only where the sheet reaches past it by the seam band on four sides, so pieces that merely touch never count.  Two
 * groups that a third one already holds together, by windows of the sheets of both, stay apart like windows of one sheet.
 * ASM_GJ_WINDOW_SHEETS 0 or VESUVIUS_GJ_WINDOW_SHEETS=0: windows are only kept apart, as before. */
#ifndef ASM_GJ_WINDOW_SHEETS
#define ASM_GJ_WINDOW_SHEETS 1
#endif
#define AGW_SETTLED_VOX 0.01               /* the motions of a sheet's windows are done when none moves farther in a sweep */
#define AGW_SWEEPS 1000

static int agw_sheets_on(void) { const char *v = getenv("VESUVIUS_GJ_WINDOW_SHEETS"); return v && *v ? strcmp(v, "0") != 0 : ASM_GJ_WINDOW_SHEETS; }

/* the cut between two windows: sums over its points, x = sum b_i a_k at [2 i + k] */
typedef struct AgwCut { int32_t a, b; double n, pa[2], pb[2], x[4]; } AgwCut;

static int agw_cut_cmp(const void *x, const void *y)
{
    const AgwCut *a = x, *b = y;
    return a->a != b->a ? (a->a > b->a)-(a->a < b->a) : (a->b > b->b)-(a->b < b->b);
}

/* sums for one window's motion: p its own points, q where the others put them */
typedef struct AgwFit { double n, p[2], q[2], x[4]; } AgwFit;

static void agw_fit_add(AgwFit *f, const AgwCut *c, int side_b, const AgjMotion *other)
{
    const double *p = side_b ? c->pb : c->pa, *o = side_b ? c->pa : c->pb; const double R[2][2] = {{other->c, -other->s}, {other->s, other->c}}, t[2] = {other->tx, other->ty};
    f->n += c->n;
    for (int i = 0; i < 2; i++) {
        f->p[i] += p[i]; f->q[i] += R[i][0]*o[0]+R[i][1]*o[1]+c->n*t[i];
        for (int j = 0; j < 2; j++) for (int k = 0; k < 2; k++) f->x[2*i+j] += R[j][k]*(side_b ? c->x[2*i+k] : c->x[2*k+i]);
        for (int j = 0; j < 2; j++) f->x[2*i+j] += p[i]*t[j];
    }
}

/* the rigid motion p -> q best in least squares; wide (nullable): how far the points reach from their middle, rms */
static AgjMotion agw_fit_motion(const AgwFit *f, double *wide)
{
    double cp[2] = {f->p[0]/f->n, f->p[1]/f->n}, cq[2] = {f->q[0]/f->n, f->q[1]/f->n}, C[4]; AgjMotion m = agj_identity();
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) C[2*i+j] = f->x[2*i+j]-f->n*cp[i]*cq[j];
    double dot = C[0]+C[3], cross = C[1]-C[2], th = atan2(cross, dot); m.c = cos(th); m.s = sin(th);
    m.tx = cq[0]-(m.c*cp[0]-m.s*cp[1]); m.ty = cq[1]-(m.s*cp[0]+m.c*cp[1]); if (wide) *wide = sqrt(hypot(dot, cross)/f->n);
    return m;
}

/* from the current frame of a window's group into its sheet's frame */
static AgjMotion agw_now(const AgwMarks *w, int32_t p) { AgjMotion back = agj_inverse(w->motion+p); return agj_compose(w->base+p, &back); }

static void agw_box_scan(const AgjCells *c, double box[4])
{
    const double h = ASM_JOIN_CELL_VOX; long i0 = LONG_MAX, i1 = LONG_MIN, j0 = LONG_MAX, j1 = LONG_MIN;
    for (size_t k = 0; k < c->n; k++) {
        long i = agj_key_i(c->k[k]), j = agj_key_j(c->k[k]);
        if (i < i0) i0 = i;
        if (i > i1) i1 = i;
        if (j < j0) j0 = j;
        if (j > j1) j1 = j;
    }
    if (!c->n) { box[0] = box[2] = INFINITY; box[1] = box[3] = -INFINITY; return; }
    box[0] = (double)i0*h; box[1] = ((double)i1+1)*h; box[2] = (double)j0*h; box[3] = ((double)j1+1)*h;
}

static void agw_box_moved(const double box[4], const AgjMotion *m, double out[4])
{
    out[0] = out[2] = INFINITY; out[1] = out[3] = -INFINITY; if (!(box[0] <= box[1])) return;
    for (int k = 0; k < 4; k++) {
        double p[2] = {box[k & 1], box[2+(k >> 1)]}, q[2]; agj_apply(m, p, q);
        out[0] = fmin(out[0], q[0]); out[1] = fmax(out[1], q[0]); out[2] = fmin(out[2], q[1]); out[3] = fmax(out[3], q[1]);
    }
}

/* before `gone`'s cells go into `kept`'s, moved by m (NULL: the kept group's cells are measured afresh, for a merge that also bends it) */
static void agw_box_merge(AgwMarks *w, size_t kept, size_t gone, const AgjMotion *m)
{
    if (!w->windows || !w->box || (w->head[kept] < 0 && w->head[gone] < 0)) return;
    double *k = w->box+4*kept, g[4], q[4]; if (!m) { agw_box_scan(w->src+kept, k); return; }
    if (w->head[kept] < 0) agw_box_scan(w->src+kept, k);
    if (w->head[gone] < 0) agw_box_scan(w->src+gone, g); else memcpy(g, w->box+4*gone, sizeof g);
    agw_box_moved(g, m, q); k[0] = fmin(k[0], q[0]); k[1] = fmax(k[1], q[1]); k[2] = fmin(k[2], q[2]); k[3] = fmax(k[3], q[3]);
}

/* Where every window lies in its sheet, from the cut joins' points as the charts lie now.  0: done or nothing to do, -1: no memory. */
static int agw_frames(const AsmRun *run, const int32_t *piece_of, size_t n_pieces, const size_t *group, const AgjMotion *motion, const AgjCells *src,
                      AgwMarks *w, int round)
{
    if (!w->windows || !agw_sheets_on()) return 0;
    size_t cap = 0, n = 0, m = 0, sheets = 0, left = 0, sweeps = 0, late = 0; int rc = -1;
    for (size_t i = 0; i < run->n_rels; i++) cap += (run->rels[i].flags & ASM_REL_WINDOW) != 0;
    AgwCut *cut = calloc(cap ? cap : 1, sizeof *cut); int32_t *win = malloc(n_pieces*sizeof *win); AgjMotion *at = malloc(n_pieces*sizeof *at);
    w->base = malloc(n_pieces*sizeof *w->base); w->first = malloc(2*n_pieces*sizeof *w->first); w->framed = calloc(n_pieces, 1); w->box = malloc(4*n_pieces*sizeof *w->box);
    w->n_pieces = n_pieces; w->group = group; w->motion = motion; w->src = src;
    if (!cut || !win || !at || !w->base || !w->first || !w->framed || !w->box) goto done;
    w->peer = w->first+n_pieces; for (size_t p = 0; p < n_pieces; p++) w->first[p] = w->peer[p] = -1;
    for (size_t i = 0; i < run->n_rels; i++) {                              /* the cuts, point by point */
        const AsmRelation *r = run->rels+i; if (!(r->flags & ASM_REL_WINDOW) || r->corr_count <= 0 || r->corr_first < 0) continue;
        int32_t a = piece_of[r->a], b = piece_of[r->b]; const AsmChart *ca = run->charts+r->a, *cb = run->charts+r->b;
        if (a < 0 || b < 0 || a == b || !ca->placed_uv || !cb->placed_uv) continue;
        int turn = a > b; AgwCut *c = cut+n; c->a = turn ? b : a; c->b = turn ? a : b;
        for (int32_t k = 0; k < r->corr_count; k++) {
            const AsmCorr *q = run->corr+(size_t)r->corr_first+(size_t)k; if (q->va < 0 || q->vb < 0 || (size_t)q->va >= ca->nv || (size_t)q->vb >= cb->nv) continue;
            const double *x = ca->placed_uv+2*(size_t)q->va, *y = cb->placed_uv+2*(size_t)q->vb, *pa = turn ? y : x, *pb = turn ? x : y;
            if (!isfinite(x[0]+x[1]+y[0]+y[1])) continue;
            c->n += 1; for (int d = 0; d < 2; d++) { c->pa[d] += pa[d]; c->pb[d] += pb[d]; for (int e = 0; e < 2; e++) c->x[2*d+e] += pb[d]*pa[e]; }
        }
        if (c->n > 0) n++; else memset(c, 0, sizeof *c);
    }
    qsort(cut, n, sizeof *cut, agw_cut_cmp);
    for (size_t i = 0; i < n; i++) {
        if (m && cut[m-1].a == cut[i].a && cut[m-1].b == cut[i].b) {
            AgwCut *c = cut+m-1; c->n += cut[i].n; for (int d = 0; d < 2; d++) { c->pa[d] += cut[i].pa[d]; c->pb[d] += cut[i].pb[d]; }
            for (int d = 0; d < 4; d++) c->x[d] += cut[i].x[d];
        } else { AgwCut c = cut[i]; cut[m++] = c; }
    }
    for (size_t p = n_pieces; p-- > 0;) if (w->sheet[p] >= 0) { w->peer[p] = w->first[w->sheet[p]]; w->first[w->sheet[p]] = (int32_t)p; }
    for (size_t s = 0; s < n_pieces; s++) if (w->first[s] >= 0) {
        size_t k = 0, own0 = 0, own1; sheets++; for (int32_t p = w->first[s]; p >= 0; p = w->peer[p]) win[k++] = p;
        /* the sheet's own cuts: both ends carry its number */
        AgwCut *c = cut; while (own0 < m && w->sheet[c[own0].a] != (int32_t)s) own0++; own1 = own0;
        for (size_t i = own0; i < m; i++) if (w->sheet[c[i].a] == (int32_t)s) { AgwCut x = c[i]; c[i] = c[own1]; c[own1++] = x; }
        if (own0 == own1) { left += k; continue; }
        size_t best = own0; for (size_t i = own0; i < own1; i++) if (c[i].n > c[best].n) best = i;
        int32_t root = c[best].a; at[root] = agj_identity(); w->framed[root] = 1;
        for (;;) {                                                          /* the tree of the longest cuts */
            best = SIZE_MAX; for (size_t i = own0; i < own1; i++) if (w->framed[c[i].a] != w->framed[c[i].b] && (best == SIZE_MAX || c[i].n > c[best].n)) best = i;
            if (best == SIZE_MAX) break;
            int to_b = !w->framed[c[best].b]; int32_t p = to_b ? c[best].b : c[best].a, o = to_b ? c[best].a : c[best].b; AgwFit f; memset(&f, 0, sizeof f);
            agw_fit_add(&f, c+best, to_b, at+o); at[p] = agw_fit_motion(&f, NULL); w->framed[p] = 1;
        }
        size_t sweep = 0; double moved = INFINITY;                          /* then every window to all its neighbours, until none moves */
        while (moved > AGW_SETTLED_VOX && sweep < AGW_SWEEPS) {
            moved = 0; sweep++;
            for (size_t i = 0; i < k; i++) if (win[i] != root && w->framed[win[i]]) {
                AgwFit f; memset(&f, 0, sizeof f); int32_t p = win[i];
                for (size_t j = own0; j < own1; j++) if (c[j].a == p || c[j].b == p) agw_fit_add(&f, c+j, c[j].b == p, at+(c[j].b == p ? c[j].a : c[j].b));
                double wide = 0; AgjMotion x = agw_fit_motion(&f, &wide); double q[2] = {f.p[0]/f.n, f.p[1]/f.n}, u[2], v[2]; agj_apply(at+p, q, u); agj_apply(&x, q, v);
                moved = fmax(moved, hypot(u[0]-v[0], u[1]-v[1])+fabs(atan2(x.s*at[p].c-x.c*at[p].s, x.c*at[p].c+x.s*at[p].s))*wide); at[p] = x;
            }
        }
        if (sweep > sweeps) sweeps = sweep;
        late += moved > AGW_SETTLED_VOX;
        for (size_t i = 0; i < k; i++) { if (w->framed[win[i]]) w->base[win[i]] = agj_compose(at+win[i], motion+win[i]); else left++; }
    }
    {
        double sum = 0, count = 0, worst = 0;                               /* how well the cuts close, point by point */
        for (size_t i = 0; i < run->n_rels; i++) {
            const AsmRelation *r = run->rels+i; if (!(r->flags & ASM_REL_WINDOW) || r->corr_count <= 0 || r->corr_first < 0) continue;
            int32_t a = piece_of[r->a], b = piece_of[r->b]; const AsmChart *ca = run->charts+r->a, *cb = run->charts+r->b; double own = 0, k_own = 0;
            if (a < 0 || b < 0 || a == b || !ca->placed_uv || !cb->placed_uv || !w->framed[a] || !w->framed[b]) continue;
            for (int32_t k = 0; k < r->corr_count; k++) {
                const AsmCorr *q = run->corr+(size_t)r->corr_first+(size_t)k; if (q->va < 0 || q->vb < 0 || (size_t)q->va >= ca->nv || (size_t)q->vb >= cb->nv) continue;
                double x[2], y[2]; agj_apply(at+a, ca->placed_uv+2*(size_t)q->va, x); agj_apply(at+b, cb->placed_uv+2*(size_t)q->vb, y);
                double d = (x[0]-y[0])*(x[0]-y[0])+(x[1]-y[1])*(x[1]-y[1]); if (isfinite(d)) { own += d; k_own += 1; }
            }
            sum += own; count += k_own; if (k_own > 0) worst = fmax(worst, sqrt(own/k_own));
        }
        fprintf(stderr, "[sheet windows] round %d: %zu windows of %zu sheets put back in their places by %zu cuts: the cuts close to %.2f vox (rms), the worst join %.2f; at most %zu sweeps, "
                        "%zu sheets unsettled, %zu windows without a cut join\n", round, w->windows, sheets, m, count > 0 ? sqrt(sum/count) : 0.0, worst, sweeps, late, left);
    }
    {
        long np = (long)n_pieces, g = 0;
#pragma omp parallel for schedule(dynamic, 64) num_threads(alf_threads())
        for (g = 0; g < np; g++) if (w->head[g] >= 0 && src) agw_box_scan(src+g, w->box+4*g);
    }
    rc = 0;
done:
    free(cut); free(win); free(at); return rc;
}

/* a group and its motion into the frame of the group asked about */
typedef struct AgwPart { size_t g; AgjMotion m; } AgwPart;

/* g, then every group that holds a window of a sheet g holds a window of, over any number of such steps; out holds w->windows+1 */
static size_t agw_parts(const AgwMarks *w, size_t g, AgwPart *out)
{
    size_t n = 1; out[0].g = g; out[0].m = agj_identity();
    for (size_t k = 0; k < n; k++) for (int32_t a = w->head[out[k].g]; a >= 0; a = w->next[a]) {
        if (!w->framed[a]) continue;
        AgjMotion now = agw_now(w, a), back = agj_inverse(&now), in = agj_compose(&out[k].m, &back);      /* from the sheet's frame */
        for (int32_t b = w->first[w->sheet[a]]; b >= 0; b = w->peer[b]) {
            size_t y = w->group[b], i = 0; if (!w->framed[b]) continue;
            while (i < n && out[i].g != y) i++;
            if (i < n) continue;
            now = agw_now(w, b); out[n].g = y; out[n].m = agj_compose(&in, &now); n++;
        }
    }
    return n;
}

/* few's cells, moved by m, that land inside big's by the seam band; stops past `limit` */
static size_t agw_cover(const AgjCells *big, const double box[4], const AgjCells *few, const AgjMotion *m, double limit)
{
    const double h = ASM_JOIN_CELL_VOX; const long e = (long)ceil(ASM_JOIN_SEAM_BAND_VOX/h); size_t hits = 0;
    for (size_t i = 0; i < few->n && (double)hits <= limit; i++) {
        double p[2] = {((double)agj_key_i(few->k[i])+0.5)*h, ((double)agj_key_j(few->k[i])+0.5)*h}, q[2]; agj_apply(m, p, q);
        if (q[0] < box[0] || q[0] > box[1] || q[1] < box[2] || q[1] > box[3]) continue;
        long a = (long)floor(q[0]/h), b = (long)floor(q[1]/h);
        hits += agj_cells_has(big, agj_key(a, b)) && agj_cells_has(big, agj_key(a-e, b)) && agj_cells_has(big, agj_key(a+e, b)) && agj_cells_has(big, agj_key(a, b-e)) && agj_cells_has(big, agj_key(a, b+e));
    }
    return hits;
}

/* gb joined to ga by t (gb's frame into ga's): 0 nothing against it; 1 one's papyrus would lie on another window of the other's sheets, by more than
 * gate x the smaller side's cells (over: how many, counted until then); 2 a third group already holds the two together; -1 no memory */
static int agw_clash(const AgwMarks *w, size_t ga, size_t gb, const AgjMotion *t, double gate, size_t *over)
{
    *over = 0; if (!w || !w->windows || !w->base || (w->head[ga] < 0 && w->head[gb] < 0)) return 0;
    AgwPart *a = malloc(2*(w->windows+1)*sizeof *a), *b = a+w->windows+1; if (!a) return -1;
    size_t na = agw_parts(w, ga, a), nb = agw_parts(w, gb, b), sa = 0, sb = 0; int rc = 0;
    for (size_t i = 0; i < na; i++) { sa += w->src[a[i].g].n; if (a[i].g == gb) rc = 2; }
    for (size_t i = 0; i < nb; i++) sb += w->src[b[i].g].n;
    double limit = gate*(double)(sa < sb ? sa : sb);
    for (size_t i = 0; i < na && !rc; i++) for (size_t j = 0; j < nb && !rc; j++) {
        if (!i && !j) continue;                                             /* the two themselves: the join's own test */
        const AgjCells *x = w->src+a[i].g, *y = w->src+b[j].g; AgjMotion back = agj_inverse(&a[i].m), m = agj_compose(&back, t); m = agj_compose(&m, &b[j].m);
        double bx[4], by[4], q[4]; if (!x->n || !y->n) continue;
        if (w->head[a[i].g] >= 0) memcpy(bx, w->box+4*a[i].g, sizeof bx); else agw_box_scan(x, bx);
        if (w->head[b[j].g] >= 0) memcpy(by, w->box+4*b[j].g, sizeof by); else agw_box_scan(y, by);
        agw_box_moved(by, &m, q); if (q[0] > bx[1] || q[1] < bx[0] || q[2] > bx[3] || q[3] < bx[2]) continue;
        if (y->n <= x->n) *over += agw_cover(x, bx, y, &m, limit-(double)*over); else { back = agj_inverse(&m); *over += agw_cover(y, by, x, &back, limit-(double)*over); }
        rc = (double)*over > limit;
    }
    free(a); return rc;
}

/* the crumb pass has no cells at hand: the source cells of every group with windows, in its current frame */
static int agw_own_cells(const AsmRun *run, const int32_t *piece_of, size_t n_pieces, size_t n_source, const size_t *group, AgwMarks *w)
{
    if (!w->windows || !agw_sheets_on()) return 0;
    w->own = calloc(n_pieces, sizeof *w->own); w->n_pieces = n_pieces; if (!w->own) return -1;
    long np = (long)n_pieces, g = 0; int bad = 0;
#pragma omp parallel for schedule(dynamic, 64) num_threads(alf_threads())
    for (g = 0; g < np; g++) {
        int fail = 0; if (w->head[g] < 0) continue;
        for (size_t c = 0; c < n_source && c < run->n_charts && !fail; c++)
            if (piece_of[c] >= 0 && group[piece_of[c]] == (size_t)g && AsmChart_registered(run->charts+c)) fail = agj_chart_cells(run->charts+c, w->own+g);
        if (!fail) agj_cells_unique(w->own+g);
        if (fail) {
#pragma omp atomic
            bad |= 1;
        }
    }
    return bad ? -1 : 0;
}

/* 1 when a crumb (its charts mem[0..n)) may not go to group `target` by t: the crumb pass's form of the two rules; -1 no memory */
static int agw_crumb_refused(AgwMarks *w, const AsmRun *run, const size_t *mem, size_t n, size_t n_source, size_t crumb, size_t target, const AgjMotion *t)
{
    if (!w->windows) return 0;
    if (agw_same_sheet(w, target, crumb)) { agw_refused++; return 1; }
    if (!w->own || w->head[target] < 0 || w->head[crumb] >= 0) return 0;
    AgjCells own = {0}; size_t over = 0; int rc = 0;
    for (size_t m = 0; m < n && !rc; m++) if (mem[m] < n_source && run->charts[mem[m]].placed_uv) rc = agj_chart_cells(run->charts+mem[m], &own);
    if (!rc) { agj_cells_unique(&own); AgjCells was = w->own[crumb]; w->own[crumb] = own; rc = agw_clash(w, target, crumb, t, agj_gate_overlap(), &over); w->own[crumb] = was; }
    free(own.k); if (rc == 1) agw_covered++; else if (rc == 2) { agw_refused++; rc = 1; }
    return rc;
}

static int agw_selftest(void)
{
    /* seven pieces of one chart each: 0 1 2 = three windows of one sheet (0-1, 1-2 marked), 3 4 = two of another, 5 and 6 free */
    AsmRelation rel[5]; memset(rel, 0, sizeof rel); int fails = 0; int32_t piece_of[7]; size_t group[7]; AgwMarks w; AsmRun run; memset(&run, 0, sizeof run);
    const int32_t ends[5][2] = {{0, 1}, {1, 2}, {3, 4}, {2, 5}, {5, 6}};
    for (int k = 0; k < 5; k++) { rel[k].a = ends[k][0]; rel[k].b = ends[k][1]; }
    for (int k = 0; k < 7; k++) { piece_of[k] = k; group[k] = (size_t)k; }
    run.rels = rel; run.n_rels = 5;
    fails += agw_marks(&run, piece_of, 7, group, &w) != 0 || w.windows != 0 || agw_same_sheet(&w, 0, 1) || w.sheet != NULL;      /* nothing marked: nothing done */
    for (int k = 0; k < 3; k++) rel[k].flags |= ASM_REL_WINDOW;
    fails += agw_marks(&run, piece_of, 7, group, &w) != 0 || w.windows != 5; if (fails) { agw_free(&w); fprintf(stderr, "  sheet windows in the grow-join: FAIL\n"); return fails; }
    fails += !agw_same_sheet(&w, 0, 1) || !agw_same_sheet(&w, 0, 2) || !agw_same_sheet(&w, 4, 3) || agw_same_sheet(&w, 0, 3) || agw_same_sheet(&w, 2, 5) || agw_same_sheet(&w, 5, 6);
    agw_merge(&w, 5, 2); fails += !agw_same_sheet(&w, 5, 1) || agw_same_sheet(&w, 5, 6) || agw_same_sheet(&w, 5, 4) || agw_broken(&w, 7) != 0;   /* a free piece takes window 2 in */
    agw_merge(&w, 5, 4); fails += !agw_same_sheet(&w, 3, 5) || !agw_same_sheet(&w, 0, 5) || agw_broken(&w, 7) != 0;                              /* ... and a window of the other sheet */
    agw_merge(&w, 6, 5); fails += !agw_same_sheet(&w, 6, 0) || !agw_same_sheet(&w, 6, 3) || agw_same_sheet(&w, 5, 0) || agw_broken(&w, 7) != 0;
    group[2] = group[4] = group[5] = 6; AgwMarks again; fails += agw_marks(&run, piece_of, 7, group, &again) != 0 || !agw_same_sheet(&again, 6, 1) || again.windows != 5;   /* the next round finds the same */
    agw_free(&again); agw_merge(&w, 6, 0); fails += agw_broken(&w, 7) != 1; agw_free(&w);                                                         /* and a broken rule would be counted */
    if (fails) fprintf(stderr, "  sheet windows in the grow-join: FAIL\n");
    return fails;
}

/* the source cells of a rectangle of papyrus, moved by m */
static int agw_test_cells(AgjCells *c, double x0, double x1, double y0, double y1, const AgjMotion *m)
{
    for (int i = 0; x0+i < x1; i++) for (int j = 0; y0+j < y1; j++) {
        double p[2] = {x0+i, y0+j}, q[2]; agj_apply(m, p, q); if (agj_cells_push(c, agj_key((long)floor(q[0]/ASM_JOIN_CELL_VOX), (long)floor(q[1]/ASM_JOIN_CELL_VOX)))) return -1;
    }
    agj_cells_unique(c); return 0;
}

/* A sheet 300 x 100 cut into three windows of 100 x 100, each turned and moved its own way; a strip 40 x 40 of the next layer; a second sheet of
 * two windows; and a piece that merely touches.  The cuts carry points on both sides, one vox apart as the mesher leaves them. */
static int agw_selftest_sheet(void)
{
    enum { W = 7, L = 25 };
    int fails = 0; size_t over = 0; AgjCells src[W]; memset(src, 0, sizeof src); AgjMotion to[W], start[W], motion[W]; int32_t piece_of[W]; size_t group[W]; AgwMarks w; AgjStats js; memset(&js, 0, sizeof js);
    const double turn[W] = {.3, -1.2, 2.5, .7, -2.9, 1.1, 0}, shift[W][2] = {{900, -40}, {-3000, 2000}, {15000, 700}, {40, 60}, {-800, -900}, {5000, 5000}, {0, 0}};
    /* pieces 0 1 2: windows x 0..100, 100..200, 200..300 of sheet A; 3 4: windows of sheet B, B's frame = A's frame moved by (0, 400); 5: a loose strip; 6: a loose strip */
    const double rect[W][4] = {{0, 100, 0, 100}, {100, 200, 0, 100}, {200, 300, 0, 100}, {0, 100, 0, 100}, {100, 200, 0, 100}, {0, 40, 0, 40}, {0, 40, 0, 40}};
    AsmRun run; memset(&run, 0, sizeof run); AsmChart ch[W]; memset(ch, 0, sizeof ch); AsmRelation rel[4]; memset(rel, 0, sizeof rel); AsmCorr corr[4*L]; memset(corr, 0, sizeof corr); double uv[W][4*L];
    for (int p = 0; p < W; p++) {
        piece_of[p] = p; group[p] = (size_t)p; to[p] = agj_identity(); to[p].c = cos(turn[p]); to[p].s = sin(turn[p]); to[p].tx = shift[p][0]; to[p].ty = shift[p][1];
        start[p] = agj_identity(); start[p].c = cos(.4*p); start[p].s = sin(.4*p); start[p].tx = 11*p; motion[p] = start[p];           /* earlier rounds' motions: whatever they were */
        if (agw_test_cells(src+p, rect[p][0], rect[p][1], rect[p][2], rect[p][3], to+p)) return 1;
        ch[p].placed_uv = uv[p]; ch[p].nv = 2*L;                          /* L points on its left rim, L on its right, half a vox inside */
        for (int k = 0; k < L; k++) for (int side = 0; side < 2; side++) { double q[2] = {side ? rect[p][1]-.5 : rect[p][0]+.5, 4.0*k+2}; agj_apply(to+p, q, uv[p]+2*(side*L+k)); }
    }
    const int cuts[3][2] = {{0, 1}, {1, 2}, {3, 4}};
    for (int r = 0; r < 3; r++) {
        rel[r].a = cuts[r][0]; rel[r].b = cuts[r][1]; rel[r].flags = ASM_REL_WINDOW; rel[r].corr_first = r*L; rel[r].corr_count = L;
        for (int k = 0; k < L; k++) { corr[r*L+k].va = L+k; corr[r*L+k].vb = k; }
    }
    run.charts = ch; run.n_charts = W; run.rels = rel; run.n_rels = 3; run.corr = corr; run.n_corr = 3*L;
    fails += agw_marks(&run, piece_of, W, group, &w) != 0 || w.windows != 5 || agw_frames(&run, piece_of, W, group, motion, src, &w, 0) != 0 || !w.base;
    if (fails) { agw_free(&w); fprintf(stderr, "  the whole sheet behind a window: FAIL (no frames)\n"); return fails; }
    AgjMotion inv, a, m, place = agj_identity(); double worst = 0;
    for (int p = 1; p < 3; p++) {                                           /* the windows lie where the sheet had them, but for the gap of a vox at each cut */
        AgjMotion now0 = agw_now(&w, 0), now = agw_now(&w, p), back = agj_inverse(&now0), rel0 = agj_compose(&back, &now);
        double q[2] = {(rect[p][0]+rect[p][1])/2, 30}, u[2], v[2], x[2]; agj_apply(to+p, q, u); agj_apply(&rel0, u, v); agj_apply(to+0, q, x); worst = fmax(worst, hypot(v[0]-x[0], v[1]-x[1]));
    }
    fails += worst > 2.5;
    /* strip 5 at window 0: at (x, y) of the sheet, by a motion of 5's frame into 0's */
#define AGW_AT(x, y, from, onto) (place.tx = (x), place.ty = (y), inv = agj_inverse(to+(from)), a = agj_compose(&place, &inv), m = agj_compose(to+(onto), &a), &m)
    fails += agw_clash(&w, 0, 5, AGW_AT(120, 30, 5, 0), .02, &over) != 1 || over < 2;      /* on window 1's papyrus: refused */
    fails += agw_clash(&w, 0, 5, AGW_AT(230, 30, 5, 0), .02, &over) != 1;                  /* on window 2's, two cuts away: refused */
    fails += agw_clash(&w, 0, 5, AGW_AT(120, 103, 5, 0), .02, &over) != 0;                 /* beside window 1, touching it: free */
    fails += agw_clash(&w, 0, 5, AGW_AT(-41, 30, 5, 0), .02, &over) != 0;                  /* beside window 0 on the free side: free */
    fails += agw_clash(&w, 0, 5, AGW_AT(20, 20, 5, 0), .02, &over) != 0;                   /* on window 0 itself: the join's own test, not this one's */
    {   /* the same with the pair the other way round: 0 comes to 5 */
        AgjMotion t = agj_inverse(AGW_AT(120, 30, 5, 0)); fails += agw_clash(&w, 5, 0, &t, .02, &over) != 1; t = agj_inverse(AGW_AT(120, 103, 5, 0)); fails += agw_clash(&w, 5, 0, &t, .02, &over) != 0;
    }
    /* sheet B beside A: its window 3 fits under window 0, window 4 then lies under window 1: free.  Moved up by 60 its window 4 lies over window 1 */
    fails += agw_clash(&w, 0, 3, AGW_AT(0, 101, 3, 0), .02, &over) != 0; fails += agw_clash(&w, 0, 3, AGW_AT(0, 60, 3, 0), .02, &over) != 1; fails += agw_clash(&w, 0, 5, AGW_AT(120, 170, 5, 0), .02, &over) != 0;
    {   /* the join of 3 to 0 is made: 3's group moves into 0's frame.  Now B's window 4 keeps strip 5 off, and 1 and 4 stay apart (0's group holds both sheets) */
        AgjMotion t = *AGW_AT(0, 101, 3, 0); AgjCells moved = {0}, u = {0}; fails += agj_cells_moved(src+3, &t, NULL, &moved) != 0 || agj_cells_union(src, &moved, &u) != 0; size_t was = w.merges;
        agw_box_merge(&w, 0, 3, &t); free(src[0].k); src[0] = u; free(src[3].k); memset(src+3, 0, sizeof src[3]); free(moved.k); motion[3] = agj_compose(&t, motion+3); group[3] = 0; agw_merge(&w, 0, 3); fails += w.merges != was+1;
        fails += agw_clash(&w, 0, 5, AGW_AT(120, 170, 5, 0), .02, &over) != 1; fails += agw_clash(&w, 0, 5, AGW_AT(120, 203, 5, 0), .02, &over) != 0; fails += agw_clash(&w, 1, 4, AGW_AT(0, 101, 4, 1), .02, &over) != 2;
        /* and seen from window 2, two steps away */
        fails += agw_clash(&w, 2, 5, AGW_AT(20, 150, 5, 2), .02, &over) != 1; fails += agw_clash(&w, 2, 6, AGW_AT(302, 20, 6, 2), .02, &over) != 0;
    }
#undef AGW_AT
    AgwPart part[W]; fails += agw_parts(&w, 2, part) != 4 || agw_parts(&w, 5, part) != 1;                                  /* 2, 1, 0 (with 3) and 4; a loose piece: itself */
    AgwMarks none; memset(&none, 0, sizeof none); fails += agw_clash(&none, 0, 5, &place, .02, &over) != 0; agw_free(&w);
    for (int p = 0; p < W; p++) free(src[p].k);
    if (fails) fprintf(stderr, "  the whole sheet behind a window: FAIL (%d; a window %.2f vox off its place)\n", fails, worst);
    return fails;
}
