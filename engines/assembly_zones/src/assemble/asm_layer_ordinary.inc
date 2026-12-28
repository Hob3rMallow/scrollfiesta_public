
























































static int ala_class_max(const char *env)
{ return env && env[0] >= '0' && env[0] <= '5' && !env[1] ? env[0]-'0' : ASM_LAYER_CLASS_MAX; }

/* A number in [lo, hi], else dflt (unset, not a number, out of range). */
static double ala_env_number(const char *env, double lo, double hi, double dflt)
{
    if (env && *env) {
        char *end = NULL; double v = strtod(env, &end);
        if (end && end != env && !*end && v >= lo && v <= hi) return v;
    }
    return dflt;
}

/* (A1) allowed[] for the first grouping: the candidates up to class_max, and every contact child's rejoin (*children).
 * left_out[6] counts the rest by class.  Returns how many were left out. */
static size_t ala_class_allowed(const AsmRun *run, const uint8_t *mask, int class_max, uint8_t *allowed, size_t *left_out,
                                size_t *children)
{
    size_t n = 0; memset(left_out, 0, 6*sizeof *left_out); *children = 0;
    for (size_t i = 0; i < run->n_rels; i++) {
        int cls = ala_class(run, run->rels+i, mask), child = 0; allowed[i] = 0;
        if (cls < 0) continue;
        child = AsmContactSplit_pair(run, run->rels+i);
        allowed[i] = (uint8_t)(cls <= class_max || child);
        if (child) (*children)++;
        else if (!allowed[i]) { left_out[cls]++; n++; }
    }
    return n;
}

/* ---- the 3-D distance of two charts on one spot ------------------------------- */

/* The part of triangle a inside triangle b, either orientation: its centroid in u.  Returns its area, 0 (u untouched) when
 * they do not meet. */
static double ala_tri_clip(double a[3][2], double b[3][2], double u[2])
{
    double poly[9][2], next[9][2], turn = (b[1][0]-b[0][0])*(b[2][1]-b[0][1])-(b[1][1]-b[0][1])*(b[2][0]-b[0][0]);
    int n = 3;
    if (!(fabs(turn) > 1e-30)) return 0;
    turn = turn > 0 ? 1 : -1;
    memcpy(poly, a, 3*sizeof *poly);
    for (int e = 0; e < 3 && n > 0; e++) {   /* each cut adds at most one corner: 6 at most */
        const double *p = b[e], *q = b[(e+1)%3]; int m = 0;
        for (int i = 0; i < n; i++) {
            const double *c = poly[i], *d = poly[(i+1)%n];
            double sc = turn*((q[0]-p[0])*(c[1]-p[1])-(q[1]-p[1])*(c[0]-p[0]));
            double sd = turn*((q[0]-p[0])*(d[1]-p[1])-(q[1]-p[1])*(d[0]-p[0]));
            if (sc >= 0) { next[m][0] = c[0]; next[m][1] = c[1]; m++; }
            if ((sc > 0 && sd < 0) || (sc < 0 && sd > 0)) {
                double t = sc/(sc-sd); next[m][0] = c[0]+t*(d[0]-c[0]); next[m][1] = c[1]+t*(d[1]-c[1]); m++;
            }
        }
        n = m; if (n > 0) memcpy(poly, next, (size_t)n*sizeof *poly);
    }
    double area = 0, cu = 0, cv = 0;
    for (int i = 1; i+1 < n; i++) {
        double s = .5*((poly[i][0]-poly[0][0])*(poly[i+1][1]-poly[0][1])-(poly[i][1]-poly[0][1])*(poly[i+1][0]-poly[0][0]));
        area += s; cu += s*(poly[0][0]+poly[i][0]+poly[i+1][0])/3; cv += s*(poly[0][1]+poly[i][1]+poly[i+1][1])/3;
    }
    if (!(fabs(area) > 1e-12)) return 0;
    u[0] = cu/area; u[1] = cv/area; return fabs(area);
}

typedef struct AlaFaceBox { double u0, u1, v0, v1; size_t face; } AlaFaceBox;
static int ala_face_box_order(const void *x, const void *y)
{ const AlaFaceBox *a = x, *b = y; return a->u0 != b->u0 ? (a->u0 < b->u0 ? -1 : 1) : (a->face > b->face)-(a->face < b->face); }

static void ala_chart_corners(const AsmChart *c, size_t t, double q[3][2])
{ for (int k = 0; k < 3; k++) for (int d = 0; d < 2; d++) q[k][d] = c->placed_uv[2*(size_t)c->faces[3*t+(size_t)k]+(size_t)d]; }

/* The point of the scroll that face t of a chart (its corners in the layout: q) puts at the layout point u inside it. */
static void ala_chart_spot(const AsmChart *c, size_t t, double q[3][2], const double u[2], double p[3])
{
    double e1[2] = {q[1][0]-q[0][0], q[1][1]-q[0][1]}, e2[2] = {q[2][0]-q[0][0], q[2][1]-q[0][1]}, r[2] = {u[0]-q[0][0], u[1]-q[0][1]};
    double det = e1[0]*e2[1]-e1[1]*e2[0], w[3] = {1/3., 1/3., 1/3.}, sum = 0;
    if (fabs(det) > 1e-30) { w[1] = (r[0]*e2[1]-r[1]*e2[0])/det; w[2] = (e1[0]*r[1]-e1[1]*r[0])/det; w[0] = 1-w[1]-w[2]; }
    for (int k = 0; k < 3; k++) { w[k] = w[k] > 0 ? w[k] : 0; sum += w[k]; }   /* roundoff at an edge */
    for (int d = 0; d < 3; d++) {
        p[d] = 0;
        for (int k = 0; k < 3; k++) p[d] += w[k]/sum*(double)c->xyz[3*(size_t)c->faces[3*t+(size_t)k]+(size_t)d];
    }
}

/* The faces of two charts (both seated) that reach the place where their boxes meet in the layout: list[s][0..n[s]), list[1] by
 * its left edge; *widest = the widest box in list[1].  0: the boxes do not meet. */
static int ala_shared_faces(Arena_T arena, const AsmChart *const ch[2], AlaFaceBox *list[2], size_t n[2], double *widest)
{
    double box[4] = {-INFINITY, INFINITY, -INFINITY, INFINITY}; n[0] = n[1] = 0; *widest = 0;
    for (int s = 0; s < 2; s++) {
        double lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY};
        for (size_t t = 0; t < ch[s]->nf; t++) {
            double q[3][2]; ala_chart_corners(ch[s], t, q);
            for (int k = 0; k < 3; k++) for (int d = 0; d < 2; d++) { lo[d] = fmin(lo[d], q[k][d]); hi[d] = fmax(hi[d], q[k][d]); }
        }
        box[0] = fmax(box[0], lo[0]); box[1] = fmin(box[1], hi[0]); box[2] = fmax(box[2], lo[1]); box[3] = fmin(box[3], hi[1]);
    }
    if (!(box[0] <= box[1] && box[2] <= box[3])) return 0;
    for (int s = 0; s < 2; s++) {
        list[s] = ARENA_ALLOC(arena, ch[s]->nf*sizeof *list[s]);
        for (size_t t = 0; t < ch[s]->nf; t++) {
            double q[3][2]; ala_chart_corners(ch[s], t, q);
            AlaFaceBox f = {fmin(q[0][0], fmin(q[1][0], q[2][0])), fmax(q[0][0], fmax(q[1][0], q[2][0])),
                            fmin(q[0][1], fmin(q[1][1], q[2][1])), fmax(q[0][1], fmax(q[1][1], q[2][1])), t};
            if (f.u0 <= box[1] && f.u1 >= box[0] && f.v0 <= box[3] && f.v1 >= box[2]) list[s][n[s]++] = f;
        }
    }
    qsort(list[1], n[1], sizeof *list[1], ala_face_box_order);
    for (size_t i = 0; i < n[1]; i++) *widest = fmax(*widest, list[1][i].u1-list[1][i].u0);
    return 1;
}
/* The first face of list[] (n, by left edge) whose box can still reach a box that begins at u0. */
static size_t ala_sweep_from(const AlaFaceBox *list, size_t n, double u0)
{ size_t lo = 0, hi = n; while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (list[mid].u0 < u0) lo = mid+1; else hi = mid; } return lo; }

/* The offset w = pa - pb of one spot's two places, split at faces ta and tb: *across = its part along the mean of their two
 * normals (either orientation), *along = the rest, in the sheet.  Faces without a normal: all of it is across. */
static void ala_spot_split(const AsmChart *a, size_t ta, const AsmChart *b, size_t tb, const double w[3], double *across, double *along)
{
    const AsmChart *ch[2] = {a, b}; const size_t t[2] = {ta, tb}; double n[2][3], sum[3], dot = 0, len = 0, d2 = 0, h = 0;
    for (int s = 0; s < 2; s++) {
        const int32_t *f = ch[s]->faces+3*t[s]; double e[2][3], l = 0;
        for (int k = 0; k < 2; k++) for (int d = 0; d < 3; d++)
            e[k][d] = (double)ch[s]->xyz[3*(size_t)f[k+1]+(size_t)d]-(double)ch[s]->xyz[3*(size_t)f[0]+(size_t)d];
        for (int d = 0; d < 3; d++) { n[s][d] = e[0][(d+1)%3]*e[1][(d+2)%3]-e[0][(d+2)%3]*e[1][(d+1)%3]; l += n[s][d]*n[s][d]; }
        for (int d = 0; d < 3; d++) n[s][d] = l > 0 ? n[s][d]/sqrt(l) : 0;
    }
    for (int d = 0; d < 3; d++) dot += n[0][d]*n[1][d];
    for (int d = 0; d < 3; d++) { sum[d] = n[0][d]+(dot < 0 ? -1 : 1)*n[1][d]; len += sum[d]*sum[d]; d2 += w[d]*w[d]; }
    if (!(len > 0)) { *across = sqrt(d2); *along = 0; return; }
    for (int d = 0; d < 3; d++) h += w[d]*sum[d];
    h = fabs(h)/sqrt(len); *across = h; *along = sqrt(fmax(0, d2-h*h));
}

/* Two charts of one layout: the area they share there, the part of it whose two surfaces lie within `bound` vox of each
 * other in the scroll (level: within it across the sheet, however far along it), the area-weighted mean distance and its
 * parts across and along the sheet, and the shared area's mean place on either surface (z, y, x). */
typedef struct AlaPairGap { double shared, within, level, mean, across, along, at[2][3]; } AlaPairGap;
static void ala_chart_gap(Arena_T arena, const AsmChart *a, const AsmChart *b, double bound, AlaPairGap *g)
{
    const AsmChart *ch[2] = {a, b}; AlaFaceBox *list[2]; size_t n[2]; double widest; memset(g, 0, sizeof *g);
    if (!a->placed_uv || !b->placed_uv || !a->xyz || !b->xyz || !a->nf || !b->nf) return;
    Arena_Mark mark = Arena_save(arena);
    if (!ala_shared_faces(arena, ch, list, n, &widest)) { Arena_restore(arena, mark); return; }
    for (size_t i = 0; i < n[0]; i++) {
        const AlaFaceBox *f = list[0]+i; double qa[3][2]; ala_chart_corners(a, f->face, qa);
        for (size_t k = ala_sweep_from(list[1], n[1], f->u0-widest); k < n[1] && list[1][k].u0 <= f->u1; k++) {
            const AlaFaceBox *h = list[1]+k; if (h->u1 < f->u0 || h->v1 < f->v0 || h->v0 > f->v1) continue;
            double qb[3][2], u[2], pa[3], pb[3]; ala_chart_corners(b, h->face, qb);
            double area = ala_tri_clip(qa, qb, u); if (!(area > 0)) continue;
            ala_chart_spot(a, f->face, qa, u, pa); ala_chart_spot(b, h->face, qb, u, pb);
            double d = sqrt((pa[0]-pb[0])*(pa[0]-pb[0])+(pa[1]-pb[1])*(pa[1]-pb[1])+(pa[2]-pb[2])*(pa[2]-pb[2]));
            double w[3] = {pa[0]-pb[0], pa[1]-pb[1], pa[2]-pb[2]}, across, along; ala_spot_split(a, f->face, b, h->face, w, &across, &along);
            g->shared += area; g->mean += area*d; g->across += area*across; g->along += area*along;
            if (d <= bound) g->within += area;
            if (across <= bound) g->level += area;
            for (int x = 0; x < 3; x++) { g->at[0][x] += area*pa[x]; g->at[1][x] += area*pb[x]; }
        }
    }
    if (g->shared > 0) {
        g->mean /= g->shared; g->across /= g->shared; g->along /= g->shared;
        for (int x = 0; x < 6; x++) g->at[x/3][x%3] /= g->shared;
    }
    Arena_restore(arena, mark);
}
static int ala_pair_copy(const AlaPairGap *g)
{ return g->shared > 0 && g->within >= .5*g->shared; }
/* The ledgers' name for a pair.  Of those apart, "shift": level over at least half the shared area, so one layer, drifted
 * along the sheet; the rules treat it as apart until it has been measured. */
static const char *ala_pair_kind(const AlaPairGap *g)
{ return ala_pair_copy(g) ? "copy" : g->shared > 0 && g->level >= .5*g->shared ? "shift" : "apart"; }

/* gap[k] for every pair[] (keys a << 32 | b) whose want[] is set (NULL: all), in parallel; each result is its own. */
static void ala_pair_gaps(const AsmRun *run, const int64_t *pair, const uint8_t *want, size_t n, double bound, int workers, AlaPairGap *gap)
{
    int total = (int)(n < INT32_MAX ? n : INT32_MAX);
#pragma omp parallel num_threads(workers > 1 && total > 8 ? workers : 1)
    {
        Arena_T own = Arena_new(); int k = 0;
#pragma omp for schedule(dynamic,4)
        for (k = 0; k < total; k++) {
            size_t a = (size_t)(pair[k] >> 32), b = (size_t)(pair[k] & 0xffffffff); memset(gap+k, 0, sizeof *gap);
            if ((want && !want[k]) || a >= run->n_charts || b >= run->n_charts || a == b) continue;
            ala_chart_gap(own, run->charts+a, run->charts+b, bound, gap+k);
        }
        Arena_dispose(&own);
    }
}

/* ---- overlaps already gone ---------------------------------------------------- */

/* Do two charts of one layout overlap, as the qualification's face-level trim sees it (ala_trim_overlap: two of their faces
 * reach more than 0.001 vox into each other)?  A chart the trim would refuse counts as overlapping. */
static int ala_charts_overlap(Arena_T arena, const AsmChart *a, const AsmChart *b)
{
    const AsmChart *ch[2] = {a, b}; AlaFaceBox *list[2]; size_t n[2]; double widest; int hit = 0;
    if (!a->placed_uv || !b->placed_uv || a->nf < 2 || b->nf < 2) return 1;
    Arena_Mark mark = Arena_save(arena);
    if (ala_shared_faces(arena, ch, list, n, &widest)) for (size_t i = 0; i < n[0] && !hit; i++) {
        const AlaFaceBox *f = list[0]+i; double c[3][2], p[6], q[6]; ala_chart_corners(a, f->face, c); memcpy(p, c, sizeof p);
        for (size_t k = ala_sweep_from(list[1], n[1], f->u0-widest); k < n[1] && list[1][k].u0 <= f->u1 && !hit; k++) {
            const AlaFaceBox *h = list[1]+k; if (h->u1 < f->u0 || h->v1 < f->v0 || h->v0 > f->v1) continue;
            ala_chart_corners(b, h->face, c); memcpy(q, c, sizeof q); hit = ala_tri_overlap(p, q, 1e-3);
        }
    }
    Arena_restore(arena, mark); return hit;
}

/* The material contact of two charts as the layout has them now, by the rule that lists a group's overlapping pairs (AsmContacts: an
 * overlap wider than the contact bound) on a field of the two and their own cuts: the summed area of their touching faces, 0 =
 * none, -1 = not measured. */
typedef struct AlaTwoHit { const AsmField *f; size_t n; double area; } AlaTwoHit;
static void ala_two_hit(void *context, size_t a, size_t b, double area)
{ AlaTwoHit *h = context; if (h->f->face_chart[a] != h->f->face_chart[b]) { h->n++; h->area += isfinite(area) ? area : 0; } }
static double ala_two_contact(Arena_T arena, const AsmRun *run, const AlaTouch *touch, size_t a, size_t b)
{
    const size_t c[2] = {a, b}; AsmChart two[2]; AsmRun pair; double area = -1; size_t cuts = 0, n = 0;
    if (!run->charts[a].placed_uv || !run->charts[b].placed_uv || !run->charts[a].nf || !run->charts[b].nf) return -1;
    Arena_Mark mark = Arena_save(arena); memset(&pair, 0, sizeof pair);
    for (int s = 0; s < 2; s++) {
        two[s] = run->charts[c[s]]; two[s].id = s;
        for (size_t t = touch->first[c[s]]; t < touch->first[c[s]+1]; t++) { const AsmRelation *r = run->rels+touch->list[t]; cuts += r->a == r->b; }
    }
    pair.arena = arena; pair.charts = two; pair.n_charts = 2; pair.corr = run->corr; pair.n_corr = run->n_corr;
    if (cuts) {
        pair.rels = ARENA_ALLOC(arena, cuts*sizeof *pair.rels); pair.n_rels = cuts;
        for (int s = 0; s < 2; s++) for (size_t t = touch->first[c[s]]; t < touch->first[c[s]+1]; t++) {
            const AsmRelation *r = run->rels+touch->list[t]; if (r->a != r->b) continue;
            pair.rels[n] = *r; pair.rels[n].a = pair.rels[n].b = s; n++;
        }
    }
    AsmField *f = AsmField_new_local(arena, &pair, NULL, NULL);
    if (f && f->charts == 2 && !AsmField_build_contacts(f)) {
        AlaTwoHit hit = {f, 0, 0}; AsmContactStats st; memset(&st, 0, sizeof st);
        if (!AsmContacts_measure(f->contacts, f->uv, NULL, ala_two_hit, &hit, &st) && st.complete) area = hit.n ? fmax(hit.area, 1e-300) : 0;
    }
    Arena_restore(arena, mark); return area;
}
/* area[k] for every pair[] (keys a << 32 | b) whose want[] is set (NULL: all; the rest 0), in parallel. */
static void ala_two_contacts(const AsmRun *run, const AlaTouch *touch, const int64_t *pair, const uint8_t *want, size_t n, int workers, double *area)
{
    int total = (int)(n < INT32_MAX ? n : INT32_MAX);
#pragma omp parallel num_threads(workers > 1 && total > 8 ? workers : 1)
    {
        Arena_T own = Arena_new(); int k = 0;
#pragma omp for schedule(dynamic,4)
        for (k = 0; k < total; k++) {
            size_t a = (size_t)(pair[k] >> 32), b = (size_t)(pair[k] & 0xffffffff); area[k] = 0;
            if ((want && !want[k]) || a >= run->n_charts || b >= run->n_charts || a == b) continue;
            area[k] = ala_two_contact(own, run, touch, a, b);
        }
        Arena_dispose(&own);
    }
}

/* (FIX_CLEAR) The qualification's list of overlapping pairs is measured anew only for pieces solved again.  A pair one round
 * trimmed clean stayed listed when nothing else in its piece failed; the next round's trim then had nothing to remove, took that
 * for an overlap it could not clear and had the two charts put in different pieces by a minimum cut (PHerc0257 42^3: some 4,300 of
 * the 13,420 pairs cut there).  Before a round, the listed pairs of one piece that no longer overlap (mode 2: are no longer in
 * contact) leave the list, the order kept.  Returns how many. */
static size_t ala_ov_clear(Arena_T arena, const AsmRun *run, const AlaTouch *touch, int mode, int64_t *ov_key, double *ov_area, size_t *n_ov,
                           const uint8_t *cut, const size_t *comp_of, int workers)
{
    size_t n = *n_ov, nc = run->n_charts, kept = 0; int total = (int)(n < INT32_MAX ? n : INT32_MAX);
    Arena_Mark mark = Arena_save(arena); uint8_t *clear = ARENA_CALLOC(arena, n ? n : 1, 1);
#pragma omp parallel num_threads(workers > 1 && total > 8 ? workers : 1)
    {
        Arena_T own = Arena_new(); int k = 0;
#pragma omp for schedule(dynamic,16)
        for (k = 0; k < total; k++) {
            size_t a = (size_t)(ov_key[k] >> 32), b = (size_t)(ov_key[k] & 0xffffffff);
            if (a == b || a >= nc || b >= nc || cut[a] || cut[b] || comp_of[a] == SIZE_MAX || comp_of[a] != comp_of[b]) continue;
            clear[k] = (uint8_t)(!ala_charts_overlap(own, run->charts+a, run->charts+b) ||
                                 (mode > 1 && fabs(ala_two_contact(own, run, touch, a, b)) <= 0));
        }
        Arena_dispose(&own);
    }
    for (size_t k = 0; k < n; k++) if (!clear[k]) { ov_key[kept] = ov_key[k]; ov_area[kept++] = ov_area[k]; }
    Arena_restore(arena, mark); *n_ov = kept; return n-kept;
}

/* (FIX_CLEAR 2) Of the pairs this round's trims left (unresolved[k]), those no longer in contact are resolved: the faces a joined
 * seam keeps are one row along it, and an overlap of one row is within the contact bound.  Returns how many. */
static size_t ala_left_clear(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const int64_t *ov_key, uint8_t *unresolved, size_t n_ov, int workers)
{
    size_t gone = 0; Arena_Mark mark = Arena_save(arena); double *area = ARENA_ALLOC(arena, (n_ov ? n_ov : 1)*sizeof *area);
    ala_two_contacts(run, touch, ov_key, unresolved, n_ov, workers, area);
    for (size_t k = 0; k < n_ov; k++) if (unresolved[k] && (ov_key[k] >> 32) != (ov_key[k] & 0xffffffff) && fabs(area[k]) <= 0) { unresolved[k] = 0; gone++; }
    Arena_restore(arena, mark); return gone;
}

/* ---- the qualification: what a trim leaves is measured ------------------------- */

/* (2026-12-25, vesuvius-c-a0; EXPERIMENT, off: VESUVIUS_LAYER_TRIM_BAND=1) The qualification measures the charts of the pieces it solves.  A chart that only
 * loses an overlap keeps its layout, but the certificate asks for a share of its area, and that is now a share of fewer faces: on PHerc0139 42^3 one chart
 * of 1.1 million, 653 vox^2 with 90.05% inside the 10% band, lost three good faces, was never measured again and failed the closing audit at 89.87%.  Here
 * every chart trimmed[] in a round and not cut is measured on the faces it has left.  One outside its certificate is listed with its shares, as a solve lists
 * it: its piece is solved again, or, after the closing round, it goes to the free stage.  Charts already listed stay as they are.  Returns how many are new. */
static size_t ala_trim_band(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *trimmed, const uint8_t *cut, int workers,
                            uint8_t *metric_bad, double *w10, double *w25)
{
    size_t nc = run->n_charts, m = 0, found = 0; Arena_Mark mark = Arena_save(arena);
    size_t *list = ARENA_ALLOC(arena, (nc ? nc : 1)*sizeof *list);
    for (size_t c = 0; c < nc; c++) if (trimmed[c] && !cut[c] && !metric_bad[c] && run->charts[c].nf && run->charts[c].placed_uv) list[m++] = c;
    int total = (int)(m < INT32_MAX ? m : INT32_MAX);
#pragma omp parallel num_threads(workers > 1 && total > 8 ? workers : 1)
    {
        Arena_T own = Arena_new(); int k = 0;
#pragma omp for schedule(dynamic,16)
        for (k = 0; k < total; k++) {
            size_t c = list[k]; const AsmChart *C = run->charts+c; Arena_Mark here = Arena_save(own);
            if (!arc_lone_check(own, run, touch, c)) {   /* (-1: not a chart this check can judge) */
                AsmMetricFace *ref = ARENA_ALLOC(own, C->nf*sizeof *ref); AsmMetricStats now; memset(&now, 0, sizeof now);
                if (!AsmMetric_prepare(C, ref)) AsmMetric_measure_encoded_uv64(C, ref, C->placed_uv, &now);
                if (now.area > 0) { w10[c] = now.within10/now.area; w25[c] = now.within25/now.area; }
                metric_bad[c] = 1;
            }
            Arena_restore(own, here);
        }
        Arena_dispose(&own);
    }
    for (size_t k = 0; k < m; k++) found += metric_bad[list[k]];
    Arena_restore(arena, mark); return found;
}

/* ---- the free pieces: trim before cutting ------------------------------------- */

typedef struct AlaFreeTrim { size_t tried, spared, pairs, cleared, charts, faces, back; double area; } AlaFreeTrim;

/* The charts of saves[] that back[] marks (NULL: all) as they were before their trims, their witness sides rebuilt, the faces they
 * had shed since first_shed forgotten.  0, or -1. */
static int ala_free_trim_undo(Arena_T scratch, AsmRun *run, const AlaTrimSave *saves, size_t n_saves, const uint8_t *back,
                              AlaShed *sheds, size_t *n_sheds, size_t first_shed)
{
    Arena_Mark mark = Arena_save(scratch); size_t n = 0, w = first_shed, retrims = 0; int rc = 0;
    uint8_t *was = ARENA_CALLOC(scratch, run->n_charts ? run->n_charts : 1, 1);
    for (size_t s = 0; s < n_saves; s++) {
        const AlaTrimSave *v = saves+s; AsmChart *C = run->charts+v->chart; if (back && !back[v->chart]) continue;
        memcpy(C->faces, v->faces, 3*v->nf*sizeof *C->faces); C->nf = v->nf; C->area3d = v->area3d; was[v->chart] = 1; n++;
        if (v->boundary && C->boundary) memcpy(C->boundary, v->boundary, C->nv);
    }
    if (n) {
        rc = AsmContinuity_retrim(scratch, run, was, &retrims) ? -1 : 0;
        for (size_t s = first_shed; s < *n_sheds; s++) if (!was[sheds[s].chart]) sheds[w++] = sheds[s];
        *n_sheds = w;
    }
    Arena_restore(scratch, mark); return rc;
}

/* (FREE_TRIM) The late stage solves a piece that holds a chart outside the certificate without the guard against overlaps, and cut
 * the piece in two for each pair of charts that solve put on top of each other (PHerc0257 42^3: 467 joins, and the largest piece
 * from 12.9M to 7.6M vox^2).  Here such pairs first lose their overlapping faces as in the qualification: the uncertified or the
 * smaller chart's, else (a seam keeps some, or the trim is refused) the other's; every joined seam of a trimmed chart must stay
 * measurable and the chart inside its certificate, or it gets its faces back.  A refined chart is not trimmed: its faces are not
 * source faces, which the audit follows.  left[k] = 1 for a pair still in contact by the contact rule.  saves[] (room for 2*n) and
 * the sheds since *n_sheds at the call undo it.  Returns how many pairs are left, SIZE_MAX on a failure. */
static size_t ala_free_trim(Arena_T scratch, Arena_T keep, AsmRun *run, const AlaTouch *touch, const uint8_t *join, const uint8_t *certified,
                            const int64_t *key, const double *area, size_t n, int workers, uint8_t *left, AlaTrimSave *saves, size_t *n_saves,
                            AlaShed **sheds, size_t *n_sheds, size_t *cap_sheds, AlaFreeTrim *st)
{
    size_t nc = run->n_charts, first_shed = *n_sheds, still = 0, retrims = 0, faces_back = 0, faces = 0; double area_back = 0, gone = 0;
    uint8_t *none = ARENA_CALLOC(scratch, nc ? nc : 1, 1), *trimmed = ARENA_CALLOC(scratch, nc ? nc : 1, 1), *revert = ARENA_CALLOC(scratch, nc ? nc : 1, 1);
    *n_saves = 0; st->tried++; st->pairs += n;
    for (size_t k = 0; k < n; k++) {
        size_t a = (size_t)(key[k] >> 32), b = (size_t)(key[k] & 0xffffffff); left[k] = 1;
        if (a == b || a >= nc || b >= nc || !(area[k] < ala_trim_share*fmin(run->charts[a].area3d, run->charts[b].area3d))) continue;
        size_t c = !certified[a] != !certified[b] ? (!certified[a] ? a : b) : (run->charts[a].area3d <= run->charts[b].area3d ? a : b);
        for (int side = 0; side < 2; side++) {
            size_t x = side ? a+b-c : c, y = a+b-x, i = 0, removed = 0, held = 0; double removed_area = 0; AlaShed got = {0, 0, 0, NULL}; AsmChart *C = run->charts+x;
            if (AsmRefine_level(C)) continue;
            while (i < *n_saves && saves[i].chart != x) i++;
            if (i == *n_saves) {   /* the chart before its first trim */
                AlaTrimSave *v = saves+(*n_saves)++; v->chart = x; v->nf = C->nf; v->area3d = C->area3d;
                v->faces = ARENA_ALLOC(scratch, (3*C->nf ? 3*C->nf : 1)*sizeof *v->faces); memcpy(v->faces, C->faces, 3*C->nf*sizeof *v->faces);
                v->boundary = C->boundary ? ARENA_ALLOC(scratch, C->nv ? C->nv : 1) : NULL; if (v->boundary) memcpy(v->boundary, C->boundary, C->nv);
            }
            if (ala_trim_overlap(scratch, run, touch, join, x, y, &removed, &removed_area, keep, &got, &held)) continue;
            if (removed) { trimmed[x] = 1; faces += removed; gone += removed_area; }
            if (got.nf) {
                if (*n_sheds == *cap_sheds) {
                    size_t cap = *cap_sheds ? 2**cap_sheds : 256; AlaShed *grown = realloc(*sheds, cap*sizeof *grown);
                    if (!grown) return SIZE_MAX; *sheds = grown; *cap_sheds = cap;
                }
                got.order = *n_sheds; (*sheds)[(*n_sheds)++] = got;
            }
            if (!held) break;   /* nothing of it lies on the other any more */
        }
    }
    if (*n_sheds > first_shed || faces) {
        if (AsmContinuity_retrim(scratch, run, trimmed, &retrims)) return SIZE_MAX;
        long r = ala_trim_verify(scratch, run, touch, join, trimmed, none, saves, *n_saves, *sheds, n_sheds, first_shed, workers, revert, &faces_back, &area_back);
        if (r < 0) return SIZE_MAX;
        uint8_t *out = ARENA_CALLOC(scratch, nc ? nc : 1, 1); size_t n_out = 0;   /* what remains of a trimmed chart must pass on its own faces */
        for (size_t s = 0; s < *n_saves; s++) {
            size_t c = saves[s].chart; if (!trimmed[c] || revert[c]) continue;
            Arena_Mark mark = Arena_save(scratch); out[c] = arc_lone_check(scratch, run, touch, c) != 1; Arena_restore(scratch, mark);
            if (!out[c]) { st->charts++; continue; }
            n_out++; faces_back += saves[s].nf-run->charts[c].nf; area_back += saves[s].area3d-run->charts[c].area3d;
        }
        if (n_out && ala_free_trim_undo(scratch, run, saves, *n_saves, out, *sheds, n_sheds, first_shed)) return SIZE_MAX;
        st->back += (size_t)r+n_out; st->faces += faces-faces_back; st->area += gone-area_back;
    }
    double *now = ARENA_ALLOC(scratch, (n ? n : 1)*sizeof *now); ala_two_contacts(run, touch, key, NULL, n, workers, now);
    for (size_t k = 0; k < n; k++) { if ((key[k] >> 32) != (key[k] & 0xffffffff)) left[k] = fabs(now[k]) > 0; still += left[k]; }
    st->cleared += n-still; return still;
}

/* (FREE_TRIM) What a free piece's solve put on top of each other, trimmed first; ala_free_separate cuts only for what is left.
 * charts[] = the piece's.  1 = the piece can be kept, with *cuts joins cut for it (join[]); 0 = it cannot, everything as before the
 * call; -1 = a failure.  A chart on itself is nothing a trim or a join can mend here: 0, as ala_free_separate. */
static int ala_free_clear(Arena_T scratch, Arena_T keep, AsmRun *run, const AlaTouch *touch, const uint8_t *in_play, uint8_t *join, const uint8_t *certified,
                          const int64_t *key, const double *area, size_t n, const size_t *charts, size_t count, int workers, AlaShed **sheds, size_t *n_sheds,
                          size_t *cap_sheds, size_t *sep_pairs, size_t *sep_rels, AlaFreeTrim *st)
{
    if (!n || !count) return 0;
    for (size_t k = 0; k < n; k++) if ((key[k] >> 32) == (key[k] & 0xffffffff)) return 0;
    Arena_Mark mark = Arena_save(scratch); size_t m = 0, n_saves = 0, first_shed = *n_sheds, still = 0, w = 0; int kept = 1;
    int64_t *in = ARENA_ALLOC(scratch, n*sizeof *in); double *in_area = ARENA_ALLOC(scratch, n*sizeof *in_area); uint8_t *left = ARENA_CALLOC(scratch, n, 1);
    AlaTrimSave *saves = ARENA_ALLOC(scratch, 2*n*sizeof *saves);
    for (size_t k = 0; k < n; k++)   /* a pair already in two parts of the piece needs nothing */
        if (!ala_contacts_apart(scratch, run, touch, join, charts, count, key+k, 1)) { in[m] = key[k]; in_area[m++] = area[k]; }
    if (m) still = ala_free_trim(scratch, keep, run, touch, join, certified, in, in_area, m, workers, left, saves, &n_saves, sheds, n_sheds, cap_sheds, st);
    if (still == SIZE_MAX) { Arena_restore(scratch, mark); return -1; }
    for (size_t k = 0; k < m; k++) if (left[k]) in[w++] = in[k];
    if (w) kept = ala_free_separate(scratch, run, touch, in_play, join, in, w, charts, count, sep_pairs, sep_rels);
    else st->spared++;
    if (!kept && ala_free_trim_undo(scratch, run, saves, n_saves, NULL, *sheds, n_sheds, first_shed)) kept = -1;
    fprintf(stderr, "[layer assembly] free piece (FREE_TRIM): %zu charts, %zu overlapping pairs, %zu in one part: %zu cleared by trims, %zu left: %s\n", count, n, m,
            m-w, w, kept < 0 ? "FAILED" : !w ? "kept, no join cut" : kept ? "the rest separated by the minimum cut -- kept" : "not separable -- as before");
    Arena_restore(scratch, mark); return kept;
}

/* ---- which stage cut which join ------------------------------------------------ */

typedef struct AlaJoinChange { size_t rel; const char *stage; int round; uint8_t now; } AlaJoinChange;
typedef struct AlaJoinTrace { uint8_t *seen; size_t nr; AlaJoinChange *row; size_t n, cap; } AlaJoinTrace;

/* (VESUVIUS_LAYER_JOIN_LEDGER, measurement only) The joins cut or made since the last call, charged to `stage`; NULL only remembers how they
 * stand.  Does nothing while seen is NULL.  0, or -1. */
static int ala_join_trace(AlaJoinTrace *t, const uint8_t *join, const char *stage, int round)
{
    if (!t->seen) return 0;
    for (size_t i = 0; i < t->nr; i++) {
        uint8_t now = join[i] != 0; if (now == t->seen[i]) continue;
        t->seen[i] = now; if (!stage) continue;
        if (t->n == t->cap) {
            size_t cap = t->cap ? 2*t->cap : 1024; AlaJoinChange *grown = realloc(t->row, cap*sizeof *grown);
            if (!grown) return -1; t->row = grown; t->cap = cap;
        }
        AlaJoinChange *w = t->row+t->n++; w->rel = i; w->stage = stage; w->round = round; w->now = now;
    }
    return 0;
}

/* ---- which charts leave ------------------------------------------------------- */

static double ala_chart_area(const AsmRun *run, size_t c)
{ double a = run->charts[c].area3d; return isfinite(a) && a > 0 ? a : 0; }

/* The other end of join t of touch's list for chart c, as a slot of group[] (ascending ids); SIZE_MAX = no join of the group. */
static size_t ala_joined_slot(const AsmRun *run, const AlaTouch *touch, const uint8_t *join, const size_t *group, size_t count,
                              size_t c, size_t t)
{
    size_t i = touch->list[t]; const AsmRelation *r = run->rels+i;
    if (!join[i] || r->a < 0 || r->b < 0 || r->a == r->b) return SIZE_MAX;
    return ala_group_slot(group, count, (size_t)(r->a == (int32_t)c ? r->b : r->a));
}

/* price[k]: the area that leaves the main part of its piece when group[k] leaves: its own, and all it alone holds on (one
 * depth-first walk per connected part, low links; O(charts + joins)). */
static void ala_leave_prices(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *join, const size_t *group,
                             size_t count, double *price)
{
    if (!count) return;
    Arena_Mark mark = Arena_save(arena); size_t clock = 0;
    size_t *disc = ARENA_CALLOC(arena, count, sizeof *disc), *low = ARENA_CALLOC(arena, count, sizeof *low);
    size_t *up = ARENA_ALLOC(arena, count*sizeof *up), *at = ARENA_ALLOC(arena, count*sizeof *at);
    size_t *stack = ARENA_ALLOC(arena, count*sizeof *stack), *seen = ARENA_ALLOC(arena, count*sizeof *seen);
    double *sub = ARENA_CALLOC(arena, count, sizeof *sub), *off = ARENA_CALLOC(arena, count, sizeof *off), *most = ARENA_CALLOC(arena, count, sizeof *most);
    for (size_t s = 0; s < count; s++) {
        if (disc[s]) continue;
        size_t n = 0, begin = clock;
        stack[n++] = s; seen[clock] = s; disc[s] = low[s] = ++clock; up[s] = SIZE_MAX; at[s] = touch->first[group[s]]; sub[s] = ala_chart_area(run, group[s]);
        while (n) {
            size_t v = stack[n-1], c = group[v];
            if (at[v] < touch->first[c+1]) {
                size_t w = ala_joined_slot(run, touch, join, group, count, c, at[v]++);
                if (w == SIZE_MAX) continue;
                if (disc[w]) { if (disc[w] < low[v]) low[v] = disc[w]; continue; }
                stack[n++] = w; seen[clock] = w; disc[w] = low[w] = ++clock; up[w] = v; at[w] = touch->first[group[w]]; sub[w] = ala_chart_area(run, group[w]);
            } else {
                size_t p = up[v]; n--;
                if (p == SIZE_MAX) continue;
                sub[p] += sub[v]; if (low[v] < low[p]) low[p] = low[v];
                if (low[v] >= disc[p]) { off[p] += sub[v]; most[p] = fmax(most[p], sub[v]); }   /* p alone holds this branch on */
            }
        }
        for (size_t k = begin; k < clock; k++) {
            size_t v = seen[k]; double rest = fmax(0, sub[s]-ala_chart_area(run, group[v])-off[v]);
            price[v] = fmax(0, sub[s]-fmax(rest, most[v]));
        }
    }
    Arena_restore(arena, mark);
}

typedef struct AlaCoverNode { double cost; size_t slot, deg; } AlaCoverNode;   /* a chart's price per pair it would still touch */
static int ala_cover_before(const AlaCoverNode *a, const AlaCoverNode *b)
{ return a->cost < b->cost || (!(b->cost < a->cost) && a->slot < b->slot); }
static void ala_cover_down(AlaCoverNode *h, size_t n, size_t i)
{
    for (;;) {
        size_t k = i, l = 2*i+1;
        if (l < n && ala_cover_before(h+l, h+k)) k = l;
        if (l+1 < n && ala_cover_before(h+l+1, h+k)) k = l+1;
        if (k == i) return;
        AlaCoverNode t = h[i]; h[i] = h[k]; h[k] = t; i = k;
    }
}
static int ala_cover_dearest(const void *x, const void *y)
{ const AlaCoverNode *a = x, *b = y; return a->cost != b->cost ? (a->cost > b->cost ? -1 : 1) : a->slot < b->slot ? 1 : -1; }

/* Charts of low price that touch every pair[] (both ends in group[], ascending ids): greedily the least price per pair not yet
 * touched (ties to the lower id), then without those all of whose pairs the others touch, dearest first.  Marks them in
 * aside[]; returns how many, 0 when a pair's chart is not in the group (nothing marked).  O(count + pairs log pairs). */
static size_t ala_aside_cover(Arena_T arena, const size_t *group, size_t count, const double *price, const int64_t *pair, size_t n,
                              uint8_t *aside)
{
    if (!n || !count) return 0;
    Arena_Mark mark = Arena_save(arena); size_t taken = 0, used = 0, left = n, m = 0;
    size_t *end = ARENA_ALLOC(arena, 2*n*sizeof *end), *other = ARENA_ALLOC(arena, 2*n*sizeof *other), *of = ARENA_ALLOC(arena, 2*n*sizeof *of);
    size_t *first = ARENA_CALLOC(arena, count+1, sizeof *first), *fill = ARENA_ALLOC(arena, count*sizeof *fill), *deg = ARENA_ALLOC(arena, count*sizeof *deg);
    uint8_t *covered = ARENA_CALLOC(arena, n, 1), *in = ARENA_CALLOC(arena, count, 1);
    for (size_t i = 0; i < 2*n; i++) {
        end[i] = ala_group_slot(group, count, (size_t)(i%2 ? pair[i/2] & 0xffffffff : pair[i/2] >> 32));
        if (end[i] == SIZE_MAX) { Arena_restore(arena, mark); return 0; }
        first[end[i]+1]++;
    }
    for (size_t s = 0; s < count; s++) { deg[s] = first[s+1]; used += deg[s] > 0; first[s+1] += first[s]; }
    memcpy(fill, first, count*sizeof *fill);
    for (size_t i = 0; i < 2*n; i++) { size_t at = fill[end[i]]++; other[at] = end[i^1]; of[at] = i/2; }
    AlaCoverNode *heap = ARENA_ALLOC(arena, used*sizeof *heap); size_t hn = 0;
    for (size_t s = 0; s < count; s++) if (deg[s]) heap[hn++] = (AlaCoverNode){price[s]/(double)deg[s], s, deg[s]};
    for (size_t i = hn/2; i-- > 0; ) ala_cover_down(heap, hn, i);
    while (left && hn) {
        size_t s = heap[0].slot;
        if (heap[0].deg != deg[s]) {   /* some of its pairs are touched already: dearer per pair, or none left */
            if (deg[s]) heap[0] = (AlaCoverNode){price[s]/(double)deg[s], s, deg[s]};
            else heap[0] = heap[--hn];
            ala_cover_down(heap, hn, 0); continue;
        }
        in[s] = 1; deg[s] = 0; heap[0] = heap[--hn]; ala_cover_down(heap, hn, 0);
        for (size_t j = first[s]; j < first[s+1]; j++) if (!covered[of[j]]) { covered[of[j]] = 1; left--; if (deg[other[j]]) deg[other[j]]--; }
    }
    for (size_t s = 0; s < count; s++) if (in[s]) heap[m++] = (AlaCoverNode){price[s], s, 0};
    qsort(heap, m, sizeof *heap, ala_cover_dearest);
    for (size_t k = 0; k < m; k++) {   /* one all of whose pairs the others touch stays in the group */
        size_t s = heap[k].slot, j = first[s];
        while (j < first[s+1] && in[other[j]]) j++;
        if (j == first[s+1]) in[s] = 0;
    }
    for (size_t s = 0; s < count; s++) if (in[s]) { aside[group[s]] = 1; taken++; }
    Arena_restore(arena, mark); return taken;
}

/* The largest part (area) the charts of group[] not in aside[] form along their joins, and how many parts. */
static double ala_aside_rest(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *join, const size_t *group,
                             size_t count, const uint8_t *aside, size_t *parts)
{
    Arena_Mark mark = Arena_save(arena); double largest = 0; *parts = 0;
    uint8_t *seen = ARENA_CALLOC(arena, count ? count : 1, 1); size_t *queue = ARENA_ALLOC(arena, (count ? count : 1)*sizeof *queue);
    for (size_t k = 0; k < count; k++) {
        if (seen[k] || aside[group[k]]) continue;
        size_t head = 0, tail = 0; double area = 0; queue[tail++] = k; seen[k] = 1; (*parts)++;
        while (head < tail) {
            size_t c = group[queue[head++]]; area += ala_chart_area(run, c);
            for (size_t t = touch->first[c]; t < touch->first[c+1]; t++) {
                size_t s = ala_joined_slot(run, touch, join, group, count, c, t);
                if (s != SIZE_MAX && !seen[s] && !aside[group[s]]) { seen[s] = 1; queue[tail++] = s; }
            }
        }
        largest = fmax(largest, area);
    }
    Arena_restore(arena, mark); return largest;
}

/* Can the group lose charts that touch every pair[] and keep all but `limit` of its area in one part?  1: they are marked in
 * aside[] (charts, their area, the area outside the main part with them, the parts).  0: nothing marked. */
typedef struct AlaAsideTry { size_t charts, parts; double area, left, total; } AlaAsideTry;
static int ala_aside_try(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *join, const size_t *group, size_t count,
                         const int64_t *pair, size_t n, double limit, uint8_t *aside, AlaAsideTry *t)
{
    memset(t, 0, sizeof *t); if (!n || !count) return 0;
    Arena_Mark mark = Arena_save(arena); double *price = ARENA_CALLOC(arena, count, sizeof *price);
    ala_leave_prices(arena, run, touch, join, group, count, price);
    t->charts = ala_aside_cover(arena, group, count, price, pair, n, aside);
    for (size_t k = 0; k < count; k++) { double a = ala_chart_area(run, group[k]); t->total += a; if (aside[group[k]]) t->area += a; }
    t->left = t->total-ala_aside_rest(arena, run, touch, join, group, count, aside, &t->parts);
    int ok = t->charts && t->left <= limit*t->total;
    if (!ok) for (size_t k = 0; k < count; k++) aside[group[k]] = 0;
    Arena_restore(arena, mark); return ok;
}

/* ---- the stages ---------------------------------------------------------------- */

typedef struct AlaAsideRow { int round; size_t group, chart, group_charts, joins_cut; AlaAsideTry t; } AlaAsideRow;
typedef struct AlaAsideCount {              /* one stage's groups that hold only such overlaps, and what became of them */
    size_t groups, kept, over, apart_groups, waiting_groups, copies, apart, charts, joins_cut, split_groups; double area, left, kept_area;
} AlaAsideCount;
typedef struct AlaAside {
    double limit, gap; int stages, workers;  /* the switches; the workers of the distance measure */
    AlaAsideCount glue, fix;                 /* the rounds; the qualification */
    AlaAsideRow *row; size_t n_row, cap_row;
} AlaAside;

static void ala_aside_add(AlaAsideCount *n, const AlaAsideTry *t, int kept)
{
    if (!kept) { n->over++; return; }
    n->kept++; n->charts += t->charts; n->area += t->area; n->left += t->left; n->kept_area += t->total-t->left; n->split_groups += t->parts > 1;
}

/* One row for layer_set_aside.csv, written at the end with the piece the chart ended in.  0, or -1 out of memory. */
static int ala_aside_record(AlaAside *a, AlaAsideRow row)
{
    if (a->n_row == a->cap_row) {
        size_t cap = a->cap_row ? 2*a->cap_row : 64; AlaAsideRow *grown = realloc(a->row, cap*sizeof *grown);
        if (!grown) return -1;
        a->row = grown; a->cap_row = cap;
    }
    a->row[a->n_row++] = row; return 0;
}

/* One pair's row of layer_overlap_gaps.csv (fp NULL: none): 1, or 0 when it could not be written.  why, for a pair the face-level
 * trim of the qualification left (0 in the rounds): 1 its other chart was already trimmed for another pair this round, 2 both charts
 * hold joined seams there, 3 the other chart's trim broke a seam and was taken back, 4 no save slot, 5 no face to trim, 6 the other
 * chart would keep too little of itself. */
static int ala_aside_pair_csv(FILE *fp, const AsmRun *run, const AlaTouch *touch, const uint8_t *join, int round, size_t group, int64_t key,
                              double overlap, double contact, const AlaPairGap *g, const char *outcome, int why)
{
    size_t c[2] = {(size_t)(key >> 32), (size_t)(key & 0xffffffff)}, joins[2] = {0, 0}; int direct = 0;
    if (!fp) return 1;
    for (int s = 0; s < 2; s++) for (size_t t = touch->first[c[s]]; t < touch->first[c[s]+1]; t++) {
        size_t i = touch->list[t]; const AsmRelation *r = run->rels+i;
        if (!join[i] || r->a == r->b) continue;
        joins[s]++; direct |= (size_t)(r->a == (int32_t)c[s] ? r->b : r->a) == c[1-s];
    }
    return fprintf(fp, "%d,%zu,%zu,%zu,%.6g,%.6g,%.6g,%.4f,%s,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.6g,%.6g,%zu,%zu,%d,%d,%.6g,%.4f,%.4f,%.9g\n", round, group, c[0], c[1],
                   overlap, g->shared, g->within, g->mean, ala_pair_kind(g), outcome, g->at[0][0], g->at[0][1], g->at[0][2],
                   g->at[1][0], g->at[1][1], g->at[1][2], run->charts[c[0]].area3d, run->charts[c[1]].area3d, joins[0], joins[1], direct, why,
                   g->level, g->across, g->along, contact) >= 0;
}

/* (the rounds) What a group does.  0: as ever (it did not fail on overlaps only, its pairs are all apart, or too much would leave).
 * 1: kept, the charts to set aside marked in aside[].  2: cut only between its pairs apart; copy[q] (n_contact) marks
 * those that wait.  Writes the group's pairs to fp (NULL: not); *io cleared when that fails.  *t: what leaves and what stays.
 * late (CARRY_ON; join[] then without the open seams): 1 a group with open seams is judged too, 2 every pair counts as a copy
 * and any share may leave. */
static int ala_aside_plan(Arena_T arena, const AsmRun *run, const AlaTouch *touch, const uint8_t *join, const size_t *order, const AlaJob *j,
                          int round, size_t group, AlaAside *a, int late, uint8_t *aside, uint8_t *copy, AlaAsideTry *t, FILE *fp, int *io)
{
    memset(t, 0, sizeof *t);
    if (!(a->limit > 0) || a->stages == 2 || j->ok || !j->solved || j->failed_solve || (j->failing_seams && !late) || j->unseated || !j->split_pairs) return 0;
    Arena_Mark mark = Arena_save(arena); AlaPairGap *gap = ARENA_CALLOC(arena, j->n_contact, sizeof *gap);
    int64_t *pair = ARENA_ALLOC(arena, j->n_contact*sizeof *pair); size_t copies = 0, apart = 0; int plan = 0;
    ala_pair_gaps(run, j->contact, j->contact_split, j->n_contact, a->gap, a->workers, gap);
    double *now = ARENA_CALLOC(arena, j->n_contact, sizeof *now); if (fp) ala_two_contacts(run, touch, j->contact, j->contact_split, j->n_contact, a->workers, now);
    for (size_t q = 0; q < j->n_contact; q++) if (j->contact_split[q]) {
        if (late > 1 || ala_pair_copy(gap+q)) { copy[q] = 1; pair[copies++] = j->contact[q]; } else apart++;
    }
    a->glue.groups++; a->glue.copies += copies; a->glue.apart += apart;
    a->glue.apart_groups += apart > 0;
    if (a->stages && apart) { a->glue.waiting_groups += copies > 0; plan = copies ? 2 : 0; }
    else if (a->stages) {   /* 0: measured only */
        plan = ala_aside_try(arena, run, touch, join, order+j->first, j->count, pair, copies, late > 1 ? 1 : a->limit, aside, t);
        ala_aside_add(&a->glue, t, plan);
    }
    for (size_t q = 0; q < j->n_contact; q++) if (j->contact_split[q]) {
        size_t c = (size_t)(j->contact[q] >> 32), d = (size_t)(j->contact[q] & 0xffffffff);
        const char *what = plan == 1 ? (aside[c] && aside[d] ? "aside_both" : aside[c] ? "aside_a" : "aside_b") : plan == 2 && copy[q] ? "wait" : "cut";
        *io &= ala_aside_pair_csv(fp, run, touch, join, round, group, j->contact[q], j->contact_area[q], now[q], gap+q, what, 0);
    }
    Arena_restore(arena, mark); return plan;
}

/* (the rounds) The charts of aside[] leave their groups: their joins to charts that stay go (per chart in cut_of[] when
 * given), those among themselves remain, each starts again from its own leaf and stays in play.  Returns the joins cut. */
static size_t ala_aside_apply(const AsmRun *run, const AlaTouch *touch, double *const *leaf_uv, const uint8_t *aside, uint8_t *join,
                              uint8_t *in_play, size_t *cut_of)
{
    size_t cut = 0;
    for (size_t c = 0; c < run->n_charts; c++) if (aside[c]) {
        for (size_t t = touch->first[c]; t < touch->first[c+1]; t++) {
            size_t i = touch->list[t]; const AsmRelation *r = run->rels+i;
            if (!join[i] || r->a == r->b) continue;
            if (aside[(size_t)(r->a == (int32_t)c ? r->b : r->a)]) continue;
            join[i] = 0; cut++; if (cut_of) cut_of[c]++;
        }
        memcpy(run->charts[c].placed_uv, leaf_uv[c], 2*run->charts[c].nv*sizeof(double)); in_play[c] = 1;
    }
    return cut;
}

/* ---- a group with open seams (CARRY_ON) ---------------------------------------- */

static int ala_carry_on = 0;   /* read once per case */
typedef struct AlaCarryCount { size_t waited, pairs, unfinished, seams_kept, late, late_seams; } AlaCarryCount;

/* The open seams group j had in the round before, by its charts' marks; 0 = none. */
static size_t ala_carry_before(const size_t *order, const AlaJob *j, const size_t *last)
{
    size_t before = 0;
    for (size_t q = 0; q < j->count; q++) if (last[order[j->first+q]] > before) before = last[order[j->first+q]];
    return before;
}

/* Has the fit said its last word on the seams still open?  Yes when it ended on its own, or closed under a tenth of what the round
 * before left; one that only ran out of steps has not. */
static int ala_carry_done(const AlaJob *j, size_t before)
{ return j->slim.converged || !j->slim.cap_stopped || (before && 10*j->failing_seams > 9*before); }

/* 0: as ever.  1: solved again before its overlaps are judged.  2: judged now, its open seams cut. */
static int ala_carry_plan(const AlaJob *j, int round, size_t before)
{
    if (!ala_carry_on || j->ok || !j->solved || j->failed_solve || (!j->failing_seams && !j->unseated)) return 0;
    if (round >= ASM_LAYER_ROUNDS-ASM_LAYER_CARRY_LATE) return 2;
    return ala_carry_done(j, before) && !j->unseated && (double)j->failing_seams <= ASM_LAYER_CARRY_OPEN*(double)j->seams ? 2 : 1;
}

/* A group that is solved again: unless its fit is done, its open seams keep their joins (their marks in drop[] go).  last[] is
 * brought up to date.  Returns the joins kept. */
static size_t ala_carry_keep(const AsmRun *run, const AlaTouch *touch, const uint8_t *join, const size_t *order, const AlaJob *j, size_t before, size_t *last, uint8_t *drop)
{
    size_t kept = 0; int go_on = !ala_carry_done(j, before);
    for (size_t q = 0; q < j->count; q++) {
        size_t c = order[j->first+q]; last[c] = j->failing_seams;
        for (size_t t = touch->first[c]; go_on && t < touch->first[c+1]; t++) {
            size_t i = touch->list[t]; if (join[i] && drop[i] && run->rels[i].a == (int32_t)c) { drop[i] = 0; kept++; }
        }
    }
    return kept;
}

typedef struct AlaFixPair { size_t piece, k; } AlaFixPair;
static int ala_fix_pair_order(const void *x, const void *y)
{ const AlaFixPair *a = x, *b = y; return a->piece != b->piece ? (a->piece < b->piece ? -1 : 1) : (a->k > b->k)-(a->k < b->k); }

/* (the qualification) The overlaps the trim left (unresolved[k]) inside a piece (order[starts[g]..] of comp_of[] g, ascending):
 * its copies resolved by setting charts aside, when all but the share of its area stays in one part.  Such a chart loses every
 * join, takes its leaf back and is marked in cut[]; its pairs are no longer unresolved.  Returns the pairs resolved, *rels += the
 * joins cut; -1 when a row could not be recorded or written. */
static long ala_aside_fix(Arena_T arena, const AsmRun *run, const AlaTouch *touch, double *const *leaf_uv, const size_t *order,
                          const size_t *starts, const size_t *counts, const size_t *comp_of, const int64_t *ov_key, const double *ov_area,
                          const uint8_t *why, uint8_t *unresolved, size_t n_ov, int round, AlaAside *a, uint8_t *aside, uint8_t *join, uint8_t *cut,
                          uint8_t *metric_bad, FILE *fp, size_t *rels)
{
    size_t nc = run->n_charts, n = 0, resolved = 0; int io = 1;
    if (!(a->limit > 0) || a->stages == 1 || !n_ov) return 0;
    Arena_Mark mark = Arena_save(arena); AlaFixPair *todo = ARENA_ALLOC(arena, n_ov*sizeof *todo);
    for (size_t k = 0; k < n_ov; k++) {
        size_t x = (size_t)(ov_key[k] >> 32), y = (size_t)(ov_key[k] & 0xffffffff);
        if (!unresolved[k] || x == y || x >= nc || y >= nc || cut[x] || cut[y] || comp_of[x] == SIZE_MAX || comp_of[x] != comp_of[y]) continue;
        todo[n++] = (AlaFixPair){comp_of[x], k};
    }
    qsort(todo, n, sizeof *todo, ala_fix_pair_order);
    int64_t *key = ARENA_ALLOC(arena, (n ? n : 1)*sizeof *key), *pair = ARENA_ALLOC(arena, (n ? n : 1)*sizeof *pair);
    AlaPairGap *gap = ARENA_CALLOC(arena, n ? n : 1, sizeof *gap);
    for (size_t i = 0; i < n; i++) key[i] = ov_key[todo[i].k];
    ala_pair_gaps(run, key, NULL, n, a->gap, a->workers, gap);
    double *now = ARENA_CALLOC(arena, n ? n : 1, sizeof *now); if (fp) ala_two_contacts(run, touch, key, NULL, n, a->workers, now);
    for (size_t lo = 0, hi = 0; lo < n; lo = hi) {
        size_t g = todo[lo].piece, copies = 0, before = resolved; AlaAsideTry t = {0}; int kept = 0;
        const size_t *group = order+starts[g];
        for (hi = lo; hi < n && todo[hi].piece == g; hi++) if (ala_pair_copy(gap+hi)) pair[copies++] = key[hi];
        a->fix.groups++; a->fix.copies += copies; a->fix.apart += hi-lo-copies; a->fix.apart_groups += copies < hi-lo;
        if (copies && a->stages) { kept = ala_aside_try(arena, run, touch, join, group, counts[g], pair, copies, a->limit, aside, &t); ala_aside_add(&a->fix, &t, kept); }
        for (size_t i = lo; i < hi; i++) {
            size_t x = (size_t)(key[i] >> 32), y = (size_t)(key[i] & 0xffffffff); int gone = kept && (aside[x] || aside[y]);
            if (gone) { unresolved[todo[i].k] = 0; resolved++; }
            io &= ala_aside_pair_csv(fp, run, touch, join, 400+round, g, key[i], ov_area[todo[i].k], now[i], gap+i,
                                     !gone ? "cut" : aside[x] && aside[y] ? "aside_both" : aside[x] ? "aside_a" : "aside_b", why[todo[i].k]);
        }
        for (size_t q = 0; kept && resolved > before && q < counts[g]; q++) {
            size_t c = group[q], lost = 0; if (!aside[c]) continue;
            for (size_t e = touch->first[c]; e < touch->first[c+1]; e++) {
                size_t i = touch->list[e]; if (join[i] && run->rels[i].a != run->rels[i].b) { join[i] = 0; lost++; }
            }
            memcpy(run->charts[c].placed_uv, leaf_uv[c], 2*run->charts[c].nv*sizeof(double));
            aside[c] = 0; cut[c] = 1; metric_bad[c] = 0; *rels += lost; a->fix.joins_cut += lost;
            if (ala_aside_record(a, (AlaAsideRow){400+round, g, c, counts[g], lost, t})) io = 0;
        }
    }
    Arena_restore(arena, mark); return io ? (long)resolved : -1;
}
