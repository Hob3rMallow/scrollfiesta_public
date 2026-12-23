/* asm_grow_target.inc -- CANDIDATE FILL MODE (2026-10-24): one user-tagged target rectangle for the grow-join rounds.
 *
 * The user (2026-10-24): "I have tagged promising areas of the new 0358 scrolls as submission candidates ... What we
 * clearly need is more area of actual papyrus in this portion of the scroll ... for a given square submission, we use every
 * hook and crook to fill every pixel with good, high-quality, distortion-free papyrus in that area; pixels should only be
 * black if, legitimately, no material exists on the CT to fill them".
 *
 * The target JSON (candidate_fill.py locate) carries the rect in the SOURCE sheet's px and samples of its covered pixels
 * with their 3-D points.  Here, in the first round:
 *   RESOLVE  every sample finds its ANCHOR, the nearest registered SOURCE vertex within ASM_TARGET_MATCH_VOX (a cell hash of
 *            the samples, one parallel scan of the charts' vertices); the anchors vote by group: the plurality is the TARGET
 *            GROUP g*, the others (pieces of the same sheet the source sheet showed as one region) are ACTIVE too;
 *   FIT      a trimmed 2-D similarity source (u, v) -> g*'s layout from g*'s anchors (ASM_JOIN_TRIM dropped once) places the
 *            rect in the layout: B.  It is RE-FITTED from the anchors whenever B is needed (a round's start, the coverage,
 *            the record): flex and whole joins, the SOLID pass and the re-pack all move the layout non-rigidly, and
 *            motion[] records only rigid parts -- anchors follow every move exactly.
 * Then, per round: SCOPE (ASM_TARGET_SCOPE_ACTIVE: only the active groups grow, fill, solidify and join; every other group
 * stays in the hash as guard material, so the full proposal's guards hold at a fraction of the cost); g* FIRST in the
 * growth order (the fill-merge order, the memory admission, the resolution: the target keeps contested papyrus); its grid
 * covers B (alf_grid_dims's extra box); a pair touching g* is never memo-skipped; the rounds end when B's covered share
 * gains under ASM_TARGET_STALL_FRAC for ASM_TARGET_STALL_ROUNDS rounds (or at ASM_GROWJOIN_ROUNDS).
 * The record fill_target_<candidate>.json and the deliverable target_piece_<candidate>.vmesh (g*'s faces in its final
 * frame, with the owning source chart and a provenance byte per vertex) are written beside the exports.
 * Nothing here runs without a target (tgt NULL = the run as before). */

static void agt_json_str(FILE *fp, const char *s);   /* defined with the record writer below */
#include "common/json_read.h"   /* the target JSON (AgtJoinNote, AgtState: asm_grow_target_types.inc, before the join round) */

static void agt_state_free(AgtState *st)
{
    free(st->piece_active); free(st->gactive); free(st->hook.rows.r); free(st->hook.absorbed); free(st->jn);
    free(st->fit_src); free(st->fit_dst); free(st->fit_keep);
    memset(st, 0, sizeof *st);
}

/* a file-name-safe copy of the candidate id */
static void agt_safe_name(const char *in, char *out, size_t cap)
{
    size_t k = 0;
    for (; in[k] && k+1 < cap; k++) {
        char c = in[k];
        out[k] = ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-') ? c : '_';
    }
    out[k] = 0;
    if (!k) snprintf(out, cap, "target");
}

/* ---- the input --------------------------------------------------------------------------------------------------- */

static double agt_json_num(const JsonValue *o, const char *key, int *ok)
{
    const JsonValue *v = Json_object_get(o, key);
    if (!v || Json_type(v) != JSON_NUMBER) { *ok = 0; return 0; }
    double d = Json_as_double(v, NAN);
    if (!isfinite(d)) *ok = 0;
    return d;
}

/* the target JSON into *t (arena-backed).  0 ok; -1 refused (the reason on stderr).  The samples' normals are optional. */
static int agt_read(Arena_T arena, const char *path, AgtTargetIn *t)
{
    memset(t, 0, sizeof *t);
    const char *err = NULL;
    const JsonValue *root = Json_parse_file(arena, path, &err);
    if (!root || Json_type(root) != JSON_OBJECT) { fprintf(stderr, "[target] %s: %s\n", path, err ? err : "not a JSON object"); return -1; }
    snprintf(t->path, sizeof t->path, "%s", path);
    const char *cand = Json_as_string(Json_object_get(root, "candidate")), *sheet = Json_as_string(Json_object_get(root, "sheet"));
    snprintf(t->candidate, sizeof t->candidate, "%s", cand ? cand : "target");
    snprintf(t->sheet, sizeof t->sheet, "%s", sheet ? sheet : "");
    const JsonValue *rect = Json_object_get(root, "rect_px");
    if (!rect || Json_type(rect) != JSON_ARRAY || Json_array_len(rect) != 4) { fprintf(stderr, "[target] %s: rect_px must be [u0, v0, u1, v1]\n", path); return -1; }
    for (size_t k = 0; k < 4; k++) t->rect[k] = Json_as_double(Json_array_get(rect, k), NAN);
    if (!isfinite(t->rect[0]) || !isfinite(t->rect[1]) || !isfinite(t->rect[2]) || !isfinite(t->rect[3]) ||
        !(t->rect[2] > t->rect[0]) || !(t->rect[3] > t->rect[1])) { fprintf(stderr, "[target] %s: rect_px is empty or not finite\n", path); return -1; }
    t->voxel_um = Json_member_double(root, "voxel_um", 0);
    const JsonValue *s = Json_object_get(root, "samples");
    if (!s || Json_type(s) != JSON_ARRAY) { fprintf(stderr, "[target] %s: no samples array\n", path); return -1; }
    size_t n = Json_array_len(s);
    t->s = ARENA_ALLOC(arena, (n ? n : 1)*sizeof *t->s);
    for (size_t i = 0; i < n; i++) {
        const JsonValue *o = Json_array_get(s, i); AgtSample *a = t->s+t->n; int ok = 1;
        if (!o || Json_type(o) != JSON_OBJECT) { fprintf(stderr, "[target] %s: sample %zu is not an object\n", path, i); return -1; }
        memset(a, 0, sizeof *a);
        a->u = agt_json_num(o, "u", &ok); a->v = agt_json_num(o, "v", &ok);
        a->p[0] = agt_json_num(o, "z", &ok); a->p[1] = agt_json_num(o, "y", &ok); a->p[2] = agt_json_num(o, "x", &ok);
        if (!ok) { fprintf(stderr, "[target] %s: sample %zu lacks finite u, v, z, y, x\n", path, i); return -1; }
        int okn = 1; double nz = agt_json_num(o, "nz", &okn), ny = agt_json_num(o, "ny", &okn), nx = agt_json_num(o, "nx", &okn);
        if (okn) { a->n[0] = nz; a->n[1] = ny; a->n[2] = nx; }
        a->chart = -1; a->vert = -1; a->d = INFINITY;
        t->n++;
    }
    if (t->n < ASM_TARGET_MIN_ANCHORS) { fprintf(stderr, "[target] %s: %zu samples, at least %d needed\n", path, t->n, (int)ASM_TARGET_MIN_ANCHORS); return -1; }
    fprintf(stderr, "[target] %s: candidate %s on %s, rect [%.0f, %.0f) x [%.0f, %.0f) px, %zu samples\n", path, t->candidate,
            t->sheet[0] ? t->sheet : "-", t->rect[0], t->rect[2], t->rect[1], t->rect[3], t->n);
    return 0;
}

/* ---- the similarity ---------------------------------------------------------------------------------------------- */

/* the least-squares similarity src -> dst over the pairs with keep[i] (complex c = sum conj(p) q / sum |p|^2 about the
 * centroids, t = mean(dst) - c mean(src)); the residuals' rms; -1 with fewer than 2 pairs or coincident sources */
static int agt_sim_solve(const double *src, const double *dst, size_t n, const uint8_t *keep, int mirror, AgtSim *s, double *res)
{
    double mu = 0, mv = 0, mx = 0, my = 0; size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        if (keep && !keep[i]) continue;
        mu += mirror ? -src[2*i] : src[2*i]; mv += src[2*i+1]; mx += dst[2*i]; my += dst[2*i+1]; k++;
    }
    if (k < 2) return -1;
    mu /= (double)k; mv /= (double)k; mx /= (double)k; my /= (double)k;
    double re = 0, im = 0, den = 0;
    for (size_t i = 0; i < n; i++) {
        if (keep && !keep[i]) continue;
        double pu = (mirror ? -src[2*i] : src[2*i])-mu, pv = src[2*i+1]-mv, qx = dst[2*i]-mx, qy = dst[2*i+1]-my;
        re += pu*qx+pv*qy; im += pu*qy-pv*qx; den += pu*pu+pv*pv;
    }
    if (!(den > 1e-12)) return -1;
    s->a = re/den; s->b = im/den; s->m = mirror;
    s->tx = mx-(s->a*mu-s->b*mv); s->ty = my-(s->b*mu+s->a*mv);
    s->scale = hypot(s->a, s->b);
    double acc = 0;
    for (size_t i = 0; i < n; i++) {
        double x, y; agt_sim_apply(s, src[2*i], src[2*i+1], &x, &y);
        double r2 = (x-dst[2*i])*(x-dst[2*i])+(y-dst[2*i+1])*(y-dst[2*i+1]);
        if (res) res[i] = sqrt(r2);
        if (!keep || keep[i]) acc += r2;
    }
    s->rms = sqrt(acc/(double)k); s->anchors = k;
    return 0;
}

static int agt_f64_cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y)-(x < y); }

/* the trimmed fit: every pair, the worst ASM_JOIN_TRIM of the residuals dropped once, the fit again over the kept; the
 * proper and the mirrored similarity tried, the better rms kept.  keep (n) out: the pairs kept.  0 ok. */
static int agt_fit_sim(const double *src, const double *dst, size_t n, uint8_t *keep, AgtSim *best)
{
    double *res = malloc((n ? n : 1)*sizeof *res), *sorted = malloc((n ? n : 1)*sizeof *sorted); uint8_t *kp = malloc(n ? n : 1);
    int found = 0;
    if (!res || !sorted || !kp) { free(res); free(sorted); free(kp); return -1; }
    for (int mirror = 0; mirror < 2; mirror++) {
        AgtSim s; memset(&s, 0, sizeof s);
        memset(kp, 1, n);
        if (agt_sim_solve(src, dst, n, kp, mirror, &s, res)) continue;
        memcpy(sorted, res, n*sizeof *sorted); qsort(sorted, n, sizeof *sorted, agt_f64_cmp);
        double cut = sorted[(size_t)floor((1.0-ASM_JOIN_TRIM)*(double)(n-1))];
        for (size_t i = 0; i < n; i++) kp[i] = (uint8_t)(res[i] <= cut);
        if (agt_sim_solve(src, dst, n, kp, mirror, &s, res)) continue;
        if (!found || s.rms < best->rms) { *best = s; memcpy(keep, kp, n); found = 1; }
    }
    free(res); free(sorted); free(kp);
    return found ? 0 : -1;
}

/* the rect's four corners through the similarity: B's bbox */
static void agt_box_of(const AgtSim *s, const double rect[4], double box[4])
{
    const double cu[4] = {rect[0], rect[2], rect[2], rect[0]}, cv[4] = {rect[1], rect[1], rect[3], rect[3]};
    box[0] = box[2] = INFINITY; box[1] = box[3] = -INFINITY;
    for (int k = 0; k < 4; k++) {
        double x, y; agt_sim_apply(s, cu[k], cv[k], &x, &y);
        box[0] = fmin(box[0], x); box[1] = fmax(box[1], x); box[2] = fmin(box[2], y); box[3] = fmax(box[3], y);
    }
}

/* the similarity from the anchors now in g* (their charts' current points) into the hook; -1 when too few (the hook keeps
 * its last fit) */
static int agt_refit(AgtState *st, const AsmRun *run, const int32_t *piece_of, const size_t *group)
{
    const AgtTargetIn *in = st->in; size_t k = 0;
    for (size_t i = 0; i < in->n; i++) {
        const AgtSample *a = in->s+i;
        if (a->chart < 0 || (size_t)a->chart >= run->n_charts || piece_of[a->chart] < 0 || group[piece_of[a->chart]] != st->root) continue;
        const AsmChart *ch = run->charts+a->chart;
        if (!AsmChart_registered(ch) || (size_t)a->vert >= ch->nv) continue;
        double p[2]; AsmChart_point(ch, (size_t)a->vert, p);
        st->fit_src[2*k] = a->u; st->fit_src[2*k+1] = a->v; st->fit_dst[2*k] = p[0]; st->fit_dst[2*k+1] = p[1]; k++;
    }
    AgtSim s; memset(&s, 0, sizeof s);
    if (k < ASM_TARGET_MIN_ANCHORS || agt_fit_sim(st->fit_src, st->fit_dst, k, st->fit_keep, &s)) return -1;
    st->hook.sim = s;
    agt_box_of(&s, in->rect, st->hook.box);
    if (ASM_TARGET_GROW_MARGIN_VOX > 0 && in->n) {           /* the growth window: the samples' 3-D box widened by the margin */
        double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
        for (size_t q = 0; q < in->n; q++) for (int d = 0; d < 3; d++) { if (in->s[q].p[d] < lo[d]) lo[d] = in->s[q].p[d]; if (in->s[q].p[d] > hi[d]) hi[d] = in->s[q].p[d]; }
        for (int d = 0; d < 3; d++) { st->hook.box3[2*d] = (float)(lo[d]-ASM_TARGET_GROW_MARGIN_VOX); st->hook.box3[2*d+1] = (float)(hi[d]+ASM_TARGET_GROW_MARGIN_VOX); }
        st->hook.has_box3 = 1;
    }
    return 0;
}

/* ---- the resolution ---------------------------------------------------------------------------------------------- */

static size_t agt_cell_key(long a, long b, long c, size_t mask)
{
    uint64_t k = (uint64_t)a*73856093u ^ (uint64_t)b*19349663u ^ (uint64_t)c*83492791u;
    return (size_t)((k*0x9E3779B97F4A7C15ull) >> 20) & mask;
}

/* The anchors, the vote, the fit: g*, the active pieces, the first B.  Called once, in the first round, with the groups as
 * they stand (every piece its own group before any join-first merge).  0 resolved; 1 unresolved (st->state says why; the run
 * goes on as without a target); -1 allocation failure. */
static int agt_resolve(AgtState *st, const AsmRun *run, const int32_t *piece_of, const size_t *group, const size_t *root_chart,
                       size_t n_pieces, size_t n_source)
{
    const AgtTargetIn *in = st->in; size_t n = in->n; int rc = -1;
    double t0 = ves_clock_sec();
    const double cell = ASM_TARGET_MATCH_VOX, r2 = ASM_TARGET_MATCH_VOX*ASM_TARGET_MATCH_VOX;
    size_t buckets = 1024; while (buckets < 2*n) buckets *= 2;
    size_t *head = malloc(buckets*sizeof *head), *next = malloc((n ? n : 1)*sizeof *next), *votes = calloc(n_pieces ? n_pieces : 1, sizeof *votes);
    float *bd = NULL; int32_t *bc = NULL, *bv = NULL; int nthreads = ASM_GROW_TARGET_THREADS;
    st->n_pieces = n_pieces;
    st->piece_active = calloc(n_pieces ? n_pieces : 1, 1); st->gactive = calloc(n_pieces ? n_pieces : 1, 1);
    st->fit_src = malloc(2*(n ? n : 1)*sizeof *st->fit_src); st->fit_dst = malloc(2*(n ? n : 1)*sizeof *st->fit_dst); st->fit_keep = malloc(n ? n : 1);
    if (!head || !next || !votes || !st->piece_active || !st->gactive || !st->fit_src || !st->fit_dst || !st->fit_keep) goto done;
    for (size_t i = 0; i < buckets; i++) head[i] = SIZE_MAX;
    for (size_t i = 0; i < n; i++) {
        const double *p = in->s[i].p;
        size_t key = agt_cell_key((long)floor(p[0]/cell), (long)floor(p[1]/cell), (long)floor(p[2]/cell), buckets-1);
        next[i] = head[key]; head[key] = i;
    }
    /* every registered source chart's vertices against the samples' cells, each thread its own bests */
    bd = malloc((size_t)nthreads*n*sizeof *bd); bc = malloc((size_t)nthreads*n*sizeof *bc); bv = malloc((size_t)nthreads*n*sizeof *bv);
    if (!bd || !bc || !bv) goto done;
    for (size_t i = 0; i < (size_t)nthreads*n; i++) { bd[i] = INFINITY; bc[i] = -1; bv[i] = -1; }
    {
        long nc = (long)(n_source < run->n_charts ? n_source : run->n_charts), c = 0;
#pragma omp parallel for schedule(dynamic, 16) num_threads(ASM_GROW_TARGET_THREADS)
        for (c = 0; c < nc; c++) {
            const AsmChart *ch = run->charts+c; int t = omp_get_thread_num();
            if (piece_of[c] < 0 || !AsmChart_registered(ch) || !ch->xyz) continue;
            float *d_t = bd+(size_t)t*n; int32_t *c_t = bc+(size_t)t*n, *v_t = bv+(size_t)t*n;
            for (size_t v = 0; v < ch->nv; v++) {
                const float *x = ch->xyz+3*v;
                long a0 = (long)floor((x[0]-cell)/cell), a1 = (long)floor((x[0]+cell)/cell);
                long b0 = (long)floor((x[1]-cell)/cell), b1 = (long)floor((x[1]+cell)/cell);
                long c0 = (long)floor((x[2]-cell)/cell), c1 = (long)floor((x[2]+cell)/cell);
                for (long a = a0; a <= a1; a++) for (long b = b0; b <= b1; b++) for (long cc = c0; cc <= c1; cc++) {
                    for (size_t i = head[agt_cell_key(a, b, cc, buckets-1)]; i != SIZE_MAX; i = next[i]) {
                        const double *p = in->s[i].p;
                        double d2 = (p[0]-x[0])*(p[0]-x[0])+(p[1]-x[1])*(p[1]-x[1])+(p[2]-x[2])*(p[2]-x[2]);
                        if (d2 > r2 || (float)d2 > d_t[i]) continue;
                        if ((float)d2 == d_t[i] && (c_t[i] < (int32_t)c || (c_t[i] == (int32_t)c && v_t[i] <= (int32_t)v))) continue;
                        d_t[i] = (float)d2; c_t[i] = (int32_t)c; v_t[i] = (int32_t)v;
                    }
                }
            }
        }
    }
    /* the bests merged: the smallest distance, ties by (chart, vertex) */
    st->n_anch = 0;
    for (size_t i = 0; i < n; i++) {
        AgtSample *a = in->s+i; a->chart = -1; a->vert = -1; a->d = INFINITY;
        for (int t = 0; t < nthreads; t++) {
            float d = bd[(size_t)t*n+i]; int32_t c = bc[(size_t)t*n+i], v = bv[(size_t)t*n+i];
            if (c < 0) continue;
            if (d < a->d || (d == a->d && (c < a->chart || (c == a->chart && v < a->vert)))) { a->d = d; a->chart = c; a->vert = v; }
        }
        if (a->chart >= 0) { a->d = sqrtf(a->d); st->n_anch++; votes[group[piece_of[a->chart]]]++; }
    }
    size_t best = SIZE_MAX, best_votes = 0, others = 0;
    for (size_t p = 0; p < n_pieces; p++) if (votes[p] > best_votes) { best_votes = votes[p]; best = p; }
    if (best == SIZE_MAX || best_votes < ASM_TARGET_MIN_ANCHORS) {
        snprintf(st->state, sizeof st->state, "few_anchors");
        fprintf(stderr, "[target] unresolved: %zu of %zu samples anchored within %.1f vox, the best group holds %zu (%d needed); the rect "
                        "lies on material the ribbon left out, or off this proposal\n", st->n_anch, n, cell, best_votes, (int)ASM_TARGET_MIN_ANCHORS);
        rc = 1; goto done;
    }
    for (size_t p = 0; p < n_pieces; p++) if (votes[p] && p != best) others++;
    st->root = best; st->root_chart0 = (int32_t)root_chart[best]; st->n_anch_root = best_votes; st->votes_other = others;
    for (size_t p = 0; p < n_pieces; p++) st->piece_active[p] = (uint8_t)(votes[group[p]] > 0);   /* g*'s pieces and the other anchored groups' */
    memcpy(st->hook.rect, in->rect, sizeof st->hook.rect);
    st->hook.ct_band = ASM_TARGET_CT_BAND; st->hook.absorb_prov = ASM_TARGET_ABSORB_PROVISIONAL;
    if (agt_refit(st, run, piece_of, group)) { snprintf(st->state, sizeof st->state, "fit"); fprintf(stderr, "[target] unresolved: the similarity fit failed\n"); rc = 1; goto done; }
    if (st->hook.sim.rms > ASM_TARGET_FIT_RMS_VOX) {
        snprintf(st->state, sizeof st->state, "fit");
        fprintf(stderr, "[target] unresolved: the source frame -> layout similarity has rms %.2f vox over %zu anchors (bound %.1f): the rect is not "
                        "one piece of this layout\n", st->hook.sim.rms, st->hook.sim.anchors, (double)ASM_TARGET_FIT_RMS_VOX);
        rc = 1; goto done;
    }
    st->resolved = 1; snprintf(st->state, sizeof st->state, "resolved");
    fprintf(stderr, "[target] resolved in %.1f s: %zu of %zu samples anchored, target group root piece %zu (root chart %d) holds %zu, %zu other "
                    "groups hold the rest (active with it); similarity scale %.4f, turn %.2f deg%s, rms %.2f vox over %zu anchors; B [%.0f, %.0f] x "
                    "[%.0f, %.0f]\n", ves_clock_sec()-t0, st->n_anch, n, best, st->root_chart0, best_votes, others, st->hook.sim.scale,
            atan2(st->hook.sim.b, st->hook.sim.a)*57.29577951308232, st->hook.sim.m ? " (mirrored)" : "", st->hook.sim.rms, st->hook.sim.anchors,
            st->hook.box[0], st->hook.box[1], st->hook.box[2], st->hook.box[3]);
    rc = 0;
done:
    free(head); free(next); free(votes); free(bd); free(bc); free(bv);
    return rc;
}

/* ---- the scope, the order, the coverage -------------------------------------------------------------------------- */

/* gactive[root] = any piece of the group is active (the groups merge, pieces keep their flag) */
static void agt_group_active(AgtState *st, const size_t *group, size_t n_pieces)
{
    memset(st->gactive, 0, n_pieces);
    for (size_t p = 0; p < n_pieces; p++) if (st->piece_active[p]) st->gactive[group[p]] = 1;
}

/* the growth order of the active groups, g* first then the rest as they came (largest first): (area, root) pairs into out;
 * the count.  Without the scope every group, g* moved to the front. */
static size_t agt_order(const AgtState *st, const double *order, size_t n_groups, double *out)
{
    size_t m = 0;
    for (size_t k = 0; k < n_groups; k++) if ((size_t)order[2*k+1] == st->root) { out[0] = order[2*k]; out[1] = order[2*k+1]; m = 1; break; }
    for (size_t k = 0; k < n_groups; k++) {
        size_t r = (size_t)order[2*k+1];
        if (r == st->root || (ASM_TARGET_SCOPE_ACTIVE && !st->gactive[r])) continue;
        out[2*m] = order[2*k]; out[2*m+1] = order[2*k+1]; m++;
    }
    return m;
}

/* B's pixels inside the rect and, of them, the ones a face of g* covers (the layout at 1 px a vox, the raster the fill
 * uses).  -1 when B is past ASM_TARGET_MAX_PX or on allocation failure (the counts then stay). */
static int agt_coverage(const AgtState *st, const AsmRun *run, const int32_t *piece_of, const size_t *group, double *inside_px, double *covered_px)
{
    const double *b = st->hook.box;
    if (!isfinite(b[0]) || !isfinite(b[1]) || !isfinite(b[2]) || !isfinite(b[3])) return -1;
    long i0 = (long)floor(b[0]), i1 = (long)ceil(b[1]), j0 = (long)floor(b[2]), j1 = (long)ceil(b[3]);
    if (i1 < i0 || j1 < j0) return -1;
    size_t W = (size_t)(i1-i0+1), H = (size_t)(j1-j0+1);
    if (W*H > (size_t)ASM_TARGET_MAX_PX) return -1;
    uint8_t *bits = calloc(W*H, 1); if (!bits) return -1;
    for (size_t c = 0; c < run->n_charts; c++) {
        const AsmChart *ch = run->charts+c;
        if (piece_of[c] < 0 || group[piece_of[c]] != st->root || !AsmChart_registered(ch)) continue;
        for (size_t t = 0; t < ch->nf; t++) {
            const int32_t *f = ch->faces+3*t; double q[3][2];
            for (int a = 0; a < 3; a++) AsmChart_point(ch, (size_t)f[a], q[a]);
            double det = (q[1][0]-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(q[1][1]-q[0][1]);
            if (!(fabs(det) > 1e-12)) continue;
            double bu0 = fmin(q[0][0], fmin(q[1][0], q[2][0])), bu1 = fmax(q[0][0], fmax(q[1][0], q[2][0]));
            double bv0 = fmin(q[0][1], fmin(q[1][1], q[2][1])), bv1 = fmax(q[0][1], fmax(q[1][1], q[2][1]));
            if (bu1 < (double)i0 || bu0 > (double)i1 || bv1 < (double)j0 || bv0 > (double)j1) continue;
            long fi0 = (long)ceil(bu0), fi1 = (long)floor(bu1), fj0 = (long)ceil(bv0), fj1 = (long)floor(bv1);
            if (fi0 < i0) fi0 = i0;
            if (fi1 > i1) fi1 = i1;
            if (fj0 < j0) fj0 = j0;
            if (fj1 > j1) fj1 = j1;
            for (long j = fj0; j <= fj1; j++) for (long i = fi0; i <= fi1; i++) {
                double x = (double)i, y = (double)j;
                double l1 = ((x-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(y-q[0][1]))/det;
                double l2 = ((q[1][0]-q[0][0])*(y-q[0][1])-(x-q[0][0])*(q[1][1]-q[0][1]))/det;
                double l0 = 1-l1-l2;
                if (l0 < -1e-9 || l1 < -1e-9 || l2 < -1e-9) continue;
                bits[(size_t)(j-j0)*W+(size_t)(i-i0)] = 1;
            }
        }
    }
    size_t ins = 0, cov = 0;
    for (long j = j0; j <= j1; j++) for (long i = i0; i <= i1; i++) {
        if (!agt_hook_inside(&st->hook, (double)i, (double)j)) continue;
        ins++; cov += bits[(size_t)(j-j0)*W+(size_t)(i-i0)];
    }
    free(bits);
    *inside_px = (double)ins; *covered_px = (double)cov;
    return 0;
}

/* ---- the absorption's trim ----------------------------------------------------------------------------------------- */

/* After a round's push (the charts from `before` on are the round's fill and growth): the faces of OTHER groups' provisional
 * charts whose every vertex lies within the contact bound of a NEW vertex of the target group are dropped -- the target's
 * growth or fill took that papyrus (the acceptance and the fill's guard passed over the foreign provisional point on the
 * target's sheet), so no two copies stay within ASM_GROW_OTHER_VOX.  Source faces are never touched.  0 ok. */
static int agt_trim_foreign(AgtState *st, AsmRun *run, const int32_t *piece_of, const size_t *group, size_t n_source, size_t before)
{
    ApgHash h; memset(&h, 0, sizeof h); size_t expect = 0; int rc = -1; size_t dropped = 0, charts = 0; double area = 0;
    for (size_t c = before; c < run->n_charts; c++) if (piece_of[c] >= 0 && group[piece_of[c]] == st->root) expect += run->charts[c].nv;
    if (!expect) return 0;
    if (apg_hash_init(&h, expect+1, ASM_GROW_HASH_CELL) || apg_hash_reserve(&h, expect)) { apg_hash_free(&h); return -1; }
    for (size_t c = before; c < run->n_charts; c++) {
        const AsmChart *ch = run->charts+c;
        if (piece_of[c] < 0 || group[piece_of[c]] != st->root) continue;
        for (size_t v = 0; v < ch->nv; v++) if (apg_hash_add(&h, ch->xyz+3*v, 0, 0, (int32_t)st->root)) goto done;
    }
    for (size_t c = n_source; c < run->n_charts; c++) {
        AsmChart *ch = run->charts+c;
        if (piece_of[c] < 0 || group[piece_of[c]] == st->root || !ch->nf || !AsmChart_registered(ch)) continue;
        size_t kept = 0, was = ch->nf;
        for (size_t t = 0; t < ch->nf; t++) {
            const int32_t *f = ch->faces+3*t; int under = 1;
            for (int k = 0; k < 3 && under; k++) {
                const float *x = ch->xyz+3*(size_t)f[k]; double q[3] = {x[0], x[1], x[2]};
                under = apg_hash_conflict(&h, q, NULL, -1, 0, 0, ASM_GROW_OTHER_VOX, 0, 0, NULL) == 1;
            }
            if (under) {
                const float *a = ch->xyz+3*(size_t)f[0], *b = ch->xyz+3*(size_t)f[1], *e = ch->xyz+3*(size_t)f[2];
                double u1[3] = {b[0]-a[0], b[1]-a[1], b[2]-a[2]}, w1[3] = {e[0]-a[0], e[1]-a[1], e[2]-a[2]};
                double n3[3] = {u1[1]*w1[2]-u1[2]*w1[1], u1[2]*w1[0]-u1[0]*w1[2], u1[0]*w1[1]-u1[1]*w1[0]};
                area += 0.5*sqrt(n3[0]*n3[0]+n3[1]*n3[1]+n3[2]*n3[2]); dropped++; continue;
            }
            if (kept != t) memcpy(ch->faces+3*kept, f, 3*sizeof *f);
            kept++;
        }
        ch->nf = kept; charts += kept != was;
    }
    st->trimmed_faces += dropped; st->trimmed_area += area; st->absorbed_total += st->hook.n_abs;
    if (dropped || st->hook.n_abs)
        fprintf(stderr, "[target] absorption: %zu grown nodes passed over another group's provisional material on the target's sheet; %zu foreign "
                        "provisional faces under the target's new material dropped (%.0f vox^2, %zu charts)\n", st->hook.n_abs, dropped, area, charts);
    rc = 0;
done:
    apg_hash_free(&h);
    return rc;
}

/* ---- the joins' notes ---------------------------------------------------------------------------------------------- */

static int agt_note_join(AgtState *st, int32_t other_piece, size_t other_group, const char *verdict, int round, int action)
{
    if (st->n_jn == st->cap_jn) {
        size_t cap = st->cap_jn ? 2*st->cap_jn : 256; AgtJoinNote *nj = realloc(st->jn, cap*sizeof *nj);
        if (!nj) return -1;
        st->jn = nj; st->cap_jn = cap;
    }
    AgtJoinNote *j = st->jn+st->n_jn++;
    j->other_piece = other_piece; j->other_group = other_group; j->round = round; j->action = action;
    snprintf(j->verdict, sizeof j->verdict, "%s", verdict ? verdict : "-");
    return 0;
}

/* ---- the record and the deliverable ------------------------------------------------------------------------------ */

static double agt_cm2(const AgtState *st, double px)
{
    double um = st->in->voxel_um; if (!(um > 0)) return 0;
    return px*(um/10000.0)*(um/10000.0);
}

/* g*'s faces in its final frame (every registered chart of the group: source, growth, fill, membranes), only the vertices a
 * face uses: target_piece_<id>.vmesh (uv64), _chart.i32 (the owning source chart) and _attr.u8 (1 source, 2 growth, 3 fill,
 * 4 membrane); the counts and areas into st.  0 ok. */
static int agt_write_piece(AgtState *st, const AsmRun *run, const int32_t *piece_of, const size_t *group, const AgjSurface *surf,
                           size_t n_source, const int32_t *owner_map, const char *dir, const AgjPackRow *rows, const AgjMotion *motion,
                           const double *shift, size_t n_pieces)
{
    /* rows / motion / shift / n_pieces (nullable rows: no pack file): the final region_pack.csv's inputs (alf_run_growjoin 3.) */
    char name[160], path[2048]; agt_safe_name(st->in->candidate, name, sizeof name);
    size_t nv = 0, nf = 0, nc = run->n_charts; int rc = -1;
    float *xyz = NULL; double *uv = NULL; int32_t *faces = NULL, *chart = NULL, *map = NULL; uint8_t *attr = NULL; FILE *fp = NULL;
    double bb[4] = {INFINITY, -INFINITY, INFINITY, -INFINITY};
    for (size_t c = 0; c < nc; c++) {
        const AsmChart *ch = run->charts+c;
        if (piece_of[c] < 0 || group[piece_of[c]] != st->root || !AsmChart_registered(ch)) continue;
        nv += ch->nv; nf += ch->nf;
        for (size_t v = 0; v < ch->nv; v++) { double p[2]; AsmChart_point(ch, v, p); bb[0] = fmin(bb[0], p[0]); bb[1] = fmax(bb[1], p[0]); bb[2] = fmin(bb[2], p[1]); bb[3] = fmax(bb[3], p[1]); }
    }
    /* the piece re-packed at the origin: its bbox starts at the ribbon gap (ASM_TARGET_PIECE_GAP) on both axes */
    double sh[2] = {isfinite(bb[0]) ? (double)ASM_TARGET_PIECE_GAP-bb[0] : 0, isfinite(bb[2]) ? (double)ASM_TARGET_PIECE_GAP-bb[2] : 0};
    memcpy(st->piece_shift, sh, sizeof sh); memcpy(st->piece_box, bb, sizeof bb);
    if (nv > (size_t)INT32_MAX) return -1;
    xyz = malloc(3*(nv ? nv : 1)*sizeof *xyz); uv = malloc(2*(nv ? nv : 1)*sizeof *uv); faces = malloc(3*(nf ? nf : 1)*sizeof *faces);
    chart = malloc((nv ? nv : 1)*sizeof *chart); attr = malloc(nv ? nv : 1);
    if (!xyz || !uv || !faces || !chart || !attr) goto done;
    size_t at = 0, ft = 0; double area[5] = {0, 0, 0, 0, 0};
    for (size_t c = 0; c < nc; c++) {
        const AsmChart *ch = run->charts+c;
        if (piece_of[c] < 0 || group[piece_of[c]] != st->root || !AsmChart_registered(ch) || !ch->nf) continue;
        int kind = c < n_source ? 1 : surf[c-n_source].kind == 2 ? 2 : surf[c-n_source].kind == 3 ? 4 : 3;
        int32_t *nm = realloc(map, (ch->nv ? ch->nv : 1)*sizeof *nm); if (!nm) goto done; map = nm;
        for (size_t v = 0; v < ch->nv; v++) map[v] = -1;
        for (size_t t = 0; t < 3*ch->nf; t++) map[ch->faces[t]] = 0;
        size_t m = 0;
        for (size_t v = 0; v < ch->nv; v++) {
            if (map[v] < 0) continue;
            size_t w = at+m; map[v] = (int32_t)m++;
            for (int d = 0; d < 3; d++) xyz[3*w+(size_t)d] = ch->xyz[3*v+(size_t)d];
            AsmChart_point(ch, v, uv+2*w); uv[2*w] += sh[0]; uv[2*w+1] += sh[1];
            chart[w] = c < n_source ? (int32_t)c : (owner_map ? owner_map[c] : -1); attr[w] = (uint8_t)kind;
        }
        for (size_t t = 0; t < ch->nf; t++) {
            const int32_t *f = ch->faces+3*t;
            for (int k = 0; k < 3; k++) faces[3*(ft+t)+(size_t)k] = (int32_t)at+map[f[k]];
            const float *a = ch->xyz+3*(size_t)f[0], *b = ch->xyz+3*(size_t)f[1], *e = ch->xyz+3*(size_t)f[2];
            double u1[3] = {b[0]-a[0], b[1]-a[1], b[2]-a[2]}, w1[3] = {e[0]-a[0], e[1]-a[1], e[2]-a[2]};
            double n3[3] = {u1[1]*w1[2]-u1[2]*w1[1], u1[2]*w1[0]-u1[0]*w1[2], u1[0]*w1[1]-u1[1]*w1[0]};
            area[kind] += 0.5*sqrt(n3[0]*n3[0]+n3[1]*n3[1]+n3[2]*n3[2]);
        }
        at += m; ft += ch->nf;
    }
    st->piece_nv = at; st->piece_nf = ft; memcpy(st->piece_area, area, sizeof area);
    snprintf(path, sizeof path, "%s/target_piece_%s.vmesh", dir, name);
    if (ft && MeshBin_write_uv64(path, xyz, at, faces, ft, uv)) goto done;
    snprintf(path, sizeof path, "%s/target_piece_%s_chart.i32", dir, name);
    if (!(fp = fopen(path, "wb"))) goto done;
    if ((at && fwrite(chart, sizeof *chart, at, fp) != at) || fclose(fp)) { fp = NULL; goto done; }
    fp = NULL;
    snprintf(path, sizeof path, "%s/target_piece_%s_attr.u8", dir, name);
    if (!(fp = fopen(path, "wb"))) goto done;
    if ((at && fwrite(attr, 1, at, fp) != at) || fclose(fp)) { fp = NULL; goto done; }
    fp = NULL;
    /* the layout record: the piece's extent at the origin, the shift, and the SOURCE-frame similarity composed with it */
    snprintf(path, sizeof path, "%s/target_piece_%s_layout.json", dir, name);
    if (!(fp = fopen(path, "wb"))) goto done;
    {
        const AgtSim *s = &st->hook.sim;
        double w = isfinite(bb[0]) ? bb[1]-bb[0]+2*(double)ASM_TARGET_PIECE_GAP : 0, hh = isfinite(bb[2]) ? bb[3]-bb[2]+2*(double)ASM_TARGET_PIECE_GAP : 0;
        fprintf(fp, "{\"schema\":\"native-candidate-fill-piece-v1\",\"doc\":\"the target group's faces alone, re-packed at the origin (uv = the run's "
                    "layout + shift; the gap on every side): a one-piece ribbon for a draft sheet; sim_piece maps the SOURCE sheet's px into it\","
                    "\"candidate\":"); agt_json_str(fp, st->in->candidate);
        fprintf(fp, ",\"regions\":1,\"charts\":%zu,\"vertices\":%zu,\"faces\":%zu,\"width\":%.17g,\"height\":%.17g,\"gap\":%.17g,\"shift\":[%.17g,%.17g],"
                    "\"layout_box\":[%.17g,%.17g,%.17g,%.17g],\"area\":{\"source\":%.6f,\"growth\":%.6f,\"fill\":%.6f,\"membrane\":%.6f},"
                    "\"sim_piece\":{\"a\":%.17g,\"b\":%.17g,\"tx\":%.17g,\"ty\":%.17g,\"mirror\":%d},\"rect_px\":[%.17g,%.17g,%.17g,%.17g],"
                    "\"files\":{\"mesh\":\"target_piece_%s.vmesh\",\"chart\":\"target_piece_%s_chart.i32\",\"attr\":\"target_piece_%s_attr.u8\",\"pack\":\"target_piece_%s_pack.csv\"}}\n",
                (size_t)0, at, ft, w, hh, (double)ASM_TARGET_PIECE_GAP, sh[0], sh[1], bb[0], bb[1], bb[2], bb[3], area[1], area[2], area[3], area[4],
                s->a, s->b, s->tx+sh[0], s->ty+sh[1], s->m, st->in->rect[0], st->in->rect[1], st->in->rect[2], st->in->rect[3], name, name, name, name);
        if (fclose(fp)) { fp = NULL; goto done; }
        fp = NULL;
    }
    /* the pack rows of the piece's source charts, shifted with it (the ribbon's region_pack.csv rule, asm_grow_join.inc 3.) */
    if (rows) {
        snprintf(path, sizeof path, "%s/target_piece_%s_pack.csv", dir, name);
        if (!(fp = fopen(path, "wb"))) goto done;
        int okay = fprintf(fp, "chart,protected_region,du,dv,origin_u,origin_v,cosine,sine,sequence,approx_turn_lo,approx_turn_hi,source_supported_charts,mirror\n") >= 0;
        for (size_t c = 0; c < n_source && okay; c++) {
            const AgjPackRow *r = rows+c; if (!r->used || piece_of[c] < 0 || group[piece_of[c]] != st->root || !AsmChart_registered(run->charts+c)) continue;
            AgjMotion mo = motion[piece_of[c]]; size_t g = group[piece_of[c]];
            double tx = mo.tx+(shift ? shift[2*g] : 0)+sh[0], ty = mo.ty+(shift ? shift[2*g+1] : 0)+sh[1];
            double du = mo.m ? -r->du : r->du, rs = mo.m ? -r->sine : r->sine;
            okay = fprintf(fp, "%zu,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%zu,%.17g,%.17g,%zu,%d\n", r->chart, (size_t)st->root, mo.c*du-mo.s*r->dv+tx,
                           mo.s*du+mo.c*r->dv+ty, r->ou, r->ov, mo.c*r->cosine-mo.s*rs, mo.s*r->cosine+mo.c*rs, (size_t)0, r->turn_lo, r->turn_hi,
                           r->supported, r->mirror^mo.m) >= 0;
        }
        (void)n_pieces;
        if (fclose(fp) || !okay) { fp = NULL; goto done; }
        fp = NULL;
    }
    fprintf(stderr, "[target] target piece: %zu vertices, %zu faces; area source %.0f, growth %.0f, fill %.0f, membrane %.0f vox^2 -> %s\n",
            at, ft, area[1], area[2], area[3], area[4], path);
    rc = 0;
done:
    if (fp) fclose(fp);
    free(xyz); free(uv); free(faces); free(chart); free(attr); free(map);
    return rc;
}

static void agt_json_str(FILE *fp, const char *s)
{
    fputc('"', fp);
    for (; *s; s++) { if (*s == '"' || *s == '\\') fputc('\\', fp); if ((unsigned char)*s >= 32) fputc(*s, fp); }
    fputc('"', fp);
}

/* fill_target_<id>.json: the state, the resolution, the similarity, B, the coverage per round, g*'s pairs' verdicts, the
 * piece written, the constants.  0 ok. */
static int agt_write_json(const AgtState *st, const char *dir, size_t rounds, const size_t *root_chart, size_t n_pieces)
{
    char name[160], path[2048]; agt_safe_name(st->in->candidate, name, sizeof name);
    snprintf(path, sizeof path, "%s/fill_target_%s.json", dir, name);
    FILE *fp = fopen(path, "wb"); if (!fp) return -1;
    const AgtTargetIn *in = st->in; const AgtSim *s = &st->hook.sim;
    fprintf(fp, "{\"schema\":\"native-candidate-fill-v1\",\"doc\":\"one user-tagged submission rectangle (candidate_fill.py locate -> target.json) "
                "resolved to a grow-join group, grown/filled/joined with the target first and the other groups frozen as guards; "
                "coverage = B's pixels inside the rect that a face of the target group covers (1 px a vox of the layout)\",");
    fprintf(fp, "\"candidate\":"); agt_json_str(fp, in->candidate); fprintf(fp, ",\"sheet\":"); agt_json_str(fp, in->sheet);
    fprintf(fp, ",\"target_json\":"); agt_json_str(fp, in->path);
    fprintf(fp, ",\"state\":\"%s\",\"rect_px\":[%.17g,%.17g,%.17g,%.17g],\"voxel_um\":%.17g,\"samples\":%zu,\"anchored\":%zu,\"anchored_in_target\":%zu,",
            st->state[0] ? st->state : "unresolved", in->rect[0], in->rect[1], in->rect[2], in->rect[3], in->voxel_um, in->n, st->n_anch, st->n_anch_root);
    fprintf(fp, "\"rounds\":%zu,\"target\":{\"root_piece\":%zu,\"root_chart\":%d,\"other_anchored_groups\":%zu,\"scope_active\":%d,"
                "\"ct_band\":%d,\"absorb_provisional\":%d},", rounds, st->resolved ? st->root : (size_t)0, st->resolved ? st->root_chart0 : -1,
            st->votes_other, (int)ASM_TARGET_SCOPE_ACTIVE, st->hook.ct_band, st->hook.absorb_prov);
    fprintf(fp, "\"sim\":{\"a\":%.17g,\"b\":%.17g,\"tx\":%.17g,\"ty\":%.17g,\"scale\":%.17g,\"turn_deg\":%.17g,\"mirror\":%d,\"rms\":%.17g,\"anchors\":%zu},",
            s->a, s->b, s->tx, s->ty, s->scale, atan2(s->b, s->a)*57.29577951308232, s->m, s->rms, s->anchors);
    fprintf(fp, "\"box\":[%.17g,%.17g,%.17g,%.17g],", st->hook.box[0], st->hook.box[1], st->hook.box[2], st->hook.box[3]);
    fprintf(fp, "\"coverage\":{\"inside_px\":%.0f,\"before_px\":%.0f,\"after_px\":%.0f,\"before_frac\":%.6f,\"after_frac\":%.6f,"
                "\"inside_cm2\":%.6f,\"before_cm2\":%.6f,\"after_cm2\":%.6f,\"stalled_rounds\":%d,\"per_round\":[",
            st->cover_inside, st->cover0, st->cover_now, st->cover_inside > 0 ? st->cover0/st->cover_inside : 0.0,
            st->cover_inside > 0 ? st->cover_now/st->cover_inside : 0.0, agt_cm2(st, st->cover_inside), agt_cm2(st, st->cover0),
            agt_cm2(st, st->cover_now), st->stalled);
    for (int k = 0; k < st->n_cover; k++) fprintf(fp, "%s{\"round\":%d,\"covered_px\":%.0f}", k ? "," : "", st->round_of[k], st->cover_round[k]);
    fprintf(fp, "]},\"joins\":[");
    for (size_t k = 0; k < st->n_jn; k++) {
        const AgtJoinNote *j = st->jn+k;
        int32_t oc = j->other_piece >= 0 && (size_t)j->other_piece < n_pieces ? (int32_t)root_chart[j->other_piece] : -1;
        fprintf(fp, "%s{\"round\":%d,\"other_piece\":%d,\"other_root_chart\":%d,\"other_group\":%zu,\"verdict\":\"%s\",\"action\":%d}",
                k ? "," : "", j->round, j->other_piece, oc, j->other_group, j->verdict, j->action);
    }
    fprintf(fp, "],\"absorbed_nodes\":%zu,\"trimmed_faces\":%zu,\"trimmed_area\":%.6f,", st->absorbed_total, st->trimmed_faces, st->trimmed_area);
    fprintf(fp, "\"piece\":{\"file\":\"target_piece_%s.vmesh\",\"vertices\":%zu,\"faces\":%zu,\"area_source\":%.6f,\"area_growth\":%.6f,"
                "\"area_fill\":%.6f,\"area_membrane\":%.6f},", name, st->piece_nv, st->piece_nf, st->piece_area[1], st->piece_area[2],
            st->piece_area[3], st->piece_area[4]);
    fprintf(fp, "\"constants\":{\"match_vox\":%g,\"min_anchors\":%d,\"fit_rms_vox\":%g,\"same_sheet_vox\":%g,\"stall_frac\":%g,\"stall_rounds\":%d,"
                "\"scope_active\":%d,\"ct_band\":%d,\"absorb_provisional\":%d,\"absorb_source\":%d,\"adopt\":%d,\"max_px\":%.0f}}\n",
            (double)ASM_TARGET_MATCH_VOX, (int)ASM_TARGET_MIN_ANCHORS, (double)ASM_TARGET_FIT_RMS_VOX, (double)ASM_TARGET_SAME_SHEET_VOX,
            (double)ASM_TARGET_STALL_FRAC, (int)ASM_TARGET_STALL_ROUNDS, (int)ASM_TARGET_SCOPE_ACTIVE, (int)ASM_TARGET_CT_BAND,
            (int)ASM_TARGET_ABSORB_PROVISIONAL, (int)ASM_TARGET_ABSORB_SOURCE, (int)ASM_TARGET_ADOPT, (double)ASM_TARGET_MAX_PX);
    int ok = !ferror(fp);
    if (fclose(fp)) ok = 0;
    if (ok) fprintf(stderr, "[target] record -> %s\n", path);
    return ok ? 0 : -1;
}
