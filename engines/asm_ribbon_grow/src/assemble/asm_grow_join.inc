/* asm_grow_join.inc -- grow-join rounds of the winding ribbon (v6, 2026-10-22).
 *
 * The user (2026-10-22): "if we now have meshes that can be joined post-growth round (i.e. they now have a connection or
 * an overlap), join them. we should in this case obviously prune the overlap and then make them behave nicely, and
 * probably at that point just re-parameterize them after a join; and then continue to try to apply growth to the new
 * pieces. We want a nice, big, bottom-up, iterative-recursive happy algorithm."
 *
 * A round (alf_run): every piece grows (asm_piece_grow.inc); the round's fill and growth become in-memory charts of
 * their piece (agj_push_surface), so the next round grows from the new frontier; then the JOINS:
 *   FRONTS  the witnesses, recorded while growing: a node refused because another laid-out piece's surface lies within
 *           ASM_GROW_OTHER_VOX of it IN ITS TANGENT PLANE (apg_piece), and a grown node the resolution dropped because a
 *           larger piece's growth already shows that papyrus, in its tangent plane (alf_resolve: the pruned overlap).
 *           Each record is one physical point in both pieces' layouts (ApgFront).
 *   GATES   per piece pair with >= ASM_JOIN_MIN_CORR records: a rigid 2-D fit of the other's layout onto this one's,
 *           trimmed (ASM_JOIN_TRIM), within the seam bound ASM_JOIN_RMS_VOX; never a reflection (every ribbon region
 *           shares the reading handedness, so two pieces of one sheet meet by a proper rotation: a better mirrored fit
 *           means opposite faces); UNIMODAL (the thirds of the front along its principal axis agree with the whole fit
 *           within ASM_JOIN_UNIMODAL_VOX / _DEG: a sheet switch inside a seam is bimodal); and NO OVERLAP: placed by the
 *           fit, the other group's covered cells (ASM_JOIN_CELL_VOX) land on this group's off the seam band for at most
 *           ASM_JOIN_OVERLAP_FRAC of them (stacked material, a fold, or a layout the rigid fit cannot reconcile).
 *   MERGES  largest support first, by union-find with motions: the other group's charts -- source, fill, growth --
 *           move rigidly into this group's frame; the seam between them becomes interior, filled by the next round.
 * The rounds stop when a round neither joins nor grows ASM_GROWJOIN_MIN_GAIN of the shown area.  The ledger is
 * grow_joins.csv. */

#include <omp.h>
#include "asm_progress.h"
#include "asm_continuity.h"          /* (relax pilot) AsmContinuity_retrim */
#include "../remesh/weld_cleanup.h"  /* (relax pilot) the mesh-quality pass */

#define AGJ_PI 3.14159265358979323846   /* MSVC defines no pi constant without _USE_MATH_DEFINES */

/* a 2-D rigid motion q -> R(c, s) M q + t, M the reflection u -> -u when m (v8g: a FOLD -- a crushed scroll's flattened
 * loop shows its two layers to the ribbon as mirror images, every region facing out, so the sheet continues around the
 * fold by a reflection), else the identity */
typedef struct AgjMotion { double c, s, tx, ty; int m; } AgjMotion;

static AgjMotion agj_identity(void) { AgjMotion m = {1, 0, 0, 0, 0}; return m; }

static void agj_apply(const AgjMotion *m, const double p[2], double q[2])
{
    double x = m->m ? -p[0] : p[0], y = p[1];
    q[0] = m->c*x-m->s*y+m->tx; q[1] = m->s*x+m->c*y+m->ty;
}

/* a after b: R_a M_a (R_b M_b p + t_b) + t_a, with M R(phi) = R(-phi) M */
static AgjMotion agj_compose(const AgjMotion *a, const AgjMotion *b)
{
    AgjMotion r; double bs = a->m ? -b->s : b->s, btx = a->m ? -b->tx : b->tx;
    r.c = a->c*b->c-a->s*bs; r.s = a->s*b->c+a->c*bs;
    r.tx = a->c*btx-a->s*b->ty+a->tx; r.ty = a->s*btx+a->c*b->ty+a->ty; r.m = a->m^b->m;
    double l = sqrt(r.c*r.c+r.s*r.s); if (l > 0) { r.c /= l; r.s /= l; }   /* keep it a rotation */
    return r;
}

/* p = M R(-th) (q - t) = R(th) M q - R(th) M t when reflecting; R(-th) (q - t) otherwise */
static AgjMotion agj_inverse(const AgjMotion *m)
{
    AgjMotion r;
    if (m->m) { r.c = m->c; r.s = m->s; r.tx = m->c*m->tx+m->s*m->ty; r.ty = m->s*m->tx-m->c*m->ty; r.m = 1; return r; }
    r.c = m->c; r.s = -m->s; r.m = 0;
    r.tx = -(m->c*m->tx+m->s*m->ty); r.ty = -(-m->s*m->tx+m->c*m->ty);
    return r;
}

static int agj_is_identity(const AgjMotion *m)
{
    return !m->m && fabs(m->c-1) < 1e-12 && fabs(m->s) < 1e-12 && fabs(m->tx) < 1e-9 && fabs(m->ty) < 1e-9;
}

/* the rigid fit of qb onto qa (b's frame into a's), trimmed: fit, drop the worst ASM_JOIN_TRIM of the residuals, refit;
 * rms over the kept.  mirror: qb reflected u -> -u first.  Returns 0 on success. */
static int agj_fit(const double *qa, const double *qb, size_t n, int mirror, AgjMotion *m, double *rms, double *scratch)
{
    double *a = scratch, *b = scratch+2*n, *res = scratch+4*n;
    for (size_t i = 0; i < n; i++) { a[2*i] = qa[2*i]; a[2*i+1] = qa[2*i+1]; b[2*i] = mirror ? -qb[2*i] : qb[2*i]; b[2*i+1] = qb[2*i+1]; }
    double th = 0, tx = 0, ty = 0, r = 0;
    if (AsmRelate_rigid_fit(a, b, NULL, n, &th, &tx, &ty, &r)) return -1;
    double c = cos(th), s = sin(th);
    for (size_t i = 0; i < n; i++) {
        double x = c*b[2*i]-s*b[2*i+1]+tx-a[2*i], y = s*b[2*i]+c*b[2*i+1]+ty-a[2*i+1];
        res[i] = x*x+y*y;
    }
    /* the kept fraction: the residual at the (1 - TRIM) quantile */
    double *sorted = scratch+5*n; memcpy(sorted, res, n*sizeof *sorted);
    size_t k = (size_t)floor((1.0-ASM_JOIN_TRIM)*(double)(n-1));
    for (size_t i = 0; i <= k; i++) {                              /* partial selection sort up to k (n is capped) */
        size_t best = i; for (size_t j = i+1; j < n; j++) if (sorted[j] < sorted[best]) best = j;
        double t = sorted[i]; sorted[i] = sorted[best]; sorted[best] = t;
    }
    double cut = sorted[k]; size_t kept = 0;
    for (size_t i = 0; i < n; i++) if (res[i] <= cut) { a[2*kept] = a[2*i]; a[2*kept+1] = a[2*i+1]; b[2*kept] = b[2*i]; b[2*kept+1] = b[2*i+1]; kept++; }
    if (kept < 3 || AsmRelate_rigid_fit(a, b, NULL, kept, &th, &tx, &ty, &r)) return -1;
    m->c = cos(th); m->s = sin(th); m->tx = tx; m->ty = ty; m->m = mirror; *rms = r;
    return 0;
}

/* the thirds of a front along its principal axis (in a's frame), each fitted on its own: the largest disagreement with
 * the whole fit at the third's own centroid (vox) and in rotation (deg).  Returns -1 when the front is too short to
 * tell (a third with fewer than 8 records). */
static int agj_unimodal(const double *qa, const double *qb, size_t n, const AgjMotion *whole, double *dev_vox, double *dev_deg,
                        double *dev_disp, size_t min_third, double *scratch)
{
    double mx = 0, my = 0;
    for (size_t i = 0; i < n; i++) { mx += qa[2*i]; my += qa[2*i+1]; }
    mx /= (double)n; my /= (double)n;
    double sxx = 0, sxy = 0, syy = 0;
    for (size_t i = 0; i < n; i++) { double x = qa[2*i]-mx, y = qa[2*i+1]-my; sxx += x*x; sxy += x*y; syy += y*y; }
    double ang = 0.5*atan2(2*sxy, sxx-syy), ax = cos(ang), ay = sin(ang);
    double *proj = scratch, *pa = scratch+n, *pb = scratch+3*n, *fs = scratch+5*n;
    for (size_t i = 0; i < n; i++) proj[i] = (qa[2*i]-mx)*ax+(qa[2*i+1]-my)*ay;
    /* the tertile cuts by selection on a copy */
    double *sorted = fs; memcpy(sorted, proj, n*sizeof *sorted);
    for (size_t i = 1; i < n; i++) { double t = sorted[i]; size_t j = i; while (j > 0 && sorted[j-1] > t) { sorted[j] = sorted[j-1]; j--; } sorted[j] = t; }
    double cut1 = sorted[n/3], cut2 = sorted[(2*n)/3];
    *dev_vox = 0; *dev_deg = 0; *dev_disp = 0;
    double th_whole = atan2(whole->s, whole->c);
    for (int t = 0; t < 3; t++) {
        size_t k = 0; double cb0 = 0, cb1 = 0;
        for (size_t i = 0; i < n; i++) {
            int third = proj[i] < cut1 ? 0 : proj[i] < cut2 ? 1 : 2;
            if (third != t) continue;
            pa[2*k] = qa[2*i]; pa[2*k+1] = qa[2*i+1]; pb[2*k] = qb[2*i]; pb[2*k+1] = qb[2*i+1];
            cb0 += qb[2*i]; cb1 += qb[2*i+1]; k++;
        }
        if (k < min_third) return -1;
        double th = 0, tx = 0, ty = 0, r = 0;
        if (AsmRelate_rigid_fit(pa, pb, NULL, k, &th, &tx, &ty, &r)) return -1;
        double cen[2] = {cb0/(double)k, cb1/(double)k}, w[2];
        agj_apply(whole, cen, w);
        double p0 = cos(th)*cen[0]-sin(th)*cen[1]+tx, p1 = sin(th)*cen[0]+cos(th)*cen[1]+ty;
        *dev_vox = fmax(*dev_vox, hypot(p0-w[0], p1-w[1]));
        double d = fabs(remainder(th-th_whole, 2*AGJ_PI))*180/AGJ_PI;
        *dev_deg = fmax(*dev_deg, d);
        double ct = cos(th), st = sin(th), d2 = 0;   /* (2026-10-30) the two motions apart over this third's own records */
        for (size_t j = 0; j < k; j++) {
            double q[2] = {pb[2*j], pb[2*j+1]}, wq[2];
            agj_apply(whole, q, wq);
            double x = ct*q[0]-st*q[1]+tx-wq[0], y = st*q[0]+ct*q[1]+ty-wq[1];
            d2 += x*x+y*y;
        }
        *dev_disp = fmax(*dev_disp, sqrt(d2/(double)k));
    }
    return 0;
}

/* (2026-10-30) the records' extent in a's frame: the equivalent length sqrt(12 x their mean squared distance from their
 * centroid) -- a front's length for records evenly along it, a few vox for a point contact, whatever their count */
static double agj_extent_vox(const double *qa, size_t n)
{
    if (n < 2) return 0;
    double mx = 0, my = 0, s = 0;
    for (size_t i = 0; i < n; i++) { mx += qa[2*i]; my += qa[2*i+1]; }
    mx /= (double)n; my /= (double)n;
    for (size_t i = 0; i < n; i++) { double x = qa[2*i]-mx, y = qa[2*i+1]-my; s += x*x+y*y; }
    return sqrt(12*s/(double)n);
}

/* covered cells (ASM_JOIN_CELL_VOX) of a set of charts in their current layout: sorted unique keys */
static int64_t agj_key(long i, long j) { return ((int64_t)i << 32) ^ (int64_t)(uint32_t)j; }
static long agj_key_i(int64_t k) { return (long)(k >> 32); }
static long agj_key_j(int64_t k) { return (long)(int32_t)(uint32_t)(k & 0xffffffff); }
static int agj_cmp64(const void *x, const void *y) { int64_t a = *(const int64_t *)x, b = *(const int64_t *)y; return (a > b)-(a < b); }

/* (v9u) LSD radix sorts for the join step's large key arrays: the 21^3's giant groups hold tens of millions of cells, and
 * every join with one sorted them again with qsort, serially -- the step's tail.  Stable: equal keys keep their input
 * order, as glibc's qsort (a merge sort) keeps them, so the cell points' means are unchanged; cell keys are distinct once
 * unique, so any order of equal ones gives the same set.  11-bit digits; a pass where one digit holds every key is skipped.
 * Below AGJ_RADIX_MIN keys, or without scratch: qsort. */
#define AGJ_RADIX_MIN ((size_t)4096)
#define AGJ_RADIX_BITS 11
#define AGJ_PAR_MIN ((size_t)65536)          /* (v9u) a loop over this many cells, points or records runs on the team */
static uint64_t agj_rkey(int64_t k) { return (uint64_t)k ^ 0x8000000000000000ull; }

/* 0 sorted, -1 no scratch (a untouched) */
static int agj_radix_keys(int64_t *a, size_t n)
{
    const size_t D = (size_t)1 << AGJ_RADIX_BITS;
    size_t *cnt = malloc(D*sizeof *cnt); int64_t *b = malloc((n ? n : 1)*sizeof *b);
    if (!cnt || !b) { free(cnt); free(b); return -1; }
    int64_t *src = a, *dst = b;
    for (int sh = 0; sh < 64; sh += AGJ_RADIX_BITS) {
        memset(cnt, 0, D*sizeof *cnt);
        for (size_t i = 0; i < n; i++) cnt[(agj_rkey(src[i]) >> sh) & (D-1)]++;
        if (n && cnt[(agj_rkey(src[0]) >> sh) & (D-1)] == n) continue;    /* one digit for every key: the pass keeps the order */
        size_t at = 0;
        for (size_t d = 0; d < D; d++) { size_t c = cnt[d]; cnt[d] = at; at += c; }
        for (size_t i = 0; i < n; i++) dst[cnt[(agj_rkey(src[i]) >> sh) & (D-1)]++] = src[i];
        int64_t *x = src; src = dst; dst = x;
    }
    if (src != a) memcpy(a, src, n*sizeof *a);
    free(cnt); free(b); return 0;
}

typedef struct AgjCells { int64_t *k; size_t n, cap; } AgjCells;

static int agj_cells_push(AgjCells *c, int64_t k)
{
    if (c->n == c->cap) {
        size_t cap = c->cap ? 2*c->cap : 1024; int64_t *nk = realloc(c->k, cap*sizeof *nk);
        if (!nk) return -1; c->k = nk; c->cap = cap;
    }
    c->k[c->n++] = k; return 0;
}

static void agj_cells_unique(AgjCells *c)
{
    if (!c->n) return;
    if (c->n < AGJ_RADIX_MIN || agj_radix_keys(c->k, c->n)) qsort(c->k, c->n, sizeof *c->k, agj_cmp64);
    size_t w = 1; for (size_t i = 1; i < c->n; i++) if (c->k[i] != c->k[w-1]) c->k[w++] = c->k[i];
    c->n = w;
}

static int agj_cells_has(const AgjCells *c, int64_t k)
{
    size_t lo = 0, hi = c->n;
    while (lo < hi) { size_t mid = (lo+hi)/2; if (c->k[mid] < k) lo = mid+1; else hi = mid; }
    return lo < c->n && c->k[lo] == k;
}

/* (v9t2) a group's covered cells with each one's mean 3-D point over the faces on it (sorted unique keys after
 * agj_pts_unique) */
typedef struct AgjCellPts { int64_t *k; float *p; size_t n, cap; } AgjCellPts;
typedef struct AgjPtRow { int64_t k; float p[3]; } AgjPtRow;

static int agj_pts_push(AgjCellPts *c, int64_t key, const float *q)
{
    if (c->n == c->cap) {
        size_t cap = c->cap ? 2*c->cap : 1024;
        int64_t *nk = realloc(c->k, cap*sizeof *nk); if (!nk) return -1; c->k = nk;
        float *np = realloc(c->p, 3*cap*sizeof *np); if (!np) return -1; c->p = np;
        c->cap = cap;
    }
    c->k[c->n] = key; c->p[3*c->n] = q[0]; c->p[3*c->n+1] = q[1]; c->p[3*c->n+2] = q[2]; c->n++;
    return 0;
}

static int agj_ptrow_cmp(const void *x, const void *y)
{
    int64_t a = ((const AgjPtRow *)x)->k, b = ((const AgjPtRow *)y)->k; return (a > b)-(a < b);
}

/* (v9u) agj_radix_keys for point rows (stable); 0 sorted, -1 no scratch */
static int agj_radix_rows(AgjPtRow *a, size_t n)
{
    const size_t D = (size_t)1 << AGJ_RADIX_BITS;
    size_t *cnt = malloc(D*sizeof *cnt); AgjPtRow *b = malloc((n ? n : 1)*sizeof *b);
    if (!cnt || !b) { free(cnt); free(b); return -1; }
    AgjPtRow *src = a, *dst = b;
    for (int sh = 0; sh < 64; sh += AGJ_RADIX_BITS) {
        memset(cnt, 0, D*sizeof *cnt);
        for (size_t i = 0; i < n; i++) cnt[(agj_rkey(src[i].k) >> sh) & (D-1)]++;
        if (n && cnt[(agj_rkey(src[0].k) >> sh) & (D-1)] == n) continue;
        size_t at = 0;
        for (size_t d = 0; d < D; d++) { size_t c = cnt[d]; cnt[d] = at; at += c; }
        for (size_t i = 0; i < n; i++) dst[cnt[(agj_rkey(src[i].k) >> sh) & (D-1)]++] = src[i];
        AgjPtRow *x = src; src = dst; dst = x;
    }
    if (src != a) memcpy(a, src, n*sizeof *a);
    free(cnt); free(b); return 0;
}

/* sorted unique keys, each point the mean of its rows; 0 ok, -1 allocation */
static int agj_pts_unique(AgjCellPts *c)
{
    if (c->n < 2) return 0;
    AgjPtRow *r = malloc(c->n*sizeof *r); if (!r) return -1;
    for (size_t i = 0; i < c->n; i++) { r[i].k = c->k[i]; r[i].p[0] = c->p[3*i]; r[i].p[1] = c->p[3*i+1]; r[i].p[2] = c->p[3*i+2]; }
    if (c->n < AGJ_RADIX_MIN || agj_radix_rows(r, c->n)) qsort(r, c->n, sizeof *r, agj_ptrow_cmp);
    size_t w = 0;
    for (size_t i = 0; i < c->n;) {
        size_t j = i; double s[3] = {0, 0, 0};
        while (j < c->n && r[j].k == r[i].k) { for (int d = 0; d < 3; d++) s[d] += r[j].p[d]; j++; }
        c->k[w] = r[i].k;
        for (int d = 0; d < 3; d++) c->p[3*w+(size_t)d] = (float)(s[d]/(double)(j-i));
        w++; i = j;
    }
    c->n = w; free(r); return 0;
}

static long agj_pts_find(const AgjCellPts *c, int64_t key)
{
    size_t lo = 0, hi = c->n;
    while (lo < hi) { size_t mid = (lo+hi)/2; if (c->k[mid] < key) lo = mid+1; else hi = mid; }
    return lo < c->n && c->k[lo] == key ? (long)lo : -1;
}

static void agj_pts_free(AgjCellPts *c) { free(c->k); free(c->p); memset(c, 0, sizeof *c); }

/* (v9u) the union of two sorted unique cell sets, as pushing b onto a and agj_cells_unique make it (out apart from both) */
static int agj_cells_union(const AgjCells *a, const AgjCells *b, AgjCells *out)
{
    size_t n = a->n+b->n, i = 0, j = 0, w = 0;
    if (out->cap < n) {
        int64_t *k = realloc(out->k, n*sizeof *k); if (!k) return -1;
        out->k = k; out->cap = n;
    }
    while (i < a->n || j < b->n) {
        int on_a = i < a->n && (j >= b->n || a->k[i] <= b->k[j]), on_b = j < b->n && (i >= a->n || b->k[j] <= a->k[i]);
        out->k[w++] = on_a ? a->k[i] : b->k[j];
        i += (size_t)on_a; j += (size_t)on_b;
    }
    out->n = w; return 0;
}

/* (v9u) the union of two sorted unique cell point sets, as pushing b's rows after a's and agj_pts_unique make it: a key on
 * both sides the mean of its two points (a's added first), every point through the same arithmetic (out apart from both) */
static int agj_pts_union(const AgjCellPts *a, const AgjCellPts *b, AgjCellPts *out)
{
    size_t n = a->n+b->n, i = 0, j = 0, w = 0;
    if (out->cap < n) {
        int64_t *nk = realloc(out->k, n*sizeof *nk); if (!nk) return -1; out->k = nk;
        float *np = realloc(out->p, 3*n*sizeof *np); if (!np) return -1; out->p = np;
        out->cap = n;
    }
    while (i < a->n || j < b->n) {
        int on_a = i < a->n && (j >= b->n || a->k[i] <= b->k[j]), on_b = j < b->n && (i >= a->n || b->k[j] <= a->k[i]);
        double sum[3] = {0, 0, 0}, m = 0;
        out->k[w] = on_a ? a->k[i] : b->k[j];
        if (on_a) { for (int d = 0; d < 3; d++) sum[d] += a->p[3*i+(size_t)d]; m += 1; i++; }
        if (on_b) { for (int d = 0; d < 3; d++) sum[d] += b->p[3*j+(size_t)d]; m += 1; j++; }
        for (int d = 0; d < 3; d++) out->p[3*w+(size_t)d] = (float)(sum[d]/m);
        w++;
    }
    out->n = w; return 0;
}

/* the source cells (per group) and (v9t2) the cells' 3-D points (per group; null = unknown) a join's trim test reads */
typedef struct AgjTrimCtx { const AgjCells *src; const AgjCellPts *pts; } AgjTrimCtx;

/* one chart's covered cells: every face's cells whose centre it covers, and its centroid's cell (a face under a cell);
 * (v9t2) pts (nullable) gets the face's 3-D centroid for each */
static int agj_chart_cells_pts(const AsmChart *ch, AgjCells *out, AgjCellPts *pts)
{
    const double h = ASM_JOIN_CELL_VOX;
    for (size_t t = 0; t < ch->nf; t++) {
        const int32_t *f = ch->faces+3*t; double q[3][2]; float c3[3] = {0, 0, 0};
        for (int a = 0; a < 3; a++) AsmChart_point(ch, (size_t)f[a], q[a]);
        if (pts) for (int a = 0; a < 3; a++) for (int d = 0; d < 3; d++) c3[d] += ch->xyz[3*(size_t)f[a]+(size_t)d]/3.0f;
        double cx = (q[0][0]+q[1][0]+q[2][0])/3, cy = (q[0][1]+q[1][1]+q[2][1])/3;
        int64_t kc = agj_key((long)floor(cx/h), (long)floor(cy/h));
        if ((out && agj_cells_push(out, kc)) || (pts && agj_pts_push(pts, kc, c3))) return -1;
        double det = (q[1][0]-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(q[1][1]-q[0][1]);
        if (!(fabs(det) > 1e-12)) continue;
        long i0 = (long)floor(fmin(q[0][0], fmin(q[1][0], q[2][0]))/h), i1 = (long)floor(fmax(q[0][0], fmax(q[1][0], q[2][0]))/h);
        long j0 = (long)floor(fmin(q[0][1], fmin(q[1][1], q[2][1]))/h), j1 = (long)floor(fmax(q[0][1], fmax(q[1][1], q[2][1]))/h);
        if ((i1-i0+1)*(j1-j0+1) > 4096) continue;                  /* a sliver across the layout: its centroid only */
        for (long j = j0; j <= j1; j++) for (long i = i0; i <= i1; i++) {
            double x = ((double)i+0.5)*h, y = ((double)j+0.5)*h;
            double l1 = ((x-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(y-q[0][1]))/det;
            double l2 = ((q[1][0]-q[0][0])*(y-q[0][1])-(x-q[0][0])*(q[1][1]-q[0][1]))/det;
            if (l1 < -1e-9 || l2 < -1e-9 || 1-l1-l2 < -1e-9) continue;
            if ((out && agj_cells_push(out, agj_key(i, j))) || (pts && agj_pts_push(pts, agj_key(i, j), c3))) return -1;
        }
    }
    return 0;
}

static int agj_chart_cells(const AsmChart *ch, AgjCells *out) { return agj_chart_cells_pts(ch, out, NULL); }

/* the cells of one group moved by m into another frame, those landing on the other group's cells off the seam band */
static size_t agj_overlap(const AgjCells *mine, const AgjCells *moving, const AgjMotion *m, const AgjCells *seam)
{
    const double h = ASM_JOIN_CELL_VOX; size_t hits = 0;
    for (size_t i = 0; i < moving->n; i++) {
        double p[2] = {((double)agj_key_i(moving->k[i])+0.5)*h, ((double)agj_key_j(moving->k[i])+0.5)*h}, q[2];
        agj_apply(m, p, q);
        int64_t k = agj_key((long)floor(q[0]/h), (long)floor(q[1]/h));
        if (agj_cells_has(mine, k) && !agj_cells_has(seam, k)) hits++;
    }
    return hits;
}

/* the pair records of one round, normalized a < b, sorted by pair */
static int agj_front_cmp(const void *x, const void *y)
{
    const ApgFront *a = x, *b = y;
    if (a->a != b->a) return a->a < b->a ? -1 : 1;
    if (a->b != b->b) return a->b < b->b ? -1 : 1;
    return 0;
}

/* (join_fast_v1) the same order, the record's layout points breaking ties: one array for every sort and platform (a pair's
 * even subsample of ASM_JOIN_MAX_CORR records reads them by position) */
static int agj_front_cmp_total(const void *x, const void *y)
{
    int c = agj_front_cmp(x, y); if (c) return c;
    const ApgFront *a = x, *b = y; const float ka[4] = {a->ua, a->va, a->ub, a->vb}, kb[4] = {b->ua, b->va, b->ub, b->vb};
    for (int k = 0; k < 4; k++) if (ka[k] != kb[k]) return ka[k] < kb[k] ? -1 : 1;
    return 0;
}

/* ---- the distortion fix (v7): every group's growth and fill re-flattened by SLIM on a coarse proxy --------------------
 * The user: "maintaining high quality distortion-free outputs ... implement post-growth/join distortion fix pass".
 * The growth marches each piece's grid out from its rim (edges within ASM_GROW_STRETCH), so a grown layout drifts from an
 * isometry over hundreds of vox, and a hole fill inherits its rim's.  Per group: its charts rasterized onto a proxy grid
 * in its layout (agj_proxy_build: 3-D at the nodes; a node a SOURCE chart covers is FIXED -- the layer assembly's
 * certified layout never moves here), every clean cell two triangles, one symmetric-Dirichlet SLIM against the 3-D rest
 * metric with the fixed nodes held (agj_slim: ala_slim with springs; the coarse proxy is the user's "solving problems on
 * coarser and coarser proxies"), the solved displacement extended over the whole grid (agj_proxy_extend), and every fill
 * and growth vertex moved by its piecewise affine field. Source charts move only rigidly in this pass, so
 * region_pack.csv stays exact for them.
 * v6b (2026-10-22, 4x5x5 run gj4) moved every chart and left a vertex more than 3 cells from a proxy node where it was:
 * growth faces past sigma 10 over 4.9 M vox^2 of layout and 15% of the shown area folded onto its own region -- the
 * reason for the held source and the extension. */
/* (v11) a solid's cone cuts: per seam node the proxy vertex of each quadrant cell (NE, NW, SE, SW; -1 none), per cell
 * beside a seam the seam and its side (+1 left, -1 right of the path from the cone to the border), and the ledger */
typedef struct AgjCut {
    size_t n_seam; int32_t *node, *copy;              /* [n_seam] sorted grid nodes; [4 n_seam] their quadrants' vertices */
    size_t n_cell; int32_t *cell, *cell_seam; int8_t *cell_side;   /* [n_cell] sorted cells (first-corner nodes) */
    size_t cones, cuts, branches, links, copies, dropped, slits, rewrites;   /* rewrites: face corners moved to a copy */
    double first_def, first_score;                                /* the largest cone's own deficit and its window score */
} AgjCut;

/* (2026-11-01, flex2) one source vertex the whole join's fine polish moved: its position in the transfer's frame (the frame of
 * the check's trial, the contact transaction's and the commit's), sorted by (chart, vertex) after the check */
typedef struct AgjFineOvr { int32_t chart, vertex; double u, v; } AgjFineOvr;

typedef struct AgjProxy {
    double u0, v0, c; size_t W, H;   /* grid node (i, j) at (u0 + i c, v0 + j c) in the layout */
    AgjCut *cut;                     /* (v11) the cone cuts, NULL without */
    int32_t *vid;                    /* [W H] grid node -> proxy vertex, -1 none */
    float *xyz; int32_t *faces; uint8_t *fixed;   /* [3 nv], [3 nf], [nv]: the mesh; fixed = held at its start */
    double *uv0, *uvn;               /* [2 nv] the layout before / after */
    float *disp;                     /* [2 W H] the displacement at every grid node once solved; NULL before */
    double *fib_dir, *fib_w;         /* (v11) [2 nf], [nf]: a face's fibre axis in its rest frame and its term's weight
                                      * lambda c_f (agj_proxy_fibre); NULL without the fibre term */
    size_t nv, nf; int solved;
    int c1;                          /* (2026-10-29, relax pilot) agj_proxy_disp samples the C1 field (agj_proxy_disp_c1) */
    AgjFineOvr *ovr; size_t n_ovr, cap_ovr;   /* (2026-11-01, flex2) the whole join's polished source vertices (heap) */
} AgjProxy;

static int32_t agj_cell_vertex(const AgjProxy *px, size_t k, int q);   /* (v11) below, with the cone cuts */
static double agj_slim_tolerance = ASM_GJ_SLIM_TOLERANCE;        /* (v11) the SLIM's stop tolerance, a variable for the selftest */

/* (2026-10-28, relax pilot) this round's RELAXATION LEVEL (pipeline_constants.h ASM_RELAX_*): 0 = every strict gate; set by
 * the round loop before the round's growth, joins and SOLID pass (agj_relax_set), read inside their parallel regions */
static int agj_relax_level;
static const double agj_relax_rms_t[ASM_RELAX_LEVELS] = ASM_RELAX_JOIN_RMS_VOX;
static const double agj_relax_uv_t[ASM_RELAX_LEVELS] = ASM_RELAX_UNIMODAL_VOX;
static const double agj_relax_ud_t[ASM_RELAX_LEVELS] = ASM_RELAX_UNIMODAL_DEG;
static const double agj_relax_ov_t[ASM_RELAX_LEVELS] = ASM_RELAX_OVERLAP_FRAC;
static const double agj_relax_fine_t[ASM_RELAX_LEVELS] = ASM_RELAX_FINE_FRAC;
static const double agj_relax_bad_t[ASM_RELAX_LEVELS] = ASM_RELAX_BAD_FRAC;
static int agj_relax_level_for(int round, int enabled)
{
    if (!enabled || round < ASM_RELAX_FROM_ROUND) return 0;
    int level = round-ASM_RELAX_FROM_ROUND+1;
    return level < ASM_RELAX_LEVELS ? level : ASM_RELAX_LEVELS;
}
static double agj_gate_rms(void) { return agj_relax_level ? agj_relax_rms_t[agj_relax_level-1] : ASM_JOIN_RMS_VOX; }
static double agj_gate_uni_vox(void) { return agj_relax_level ? agj_relax_uv_t[agj_relax_level-1] : ASM_JOIN_UNIMODAL_VOX; }
static double agj_gate_uni_deg(void) { return agj_relax_level ? agj_relax_ud_t[agj_relax_level-1] : ASM_JOIN_UNIMODAL_DEG; }
/* (2026-10-30) the evidence join gates (ASM_JOIN_EVIDENCE_GATES; experiment-only VESUVIUS_GJ_JOIN_GATES=evidence|count),
 * set once per run before its rounds (agj_evidence_init).  A bit mask, each part on its own for the A/B: AGJ_EV_THIRDS the
 * thirds judged by displacement, AGJ_EV_THIRD3 three records a third (not eight), AGJ_EV_EXTENT the FEW gate by the
 * records' extent (not by the smaller piece's record minimum).  VESUVIUS_GJ_JOIN_GATES = count | thirds | thirds3 | evidence
 * (0 | 1 | 3 | 7). */
enum { AGJ_EV_THIRDS = 1, AGJ_EV_THIRD3 = 2, AGJ_EV_EXTENT = 4, AGJ_EV_CAP16 = 8 };   /* CAP16: thirds3cap = 11 */
static int agj_evidence = ASM_JOIN_EVIDENCE_GATES;
static void agj_evidence_init(void)
{
    const char *v = getenv("VESUVIUS_GJ_JOIN_GATES");
    agj_evidence = !v ? ASM_JOIN_EVIDENCE_GATES : !strcmp(v, "evidence") ? 7 : !strcmp(v, "thirds3cap") ? 11 : !strcmp(v, "thirds3") ? 3 :
                   !strcmp(v, "thirds") ? 1 :
                   !strcmp(v, "count") ? 0 : ASM_JOIN_EVIDENCE_GATES;
    fprintf(stderr, "[grow join] join gates: thirds by %s, %d records a third, FEW by %s\n",
            agj_evidence & AGJ_EV_THIRDS ? "DISPLACEMENT" : "centroid and rotation", agj_evidence & AGJ_EV_THIRD3 ? 3 : 8,
            agj_evidence & AGJ_EV_EXTENT ? "the records' EXTENT (>= 16 vox, >= 8 records)" :
            agj_evidence & AGJ_EV_CAP16 ? "the smaller piece's record minimum, CAPPED at 16" : "the smaller piece's record minimum");
}
static double agj_gate_overlap(void) { return agj_relax_level ? agj_relax_ov_t[agj_relax_level-1] : ASM_JOIN_OVERLAP_FRAC; }
static double agj_relax_fine_frac(void) { return agj_relax_level ? agj_relax_fine_t[agj_relax_level-1] : 0.0; }
static double agj_relax_bad_frac(void) { return agj_relax_level ? agj_relax_bad_t[agj_relax_level-1] : 0.0; }
/* this round's relaxation tallies (main thread resets and prints them; workers add under omp atomic) */
static size_t agj_relax_welded_groups, agj_relax_weld_rows, agj_relax_harmonic_charts, agj_relax_harmonic_vertices,
              agj_relax_fine_budgeted, agj_relax_bad_budgeted, agj_relax_whole_left, agj_relax_torn_weld_rows, agj_relax_torn_weld_rels;

static void agj_proxy_free(AgjProxy *p)
{
    free(p->vid); free(p->xyz); free(p->faces); free(p->fixed); free(p->uv0); free(p->uvn); free(p->disp);
    free(p->fib_dir); free(p->fib_w); free(p->ovr);
    if (p->cut) { free(p->cut->node); free(p->cut->copy); free(p->cut->cell); free(p->cut->cell_seam); free(p->cut->cell_side); free(p->cut); }
    memset(p, 0, sizeof *p);
}

typedef struct AgjFlatStats {
    size_t groups, solved, failed, unchanged, overlapped, nodes, fixed, faces, conflicts, moved;
    double energy_before, energy_after, seconds, max_move;
} AgjFlatStats;

/* the proxy's cell for a surface of area3d: ASM_GJ_PROXY_VOX, coarser past ASM_GJ_PROXY_TARGET_NODES nodes */
static double agj_proxy_cell_for(double area3d, double target_nodes)
{
    double h = ASM_GJ_PROXY_VOX;
    if (area3d > target_nodes*h*h) h = sqrt(area3d/target_nodes);
    return h;
}

static double agj_proxy_cell(double area3d) { return agj_proxy_cell_for(area3d, ASM_GJ_PROXY_TARGET_NODES); }

/* A proxy of a set of charts in their layout: rasterized onto a grid of cell h (3-D positions at the nodes; a node two
 * charts put farther apart than ASM_GJ_PROXY_CONFLICT_VOX is left out: two surfaces under one layout point; a node a
 * source chart (index < n_source) covers is FIXED), every cell with four clean corners two counter-clockwise triangles.
 * window (nullable: the whole layout) [u_lo, u_hi, v_lo, v_hi] clips the grid; the nodes along a clipped side are fixed
 * too.  chart_box (nullable) the charts' layout boxes by chart id (agj_chart_box), else measured here.  fix_source 0 (v9a, the
 * whole join): a source node is as free as any other.  Returns 0 (px->nf 0: too little to solve), -1 on allocation failure. */
#include "asm_join_tri_windows.inc"

static int agj_proxy_build(const AsmRun *run, const size_t *charts, size_t n, size_t n_source, double h, const double *window,
                           const double *chart_box, AgjTriIndex *tri_index, AgjProxy *px, size_t *conflicts, int fix_source)
{
    memset(px, 0, sizeof *px);
    double u0 = INFINITY, v0 = INFINITY, u1 = -INFINITY, v1 = -INFINITY;
    double *box = malloc(4*(n ? n : 1)*sizeof *box); if (!box) return -1;   /* each chart's layout box: a window skips the rest */
    for (size_t k = 0; k < n; k++) {
        const AsmChart *c = run->charts+charts[k]; double *b = box+4*k;
        if (chart_box) memcpy(b, chart_box+4*charts[k], 4*sizeof *b);
        else {
            b[0] = b[2] = INFINITY; b[1] = b[3] = -INFINITY;
            for (size_t v = 0; v < c->nv; v++) {
                double p[2]; AsmChart_point(c, v, p);
                b[0] = fmin(b[0], p[0]); b[1] = fmax(b[1], p[0]); b[2] = fmin(b[2], p[1]); b[3] = fmax(b[3], p[1]);
            }
        }
        u0 = fmin(u0, b[0]); u1 = fmax(u1, b[1]); v0 = fmin(v0, b[2]); v1 = fmax(v1, b[3]);
    }
    int clip[4] = {0, 0, 0, 0};
    if (window) {
        if (window[0] > u0) { u0 = window[0]; clip[0] = 1; }
        if (window[1] < u1) { u1 = window[1]; clip[1] = 1; }
        if (window[2] > v0) { v0 = window[2]; clip[2] = 1; }
        if (window[3] < v1) { v1 = window[3]; clip[3] = 1; }
    }
    if (!(u1 > u0) || !(v1 > v0) || !(h > 0)) { free(box); return 0; }
    size_t W = (size_t)ceil((u1-u0)/h)+3, H = (size_t)ceil((v1-v0)/h)+3;
    if ((double)W*(double)H > (double)ASM_GJ_PROXY_MAX_NODES) {
        fprintf(stderr, "[grow join] a proxy of %zu x %zu nodes is past the cap: not re-flattened\n", W, H); free(box); return 0;
    }
    size_t N = W*H; int rc = -1;
    u0 -= h; v0 -= h;
    float *P = malloc(3*N*sizeof *P); uint8_t *in = calloc(N, 1), *src = calloc(N, 1);   /* in: 0 empty, 1 clean, 2 conflict */
    int32_t *vid = malloc(N*sizeof *vid);
    if (!P || !in || !src || !vid) goto done;
    for (size_t k = 0; k < n; k++) {
        const AsmChart *c = run->charts+charts[k]; uint8_t is_src = charts[k] < n_source; const double *b = box+4*k;
        if (b[1] < u0 || b[3] < v0 || b[0] > u0+(double)(W-1)*h || b[2] > v0+(double)(H-1)*h) continue;
        AgjTriIndex *ti = tri_index && window && c->nf >= AGJ_TRI_MIN_FACES ? tri_index+charts[k] : NULL;
        if (ti && agj_tri_prepare(c, ti)) goto done;
        if (ti) ti->queries++;
        for (size_t t = 0; t < c->nf; t++) {
            if (ti && t%AGJ_TRI_BLOCK == 0) {
                size_t count = c->nf-t < AGJ_TRI_BLOCK ? c->nf-t : AGJ_TRI_BLOCK;
                if (agj_tri_outside(ti->box+4*(t/AGJ_TRI_BLOCK), u0, v0, h, W, H)) {
                    ti->skipped_faces += count; t += count-1; continue;
                }
            }
            if (ti) ti->visited_faces++;
            const int32_t *f = c->faces+3*t; double q[3][2];
            for (int a = 0; a < 3; a++) AsmChart_point(c, (size_t)f[a], q[a]);
            double det = (q[1][0]-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(q[1][1]-q[0][1]);
            if (!(fabs(det) > 1e-12)) continue;
            long i0 = (long)ceil((fmin(q[0][0], fmin(q[1][0], q[2][0]))-u0)/h), i1 = (long)floor((fmax(q[0][0], fmax(q[1][0], q[2][0]))-u0)/h);
            long j0 = (long)ceil((fmin(q[0][1], fmin(q[1][1], q[2][1]))-v0)/h), j1 = (long)floor((fmax(q[0][1], fmax(q[1][1], q[2][1]))-v0)/h);
            if (i1 < 0 || j1 < 0 || i0 >= (long)W || j0 >= (long)H) continue;
            for (long j = j0 < 0 ? 0 : j0; j <= j1 && j < (long)H; j++) for (long i = i0 < 0 ? 0 : i0; i <= i1 && i < (long)W; i++) {
                size_t node = (size_t)j*W+(size_t)i; if (in[node] == 2) continue;
                double x = u0+(double)i*h, y = v0+(double)j*h;
                double l1 = ((x-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(y-q[0][1]))/det;
                double l2 = ((q[1][0]-q[0][0])*(y-q[0][1])-(x-q[0][0])*(q[1][1]-q[0][1]))/det, l0 = 1-l1-l2;
                if (l0 < -1e-9 || l1 < -1e-9 || l2 < -1e-9) continue;
                float cand[3];
                for (int d = 0; d < 3; d++)
                    cand[d] = (float)(l0*c->xyz[3*(size_t)f[0]+(size_t)d]+l1*c->xyz[3*(size_t)f[1]+(size_t)d]+l2*c->xyz[3*(size_t)f[2]+(size_t)d]);
                if (in[node] == 1) {                     /* covered twice: one surface, or two that disagree (a CONFLICT) */
                    double e2 = 0; for (int d = 0; d < 3; d++) { double e = (double)cand[d]-(double)P[3*node+(size_t)d]; e2 += e*e; }
                    if (e2 > ASM_GJ_PROXY_CONFLICT_VOX*ASM_GJ_PROXY_CONFLICT_VOX) { in[node] = 2; if (conflicts) (*conflicts)++; }
                    else src[node] |= is_src;
                    continue;
                }
                for (int d = 0; d < 3; d++) P[3*node+(size_t)d] = cand[d];
                in[node] = 1; src[node] = is_src;
            }
        }
    }
    size_t nv = 0, nf = 0;
    for (size_t k = 0; k < N; k++) vid[k] = -1;
    for (size_t j = 0; j+1 < H; j++) for (size_t i = 0; i+1 < W; i++) {
        size_t c4[4] = {j*W+i, j*W+i+1, (j+1)*W+i+1, (j+1)*W+i};
        if (in[c4[0]] != 1 || in[c4[1]] != 1 || in[c4[2]] != 1 || in[c4[3]] != 1) continue;
        for (int k = 0; k < 4; k++) if (vid[c4[k]] < 0) vid[c4[k]] = (int32_t)nv++;
        nf += 2;
    }
    if (nf < ASM_GJ_PROXY_MIN_FACES) { rc = 0; goto done; }
    px->xyz = malloc(3*nv*sizeof *px->xyz); px->faces = malloc(3*nf*sizeof *px->faces); px->fixed = malloc(nv);
    px->uv0 = malloc(2*nv*sizeof *px->uv0); px->uvn = malloc(2*nv*sizeof *px->uvn);
    if (!px->xyz || !px->faces || !px->fixed || !px->uv0 || !px->uvn) goto done;
    for (size_t k = 0; k < N; k++) if (vid[k] >= 0) {
        size_t v = (size_t)vid[k], i = k%W, j = k/W;
        for (int d = 0; d < 3; d++) px->xyz[3*v+(size_t)d] = P[3*k+(size_t)d];
        px->uv0[2*v] = u0+(double)i*h; px->uv0[2*v+1] = v0+(double)j*h;
        px->fixed[v] = (uint8_t)((fix_source && src[k]) || (clip[0] && i <= 1) || (clip[1] && i+2 >= W) || (clip[2] && j <= 1) || (clip[3] && j+2 >= H));
    }
    memcpy(px->uvn, px->uv0, 2*nv*sizeof *px->uvn);
    size_t ft = 0;
    for (size_t j = 0; j+1 < H; j++) for (size_t i = 0; i+1 < W; i++) {
        size_t c4[4] = {j*W+i, j*W+i+1, (j+1)*W+i+1, (j+1)*W+i};
        if (vid[c4[0]] < 0 || vid[c4[1]] < 0 || vid[c4[2]] < 0 || vid[c4[3]] < 0) continue;
        int32_t t1[3] = {vid[c4[0]], vid[c4[1]], vid[c4[2]]}, t2[3] = {vid[c4[0]], vid[c4[2]], vid[c4[3]]};
        memcpy(px->faces+3*ft, t1, sizeof t1); ft++; memcpy(px->faces+3*ft, t2, sizeof t2); ft++;
    }
    px->u0 = u0; px->v0 = v0; px->c = h; px->W = W; px->H = H; px->vid = vid; vid = NULL; px->nv = nv; px->nf = nf;
    rc = 0;
done:
    free(P); free(in); free(src); free(vid); free(box);
    if (rc) agj_proxy_free(px);
    else if (!px->nf) agj_proxy_free(px);
    return rc;
}

/* SLIM of k proxies together (their nodes concatenated in order; uvn the start and the result), the fixed nodes held at
 * their start (springs of ASM_GJ_PIN_FIXED) and the rows (vertex indices into the concatenation) seam-weighted
 * (ASM_LAYER_SEAM_WEIGHT); a face degenerate in 3-D is left out.  *solved: 1 moved, 0 refused (uvn kept), 2 nothing
 * free to move.  Returns -1 on allocation failure only. */
static int agj_slim(Arena_T arena, AgjProxy *const *px, int k, AlaRow *rows, size_t n_rows, int iterations, AlaSlimStats *ss,
                    int *solved, const double *const *ref)
{
    /* (v11) ref: per proxy, a layout the result is judged against instead of the start (NULL entries: the start) -- the
     * SOLID pass turns a proxy to its fibre term's optimum before the solve, and that turn's drop counts */
    Arena_Mark mark = Arena_save(arena); *solved = 2; memset(ss, 0, sizeof *ss);
    size_t nv = 0, nf = 0;
    for (int i = 0; i < k; i++) { nv += px[i]->nv; nf += px[i]->nf; }
    if (!nv || !nf) { Arena_restore(arena, mark); return 0; }
    int32_t *faces = ARENA_ALLOC(arena, 3*nf*sizeof *faces); AsmMetricFace *metric = ARENA_ALLOC(arena, nf*sizeof *metric);
    double *uv = ARENA_ALLOC(arena, 2*nv*sizeof *uv), *pin_w = ARENA_CALLOC(arena, nv, sizeof *pin_w);
    double *pin_uv = ARENA_ALLOC(arena, 2*nv*sizeof *pin_uv);
    size_t at = 0, ft = 0; int any_free = 0, any_fib = 0;
    for (int i = 0; i < k; i++) any_fib |= px[i]->fib_w != NULL;      /* (v11) the fibre term, carried per kept face */
    double *fdir = any_fib ? ARENA_ALLOC(arena, 2*nf*sizeof *fdir) : NULL, *fw = any_fib ? ARENA_CALLOC(arena, nf, sizeof *fw) : NULL;
    for (int i = 0; i < k; i++) {
        const AgjProxy *p = px[i];
        for (size_t v = 0; v < p->nv; v++) {
            uv[2*(at+v)] = pin_uv[2*(at+v)] = p->uvn[2*v]; uv[2*(at+v)+1] = pin_uv[2*(at+v)+1] = p->uvn[2*v+1];
            if (p->fixed[v]) pin_w[at+v] = ASM_GJ_PIN_FIXED; else { pin_w[at+v] = ASM_GJ_PIN_FREE; any_free = 1; }
        }
        for (size_t t = 0; t < p->nf; t++) {
            const int32_t *f = p->faces+3*t;
            const float *a = p->xyz+3*(size_t)f[0], *b = p->xyz+3*(size_t)f[1], *c = p->xyz+3*(size_t)f[2];
            double e[3], d[3], cr[3], l2 = 0, dot = 0;     /* the rest triangle, as AsmMetric_prepare */
            for (int q = 0; q < 3; q++) { e[q] = (double)b[q]-a[q]; d[q] = (double)c[q]-a[q]; l2 += e[q]*e[q]; dot += e[q]*d[q]; }
            for (int q = 0; q < 3; q++) cr[q] = e[(q+1)%3]*d[(q+2)%3]-e[(q+2)%3]*d[(q+1)%3];
            double len = sqrt(l2), a2 = sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
            if (!(len > 1e-6) || !(a2 > 1e-6)) continue;
            metric[ft] = (AsmMetricFace){len, dot/len, a2/len, .5*a2};
            for (int q = 0; q < 3; q++) faces[3*ft+(size_t)q] = (int32_t)at+f[q];
            if (any_fib) {
                fw[ft] = p->fib_w ? p->fib_w[t] : 0;
                fdir[2*ft] = p->fib_dir ? p->fib_dir[2*t] : 1; fdir[2*ft+1] = p->fib_dir ? p->fib_dir[2*t+1] : 0;
            }
            ft++;
        }
        at += p->nv;
    }
    if (!any_free || ft < ASM_GJ_PROXY_MIN_FACES) { Arena_restore(arena, mark); return 0; }
    *solved = 0;
    AlaSystem s; memset(&s, 0, sizeof s); s.nv = nv; s.nf = ft; s.faces = faces; s.metric = metric;
    s.row = rows; s.rows = n_rows; s.seam_weight = ASM_LAYER_SEAM_WEIGHT; s.pin_w = pin_w; s.pin_uv = pin_uv;
    s.fib_dir = fdir; s.fib_w = fw;
    double e_ref = -1;
    if (ref) {
        double *ur = ARENA_ALLOC(arena, 2*nv*sizeof *ur); at = 0;
        for (int i = 0; i < k; i++) { memcpy(ur+2*at, ref[i] ? ref[i] : px[i]->uvn, 2*px[i]->nv*sizeof *ur); at += px[i]->nv; }
        e_ref = ala_energy(&s, ur);
    }
    int rc = ala_slim(arena, &s, uv, iterations, agj_slim_tolerance, ss);
    if (e_ref >= 0 && isfinite(e_ref)) ss->energy_before = e_ref;
    if (rc == 0 && isfinite(ss->energy_after) && ss->energy_after <= ss->energy_before) {
        at = 0;
        for (int i = 0; i < k; i++) { memcpy(px[i]->uvn, uv+2*at, 2*px[i]->nv*sizeof *uv); at += px[i]->nv; }
        *solved = 1;
    }
    Arena_restore(arena, mark); return 0;
}

/* Re-evaluate one proxy's objective after shortening its transferred step.
 * Same rest faces, fibre term and finite pins as agj_slim; joint seam terms
 * are added by the whole-join caller. */
static double agj_proxy_energy(const AgjProxy *px, const double *uv, const double *anchor)
{
    double energy = 0;
    for (size_t t = 0; t < px->nf; t++) {
        const int32_t *f = px->faces+3*t;
        const float *a = px->xyz+3*(size_t)f[0], *b = px->xyz+3*(size_t)f[1], *c = px->xyz+3*(size_t)f[2];
        double e[3], d[3], cr[3], l2 = 0, dot = 0;
        for (int q = 0; q < 3; q++) { e[q] = (double)b[q]-a[q]; d[q] = (double)c[q]-a[q]; l2 += e[q]*e[q]; dot += e[q]*d[q]; }
        for (int q = 0; q < 3; q++) cr[q] = e[(q+1)%3]*d[(q+2)%3]-e[(q+2)%3]*d[(q+1)%3];
        double len = sqrt(l2), a2 = sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
        if (!(len > 1e-6) || !(a2 > 1e-6)) continue;
        AsmMetricFace metric = {len, dot/len, a2/len, .5*a2}; AlaSystem s; memset(&s, 0, sizeof s);
        s.nf = 1; s.faces = f; s.metric = &metric;
        s.fib_dir = px->fib_dir ? px->fib_dir+2*t : NULL; s.fib_w = px->fib_w ? px->fib_w+t : NULL;
        energy += ala_energy(&s, uv);
    }
    for (size_t v = 0; v < px->nv; v++) {
        double du = uv[2*v]-anchor[2*v], dv = uv[2*v+1]-anchor[2*v+1];
        energy += (px->fixed[v] ? ASM_GJ_PIN_FIXED : ASM_GJ_PIN_FREE)*(du*du+dv*dv);
    }
    return isfinite(energy) ? energy : INFINITY;
}

static double agj_proxy_frame_energy(const AgjProxy *px, const double *uv, const double *anchor,
                                     const AgjMotion *frame, double *scratch)
{
    /* The rigid gauge removed after SLIM must be restored for finite pins AND
     * fibre-axis energy. Rotating anchors alone would change the fibre term. */
    for (size_t v = 0; v < px->nv; v++) agj_apply(frame, uv+2*v, scratch+2*v);
    return agj_proxy_energy(px, scratch, anchor);
}

/* The solved displacement over the whole grid: at a proxy node its own (uvn - base; base NULL = uv0), off the proxy the
 * HARMONIC extension (v8k): the nearest node's by a breadth-first sweep as the start, then SOR to ASM_GJ_EXTEND_TOL_VOX
 * (at most ASM_GJ_EXTEND_SWEEPS).  v7-v8j smoothed the nearest-node copy only ASM_GJ_EXTEND_SMOOTH times: a fringe strip
 * between two solved parts that moved apart took each side's displacement up to its middle and TORE there -- the same
 * papyrus on both lips of a black slit (gj30's own folds, 0.31%: 82% within one chart's growth, pairs along the slits). */
static int agj_proxy_extend(AgjProxy *px, const double *base)
{
    size_t N = px->W*px->H, W = px->W, head = 0, tail = 0;
    float *d = malloc(2*N*sizeof *d); size_t *queue = malloc(N*sizeof *queue); uint8_t *seen = calloc(N, 1);
    if (!d || !queue || !seen) { free(d); free(queue); free(seen); return -1; }
    for (size_t k = 0; k < 2*N; k++) d[k] = 0;
    for (size_t k = 0; k < N; k++) if (px->vid[k] >= 0) {
        size_t v = (size_t)px->vid[k]; const double *b = base ? base+2*v : px->uv0+2*v;
        d[2*k] = (float)(px->uvn[2*v]-b[0]); d[2*k+1] = (float)(px->uvn[2*v+1]-b[1]); seen[k] = 2; queue[tail++] = k;
    }
    while (head < tail) {
        size_t k = queue[head++], i = k%W, j = k/W, nb[4]; int m = 0;
        if (i > 0) nb[m++] = k-1;
        if (i+1 < W) nb[m++] = k+1;
        if (j > 0) nb[m++] = k-W;
        if (j+1 < px->H) nb[m++] = k+W;
        for (int q = 0; q < m; q++) if (!seen[nb[q]]) { seen[nb[q]] = 1; d[2*nb[q]] = d[2*k]; d[2*nb[q]+1] = d[2*k+1]; queue[tail++] = nb[q]; }
    }
    /* (2026-10-28, vesuvius-c-22) the sweeps visit the extended nodes (seen 1) from a list made once, in index order, each
     * with its neighbours' presence: the same nodes, order, sums and stop test as a scan of the whole grid, without its
     * division per node or its pass over the solved and unreached ones (21% of PHerc0211 32^3 round 1's SOLID samples) */
    size_t n_ext = 0; uint8_t *side = seen;              /* seen is not read again: its bytes become the flags */
    for (size_t k = 0; k < N; k++) if (seen[k] == 1) queue[n_ext++] = k;
    for (size_t q = 0; q < n_ext; q++) {
        size_t k = queue[q], i = k%W, j = k/W;
        side[q] = (uint8_t)((i > 0 ? 1 : 0) | (i+1 < W ? 2 : 0) | (j > 0 ? 4 : 0) | (j+1 < px->H ? 8 : 0));
    }
    for (int sweep = 0; sweep < ASM_GJ_EXTEND_SWEEPS; sweep++) {
        double change = 0;
        for (size_t q = 0; q < n_ext; q++) {
            size_t k = queue[q]; uint8_t f = side[q]; double s0 = 0, s1 = 0; int m = 0;
            if (f & 1) { s0 += d[2*(k-1)]; s1 += d[2*(k-1)+1]; m++; }
            if (f & 2) { s0 += d[2*(k+1)]; s1 += d[2*(k+1)+1]; m++; }
            if (f & 4) { s0 += d[2*(k-W)]; s1 += d[2*(k-W)+1]; m++; }
            if (f & 8) { s0 += d[2*(k+W)]; s1 += d[2*(k+W)+1]; m++; }
            if (!m) continue;
            double n0 = (1-ASM_FILL_SOR_OMEGA)*d[2*k]+ASM_FILL_SOR_OMEGA*s0/m, n1 = (1-ASM_FILL_SOR_OMEGA)*d[2*k+1]+ASM_FILL_SOR_OMEGA*s1/m;
            change = fmax(change, fmax(fabs(n0-d[2*k]), fabs(n1-d[2*k+1])));
            d[2*k] = (float)n0; d[2*k+1] = (float)n1;
        }
        if (change < ASM_GJ_EXTEND_TOL_VOX) break;
    }
    free(px->disp); px->disp = d; free(queue); free(seen);
    return 0;
}

/* Barycentric weights for the SAME diagonal as the proxy's two triangles:
 * corners (00,10,01,11), faces (00,10,11) and (00,11,01). Bilinear
 * interpolation is a different map and can invert inside a concave cell
 * even when both solved triangles have positive determinants. */
static void agj_cell_weights(double fx, double fy, double w[4])
{
    if (fx >= fy) { w[0] = 1-fx; w[1] = fx-fy; w[2] = 0; w[3] = fy; }
    else { w[0] = 1-fy; w[1] = 0; w[2] = fy-fx; w[3] = fx; }
}

/* The displacement on the proxy's affine triangles, clamped to its grid;
 * none before the solve. Extended/uncovered cells are not certified faces. */
static void agj_proxy_disp_c1(const AgjProxy *px, const double p[2], double d[2]);   /* (relax pilot) below */
static void agj_proxy_disp(const AgjProxy *px, const double p[2], double d[2])
{
    d[0] = d[1] = 0;
    if (!px || !px->disp || px->W < 2 || px->H < 2) return;
    if (px->c1) { agj_proxy_disp_c1(px, p, d); return; }   /* (relax pilot) the whole join's transfer in relaxed rounds */
    double x = (p[0]-px->u0)/px->c, y = (p[1]-px->v0)/px->c;
    x = fmin(fmax(x, 0), (double)(px->W-1)); y = fmin(fmax(y, 0), (double)(px->H-1));
    size_t i = (size_t)floor(x), j = (size_t)floor(y);
    if (i+1 >= px->W) i = px->W-2;
    if (j+1 >= px->H) j = px->H-2;
    double fx = x-(double)i, fy = y-(double)j, w[4]; agj_cell_weights(fx, fy, w);
    const float *a = px->disp+2*(j*px->W+i), *b = a+2, *c = a+2*px->W, *e = c+2;
    for (int q = 0; q < 2; q++) d[q] = w[0]*a[q]+w[1]*b[q]+w[2]*c[q]+w[3]*e[q];
}

#include "asm_join_fine_transfer.inc"
#include "asm_join_contact_transfer.inc"
#include "asm_join_contact_transfer_test.inc"
#include "asm_join_material_transfer.inc"
#include "asm_join_material_transfer_test.inc"

/* the face of a proxy over a layout point (its own grid cell or, past the proxy's rim, the nearest full cell within
 * ASM_GJ_FLEX_REACH_CELLS rings, extrapolated: the seam's records lie in the gap between two fronts, where neither proxy
 * has a face): three vertices and barycentric weights.  Returns -1 when none. */
static int agj_proxy_locate(const AgjProxy *px, const double p[2], int32_t v[3], double lam[3])
{
    double x = (p[0]-px->u0)/px->c, y = (p[1]-px->v0)/px->c;
    long ci = (long)floor(x), cj = (long)floor(y), bi = -1, bj = -1, reach = ASM_GJ_FLEX_REACH_CELLS; double best = INFINITY;
    for (long dj = -reach; dj <= reach; dj++) for (long di = -reach; di <= reach; di++) {
        long i = ci+di, j = cj+dj;
        if (i < 0 || j < 0 || i+1 >= (long)px->W || j+1 >= (long)px->H) continue;
        size_t k = (size_t)j*px->W+(size_t)i;
        if (px->vid[k] < 0 || px->vid[k+1] < 0 || px->vid[k+px->W] < 0 || px->vid[k+px->W+1] < 0) continue;
        double r = ((double)i+.5-x)*((double)i+.5-x)+((double)j+.5-y)*((double)j+.5-y);
        if (r < best) { best = r; bi = i; bj = j; }
    }
    if (bi < 0) return -1;
    size_t k = (size_t)bj*px->W+(size_t)bi;
    double fx = x-(double)bi, fy = y-(double)bj;
    if (fx >= fy) { v[0] = px->vid[k]; v[1] = px->vid[k+1]; v[2] = px->vid[k+px->W+1]; lam[0] = 1-fx; lam[1] = fx-fy; lam[2] = fy; }
    else { v[0] = px->vid[k]; v[1] = px->vid[k+px->W+1]; v[2] = px->vid[k+px->W]; lam[0] = 1-fy; lam[1] = fx; lam[2] = fy-fx; }
    return 0;
}

/* faces of a proxy whose layout cell (a face centroid's, ASM_GJ_PROXY_VOX wide) another face shares from more than
 * ASM_GROW_OTHER_VOX away in 3-D: the layout laid over itself (SLIM keeps every face oriented, not two distant parts apart) */
typedef struct AgjCellFace { int64_t key; float c[3]; } AgjCellFace;
static int agj_cellface_cmp(const void *x, const void *y)
{ int64_t a = ((const AgjCellFace *)x)->key, b = ((const AgjCellFace *)y)->key; return (a > b)-(a < b); }

static long agj_proxy_overlaps(const AgjProxy *px, const double *uv)
{
    AgjCellFace *cf = malloc((px->nf ? px->nf : 1)*sizeof *cf); if (!cf) return -1;
    for (size_t t = 0; t < px->nf; t++) {
        const int32_t *f = px->faces+3*t; double u = 0, v = 0;
        for (int q = 0; q < 3; q++) { u += uv[2*(size_t)f[q]]; v += uv[2*(size_t)f[q]+1]; }
        cf[t].key = agj_key((long)floor(u/3/ASM_GJ_PROXY_VOX), (long)floor(v/3/ASM_GJ_PROXY_VOX));
        for (int d = 0; d < 3; d++) cf[t].c[d] = (px->xyz[3*(size_t)f[0]+(size_t)d]+px->xyz[3*(size_t)f[1]+(size_t)d]+px->xyz[3*(size_t)f[2]+(size_t)d])/3;
    }
    qsort(cf, px->nf, sizeof *cf, agj_cellface_cmp);
    long over = 0;
    for (size_t i = 0; i < px->nf;) {
        size_t j = i+1;
        while (j < px->nf && cf[j].key == cf[i].key) {
            double e2 = 0; for (int d = 0; d < 3; d++) { double e = (double)cf[j].c[d]-cf[i].c[d]; e2 += e*e; }
            if (e2 > ASM_GROW_OTHER_VOX*ASM_GROW_OTHER_VOX) over++;
            j++;
        }
        i = j;
    }
    free(cf); return over;
}

/* singular values of a proxy face's map from its 3-D triangle to uv (s1 >= s2; s2 <= 0 flipped) */
static void agj_face_sigma(const float *xyz, const int32_t *f, const double *uv, double *s1, double *s2, double *area)
{
    const float *a = xyz+3*(size_t)f[0], *b = xyz+3*(size_t)f[1], *c = xyz+3*(size_t)f[2];
    double e[3], d[3], cr[3], l2 = 0, dot = 0;
    for (int q = 0; q < 3; q++) { e[q] = (double)b[q]-a[q]; d[q] = (double)c[q]-a[q]; l2 += e[q]*e[q]; dot += e[q]*d[q]; }
    for (int q = 0; q < 3; q++) cr[q] = e[(q+1)%3]*d[(q+2)%3]-e[(q+2)%3]*d[(q+1)%3];
    double len = sqrt(l2), a2 = sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
    *area = .5*a2; *s1 = INFINITY; *s2 = 0;
    /* Missing rank is not an isometry. Keep a tiny valid triangle measurable
     * while a collapsed proxy face triggers the fine birth fallback. */
    if (!(len > 0) || !(a2 > 0) || !isfinite(len) || !isfinite(a2)) return;
    AsmMetricFace r = {len, dot/len, a2/len, .5*a2}; double gx[3], gy[3], j[4];
    ala_gradients(&r, gx, gy); ala_jacobian(uv, f, gx, gy, j);
    double E = .5*(j[0]+j[3]), F = .5*(j[0]-j[3]), G = .5*(j[2]+j[1]), H = .5*(j[2]-j[1]);
    double Q = hypot(E, H), R = hypot(F, G); *s1 = Q+R; *s2 = Q-R;
}

/* a proxy's area outside the isometry band (s1 > 1 + band or s2 < 1 - band) at the layout uv (its uv0 or uvn) */
static double agj_proxy_bad_area(const AgjProxy *px, const double *uv, double band, double *total)
{
    double bad = 0, all = 0;
    for (size_t t = 0; t < px->nf; t++) {
        double s1, s2, a; agj_face_sigma(px->xyz, px->faces+3*t, uv, &s1, &s2, &a);
        all += a; if (s1 > 1+band || s2 < 1-band) bad += a;
    }
    if (total) *total = all;
    return bad;
}

static const int agj_fix_groups = ASM_GJ_FIX_GROUPS;   /* a variable, so the round's test is not a constant */

/* one group's distortion fix: its proxy (the source fixed) re-flattened, the displacement extended, every fill and
 * growth vertex moved; px kept (solved, with its displacement) for the round's records.  A solve that lays the layout
 * over itself (agj_proxy_overlaps up by more than ASM_GJ_FIX_OVERLAP_FACES) is refused: the layout stays. */
static int agj_fix_group(Arena_T arena, AsmRun *run, const size_t *charts, size_t n, size_t n_source, AgjProxy *px, AgjFlatStats *fs,
                         const ApgEvidence *fev)
{
    double area = 0; for (size_t k = 0; k < n; k++) area += run->charts[charts[k]].area3d;
    if (agj_proxy_build(run, charts, n, n_source, agj_proxy_cell(area), NULL, NULL, NULL, px, &fs->conflicts, 1)) return -1;
    if (!px->nf) return 0;
    /* LOCAL (v7b): only the nodes within ASM_GJ_FIX_REACH_VOX of a face outside the ASM_GJ_FIX_BAND isometry band are
     * free, every other node held -- the relaxation stays where the growth stretched, never swings an arm */
    {
        size_t N = px->W*px->H; int32_t *grid_of = malloc((px->nv ? px->nv : 1)*sizeof *grid_of);
        uint8_t *in_reach = calloc(px->nv ? px->nv : 1, 1); size_t *queue = malloc((px->nv ? px->nv : 1)*sizeof *queue);
        int32_t *dist = malloc((px->nv ? px->nv : 1)*sizeof *dist);
        if (!grid_of || !in_reach || !queue || !dist) { free(grid_of); free(in_reach); free(queue); free(dist); return -1; }
        for (size_t k = 0; k < N; k++) if (px->vid[k] >= 0) grid_of[px->vid[k]] = (int32_t)k;
        size_t head = 0, tail = 0;
        for (size_t v = 0; v < px->nv; v++) dist[v] = -1;
        for (size_t t = 0; t < px->nf; t++) {
            double s1, s2, a; agj_face_sigma(px->xyz, px->faces+3*t, px->uv0, &s1, &s2, &a);
            if (!(s1 > 1+ASM_GJ_FIX_BAND || s2 < 1-ASM_GJ_FIX_BAND)) continue;
            for (int q = 0; q < 3; q++) { size_t v = (size_t)px->faces[3*t+(size_t)q]; if (dist[v] < 0) { dist[v] = 0; queue[tail++] = v; } }
        }
        long reach = (long)ceil(ASM_GJ_FIX_REACH_VOX/px->c);
        while (head < tail) {
            size_t v = queue[head++]; in_reach[v] = 1; if (dist[v] >= reach) continue;
            size_t k = (size_t)grid_of[v], i = k%px->W, j = k/px->W, nb[4]; int m = 0;
            if (i > 0) nb[m++] = k-1;
            if (i+1 < px->W) nb[m++] = k+1;
            if (j > 0) nb[m++] = k-px->W;
            if (j+1 < px->H) nb[m++] = k+px->W;
            for (int q = 0; q < m; q++) {
                int32_t w = px->vid[nb[q]]; if (w < 0 || dist[w] >= 0) continue;
                dist[w] = dist[v]+1; queue[tail++] = (size_t)w;
            }
        }
        for (size_t v = 0; v < px->nv; v++) if (!in_reach[v]) px->fixed[v] = 1;
        free(grid_of); free(in_reach); free(queue); free(dist);
    }
    fs->groups++; fs->nodes += px->nv; fs->faces += px->nf;
    for (size_t v = 0; v < px->nv; v++) fs->fixed += px->fixed[v];
    AgjProxy *one = px; AlaSlimStats ss; int solved = 0;
    if (agj_slim(arena, &one, 1, NULL, 0, ASM_GJ_SLIM_ITERS, &ss, &solved, NULL)) return -1;
    if (solved == 2) { fs->unchanged++; return 0; }
    if (!solved) { fs->failed++; return 0; }      /* a refused solve keeps the layout (the SLIM rule) */
    long ob = agj_proxy_overlaps(px, px->uv0), oa = agj_proxy_overlaps(px, px->uvn);
    if (ob < 0 || oa < 0) return -1;
    if (oa > ob+ASM_GJ_FIX_OVERLAP_FACES) { fs->overlapped++; memcpy(px->uvn, px->uv0, 2*px->nv*sizeof *px->uvn); return 0; }
    px->solved = 1;
    if (agj_proxy_extend(px, NULL)) return -1;
    {
        Arena_Mark contact_mark=Arena_save(arena);AgjContactTransfer contact;AgjContactStats result;
        if(agj_contact_new(arena,run,charts,n,NULL,0,&contact)) { Arena_restore(arena,contact_mark);return -1; }
        AgjMaterialTransfer material;AgjMaterialStats ms;
        if(agj_material_new(arena,run,charts,n,NULL,0,n_source,fev,&material)){Arena_restore(arena,contact_mark);return -1;}
        agj_contact_group(&contact,run,charts,n,n_source,0,NULL,px);
        int refused=agj_contact_check(&contact,&result);
        if(refused)agj_contact_report("fix",&result);
        int material_bad=agj_material_check(&material,&contact,0,&ms);
        agj_material_report("fix",&ms,material_bad);refused|=material_bad;
        Arena_restore(arena,contact_mark);
        if(refused){
            px->solved=0;fs->overlapped++;
            memcpy(px->uvn,px->uv0,2*px->nv*sizeof *px->uvn);
            if(px->disp)memset(px->disp,0,2*px->W*px->H*sizeof *px->disp);
            return 0;
        }
    }
    fs->solved++; fs->energy_before += ss.energy_before; fs->energy_after += ss.energy_after;
    for (size_t k = 0; k < n; k++) {
        if (charts[k] < n_source) continue;
        AsmChart *ch = run->charts+charts[k]; if (!ch->placed_uv) continue;
        for (size_t v = 0; v < ch->nv; v++) {
            double p[2] = {ch->placed_uv[2*v], ch->placed_uv[2*v+1]}, d[2]; agj_proxy_disp(px, p, d);
            ch->placed_uv[2*v] += d[0]; ch->placed_uv[2*v+1] += d[1];
            fs->moved++; fs->max_move = fmax(fs->max_move, hypot(d[0], d[1]));
        }
    }
    return 0;
}


/* ---- the SOLID pass (v8) ------------------------------------------------------------------------------------------------
 * The user, 2026-10-22: "after we get the solid piece we need to clean up basically all the holes, and then completely
 * reparameterize post-join. the goal should be to try to minimize distortion throughout"; "why didn't we fix that worm
 * trail? Why can't we close that hole regardless?".  The 4x5x5's longest trails were not missing papyrus but layout:
 * trail 7x148 runs between the growth of two charts of one region whose sides lie 56 vox apart in 3-D across 10 px of
 * layout (8x70 65 vox, 8x71 38) -- no fill can span them in place (the stretch gate refuses a 5x membrane, rightly), and the
 * v7 fix could not move them (it held every source chart).
 * After each round's joins, every group as ONE surface on a grid of ASM_GJ_PROXY_VOX (coarser past ASM_SOLID_TARGET_NODES):
 *   1. its charts rasterized, source, fill and growth (where two cover a node the source's point wins -- nothing is left
 *      out, unlike the join's proxy, so no interior hole of the solid comes from a seam);
 *   2. every HOLE -- the empty nodes the closing of radius ASM_SOLID_CLOSE_VOX keeps from the outside: trails, bays and
 *      voids behind a fistula, at any size -- spanned by a membrane (SOR over its rim), but where the papyrus is not
 *      there: a node within ASM_GROW_OTHER_VOX of another group's surface or over the group's own fold is open with the
 *      fill's margin (a hole mostly so: open whole), and a hole whose membrane's CT peaks lie under ASM_SOLID_CT_FRAC of
 *      the group's own is open whole (alf_ct_median);
 *   3. every full cell two faces, never cut (a 3-D jump between two charts opens in the layout as a membrane does; a
 *      cut lets its sides slide over each other);
 *   4. ONE SLIM of the whole solid, every node free (the source included), held only by the weak springs
 *      ASM_GJ_PIN_FREE; the solve's rigid part taken out (the group keeps its place and its fibre frame's turn);
 *   5. refused -- the layout kept, the SLIM rule -- when the solve fails, the energy does not drop, the solid is laid over
 *      itself even scaled back to 2^-ASM_SOLID_ALPHA_STEPS of it (agj_layout_overlaps: faces crossing others, by more than
 *      ASM_GJ_FIX_OVERLAP_FACES), a node moves past ASM_SOLID_MAX_MOVE_VOX, or
 *      more of it lies outside the isometry band ASM_GJ_FLEX_BAND than before;
 *   6. else EVERY chart of the group moves by the solved displacement (agj_proxy_extend, triangle transfer).
 * A trail the layout held too close opens to its papyrus' width, and the next round's fill (the same closing, the CT gate,
 * no size cap: ASM_FILL_MAX_AREA_CLOSED) and growth reach what lies between.  solid_holes.csv says why each hole stayed
 * open; solid_groups.csv each group's verdict. */
typedef struct AgjSolidStats {
    size_t groups, solved, refused_solve, refused_energy, refused_overlap, refused_move, refused_distortion, small, nodes, faces,
           cut_faces, holes, holes_spanned, holes_guarded, holes_dark, hole_nodes, open_nodes, vertices_moved, pin_rounds,
           alpha_halvings, partial;
    double membrane_area, membrane_refused;
    size_t membrane_refused_faces;
    double energy_before, energy_after, bad_before, bad_after, max_move, seconds;
    size_t fib_groups;               /* (v11) the fibre term: groups with a weighted face; sums of weight, weight x the */
    double fib_w, fib_in0, fib_in1, fib_deg0, fib_deg1, fib_turn;   /* within-10-deg share and x the mean angle, before
                                                                     * / after the solve; and of |turn| */
    size_t cones, cuts, cut_links, cut_copies, cut_dropped, slits, cut_rewrites, cut_branches, cut_retries;   /* (v11) the cone cuts */
    double cone_def, cone_score;     /* (v11) sums over groups of the largest cone's own deficit and window score */
    double membrane_unsolved;        /* (v11) of membrane_area: emitted at the old layout, the solve refused */
    size_t guard_same, guard_touch, guard_leftout, guard_self, guard_unknown;   /* (v11f) guarded membrane nodes by what blocked them */
} AgjSolidStats;

static void agj_solid_stats_add(AgjSolidStats *to, const AgjSolidStats *s)
{
    to->fib_groups += s->fib_groups; to->fib_w += s->fib_w; to->fib_in0 += s->fib_in0; to->fib_in1 += s->fib_in1;
    to->fib_deg0 += s->fib_deg0; to->fib_deg1 += s->fib_deg1; to->fib_turn += s->fib_turn;
    to->cones += s->cones; to->cuts += s->cuts; to->cut_links += s->cut_links; to->cut_copies += s->cut_copies;
    to->cut_dropped += s->cut_dropped; to->slits += s->slits; to->cut_rewrites += s->cut_rewrites;
    to->cone_def += s->cone_def; to->cone_score += s->cone_score; to->cut_branches += s->cut_branches; to->cut_retries += s->cut_retries;
    to->membrane_unsolved += s->membrane_unsolved;
    to->guard_same += s->guard_same; to->guard_touch += s->guard_touch; to->guard_leftout += s->guard_leftout;
    to->guard_self += s->guard_self; to->guard_unknown += s->guard_unknown;
    to->groups += s->groups; to->solved += s->solved; to->refused_solve += s->refused_solve; to->refused_energy += s->refused_energy;
    to->refused_overlap += s->refused_overlap; to->refused_move += s->refused_move; to->refused_distortion += s->refused_distortion;
    to->small += s->small; to->nodes += s->nodes; to->faces += s->faces; to->cut_faces += s->cut_faces; to->holes += s->holes;
    to->holes_spanned += s->holes_spanned; to->holes_guarded += s->holes_guarded; to->holes_dark += s->holes_dark;
    to->hole_nodes += s->hole_nodes; to->open_nodes += s->open_nodes; to->vertices_moved += s->vertices_moved;
    to->pin_rounds += s->pin_rounds; to->alpha_halvings += s->alpha_halvings; to->partial += s->partial;
    to->membrane_area += s->membrane_area; to->membrane_refused += s->membrane_refused;
    to->membrane_refused_faces += s->membrane_refused_faces;
    to->energy_before += s->energy_before; to->energy_after += s->energy_after; to->bad_before += s->bad_before;
    to->bad_after += s->bad_after; to->max_move = fmax(to->max_move, s->max_move);
}

/* (v8) faces of a proxy laid over others in the layout: a face whose 2-D triangle overlaps, with positive area, one it
 * shares no vertex with (separating axes; 0.01 vox of clearance is not an overlap), or is flipped.  The 4-vox cell test
 * (agj_proxy_overlaps) counts a stretched membrane's two halves; this one only what crosses.  -1 on allocation failure. */
typedef struct AgjFaceKey { int64_t key; int32_t face; } AgjFaceKey;
static int agj_facekey_cmp(const void *x, const void *y)
{ const AgjFaceKey *a = x, *b = y; return a->key != b->key ? (a->key > b->key)-(a->key < b->key) : (a->face > b->face)-(a->face < b->face); }

static int agj_tri_overlap(const double a[3][2], const double b[3][2])
{
    for (int s = 0; s < 2; s++) for (int e = 0; e < 3; e++) {
        const double (*tt)[2] = s ? b : a; const double *p = tt[e], *q = tt[(e+1)%3];
        double nx = q[1]-p[1], ny = p[0]-q[0], len = hypot(nx, ny);
        if (!(len > 0)) continue;
        double amin = INFINITY, amax = -INFINITY, bmin = INFINITY, bmax = -INFINITY;
        for (int k = 0; k < 3; k++) {
            double x = a[k][0]*nx+a[k][1]*ny, y = b[k][0]*nx+b[k][1]*ny;
            amin = fmin(amin, x); amax = fmax(amax, x); bmin = fmin(bmin, y); bmax = fmax(bmax, y);
        }
        double tol = 0.01*len;
        if (amax <= bmin+tol || bmax <= amin+tol) return 0;
    }
    return 1;
}

static long agj_layout_overlaps(const AgjProxy *px, const double *uv, uint8_t *marks)
{
    size_t nf = px->nf, ne = 0, cap = 4*(nf ? nf : 1); long over = 0;
    AgjFaceKey *ek = malloc(cap*sizeof *ek); uint8_t *mark = calloc(nf ? nf : 1, 1);
    if (!ek || !mark) { free(ek); free(mark); return -1; }
    double cell = 2*px->c;
    for (size_t t = 0; t < nf; t++) {
        const int32_t *f = px->faces+3*t; double lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY};
        const double *p0 = uv+2*(size_t)f[0], *p1 = uv+2*(size_t)f[1], *p2 = uv+2*(size_t)f[2];
        double s = (p1[0]-p0[0])*(p2[1]-p0[1])-(p2[0]-p0[0])*(p1[1]-p0[1]);
        if (!(s > 0)) { mark[t] = 1; continue; }                  /* flipped or degenerate: laid over itself */
        for (int q = 0; q < 3; q++) for (int d = 0; d < 2; d++) { lo[d] = fmin(lo[d], uv[2*(size_t)f[q]+(size_t)d]); hi[d] = fmax(hi[d], uv[2*(size_t)f[q]+(size_t)d]); }
        long i0 = (long)floor(lo[0]/cell), i1 = (long)floor(hi[0]/cell), j0 = (long)floor(lo[1]/cell), j1 = (long)floor(hi[1]/cell);
        for (long j = j0; j <= j1; j++) for (long i = i0; i <= i1; i++) {
            if (ne == cap) {
                AgjFaceKey *g = realloc(ek, 2*cap*sizeof *ek); if (!g) { free(ek); free(mark); return -1; }
                ek = g; cap *= 2;
            }
            ek[ne].key = agj_key(i, j); ek[ne].face = (int32_t)t; ne++;
        }
    }
    qsort(ek, ne, sizeof *ek, agj_facekey_cmp);
    for (size_t i = 0; i < ne;) {
        size_t j = i; while (j < ne && ek[j].key == ek[i].key) j++;
        for (size_t a = i; a < j; a++) for (size_t b = a+1; b < j; b++) {
            int32_t fa = ek[a].face, fb = ek[b].face; if (mark[fa] && mark[fb]) continue;
            const int32_t *A = px->faces+3*(size_t)fa, *B = px->faces+3*(size_t)fb; int shared = 0;
            for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) shared |= A[x] == B[y];
            if (shared) continue;
            double ta[3][2], tb[3][2];
            for (int q = 0; q < 3; q++) for (int d = 0; d < 2; d++) { ta[q][d] = uv[2*(size_t)A[q]+(size_t)d]; tb[q][d] = uv[2*(size_t)B[q]+(size_t)d]; }
            if (agj_tri_overlap(ta, tb)) { mark[fa] = mark[fb] = 1; }
        }
        i = j;
    }
    for (size_t t = 0; t < nf; t++) over += mark[t];
    if (marks) memcpy(marks, mark, nf ? nf : 1);
    free(ek); free(mark);
    return over;
}

/* (v8e) the solved displacement at a chart vertex: bilinear over its grid cell's corners, but ONLY those its own material
 * covers (state 1) -- never a spanned hole's membrane node (state 4), whose opening belongs to the gap.  gj24 took the
 * plain bilinear field: the rim faces of an opened trail took part of the membrane's opening, a 46-vox opening across
 * three cells drew them into needles (and pulled the growth's coarse/fine T-junctions apart: combs of black slits), and
 * the next round grew folds from those rims (own folds 0.01% -> 0.21%).  No covered corner: the extended field. */
/* (v9c) a node of chart material: covered (a spanned membrane's node stretches with the solve, a chart's does not) */
static int agj_on(uint8_t s) { return s == 1; }

static double agj_node_d2(const float *P, size_t a, size_t b)
{
    double s = 0;
    for (int d = 0; d < 3; d++) { double e = (double)P[3*a+(size_t)d]-(double)P[3*b+(size_t)d]; s += e*e; }
    return s;
}

static double agj_point_d2(const float *P, size_t a, const float *x)
{
    double s = 0;
    for (int d = 0; d < 3; d++) { double e = (double)P[3*a+(size_t)d]-(double)x[d]; s += e*e; }
    return s;
}

/* (v9c) The solved displacement carried over the SURFACE only: from the solved nodes through the solid's covered and
 * spanned nodes, never across a grid link whose two nodes lie farther apart in 3-D than tol -- a trail the solve opened,
 * its sides 38-65 vox apart -- and only through chart material (state 1).  The full-grid extension (agj_proxy_extend) blended both sides of such a trail into the
 * fringe between them; the vertices there took both sides' motion and their faces streaked into the combs of
 * gj29-gj35 (the user's "teeth").  sd [2N] the displacement, sh [N] 2 solved, 1 carried, 0 none. */
static int agj_surface_extend(const AgjProxy *px, const uint8_t *state, const float *P, double tol, float **sd_out, uint8_t **sh_out)
{
    size_t W = px->W, H = px->H, N = W*H, head = 0, tail = 0; double t2 = tol*tol;
    float *sd = malloc(2*(N ? N : 1)*sizeof *sd); uint8_t *sh = calloc(N ? N : 1, 1); size_t *queue = malloc((N ? N : 1)*sizeof *queue);
    if (!sd || !sh || !queue) { free(sd); free(sh); free(queue); return -1; }
    for (size_t k = 0; k < 2*N; k++) sd[k] = 0;
    for (size_t k = 0; k < N; k++) if (px->vid[k] >= 0 && agj_on(state[k])) { sd[2*k] = px->disp[2*k]; sd[2*k+1] = px->disp[2*k+1]; sh[k] = 2; queue[tail++] = k; }
    while (head < tail) {
        size_t k = queue[head++], nb[4]; int m = apg_nb4(k, W, H, nb);
        for (int e = 0; e < m; e++) {
            size_t b = nb[e];
            if (sh[b] || !agj_on(state[b]) || agj_node_d2(P, k, b) > t2) continue;
            sh[b] = 1; sd[2*b] = sd[2*k]; sd[2*b+1] = sd[2*k+1]; queue[tail++] = b;
        }
    }
    for (int sweep = 0; sweep < ASM_GJ_EXTEND_SWEEPS; sweep++) {
        double change = 0;
        for (size_t q = 0; q < tail; q++) {
            size_t k = queue[q], nb[4]; if (sh[k] != 1) continue;
            int m = apg_nb4(k, W, H, nb), used = 0; double s0 = 0, s1 = 0;
            for (int e = 0; e < m; e++) {
                size_t b = nb[e]; if (!sh[b] || agj_node_d2(P, k, b) > t2) continue;
                s0 += sd[2*b]; s1 += sd[2*b+1]; used++;
            }
            if (!used) continue;
            double n0 = (1-ASM_FILL_SOR_OMEGA)*sd[2*k]+ASM_FILL_SOR_OMEGA*s0/used, n1 = (1-ASM_FILL_SOR_OMEGA)*sd[2*k+1]+ASM_FILL_SOR_OMEGA*s1/used;
            change = fmax(change, fmax(fabs(n0-sd[2*k]), fabs(n1-sd[2*k+1])));
            sd[2*k] = (float)n0; sd[2*k+1] = (float)n1;
        }
        if (change < ASM_GJ_EXTEND_TOL_VOX) break;
    }
    free(queue); *sd_out = sd; *sh_out = sh; return 0;
}

/* A chart vertex's displacement (x its 3-D point, p its layout point): the
 * proxy triangle when all its contributing corners belong to the same
 * nearby material. At an incomplete material rim retain the existing
 * normalized corner fallback, then the nearest own-sheet nodes in rings,
 * then the full-grid extension. Those fallbacks are not an affine-face
 * certificate; never mix an off-sheet or membrane corner into the result. */
/* (2026-10-28, relax pilot) *branch (nullable): which transfer gave d -- 0 the proxy triangle (every corner with weight
 * eligible), 1 the renormalized eligible corners, 2 the own-sheet rings, 3 the full-grid extension */
static void agj_solid_disp_b(const AgjProxy *px, const uint8_t *state, const float *P, const float *sd, const uint8_t *sh, double tol,
                             const float *x, const double p[2], double d[2], int *branch)
{
    (void)state;
    double gx = (p[0]-px->u0)/px->c, gy = (p[1]-px->v0)/px->c, t2 = tol*tol;
    long i = (long)floor(gx), j = (long)floor(gy), W = (long)px->W, H = (long)px->H;
    int dummy = 0;
    if (!branch) branch = &dummy;
    d[0] = d[1] = 0;
    if (W >= 2 && H >= 2 && gx >= 0 && gy >= 0 && gx <= (double)(W-1) && gy <= (double)(H-1)) {
        /* The closed top/right boundary belongs to the last cell, just as
         * in agj_proxy_disp. Sending it to the ring fallback breaks nodal
         * interpolation and makes the transfer discontinuous at the rim. */
        if (i+1 >= W) i = W-2;
        if (j+1 >= H) j = H-2;
        double fx = gx-(double)i, fy = gy-(double)j, w[4], sw = 0, a0 = 0, a1 = 0;
        size_t k0 = (size_t)j*px->W+(size_t)i, k[4] = {k0, k0+1, k0+px->W, k0+px->W+1};
        int eligible[4], complete = 1;
        agj_cell_weights(fx, fy, w);
        for (int q = 0; q < 4; q++) {
            eligible[q] = sh[k[q]] && agj_point_d2(P, k[q], x) <= t2;
            if (w[q] > 0 && !eligible[q]) complete = 0;
        }
        if (!complete) {
            w[0] = (1-fx)*(1-fy); w[1] = fx*(1-fy); w[2] = (1-fx)*fy; w[3] = fx*fy;
        }
        for (int q = 0; q < 4; q++) {
            if (!eligible[q] || !(w[q] > 0)) continue;
            double du = sd[2*k[q]], dv = sd[2*k[q]+1];
            if (px->cut) {                                   /* (v11) a seam node: its copy on this cell's side (corner q is quadrant q) */
                int32_t cv = agj_cell_vertex(px, k[q], q);
                if (cv != px->vid[k[q]]) { du = px->uvn[2*(size_t)cv]-px->uv0[2*(size_t)cv]; dv = px->uvn[2*(size_t)cv+1]-px->uv0[2*(size_t)cv+1]; }
            }
            a0 += w[q]*du; a1 += w[q]*dv; sw += w[q];
        }
        if (sw > 1e-9) { d[0] = a0/sw; d[1] = a1/sw; *branch = complete ? 0 : 1; return; }
    }
    {
        long ci = lround(gx), cj = lround(gy); double sw = 0, a0 = 0, a1 = 0;
        for (long r = 1; r <= ASM_SOLID_DISP_RINGS && !(sw > 0); r++)
            for (long dj = -r; dj <= r; dj++) for (long di = -r; di <= r; di++) {
                if (labs(di) != r && labs(dj) != r) continue;     /* the ring only */
                long a = ci+di, b = cj+dj; if (a < 0 || b < 0 || a >= W || b >= H) continue;
                size_t kk = (size_t)b*px->W+(size_t)a; if (!sh[kk]) continue;
                double e2 = agj_point_d2(P, kk, x); if (e2 > t2) continue;
                double ww = 1.0/(sqrt(e2)+0.5); a0 += ww*sd[2*kk]; a1 += ww*sd[2*kk+1]; sw += ww;
            }
        if (sw > 0) { d[0] = a0/sw; d[1] = a1/sw; *branch = 2; return; }
    }
    agj_proxy_disp(px, p, d);
    *branch = 3;
}

static void agj_solid_disp(const AgjProxy *px, const uint8_t *state, const float *P, const float *sd, const uint8_t *sh, double tol,
                           const float *x, const double p[2], double d[2])
{
    agj_solid_disp_b(px, state, P, sd, sh, tol, x, p, d, NULL);
}

/* (2026-10-28, relax pilot) the HARMONIC completion of a chart's displacement over its own mesh: the vertices `fixed` marks
 * keep theirs; the others take the harmonic extension from them over the chart's edges (uniform weights, an edge once per
 * face that has it; SOR to ASM_GJ_EXTEND_TOL_VOX from their own values, at most ASM_GJ_EXTEND_SWEEPS); a chart without a
 * fixed vertex moves by its vertices' mean, rigidly.  disp [2 nv] in/out.  Arena scratch (restored); -1 never (the arena
 * raises). */
static int agj_chart_harmonic(Arena_T arena, size_t nv, const int32_t *faces, size_t nf, const uint8_t *fixed, double *disp)
{
    size_t n_fixed = 0;
    for (size_t v = 0; v < nv; v++) n_fixed += fixed[v] != 0;
    if (!nv || n_fixed == nv) return 0;
    if (!n_fixed) {
        double mu = 0, mv = 0;
        for (size_t v = 0; v < nv; v++) { mu += disp[2*v]; mv += disp[2*v+1]; }
        mu /= (double)nv; mv /= (double)nv;
        for (size_t v = 0; v < nv; v++) { disp[2*v] = mu; disp[2*v+1] = mv; }
        return 0;
    }
    Arena_Mark mark = Arena_save(arena);
    size_t *start = ARENA_CALLOC(arena, nv+1, sizeof *start);
    for (size_t t = 0; t < nf; t++) for (int e = 0; e < 3; e++) start[(size_t)faces[3*t+(size_t)e]+1] += 2;
    for (size_t v = 0; v < nv; v++) start[v+1] += start[v];
    size_t *at = ARENA_ALLOC(arena, nv*sizeof *at), *nb = ARENA_ALLOC(arena, (start[nv] ? start[nv] : 1)*sizeof *nb);
    memcpy(at, start, nv*sizeof *at);
    for (size_t t = 0; t < nf; t++) for (int e = 0; e < 3; e++) {
        size_t a = (size_t)faces[3*t+(size_t)e];
        nb[at[a]++] = (size_t)faces[3*t+(size_t)((e+1)%3)]; nb[at[a]++] = (size_t)faces[3*t+(size_t)((e+2)%3)];
    }
    size_t *q = ARENA_ALLOC(arena, nv*sizeof *q), n_free = 0;
    for (size_t v = 0; v < nv; v++) if (!fixed[v] && start[v+1] > start[v]) q[n_free++] = v;
    for (int sweep = 0; sweep < ASM_GJ_EXTEND_SWEEPS && n_free; sweep++) {
        double change = 0;
        for (size_t i = 0; i < n_free; i++) {
            size_t v = q[i]; double s0 = 0, s1 = 0, m = (double)(start[v+1]-start[v]);
            for (size_t k = start[v]; k < start[v+1]; k++) { s0 += disp[2*nb[k]]; s1 += disp[2*nb[k]+1]; }
            double n0 = (1-ASM_FILL_SOR_OMEGA)*disp[2*v]+ASM_FILL_SOR_OMEGA*s0/m, n1 = (1-ASM_FILL_SOR_OMEGA)*disp[2*v+1]+ASM_FILL_SOR_OMEGA*s1/m;
            change = fmax(change, fmax(fabs(n0-disp[2*v]), fabs(n1-disp[2*v+1])));
            disp[2*v] = n0; disp[2*v+1] = n1;
        }
        if (change < ASM_GJ_EXTEND_TOL_VOX) break;
    }
    Arena_restore(arena, mark);
    return 0;
}

/* (2026-10-29, relax pilot) Catmull-Rom weights at t in [0, 1] of the four nodes -1, 0, 1, 2: interpolating, C1, summing to 1 */
static void agj_catmull_rom(double t, double w[4])
{
    double t2 = t*t, t3 = t2*t;
    w[0] = .5*(-t3+2*t2-t); w[1] = .5*(3*t3-5*t2+2); w[2] = .5*(-3*t3+4*t2+t); w[3] = .5*(t3-t2);
}

/* (2026-10-29, relax pilot) the solved displacement at layout point p as a C1 FIELD: Catmull-Rom bicubic over the proxy's
 * full-grid extension (px->disp, agj_proxy_extend), the grid clamped at its border.  A face whose vertices sample one C1
 * field deforms by the field's local gradient whatever its shape: the piecewise-affine field kinks at every cell edge, and a
 * sliver straddling a kink strains in proportion to its aspect (C4 2026-10-29: the source faces still failing after the
 * per-vertex fallbacks were gone had a median aspect 10.8, p90 49) */
static void agj_proxy_disp_c1(const AgjProxy *px, const double p[2], double d[2])
{
    d[0] = d[1] = 0;
    if (!px || !px->disp || px->W < 2 || px->H < 2) return;
    double x = (p[0]-px->u0)/px->c, y = (p[1]-px->v0)/px->c;
    x = fmin(fmax(x, 0), (double)(px->W-1)); y = fmin(fmax(y, 0), (double)(px->H-1));
    long W = (long)px->W, H = (long)px->H, i = (long)floor(x), j = (long)floor(y);
    if (i > W-2) i = W-2;
    if (j > H-2) j = H-2;
    double wx[4], wy[4];
    agj_catmull_rom(x-(double)i, wx); agj_catmull_rom(y-(double)j, wy);
    for (int b = 0; b < 4; b++) {
        long jj = j-1+b; jj = jj < 0 ? 0 : (jj >= H ? H-1 : jj);
        for (int a = 0; a < 4; a++) {
            long ii = i-1+a; ii = ii < 0 ? 0 : (ii >= W ? W-1 : ii);
            const float *q = px->disp+2*((size_t)jj*px->W+(size_t)ii); double w = wx[a]*wy[b];
            d[0] += w*(double)q[0]; d[1] += w*(double)q[1];
        }
    }
}

/* (2026-10-28/29, relax pilot) a SOURCE chart's SOLID displacement.  Without `c1`: agj_solid_disp_b at every vertex, as
 * before.  With it (relaxed rounds): every vertex samples ONE C1 field (agj_proxy_disp_c1) at its layout point.  The
 * per-vertex choice between the proxy triangle and its fallbacks (renormalized corners, rings, extension) gave neighbouring
 * vertices of a face unrelated displacements at every proxy rim -- a hole, a chart gap, an internal seam, a membrane -- and
 * tore faces that were isometric before (C4 2026-10-28, VESUVIUS_FINE_WITNESS: 94% of the faces still failing at a refused
 * group's last share had a vertex on a fallback, their median margin inside the 25% band 0.22); a graph-harmonic completion
 * of the fallbacks (pilot p3-p5, agj_chart_harmonic) stayed smooth only in index space and still broke the rims' slivers.
 * branch [nv] (the per-vertex path each vertex would have taken: the witness and the tallies) and disp [2 nv] out; *n_free
 * (nullable) the vertices whose path was a fallback.  Validation and commit call it alike (the same inputs, the same field). */
static int agj_solid_chart_disp(Arena_T arena, const AgjProxy *px, const uint8_t *state, const float *P, const float *sd,
                                const uint8_t *sh, double tol, const AsmChart *ch, int c1, double *disp, uint8_t *branch,
                                size_t *n_free)
{
    (void)arena;
    size_t free_n = 0;
    for (size_t v = 0; v < ch->nv; v++) {
        int b = 0; double d[2] = {0, 0};
        agj_solid_disp_b(px, state, P, sd, sh, tol, ch->xyz+3*v, ch->placed_uv+2*v, d, &b);
        if (c1) agj_proxy_disp_c1(px, ch->placed_uv+2*v, d);
        disp[2*v] = d[0]; disp[2*v+1] = d[1]; branch[v] = (uint8_t)b; free_n += b != 0;
    }
    if (n_free) *n_free = free_n;
    return 0;
}

/* (2026-10-28, relax pilot) SEAM WELDS of a SOLID proxy (pipeline_constants.h ASM_RELAX_WELD_*): each material node (mat)
 * whose 3-D place the proxy also shows elsewhere -- another material node within ASM_RELAX_WELD_NORMAL_VOX of it along its
 * normal and a cell h along the sheet, normals oriented alike (a fold's two layers face apart), the layout putting them
 * farther apart than in 3-D by the weld gap (to ASM_RELAX_WELD_MAX_VOX): an internal seam, faces that should be joined but are not -- gets a
 * row pulling it onto the other side's proxy triangle at its 3-D point (barycentric in 3-D).  *rows (malloc'd, NULL when
 * none) / *n_rows out; *resid_p50 the rows' median residual at the start layout uvn.  Arena scratch; -1 on allocation
 * failure only. */
static int agj_double_cmp(const void *x, const void *y);   /* below, with the flex join */
static int32_t agj_proxy_nearest(const AgjProxy *px, const double p[2]);   /* below, with the flex join */

/* (2026-10-29, relax pilot) the first pass's TORN relations.  A relation the bottom-up finisher tore (ASM_REL_TORN: joined,
 * then torn because its seam could not close within the tolerance; never a cross-wrap or layer-cut verdict) still holds
 * its boundary correspondences: va on chart a and vb on chart b are one physical place across a cube seam.  On PHerc0306B
 * (2026-10-29, the user's defect d20261029T033733867216Z) the "missing rectangle" was a region whose 13 relations to the
 * region around it were all torn (250 correspondences), and the region itself held 342 torn correspondences: its thin
 * internal seams.  Growth fronts never re-create that evidence.  agj_torn_usable: the relation is such a tear between two
 * placed, registered charts with a piece each. */
static int agj_torn_usable(const AsmRun *run, const int32_t *piece_of, const AsmRelation *r)
{
    if (!(r->flags & ASM_REL_TORN) || (r->flags & (ASM_REL_CROSSWRAP | ASM_REL_LAYER_CUT))) return 0;
    if (r->a < 0 || r->b < 0 || (size_t)r->a >= run->n_charts || (size_t)r->b >= run->n_charts || r->corr_first < 0 ||
        r->corr_count <= 0 || (size_t)r->corr_first+(size_t)r->corr_count > run->n_corr) return 0;
    const AsmChart *ca = run->charts+r->a, *cb = run->charts+r->b;
    return piece_of[r->a] >= 0 && piece_of[r->b] >= 0 && ca->placed_uv && cb->placed_uv &&
           AsmChart_registered(ca) && AsmChart_registered(cb);
}

/* torn relations between two GROUPS as join records (both sides' current layout points, the groups' frames); *n_rel the
 * relations used.  Returns the records added, -1 on allocation failure. */
static long agj_torn_records(const AsmRun *run, const int32_t *piece_of, const size_t *group, ApgFronts *fr, size_t *n_rel)
{
    long added = 0; *n_rel = 0;
    for (size_t i = 0; i < run->n_rels; i++) {
        const AsmRelation *r = run->rels+i;
        if (!agj_torn_usable(run, piece_of, r)) continue;
        int32_t pa = piece_of[r->a], pb = piece_of[r->b];
        if (group[pa] == group[pb]) continue;
        const AsmChart *ca = run->charts+r->a, *cb = run->charts+r->b; size_t used = 0;
        for (int32_t k = 0; k < r->corr_count; k++) {
            const AsmCorr *c = run->corr+(size_t)r->corr_first+(size_t)k;
            if (c->va < 0 || c->vb < 0 || (size_t)c->va >= ca->nv || (size_t)c->vb >= cb->nv) continue;
            if (apg_front_push(fr, pa, pb, ca->placed_uv[2*(size_t)c->va], ca->placed_uv[2*(size_t)c->va+1],
                               cb->placed_uv[2*(size_t)c->vb], cb->placed_uv[2*(size_t)c->vb+1])) return -1;
            used++; added++;
        }
        if (used) (*n_rel)++;
    }
    return added;
}

/* (relax pilot) the SOLID pass's index of torn relations INSIDE a group (by group root), set by agj_solid_round around its
 * parallel loop (read only there), NULL otherwise */
static const size_t *agj_torn_first, *agj_torn_list;

/* the group's torn relations as SEAM WELDS of its SOLID proxy, appended to *rows: per correspondence, the proxy node nearest
 * va's layout point onto the proxy triangle at vb's layout point (shifted by the node's offset from va: one rigid frame
 * locally, as the flex join's rows) -- the internal seam closed where the first pass says the sheet continues.  Returns -1
 * on allocation failure only. */
static int agj_torn_weld_rows(const AgjProxy *px, const AsmRun *run, int32_t g, double h, AlaRow **rows, size_t *n_rows,
                              size_t *n_rel)
{
    *n_rel = 0;
    if (!agj_torn_first || !agj_torn_list || g < 0) return 0;
    size_t cap = *n_rows;
    for (size_t q = agj_torn_first[g]; q < agj_torn_first[(size_t)g+1]; q++) {
        const AsmRelation *r = run->rels+agj_torn_list[q]; const AsmChart *ca = run->charts+r->a, *cb = run->charts+r->b;
        size_t used = 0;
        for (int32_t k = 0; k < r->corr_count; k++) {
            const AsmCorr *c = run->corr+(size_t)r->corr_first+(size_t)k;
            if (c->va < 0 || c->vb < 0 || (size_t)c->va >= ca->nv || (size_t)c->vb >= cb->nv) continue;
            double pa[2] = {ca->placed_uv[2*(size_t)c->va], ca->placed_uv[2*(size_t)c->va+1]};
            double pb[2] = {cb->placed_uv[2*(size_t)c->vb], cb->placed_uv[2*(size_t)c->vb+1]};
            int32_t node = agj_proxy_nearest(px, pa); if (node < 0) continue;
            double t[2] = {pb[0]+px->uv0[2*(size_t)node]-pa[0], pb[1]+px->uv0[2*(size_t)node+1]-pa[1]}, lam[3]; int32_t v3[3];
            if (agj_proxy_locate(px, t, v3, lam)) continue;
            if (v3[0] == node || v3[1] == node || v3[2] == node) continue;   /* already one place in the proxy */
            if (*n_rows == cap || !*rows) {
                cap = cap ? 2*cap : 256; AlaRow *nr = realloc(*rows, cap*sizeof *nr); if (!nr) return -1; *rows = nr;
            }
            AlaRow *row = *rows+(*n_rows)++;
            row->v[0] = node; row->c[0] = 1;
            for (int e = 0; e < 3; e++) { row->v[e+1] = v3[e]; row->c[e+1] = -lam[e]; }
            row->w = ASM_RELAX_WELD_W_CELLS2*h*h; used++;
        }
        if (used) (*n_rel)++;
    }
    return 0;
}
typedef struct AgjWeldKey { int64_t key; size_t v; } AgjWeldKey;
static int agj_weld_key_order(const void *x, const void *y)
{
    const AgjWeldKey *a = x, *b = y;
    return a->key != b->key ? (a->key > b->key)-(a->key < b->key) : (a->v > b->v)-(a->v < b->v);
}
static int64_t agj_weld_cell(double x, double y, double z, double s)
{
    int64_t i = (int64_t)floor(x/s)+(1 << 20), j = (int64_t)floor(y/s)+(1 << 20), k = (int64_t)floor(z/s)+(1 << 20);
    return ((i & 0x1FFFFF) << 42) | ((j & 0x1FFFFF) << 21) | (k & 0x1FFFFF);
}
static int agj_weld_rows(Arena_T arena, const AgjProxy *px, const uint8_t *mat, double h, AlaRow **rows_out, size_t *n_out,
                         double *resid_p50)
{
    *rows_out = NULL; *n_out = 0; *resid_p50 = 0;
    size_t nv = px->nv, nf = px->nf;
    if (!nv || !nf) return 0;
    Arena_Mark mark = Arena_save(arena);
    double *nrm = ARENA_CALLOC(arena, 3*nv, sizeof *nrm);
    size_t *vs = ARENA_CALLOC(arena, nv+1, sizeof *vs);
    for (size_t t = 0; t < nf; t++) {
        const int32_t *f = px->faces+3*t; double e[3], d[3], c[3];
        for (int q = 0; q < 3; q++) {
            e[q] = (double)px->xyz[3*(size_t)f[1]+(size_t)q]-px->xyz[3*(size_t)f[0]+(size_t)q];
            d[q] = (double)px->xyz[3*(size_t)f[2]+(size_t)q]-px->xyz[3*(size_t)f[0]+(size_t)q];
        }
        for (int q = 0; q < 3; q++) c[q] = e[(q+1)%3]*d[(q+2)%3]-e[(q+2)%3]*d[(q+1)%3];
        for (int k = 0; k < 3; k++) { for (int q = 0; q < 3; q++) nrm[3*(size_t)f[k]+(size_t)q] += c[q]; vs[(size_t)f[k]+1]++; }
    }
    for (size_t v = 0; v < nv; v++) {
        double l = sqrt(nrm[3*v]*nrm[3*v]+nrm[3*v+1]*nrm[3*v+1]+nrm[3*v+2]*nrm[3*v+2]);
        for (int q = 0; q < 3; q++) nrm[3*v+(size_t)q] = l > 0 ? nrm[3*v+(size_t)q]/l : 0;
        vs[v+1] += vs[v];
    }
    size_t *vat = ARENA_ALLOC(arena, nv*sizeof *vat), *vf = ARENA_ALLOC(arena, (vs[nv] ? vs[nv] : 1)*sizeof *vf);
    memcpy(vat, vs, nv*sizeof *vat);
    for (size_t t = 0; t < nf; t++) for (int k = 0; k < 3; k++) vf[vat[(size_t)px->faces[3*t+(size_t)k]]++] = t;
    AgjWeldKey *keys = ARENA_ALLOC(arena, nv*sizeof *keys); size_t nk = 0;
    for (size_t v = 0; v < nv; v++) if (mat[v] && vs[v+1] > vs[v])
        keys[nk++] = (AgjWeldKey){agj_weld_cell(px->xyz[3*v], px->xyz[3*v+1], px->xyz[3*v+2], h), v};
    qsort(keys, nk, sizeof *keys, agj_weld_key_order);
    size_t cap = 1024, n = 0; AlaRow *rows = malloc(cap*sizeof *rows); double *res = malloc(cap*sizeof *res);
    if (!rows || !res) { free(rows); free(res); Arena_restore(arena, mark); return -1; }
    const double lgap = fmax(ASM_RELAX_WELD_GAP_VOX, ASM_RELAX_WELD_GAP_CELLS*h), lmax = ASM_RELAX_WELD_MAX_VOX;
    for (size_t ki = 0; ki < nk; ki++) {
        size_t i = keys[ki].v; const double *ni = nrm+3*i; double xi[3] = {px->xyz[3*i], px->xyz[3*i+1], px->xyz[3*i+2]};
        if (!(ni[0]*ni[0]+ni[1]*ni[1]+ni[2]*ni[2] > .5)) continue;
        size_t best = SIZE_MAX; double best_t = INFINITY;
        for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            AgjWeldKey probe = {agj_weld_cell(xi[0]+dx*h, xi[1]+dy*h, xi[2]+dz*h, h), 0};
            size_t lo = 0, hi = nk;                              /* the first key >= probe */
            while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (keys[mid].key < probe.key) lo = mid+1; else hi = mid; }
            for (size_t kj = lo; kj < nk && keys[kj].key == probe.key; kj++) {
                size_t j = keys[kj].v; if (j == i) continue;
                double dxv[3] = {px->xyz[3*j]-xi[0], px->xyz[3*j+1]-xi[1], px->xyz[3*j+2]-xi[2]};
                double dn = dxv[0]*ni[0]+dxv[1]*ni[1]+dxv[2]*ni[2]; if (fabs(dn) > ASM_RELAX_WELD_NORMAL_VOX) continue;
                double t0 = dxv[0]-dn*ni[0], t1 = dxv[1]-dn*ni[1], t2 = dxv[2]-dn*ni[2], tt = sqrt(t0*t0+t1*t1+t2*t2);
                if (tt > h || tt >= best_t) continue;
                const double *nj = nrm+3*j;
                if (ni[0]*nj[0]+ni[1]*nj[1]+ni[2]*nj[2] < ASM_RELAX_WELD_NORMAL_DOT) continue;
                double l = hypot(px->uv0[2*i]-px->uv0[2*j], px->uv0[2*i+1]-px->uv0[2*j+1]);
                if (l < sqrt(dxv[0]*dxv[0]+dxv[1]*dxv[1]+dxv[2]*dxv[2])+lgap || l > lmax) continue;   /* the layout splits it */
                best = j; best_t = tt;
            }
        }
        if (best == SIZE_MAX) continue;
        /* the other side's triangle at xi: of best's faces, the one whose 3-D barycentric coordinates of xi are least negative */
        double bl[3] = {0, 0, 0}, bmin = -INFINITY; size_t bf = SIZE_MAX;
        for (size_t k = vs[best]; k < vs[best+1]; k++) {
            const int32_t *f = px->faces+3*vf[k]; int own = 0;
            for (int q = 0; q < 3; q++) own |= (size_t)f[q] == i;
            if (own) continue;
            double a[3], e1[3], e2[3], w[3];
            for (int q = 0; q < 3; q++) {
                a[q] = px->xyz[3*(size_t)f[0]+(size_t)q]; e1[q] = px->xyz[3*(size_t)f[1]+(size_t)q]-a[q];
                e2[q] = px->xyz[3*(size_t)f[2]+(size_t)q]-a[q]; w[q] = xi[q]-a[q];
            }
            double d00 = e1[0]*e1[0]+e1[1]*e1[1]+e1[2]*e1[2], d01 = e1[0]*e2[0]+e1[1]*e2[1]+e1[2]*e2[2], d11 = e2[0]*e2[0]+e2[1]*e2[1]+e2[2]*e2[2];
            double d20 = w[0]*e1[0]+w[1]*e1[1]+w[2]*e1[2], d21 = w[0]*e2[0]+w[1]*e2[1]+w[2]*e2[2], den = d00*d11-d01*d01;
            if (!(fabs(den) > 1e-12)) continue;
            double l1 = (d11*d20-d01*d21)/den, l2 = (d00*d21-d01*d20)/den, l0 = 1-l1-l2, m = fmin(l0, fmin(l1, l2));
            if (m > bmin) { bmin = m; bf = vf[k]; bl[0] = l0; bl[1] = l1; bl[2] = l2; }
        }
        if (bf == SIZE_MAX || bmin < -0.25) continue;
        if (n == cap) {
            cap *= 2; AlaRow *nr = realloc(rows, cap*sizeof *rows); double *nres = realloc(res, cap*sizeof *res);
            if (nr) rows = nr;
            if (nres) res = nres;
            if (!nr || !nres) { free(rows); free(res); Arena_restore(arena, mark); return -1; }
        }
        double s = bl[0]+bl[1]+bl[2]; AlaRow *r = rows+n; const int32_t *f = px->faces+3*bf; double ru = px->uvn[2*i], rv = px->uvn[2*i+1];
        r->v[0] = (int32_t)i; r->c[0] = 1;
        for (int q = 0; q < 3; q++) {
            r->v[q+1] = f[q]; r->c[q+1] = -bl[q]/s;
            ru += r->c[q+1]*px->uvn[2*(size_t)f[q]]; rv += r->c[q+1]*px->uvn[2*(size_t)f[q]+1];
        }
        r->w = ASM_RELAX_WELD_W_CELLS2*h*h; res[n] = hypot(ru, rv); n++;
    }
    Arena_restore(arena, mark);
    if (n > (size_t)ASM_RELAX_WELD_MAX_ROWS) {                       /* an even subsample, in node order */
        size_t m = 0, keep = (size_t)ASM_RELAX_WELD_MAX_ROWS;
        for (size_t k = 0; k < keep; k++) { size_t src = (k*n)/keep; rows[m] = rows[src]; res[m] = res[src]; m++; }
        n = m;
    }
    if (n) {
        double *sorted = malloc(n*sizeof *sorted);
        if (sorted) { memcpy(sorted, res, n*sizeof *sorted); qsort(sorted, n, sizeof *sorted, agj_double_cmp); *resid_p50 = sorted[n/2]; free(sorted); }
        *rows_out = rows; *n_out = n;
    } else free(rows);
    free(res);
    return 0;
}

/* the best rigid motion (never a reflection) taking a onto b, n 2-D points: b ~ R a + t */
static AgjMotion agj_procrustes(const double *a, const double *b, size_t n)
{
    double ca[2] = {0, 0}, cb[2] = {0, 0}, dot = 0, cross = 0;
    for (size_t i = 0; i < n; i++) { ca[0] += a[2*i]; ca[1] += a[2*i+1]; cb[0] += b[2*i]; cb[1] += b[2*i+1]; }
    if (n) { ca[0] /= (double)n; ca[1] /= (double)n; cb[0] /= (double)n; cb[1] /= (double)n; }
    for (size_t i = 0; i < n; i++) {
        double px = a[2*i]-ca[0], py = a[2*i+1]-ca[1], qx = b[2*i]-cb[0], qy = b[2*i+1]-cb[1];
        dot += px*qx+py*qy; cross += px*qy-py*qx;
    }
    double th = atan2(cross, dot); AgjMotion m;
    m.c = cos(th); m.s = sin(th); m.tx = cb[0]-(m.c*ca[0]-m.s*ca[1]); m.ty = cb[1]-(m.s*ca[0]+m.c*ca[1]); m.m = 0;
    return m;
}

/* One group's solid pass (the header above): charts[n] its registered charts (source ones below n_source), g its id in
 * the hash, ct (nullable) this thread's CT handle.  The logs (nullable) get a line per hole and one for the group.
 * Returns -1 on allocation failure only. */
/* ---- (v9j) the membrane onto the CT ridge ------------------------------------------------------------------------- */
static const int agj_solid_snap = ASM_SOLID_SNAP;   /* a variable, so the tests are not constants */
static double agj_solid_fibre_lambda = ASM_SOLID_FIBRE_LAMBDA;   /* (v11) the fibre term's weight; the selftest sets 0 */
static const int agj_join_first = ASM_GROWJOIN_JOIN_FIRST;       /* (v11) round 0 joins the source pieces before any growth */
static int agj_solid_cuts = ASM_SOLID_CONE_CUTS;                 /* (v11) the cone cuts; the selftest sets 0 for its A/B */
static int agj_solid_slim_iters = ASM_SOLID_SLIM_ITERS;          /* (v11) a variable, so the selftest can measure convergence */

/* the brightest CT within +-reach vox of p along n (0.5 vox steps) */
static double agj_ct_peak_at(ZarrU8 *ct, const double p[3], const double n[3], double reach)
{
    double best = 0;
    for (double s = -reach; s <= reach+1e-9; s += 0.5) {
        double q[3] = {p[0]+s*n[0], p[1]+s*n[1], p[2]+s*n[2]};
        best = fmax(best, apg_tri(ct, q));
    }
    return best;
}

/* The hole's nodes (state 3) snapped toward the CT ridge and relaxed (the header above).  -1 on allocation failure. */
static int agj_membrane_snap(ZarrU8 *ct, float *P, const uint8_t *state, size_t W, size_t H, const size_t *nodes, size_t n,
                             double thr)
{
    float *T = malloc(3*(n ? n : 1)*sizeof *T); uint8_t *has = malloc(n ? n : 1);
    if (!T || !has) { free(T); free(has); return -1; }
    for (int it = 0; it < ASM_SOLID_SNAP_ITERS; it++) {
        for (size_t q = 0; q < n; q++) {
            size_t k = nodes[q]; double nrm[3]; has[q] = 0;
            if (state[k] != 3 || alf_normal(P, state, W, H, k, nrm)) continue;
            double p[3] = {P[3*k], P[3*k+1], P[3*k+2]}, best = -INFINITY, bs = 0;
            for (double s = -ASM_SOLID_SNAP_VOX; s <= ASM_SOLID_SNAP_VOX+1e-9; s += 0.5) {
                double r[3] = {p[0]+s*nrm[0], p[1]+s*nrm[1], p[2]+s*nrm[2]}, v = apg_tri(ct, r)-ASM_SOLID_SNAP_PULL*fabs(s);
                if (v > best) { best = v; bs = s; }
            }
            double r[3] = {p[0]+bs*nrm[0], p[1]+bs*nrm[1], p[2]+bs*nrm[2]};
            if (apg_tri(ct, r) < thr) continue;                     /* no papyrus near: the membrane keeps its place */
            for (int d = 0; d < 3; d++) T[3*q+(size_t)d] = (float)r[d];
            has[q] = 1;
        }
        for (int sw = 0; sw < ASM_SOLID_SNAP_SMOOTH; sw++)
            for (size_t q = 0; q < n; q++) {
                size_t k = nodes[q], nb[4]; if (state[k] != 3) continue;
                int m = apg_nb4(k, W, H, nb), used = 0; double acc[3] = {0, 0, 0};
                for (int e = 0; e < m; e++) if (state[nb[e]] == 1 || state[nb[e]] == 3) { for (int d = 0; d < 3; d++) acc[d] += P[3*nb[e]+(size_t)d]; used++; }
                if (!used) continue;
                for (int d = 0; d < 3; d++) {
                    double next = acc[d]/used;
                    if (has[q]) next = (1-ASM_SOLID_SNAP_ALPHA)*next+ASM_SOLID_SNAP_ALPHA*(double)T[3*q+(size_t)d];
                    P[3*k+(size_t)d] = (float)next;
                }
            }
    }
    free(T); free(has);
    return 0;
}

/* The CUT: every grid edge of the hole (between its nodes, and to its covered rim) whose midpoint lies over no papyrus (the CT
 * within +-1 vox under thr) opens one endpoint -- the hole node over less papyrus (its own CT within +-1), a rim edge's
 * hole node -- as cut_s, so no face crosses a dark gap (a membrane across two layers crosses the dark between them; one
 * bent sheet keeps every midpoint on papyrus).  *share the dark edges' share; returns the nodes cut, (size_t)-1 on
 * allocation failure. */
static size_t agj_membrane_cut(ZarrU8 *ct, const float *P, uint8_t *state, size_t W, size_t H, const size_t *nodes, size_t n,
                               double thr, uint8_t cut_s, double *share)
{
    double *pk = malloc((n ? n : 1)*sizeof *pk), *nm = malloc(3*(n ? n : 1)*sizeof *nm); int32_t *loc = NULL;
    uint8_t *mark = calloc(n ? n : 1, 1);
    size_t i0 = SIZE_MAX, i1 = 0, j0 = SIZE_MAX, j1 = 0, edges = 0, dark = 0, cut = 0;
    for (size_t q = 0; q < n; q++) {
        size_t i = nodes[q]%W, j = nodes[q]/W;
        if (i < i0) i0 = i;
        if (i > i1) i1 = i;
        if (j < j0) j0 = j;
        if (j > j1) j1 = j;
    }
    size_t LW = n ? i1-i0+1 : 1, LH = n ? j1-j0+1 : 1;
    loc = malloc(LW*LH*sizeof *loc);
    if (!pk || !nm || !mark || !loc) { free(pk); free(nm); free(mark); free(loc); return (size_t)-1; }
    for (size_t k = 0; k < LW*LH; k++) loc[k] = -1;
    for (size_t q = 0; q < n; q++) {
        size_t k = nodes[q]; pk[q] = -1;
        loc[(k/W-j0)*LW+(k%W-i0)] = (int32_t)q;
        if (state[k] != 3 || alf_normal(P, state, W, H, k, nm+3*q)) continue;
        double p[3] = {P[3*k], P[3*k+1], P[3*k+2]};
        pk[q] = agj_ct_peak_at(ct, p, nm+3*q, 1.0);
    }
    for (size_t q = 0; q < n; q++) {
        size_t k = nodes[q], nb[4]; if (state[k] != 3 || pk[q] < 0) continue;
        int m = apg_nb4(k, W, H, nb);
        for (int e = 0; e < m; e++) {
            size_t b = nb[e]; int rim = state[b] == 1;
            if (!rim && !(state[b] == 3 && b > k)) continue;          /* each hole-hole edge once; hole-rim edges too */
            double mid[3]; for (int d = 0; d < 3; d++) mid[d] = .5*((double)P[3*k+(size_t)d]+(double)P[3*b+(size_t)d]);
            edges++;
            if (agj_ct_peak_at(ct, mid, nm+3*q, 1.0) >= thr) continue;
            dark++;
            size_t open_q = q;
            if (!rim) {
                long lb = b/W >= j0 && b/W <= j1 && b%W >= i0 && b%W <= i1 ? loc[(b/W-j0)*LW+(b%W-i0)] : -1;
                if (lb >= 0 && pk[lb] >= 0 && pk[lb] < pk[q]) open_q = (size_t)lb;
            }
            mark[open_q] = 1;
        }
    }
    for (size_t q = 0; q < n; q++) if (mark[q]) { state[nodes[q]] = cut_s; cut++; }
    if (share) *share = edges ? (double)dark/(double)edges : 0;
    free(pk); free(nm); free(mark); free(loc);
    return cut;
}

/* (v11) the fibre term's data for a proxy: each face's SD2 fibre axis in its rest frame and the term's weight lambda c_f.
 * Four samples per face -- the centroid and the corners -- of the field's presence and axis (apg_fibre); the axis is
 * projected into the face's plane and taken as an angle psi from e1 = p1 - p0 (the rest x axis; e2 = n x e1 the rest y,
 * as agj_slim lays the triangle); the samples are averaged 4-fold, Z = sum w e^{4 i psi} with w = presence x the in-plane
 * share, so the cross's two families agree, and c_f = |Z| / 4: 1 for four coherent samples of full presence, falling
 * continuously with disagreement or absence (no gate).  Faces are read in chunk order for the handles' caches.
 * Nothing without a field or with lambda 0; -1 on allocation failure. */
static int agj_proxy_fibre(AgjProxy *px, const ApgEvidence *ev, double lambda)
{
    size_t nf = px->nf;
    if (!nf || !ev || !ev->fp || !ev->fx || !ev->fy || !(lambda > 0)) return 0;
    double *dir = malloc(2*nf*sizeof *dir), *w = calloc(nf, sizeof *w); AgjFaceKey *order = malloc(nf*sizeof *order);
    if (!dir || !w || !order) { free(dir); free(w); free(order); return -1; }
    for (size_t t = 0; t < nf; t++) {
        const int32_t *f = px->faces+3*t;
        const float *a = px->xyz+3*(size_t)f[0], *b = px->xyz+3*(size_t)f[1], *c = px->xyz+3*(size_t)f[2];
        long kz = (long)floor(((double)a[0]+b[0]+c[0])/384), ky = (long)floor(((double)a[1]+b[1]+c[1])/384), kx = (long)floor(((double)a[2]+b[2]+c[2])/384);
        order[t].key = ((int64_t)(kz & 0xfffff) << 40) | ((int64_t)(ky & 0xfffff) << 20) | (int64_t)(kx & 0xfffff);
        order[t].face = (int32_t)t;
        dir[2*t] = 1; dir[2*t+1] = 0;
    }
    qsort(order, nf, sizeof *order, agj_facekey_cmp);
    for (size_t q = 0; q < nf; q++) {
        size_t t = (size_t)order[q].face; const int32_t *f = px->faces+3*t;
        const float *a = px->xyz+3*(size_t)f[0], *b = px->xyz+3*(size_t)f[1], *c = px->xyz+3*(size_t)f[2];
        double e[3], d[3], n[3], e1[3], e2[3], l2 = 0, nn = 0, zr = 0, zi = 0;
        for (int k = 0; k < 3; k++) { e[k] = (double)b[k]-a[k]; d[k] = (double)c[k]-a[k]; l2 += e[k]*e[k]; }
        for (int k = 0; k < 3; k++) n[k] = e[(k+1)%3]*d[(k+2)%3]-e[(k+2)%3]*d[(k+1)%3];
        for (int k = 0; k < 3; k++) nn += n[k]*n[k];
        if (!(l2 > 1e-12) || !(nn > 1e-12)) continue;
        for (int k = 0; k < 3; k++) { e1[k] = e[k]/sqrt(l2); n[k] /= sqrt(nn); }
        for (int k = 0; k < 3; k++) e2[k] = n[(k+1)%3]*e1[(k+2)%3]-n[(k+2)%3]*e1[(k+1)%3];
        for (int s = 0; s < 4; s++) {
            double p[3], ax[3], an, t1 = 0, t2 = 0, tt = 0;
            for (int k = 0; k < 3; k++) p[k] = s == 0 ? ((double)a[k]+b[k]+c[k])/3 : (double)(s == 1 ? a[k] : s == 2 ? b[k] : c[k]);
            double pres = apg_fibre(ev, p, ax);
            if (!(pres > 0)) continue;
            an = ax[0]*n[0]+ax[1]*n[1]+ax[2]*n[2];
            for (int k = 0; k < 3; k++) { double tk = ax[k]-an*n[k]; t1 += tk*e1[k]; t2 += tk*e2[k]; tt += tk*tk; }
            if (!(tt > 1e-12)) continue;
            double psi = atan2(t2, t1), ws = pres*tt;
            zr += ws*cos(4*psi); zi += ws*sin(4*psi);
        }
        double mag = hypot(zr, zi);
        if (!(mag > 0)) continue;
        double psi_f = atan2(zi, zr)/4;
        dir[2*t] = cos(psi_f); dir[2*t+1] = sin(psi_f); w[t] = lambda*mag/4;
    }
    free(order); free(px->fib_dir); free(px->fib_w); px->fib_dir = dir; px->fib_w = w;
    return 0;
}

/* (v11) the angle (radians) a proxy face's fibre axis makes with the u axis under the layout uv, and the face's rest area;
 * 0 on a degenerate face (not counted) */
static int agj_face_fibre_angle(const AgjProxy *px, const double *uv, size_t t, double *phi, double *area)
{
    const int32_t *f = px->faces+3*t;
    const float *a = px->xyz+3*(size_t)f[0], *b = px->xyz+3*(size_t)f[1], *c = px->xyz+3*(size_t)f[2];
    double e[3], d[3], cr[3], l2 = 0, dot = 0, gx[3], gy[3], j[4];
    for (int q = 0; q < 3; q++) { e[q] = (double)b[q]-a[q]; d[q] = (double)c[q]-a[q]; l2 += e[q]*e[q]; dot += e[q]*d[q]; }
    for (int q = 0; q < 3; q++) cr[q] = e[(q+1)%3]*d[(q+2)%3]-e[(q+2)%3]*d[(q+1)%3];
    double len = sqrt(l2), a2 = sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
    if (!(len > 1e-6) || !(a2 > 1e-6)) return 0;
    AsmMetricFace m = {len, dot/len, a2/len, .5*a2};
    ala_gradients(&m, gx, gy); ala_jacobian(uv, f, gx, gy, j);
    double cs = px->fib_dir[2*t], sn = px->fib_dir[2*t+1], mx = j[0]*cs+j[1]*sn, my = j[2]*cs+j[3]*sn;
    if (!(mx*mx+my*my > 0)) return 0;
    *phi = atan2(my, mx); *area = .5*a2;
    return 1;
}

/* (v11) the fibre term's measure of a layout: the sum of the faces' weights (area x lambda c_f), the weighted share of
 * faces whose axis lies within 10 deg of an axis, and the weighted mean of that angle (degrees) */
static void agj_fibre_measure(const AgjProxy *px, const double *uv, double *wsum, double *within10, double *mean_deg)
{
    double ws = 0, w10 = 0, md = 0;
    for (size_t t = 0; t < px->nf; t++) {
        double phi, area;
        if (!(px->fib_w[t] > 0) || !agj_face_fibre_angle(px, uv, t, &phi, &area)) continue;
        double arm = ALA_HALF_PI*floor(phi/ALA_HALF_PI+0.5), dd = fabs(phi-arm)*57.29577951308232, w = area*px->fib_w[t];
        ws += w; md += w*dd; if (dd <= 10) w10 += w;
    }
    *wsum = ws; *within10 = ws > 0 ? w10/ws : 0; *mean_deg = ws > 0 ? md/ws : 0;
}

/* (v11) the fibre term's rigid optimum from the layout uv: the turn -arg(sum A lambda c_f e^{4 i phi}) / 4, within
 * +-45 deg (radians; 0 without a weighted face) */
static double agj_fibre_turn(const AgjProxy *px, const double *uv)
{
    double zr = 0, zi = 0;
    for (size_t t = 0; t < px->nf; t++) {
        double phi, area;
        if (!(px->fib_w[t] > 0) || !agj_face_fibre_angle(px, uv, t, &phi, &area)) continue;
        zr += area*px->fib_w[t]*cos(4*phi); zi += area*px->fib_w[t]*sin(4*phi);
    }
    return hypot(zr, zi) > 0 ? -atan2(zi, zr)/4 : 0;
}

/* (v11) the SOLID threads' evidence: the CT handle (alf_ct_clone) and, with the fibre term on, the fibre field's three on
 * small caches of the thread's own (the zarr reader's cache is not shared between threads) */
/* (gw4, 2026-11-29) A list schedule in index order hands the largest groups out wherever they fall, often last, and the
 * round waits for them (col27's mid window at 64 threads: the SOLID groups' own seconds schedule to 197 s in index order,
 * 159 s largest first, against a 159 s bound).  The SOLID pass and the generated births take their groups largest first:
 * by the faces of the group's charts (known before the solve), the group index breaking ties, so the order is one total
 * order on every platform.  Each group's work moves only its own charts and reads the round's hash and the shared
 * evidence; the births merge in group order after all of them.  The order changes no answer.
 * *order (malloc'd; the caller frees it) lists the *n_order groups p < ng with count[p] and (no gactive or gactive[p]).
 * 0 ok, -1 out of memory. */
typedef struct { size_t faces, p; } AgjGroupCost;
static int agj_group_cost_order(const void *x, const void *y)
{
    const AgjGroupCost *a = (const AgjGroupCost *)x, *b = (const AgjGroupCost *)y;
    if (a->faces != b->faces) return a->faces > b->faces ? -1 : 1;
    return a->p < b->p ? -1 : (a->p > b->p);
}
static int agj_groups_largest_first(const AsmRun *run, const size_t *members, const size_t *first, const size_t *count,
                                    const uint8_t *gactive, size_t ng, size_t **order, size_t *n_order)
{
    *order = NULL; *n_order = 0;
    AgjGroupCost *c = (AgjGroupCost *)malloc((ng ? ng : 1)*sizeof *c);
    if (!c) return -1;
    size_t n = 0;
    for (size_t p = 0; p < ng; p++) {
        if (!count[p] || (gactive && !gactive[p])) continue;
        size_t f = 0;
        for (size_t m = 0; m < count[p]; m++) f += run->charts[members[first[p]+m]].nf;
        c[n].faces = f; c[n].p = p; n++;
    }
    qsort(c, n, sizeof *c, agj_group_cost_order);
    size_t *o = (size_t *)malloc((n ? n : 1)*sizeof *o);
    if (!o) { free(c); return -1; }
    for (size_t k = 0; k < n; k++) o[k] = c[k].p;
    free(c);
    *order = o; *n_order = n;
    return 0;
}

static int agj_solid_clone(const ApgEvidence *src, ApgEvidence *dst)
{
    if (alf_ct_clone(src, dst)) return -1;
    if (!src || !src->fp || !src->fx || !src->fy || !(agj_solid_fibre_lambda > 0)) return 0;
    ZarrU8 *const from[3] = {src->fp, src->fx, src->fy}; ZarrU8 **to[3] = {&dst->fp, &dst->fx, &dst->fy};
    for (int k = 0; k < 3; k++) {
        ZarrU8 *z = calloc(1, sizeof *z);
        if (!z || ZarrU8_clone(z, from[k])) { free(z); apg_evidence_free(dst); return -1; }
        z->slot_limit = ASM_SOLID_FIBRE_CACHE_SLOTS; *to[k] = z;
    }
    return 0;
}

/* ---- (v11) the cone cuts ------------------------------------------------------------------------------------------------
 * The user, 2026-10-23: "We actually prefer, given a cone singularity, to cut it out to the border so that things can
 * flatten correctly."  A CONE is an interior node of the solid whose angle deficit (2 pi less the sum of its six faces'
 * angles at it, in 3-D), summed with a tent kernel over ASM_SOLID_CONE_RADIUS_VOX, is at least ASM_SOLID_CONE_RAD and the
 * largest of its window; a saddle (the deficit negative) is left alone, its lips would overlap.  Every cone is joined to
 * the nearest rim or hole lip by the shortest grid path in 3-D that never enters SOURCE material (one multi-source Dijkstra
 * for all of a solid's cones), and the solid is cut along it: each seam node's quadrant cells are grouped across the
 * uncut links around it and every group past the first gets a copy of the vertex, so the SLIM opens the slit.  A chart
 * vertex then takes the displacement of its cell's side (agj_cell_vertex in agj_solid_disp); a fill or growth face whose
 * vertices lie in cells on both sides of one seam is dropped (the slit shows as a hairline); a source face never (the
 * seam never enters source material).  A hole whose membrane has almost no 3-D area for its layout area is such a slit
 * from an earlier round: left open. */

static int32_t agj_cut_find(const int32_t *arr, size_t n, int32_t key)   /* index in a sorted array, -1 if absent */
{
    size_t lo = 0, hi = n;
    while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (arr[mid] < key) lo = mid+1; else hi = mid; }
    return lo < n && arr[lo] == key ? (int32_t)lo : -1;
}

/* the proxy vertex of node k for a cell in its quadrant q (0 NE, 1 NW, 2 SE, 3 SW): its seam copy there, else its own */
static int32_t agj_cell_vertex(const AgjProxy *px, size_t k, int q)
{
    if (px->cut && px->cut->n_seam) {
        int32_t at = agj_cut_find(px->cut->node, px->cut->n_seam, (int32_t)k);
        if (at >= 0 && px->cut->copy[4*(size_t)at+(size_t)q] >= 0) return px->cut->copy[4*(size_t)at+(size_t)q];
    }
    return px->vid[k];
}

/* the angle deficit at node k: 2 pi less the angles at k of the faces of its four cells (NE both faces, NW the first, SE
 * the second, SW both: a cell's faces are (c0, c1, c2), (c0, c2, c3) from its first corner); 0 unless all four cells are
 * full and k is not source material */
static double agj_node_deficit(const AgjProxy *px, const int32_t *cell_face, const uint8_t *srcf, size_t k)
{
    size_t W = px->W, H = px->H, i = k%W, j = k/W;
    if (i == 0 || j == 0 || i+1 >= W || j+1 >= H || srcf[k] || px->vid[k] < 0) return 0;
    size_t cells[4] = {k, k-1, k-W, k-W-1}; int32_t vk = px->vid[k]; double sum = 0;
    for (int q = 0; q < 4; q++) if (cell_face[cells[q]] < 0) return 0;
    for (int q = 0; q < 4; q++) for (int t = 0; t < 2; t++) {
        if ((q == 1 && t == 1) || (q == 2 && t == 0)) continue;
        const int32_t *f = px->faces+3*(size_t)(cell_face[cells[q]]+t); const float *a = NULL, *b = NULL, *c = NULL;
        for (int e = 0; e < 3; e++) { const float *pv = px->xyz+3*(size_t)f[e]; if (f[e] == vk) a = pv; else if (!b) b = pv; else c = pv; }
        if (!a || !b || !c) continue;
        double u[3], v[3], du = 0, dv = 0, dd = 0;
        for (int d = 0; d < 3; d++) { u[d] = (double)b[d]-a[d]; v[d] = (double)c[d]-a[d]; du += u[d]*u[d]; dv += v[d]*v[d]; dd += u[d]*v[d]; }
        if (!(du > 1e-12) || !(dv > 1e-12)) continue;
        double cs = dd/sqrt(du*dv); sum += acos(cs > 1 ? 1 : cs < -1 ? -1 : cs);
    }
    return 2*AGJ_PI-sum;
}

/* the cones of a solid: the kernel-summed deficit at every interior node, the maxima at or over the threshold, the
 * largest first (at most *n_cones; *n_cones the count on return).  -1 on allocation failure. */
static int agj_cones(const AgjProxy *px, const int32_t *cell_face, const uint8_t *srcf, double h, size_t *cones, size_t *n_cones,
                     double first[2], float **def_out)
{
    first[0] = first[1] = 0; *def_out = NULL;
    size_t W = px->W, H = px->H, N = W*H, cap = *n_cones, n = 0, any = 0; int rc = -1;
    long r = (long)ceil(ASM_SOLID_CONE_RADIUS_VOX/h); if (r < 1) r = 1;
    float *def = calloc(N ? N : 1, sizeof *def), *score = NULL; AgjFaceKey *keys = NULL;
    *n_cones = 0;
    if (!def) return -1;
    for (size_t k = 0; k < N; k++) {
        double d = agj_node_deficit(px, cell_face, srcf, k);
        if (fabs(d) >= 5e-3) { def[k] = (float)d; any++; }
    }
    if (!any) { free(def); return 0; }
    *def_out = def;                                                  /* the caller's, for the branch cuts */
    score = calloc(N, sizeof *score); keys = malloc((cap ? cap : 1)*sizeof *keys);
    if (!score || !keys) goto done;
    for (size_t k = 0; k < N; k++) {                                /* the tent kernel, from every node with a deficit */
        if (def[k] == 0) continue;
        long i = (long)(k%W), j = (long)(k/W);
        for (long dj = -r; dj <= r; dj++) for (long di = -r; di <= r; di++) {
            long a = i+di, b = j+dj; if (a < 0 || b < 0 || a >= (long)W || b >= (long)H) continue;
            long cheb = labs(di) > labs(dj) ? labs(di) : labs(dj);
            score[(size_t)b*W+(size_t)a] += def[k]*(float)(1.0-(double)cheb/(double)(r+1));
        }
    }
    for (size_t k = 0; k < N && n < cap; k++) {                      /* the window maxima over the threshold: positive cones */
        if (def[k] == 0 || !(score[k] >= (float)ASM_SOLID_CONE_RAD)) continue;
        long i = (long)(k%W), j = (long)(k/W); int best = 1;
        for (long dj = -r; dj <= r && best; dj++) for (long di = -r; di <= r && best; di++) {
            if (!di && !dj) continue;
            long a = i+di, b = j+dj; if (a < 0 || b < 0 || a >= (long)W || b >= (long)H) continue;
            size_t w = (size_t)b*W+(size_t)a;
            if (score[w] > score[k] || (score[w] == score[k] && (def[w] > def[k] || (def[w] == def[k] && w < k)))) best = 0;
        }
        if (best) { keys[n].key = -(int64_t)llround((double)score[k]*1e6); keys[n].face = (int32_t)k; n++; }
    }
    qsort(keys, n, sizeof *keys, agj_facekey_cmp);
    for (size_t q = 0; q < n; q++) cones[q] = (size_t)keys[q].face;
    if (n) { first[0] = def[cones[0]]; first[1] = score[cones[0]]; }
    *n_cones = n; rc = 0;
done:
    free(score); free(keys);
    if (rc) { free(def); *def_out = NULL; }
    return rc;
}

/* a node on a cut: one of its four links cut */
static int agj_on_cut(const uint8_t *cutmask, size_t W, size_t k)
{
    size_t i = k%W, j = k/W;
    return (cutmask[k]&3) != 0 || (i > 0 && (cutmask[k-1]&1)) || (j > 0 && (cutmask[k-W]&2));
}

/* the cells left and right of the step a -> b, as (i, j) of their first corner */
static void agj_step_cells(size_t a, size_t b, size_t W, long lc[2], long rcl[2])
{
    long i = (long)(a%W), j = (long)(a/W);
    if (b == a+1)      { lc[0] = i;   lc[1] = j;   rcl[0] = i;   rcl[1] = j-1; }
    else if (b+1 == a) { lc[0] = i-1; lc[1] = j-1; rcl[0] = i-1; rcl[1] = j;   }
    else if (b == a+W) { lc[0] = i-1; lc[1] = j;   rcl[0] = i;   rcl[1] = j;   }
    else               { lc[0] = i;   lc[1] = j-1; rcl[0] = i-1; rcl[1] = j-1; }
}

typedef struct AgjHeapItem { float key; uint32_t node; } AgjHeapItem;
typedef struct AgjHeap { AgjHeapItem *a; size_t n, cap; } AgjHeap;

static int agj_heap_push(AgjHeap *hp, float key, uint32_t node)
{
    if (hp->n == hp->cap) {
        size_t cap = hp->cap ? 2*hp->cap : 4096; AgjHeapItem *na = realloc(hp->a, cap*sizeof *na);
        if (!na) return -1; hp->a = na; hp->cap = cap;
    }
    size_t i = hp->n++;
    while (i > 0) { size_t p = (i-1)/2; if (!(key < hp->a[p].key)) break; hp->a[i] = hp->a[p]; i = p; }
    hp->a[i].key = key; hp->a[i].node = node;
    return 0;
}

static void agj_heap_pop(AgjHeap *hp, float *key, uint32_t *node)
{
    *key = hp->a[0].key; *node = hp->a[0].node;
    AgjHeapItem last = hp->a[--hp->n]; size_t i = 0;
    while (2*i+1 < hp->n) {
        size_t c = 2*i+1; if (c+1 < hp->n && hp->a[c+1].key < hp->a[c].key) c++;
        if (!(hp->a[c].key < last.key)) break;
        hp->a[i] = hp->a[c]; i = c;
    }
    if (hp->n) hp->a[i] = last;
}

static int agj_cut_cell_cmp(const void *x, const void *y)
{ const AgjFaceKey *a = x, *b = y; return a->key != b->key ? (a->key > b->key)-(a->key < b->key) : (a->face > b->face)-(a->face < b->face); }

/* the paths: one Dijkstra from every rim and lip node (a non-source node of the mesh with an uncovered 4-neighbour or the
 * grid's edge beside it), 3-D link lengths, never through source material or off the mesh, stopped once every cone is
 * settled; then each cone's path to its source, the largest first: its links marked (cutmask bit 0 the node's +i link,
 * bit 1 its +j link) and the cells beside each link labelled with the seam and the side.  Cones no path reaches are left.
 * -1 on allocation failure. */
static int agj_cut_paths(const AgjProxy *px, const float *P, const uint8_t *srcf, const float *def, double h, const size_t *cones,
                         size_t n_cones, uint8_t *cutmask, AgjCut *cut)
{
    size_t W = px->W, H = px->H, N = W*H, left = 0, n_cells = 0, cap_cells = 0; int rc = -1;
    float *dist = malloc((N ? N : 1)*sizeof *dist); int32_t *parent = malloc((N ? N : 1)*sizeof *parent);
    uint8_t *done = calloc(N ? N : 1, 1), *is_cone = calloc(N ? N : 1, 1); AgjHeap hp = {NULL, 0, 0}; AgjFaceKey *cells = NULL;
    size_t *touched = NULL, n_touched = 0; AgjFaceKey *branch = NULL;
    if (!dist || !parent || !done || !is_cone) goto out;
    for (size_t k = 0; k < N; k++) { dist[k] = INFINITY; parent[k] = -1; }
    for (size_t k = 0; k < N; k++) {
        if (px->vid[k] < 0 || srcf[k]) continue;
        size_t nb[4]; int m = apg_nb4(k, W, H, nb), open = m < 4;
        for (int e = 0; e < m && !open; e++) if (px->vid[nb[e]] < 0) open = 1;
        if (open) { dist[k] = 0; if (agj_heap_push(&hp, 0, (uint32_t)k)) goto out; }
    }
    for (size_t q = 0; q < n_cones; q++) if (!is_cone[cones[q]]) { is_cone[cones[q]] = 1; left++; }
    while (hp.n && left) {
        float d; uint32_t k; agj_heap_pop(&hp, &d, &k);
        if (done[k]) continue;
        done[k] = 1; if (is_cone[k]) left--;
        size_t nb[4]; int m = apg_nb4(k, W, H, nb);
        for (int e = 0; e < m; e++) {
            size_t b = nb[e]; if (done[b] || px->vid[b] < 0 || srcf[b]) continue;
            float nd = d+(float)sqrt(agj_node_d2(P, k, b));
            if (nd < dist[b]) { dist[b] = nd; parent[b] = (int32_t)k; if (agj_heap_push(&hp, nd, (uint32_t)b)) goto out; }
        }
    }
    for (size_t q = 0; q < n_cones; q++) {
        size_t k = cones[q]; if (!done[k] || !isfinite(dist[k])) continue;
        int32_t seam = (int32_t)cut->cuts; size_t links = 0;
        for (size_t a = k; parent[a] >= 0; a = (size_t)parent[a]) {
            size_t b = (size_t)parent[a], lo = a < b ? a : b;   /* the step a -> b, toward the border */
            cutmask[lo] |= (b == a+1 || a == b+1) ? 1 : 2; links++;
            long lc[2], rcl[2]; agj_step_cells(a, b, W, lc, rcl);
            for (int s = 0; s < 2; s++) {
                long ci = s ? rcl[0] : lc[0], cj = s ? rcl[1] : lc[1];
                if (ci < 0 || cj < 0 || ci+1 >= (long)W || cj+1 >= (long)H) continue;
                if (n_cells == cap_cells) {
                    size_t nc = cap_cells ? 2*cap_cells : 1024; AgjFaceKey *na = realloc(cells, nc*sizeof *na);
                    if (!na) goto out; cells = na; cap_cells = nc;
                }
                cells[n_cells].key = (int64_t)((size_t)cj*W+(size_t)ci); cells[n_cells].face = seam*2+(s ? 1 : 0); n_cells++;
            }
        }
        if (links) { cut->cuts++; cut->links += links; }
    }
    /* the BRANCHES: the discretization spreads a cone's curvature over the nodes around it (a cone between four grid
     * nodes gives each a share), and a node with deficit left beside the cut is still a cone of its own.  Every node
     * within a cone's window holding at least ASM_SOLID_CONE_NODE_RAD, not yet on a cut, is joined to the nearest cut or
     * lip by its own short path (a bounded search from it), the largest deficit first -- the cut becomes a small tree
     * about the cone, as Seamster's. */
    if (cut->cuts && def) {
        long r = (long)ceil(ASM_SOLID_CONE_RADIUS_VOX/h); if (r < 1) r = 1;
        size_t nb_cap = n_cones*(size_t)((2*r+1)*(2*r+1)), nb = 0;
        branch = malloc((nb_cap ? nb_cap : 1)*sizeof *branch); touched = malloc((N ? N : 1)*sizeof *touched);
        if (!branch || !touched) goto out;
        for (size_t q = 0; q < n_cones; q++) {
            size_t k = cones[q]; if (!done[k] || !isfinite(dist[k])) continue;   /* a cone that was cut */
            long i = (long)(k%W), j = (long)(k/W);
            for (long dj = -r; dj <= r; dj++) for (long di = -r; di <= r; di++) {
                long a = i+di, b = j+dj; if (a < 0 || b < 0 || a >= (long)W || b >= (long)H) continue;
                size_t w = (size_t)b*W+(size_t)a;
                if (px->vid[w] < 0 || srcf[w] || !(def[w] >= (float)ASM_SOLID_CONE_NODE_RAD) || agj_on_cut(cutmask, W, w)) continue;
                branch[nb].key = -(int64_t)llround((double)def[w]*1e6); branch[nb].face = (int32_t)w; nb++;
            }
        }
        qsort(branch, nb, sizeof *branch, agj_facekey_cmp);
        for (size_t q = 0; q < nb; q++) {
            size_t w = (size_t)branch[q].face;
            if (q && branch[q].face == branch[q-1].face) continue;
            if (agj_on_cut(cutmask, W, w)) continue;                 /* an earlier branch reached it */
            /* the bounded search from w: the first node settled that is a lip or on a cut ends it */
            n_touched = 0; hp.n = 0;
            dist[w] = 0; parent[w] = -1; done[w] = 0; touched[n_touched++] = w;
            if (agj_heap_push(&hp, 0, (uint32_t)w)) goto out;
            size_t end = SIZE_MAX; long wi = (long)(w%W), wj = (long)(w/W);
            while (hp.n) {
                float d; uint32_t k; agj_heap_pop(&hp, &d, &k);
                if (done[k] == 2) continue;
                done[k] = 2;
                if (k != w) {
                    size_t nb4[4]; int m = apg_nb4(k, W, H, nb4), lip = m < 4;
                    for (int e = 0; e < m && !lip; e++) if (px->vid[nb4[e]] < 0) lip = 1;
                    if (lip || agj_on_cut(cutmask, W, k)) { end = k; break; }
                }
                size_t nb4[4]; int m = apg_nb4(k, W, H, nb4);
                for (int e = 0; e < m; e++) {
                    size_t b = nb4[e]; long bi = (long)(b%W), bj = (long)(b/W);
                    if (done[b] == 2 || px->vid[b] < 0 || srcf[b] || labs(bi-wi) > 2*r || labs(bj-wj) > 2*r) continue;
                    float nd = d+(float)sqrt(agj_node_d2(P, k, b));
                    int fresh = 1;
                    for (size_t t = 0; t < n_touched && fresh; t++) if (touched[t] == b) fresh = 0;
                    if (fresh) { dist[b] = INFINITY; parent[b] = -1; done[b] = 0; touched[n_touched++] = b; }
                    if (nd < dist[b]) { dist[b] = nd; parent[b] = (int32_t)k; if (agj_heap_push(&hp, nd, (uint32_t)b)) goto out; }
                }
            }
            if (end == SIZE_MAX) continue;
            int32_t seam = (int32_t)(cut->cuts+cut->branches); size_t links = 0;
            for (size_t a = end; parent[a] >= 0; a = (size_t)parent[a]) {     /* from the end back to w: the step a -> b */
                size_t b = (size_t)parent[a], lo = a < b ? a : b;
                cutmask[lo] |= (b == a+1 || a == b+1) ? 1 : 2; links++;
                long lc[2], rcl[2]; agj_step_cells(b, a, W, lc, rcl);        /* the side labels run w -> end */
                for (int s = 0; s < 2; s++) {
                    long ci = s ? rcl[0] : lc[0], cj = s ? rcl[1] : lc[1];
                    if (ci < 0 || cj < 0 || ci+1 >= (long)W || cj+1 >= (long)H) continue;
                    if (n_cells == cap_cells) {
                        size_t nc = cap_cells ? 2*cap_cells : 1024; AgjFaceKey *na = realloc(cells, nc*sizeof *na);
                        if (!na) goto out; cells = na; cap_cells = nc;
                    }
                    cells[n_cells].key = (int64_t)((size_t)cj*W+(size_t)ci); cells[n_cells].face = seam*2+(s ? 1 : 0); n_cells++;
                }
            }
            if (links) { cut->branches++; cut->links += links; }
        }
    }
    if (n_cells) {                                                  /* the cells sorted, a cell's first label kept */
        qsort(cells, n_cells, sizeof *cells, agj_cut_cell_cmp);
        cut->cell = malloc(n_cells*sizeof *cut->cell); cut->cell_seam = malloc(n_cells*sizeof *cut->cell_seam);
        cut->cell_side = malloc(n_cells*sizeof *cut->cell_side);
        if (!cut->cell || !cut->cell_seam || !cut->cell_side) goto out;
        size_t m = 0;
        for (size_t q = 0; q < n_cells; q++) {
            if (q && cells[q].key == cells[q-1].key) continue;
            cut->cell[m] = (int32_t)cells[q].key; cut->cell_seam[m] = cells[q].face/2; cut->cell_side[m] = (int8_t)(cells[q].face%2 ? -1 : 1); m++;
        }
        cut->n_cell = m;
    }
    rc = 0;
out:
    free(dist); free(parent); free(done); free(is_cone); free(hp.a); free(cells); free(touched); free(branch);
    return rc;
}

/* the cut: every seam node's quadrant cells grouped across its uncut links (NE | NW across +j, NE | SE across +i, SE | SW
 * across -j, SW | NW across -i); the group holding the first quadrant keeps the vertex, every other group with a cell gets
 * a copy (xyz, layout, free) and its cells' faces are rewritten to it; the seam table for agj_cell_vertex.  -1 on
 * allocation failure. */
static int agj_cut_surgery(AgjProxy *px, const int32_t *cell_face, const uint8_t *cutmask, AgjCut *cut)
{
    size_t W = px->W, H = px->H, N = W*H, n_seam = 0, nv = px->nv;
    for (size_t k = 0; k < N; k++) {
        size_t i = k%W, j = k/W;
        if (px->vid[k] >= 0 && ((cutmask[k]&3) || (i > 0 && (cutmask[k-1]&1)) || (j > 0 && (cutmask[k-W]&2)))) n_seam++;
    }
    if (!n_seam) return 0;
    size_t cap = nv+3*n_seam;
    int32_t *node = malloc(n_seam*sizeof *node), *copy = malloc(4*n_seam*sizeof *copy);
    float *xyz = realloc(px->xyz, 3*cap*sizeof *xyz); if (xyz) px->xyz = xyz;
    double *uv0 = realloc(px->uv0, 2*cap*sizeof *uv0); if (uv0) px->uv0 = uv0;
    double *uvn = realloc(px->uvn, 2*cap*sizeof *uvn); if (uvn) px->uvn = uvn;
    uint8_t *fixed = realloc(px->fixed, cap); if (fixed) px->fixed = fixed;
    if (!node || !copy || !xyz || !uv0 || !uvn || !fixed) { free(node); free(copy); return -1; }
    size_t s = 0;
    for (size_t k = 0; k < N; k++) {
        size_t i = k%W, j = k/W;
        int cpi = (cutmask[k]&1) != 0, cpj = (cutmask[k]&2) != 0, cmi = i > 0 && (cutmask[k-1]&1), cmj = j > 0 && (cutmask[k-W]&2);
        if (!(cpi || cpj || cmi || cmj) || px->vid[k] < 0) continue;
        long qc[4] = {(long)k, i > 0 ? (long)(k-1) : -1, j > 0 ? (long)(k-W) : -1, (i > 0 && j > 0) ? (long)(k-W-1) : -1};
        int has[4], comp[4] = {0, 1, 2, 3}, root[4], first = -1;
        for (int q = 0; q < 4; q++) has[q] = qc[q] >= 0 && cell_face[qc[q]] >= 0;
        /* across an uncut link, and only between quadrants that have a cell: an absent quadrant (the outside at a rim
         * or lip node) joins nothing, else the two sides of a cut ending there would meet round the outside and the
         * slit would stay sewn at its mouth */
#define AGJ_UNION(a, b) do { if (has[a] && has[b]) { int ra = (a), rb = (b); while (comp[ra] != ra) ra = comp[ra]; \
                             while (comp[rb] != rb) rb = comp[rb]; if (ra != rb) { if (ra < rb) comp[rb] = ra; else comp[ra] = rb; } } } while (0)
        if (!cpj) AGJ_UNION(0, 1);
        if (!cpi) AGJ_UNION(0, 2);
        if (!cmj) AGJ_UNION(2, 3);
        if (!cmi) AGJ_UNION(3, 1);
#undef AGJ_UNION
        for (int q = 0; q < 4; q++) { int r = comp[q]; while (comp[r] != r) r = comp[r]; root[q] = r; }
        for (int q = 0; q < 4; q++) if (has[q]) { first = q; break; }
        if (first < 0) continue;
        int32_t own = px->vid[k], gv[4] = {-1, -1, -1, -1}, vq[4] = {-1, -1, -1, -1};
        gv[root[first]] = own;
        for (int q = 0; q < 4; q++) {
            if (!has[q]) continue;
            if (gv[root[q]] < 0) {
                size_t v = nv++;
                for (int d = 0; d < 3; d++) px->xyz[3*v+(size_t)d] = px->xyz[3*(size_t)own+(size_t)d];
                px->uv0[2*v] = px->uv0[2*(size_t)own]; px->uv0[2*v+1] = px->uv0[2*(size_t)own+1];
                px->uvn[2*v] = px->uvn[2*(size_t)own]; px->uvn[2*v+1] = px->uvn[2*(size_t)own+1];
                px->fixed[v] = 0; gv[root[q]] = (int32_t)v; cut->copies++;
            }
            vq[q] = gv[root[q]];
            if (vq[q] != own) for (int t = 0; t < 2; t++) {
                if ((q == 1 && t == 1) || (q == 2 && t == 0)) continue;
                int32_t *f = px->faces+3*(size_t)(cell_face[qc[q]]+t);
                for (int e = 0; e < 3; e++) if (f[e] == own) { f[e] = vq[q]; cut->rewrites++; }
            }
        }
        node[s] = (int32_t)k; for (int q = 0; q < 4; q++) copy[4*s+(size_t)q] = vq[q]; s++;
    }
    px->nv = nv; cut->node = node; cut->copy = copy; cut->n_seam = s;
    return 0;
}

/* (v11) The least-squares conformal map of a cut proxy, the SLIM's start.  The local-global SLIM from the layout as it
 * is barely opens a slit (its energy is flat along a lip's slide, and the squeezed start is a local minimum of the
 * compromise); the conformal map is one global linear solve that opens every slit at once.  Pinned at two far-apart
 * nodes, scaled to the proxy's 3-D area and set over the old layout by the best rigid motion.  Left alone when the map
 * folds (a non-developable part): the SLIM then starts from the old layout, as v10.  -1 on allocation failure. */
static int agj_lscm_debug = 0;   /* the selftest's trace */

static int agj_lscm_start(Arena_T arena, AgjProxy *px, int *used_lscm)
{
    *used_lscm = 0;
    Arena_Mark mark = Arena_save(arena); int rc = -1; SparseFactor_T factor = NULL;
    size_t nv = px->nv, nf = px->nf, nu = 2*nv, ft = 0;
    if (!nv || !nf) { Arena_restore(arena, mark); return 0; }
    int32_t *faces = ARENA_ALLOC(arena, 3*nf*sizeof *faces); AsmMetricFace *metric = ARENA_ALLOC(arena, nf*sizeof *metric);
    double *x = ARENA_ALLOC(arena, nu*sizeof *x), *pin_w = ARENA_CALLOC(arena, nv, sizeof *pin_w), *pin_uv = ARENA_ALLOC(arena, nu*sizeof *pin_uv);
    uint8_t *used = ARENA_CALLOC(arena, nv, 1);
    double area3 = 0;
    for (size_t t = 0; t < nf; t++) {                                /* the rest triangles, as agj_slim lays them */
        const int32_t *f = px->faces+3*t;
        const float *a = px->xyz+3*(size_t)f[0], *b = px->xyz+3*(size_t)f[1], *c = px->xyz+3*(size_t)f[2];
        double e[3], d[3], cr[3], l2 = 0, dot = 0;
        for (int q = 0; q < 3; q++) { e[q] = (double)b[q]-a[q]; d[q] = (double)c[q]-a[q]; l2 += e[q]*e[q]; dot += e[q]*d[q]; }
        for (int q = 0; q < 3; q++) cr[q] = e[(q+1)%3]*d[(q+2)%3]-e[(q+2)%3]*d[(q+1)%3];
        double len = sqrt(l2), a2 = sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
        if (!(len > 1e-6) || !(a2 > 1e-6)) continue;
        metric[ft] = (AsmMetricFace){len, dot/len, a2/len, .5*a2}; area3 += .5*a2;
        for (int q = 0; q < 3; q++) { faces[3*ft+(size_t)q] = f[q]; used[f[q]] = 1; }
        ft++;
    }
    if (ft < ASM_GJ_PROXY_MIN_FACES) { Arena_restore(arena, mark); return 0; }
    /* the pins: the used nodes farthest apart along u, then along v, held at their old layout */
    size_t p0 = SIZE_MAX, p1 = SIZE_MAX;
    for (size_t v = 0; v < nv; v++) {
        if (!used[v]) continue;
        if (p0 == SIZE_MAX || px->uv0[2*v] < px->uv0[2*p0]) p0 = v;
        if (p1 == SIZE_MAX || px->uv0[2*v] > px->uv0[2*p1]) p1 = v;
    }
    if (p0 == SIZE_MAX || p1 == p0) { Arena_restore(arena, mark); return 0; }
    for (size_t v = 0; v < nv; v++) { pin_uv[2*v] = px->uv0[2*v]; pin_uv[2*v+1] = px->uv0[2*v+1]; }
    pin_w[p0] = pin_w[p1] = 1e4;
    AlaSystem s; memset(&s, 0, sizeof s); s.nv = nv; s.nf = ft; s.faces = faces; s.metric = metric; s.pin_w = pin_w; s.pin_uv = pin_uv;
    if (ala_system_new(arena, &s)) goto done;
    memset(s.values, 0, (size_t)s.colptr[nu]*sizeof *s.values); memset(s.b, 0, nu*sizeof *s.b);
    for (size_t t = 0; t < ft; t++) {                                /* sum A |du/dx - dv/dy|^2 + |du/dy + dv/dx|^2 */
        const int32_t *f = faces+3*t; double gx[3], gy[3]; ala_gradients(metric+t, gx, gy);
        double A = metric[t].area; const int kk[6][2] = {{0,0},{1,1},{2,2},{0,1},{0,2},{1,2}};
        for (int q = 0; q < 6; q++) {
            int k = kk[q][0], l = kk[q][1]; int32_t i = f[k], j = f[l];
            double S = A*(gx[k]*gx[l]+gy[k]*gy[l]), C = A*(gy[k]*gx[l]-gx[k]*gy[l]);   /* H[(k,u),(l,v)] */
            double m[2][2];
            if (i == j) { m[0][0] = S; m[0][1] = 0; m[1][0] = 0; m[1][1] = S; }
            else if (i > j) { m[0][0] = S; m[0][1] = C; m[1][0] = -C; m[1][1] = S; }     /* the stored block: rows i, columns j */
            else { m[0][0] = S; m[0][1] = -C; m[1][0] = C; m[1][1] = S; }                /* rows j, columns i */
            ala_add(&s, s.face_pair[6*t+(size_t)q], i, j, m);
        }
    }
    for (size_t v = 0; v < nv; v++) if (pin_w[v] > 0) for (size_t d = 0; d < 2; d++) {
        s.values[s.colptr[2*v+d]] += pin_w[v]; s.b[2*v+d] += pin_w[v]*pin_uv[2*v+d];
    }
    for (size_t j = 0; j < nu; j++) s.values[s.colptr[j]] += 1e-9;   /* the unused nodes */
    if (Sparse_factor_spd_ccs((int)nu, s.colptr, s.rowind, s.values, &factor)) {   /* not a failure: no start */
        if (agj_lscm_debug) fprintf(stderr, "    [lscm] %zu faces, %zu nodes: the factorization failed\n", ft, nv);
        rc = 0; goto done;
    }
    if (Sparse_factor_solve(factor, s.b, s.x)) { rc = 0; goto done; }
    memcpy(x, s.x, nu*sizeof *x);
    if (agj_lscm_debug) {
        double e0 = ala_energy(&s, px->uv0); s.pin_w = NULL; double e1 = ala_energy(&s, x); s.pin_w = pin_w;
        fprintf(stderr, "    [lscm] %zu faces, %zu nodes, pins %zu %zu: energy at the old layout %.5g, at the raw map %.5g; pin 0 at (%.1f %.1f) -> "
                        "(%.2f %.2f)\n", ft, nv, p0, p1, e0, e1, px->uv0[2*p0], px->uv0[2*p0+1], x[2*p0], x[2*p0+1]);
    }
    {   /* the scale to the 3-D area, about the centroid; folded: no start */
        double area2 = 0, cu = 0, cv = 0; size_t n_used = 0;
        for (size_t t = 0; t < ft; t++) {
            const int32_t *f = faces+3*t; const double *a = x+2*(size_t)f[0], *b = x+2*(size_t)f[1], *c = x+2*(size_t)f[2];
            area2 += .5*fabs((b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1]));
        }
        if (!(area2 > 0)) { rc = 0; goto done; }
        double sc = sqrt(area3/area2);
        for (size_t v = 0; v < nv; v++) if (used[v]) { cu += x[2*v]; cv += x[2*v+1]; n_used++; }
        cu /= (double)n_used; cv /= (double)n_used;
        for (size_t v = 0; v < nv; v++) { x[2*v] = cu+sc*(x[2*v]-cu); x[2*v+1] = cv+sc*(x[2*v+1]-cv); }
        s.pin_w = NULL;
        double e2 = ala_energy(&s, x);
        if (agj_lscm_debug) fprintf(stderr, "    [lscm] scale %.4f (3-D area %.0f, map area %.0f): energy at the scaled map %.5g (4 x area %.5g)\n",
                                    sc, area3, area2, e2, 4*area3);
        if (!isfinite(e2)) { rc = 0; goto done; }
    }
    {   /* over the old layout by the best rigid motion of the used nodes */
        double *a2 = malloc(4*nv*sizeof *a2); if (!a2) goto done;
        double *b2 = a2+2*nv; size_t n_used = 0;
        for (size_t v = 0; v < nv; v++) if (used[v]) { a2[2*n_used] = x[2*v]; a2[2*n_used+1] = x[2*v+1]; b2[2*n_used] = px->uv0[2*v]; b2[2*n_used+1] = px->uv0[2*v+1]; n_used++; }
        AgjMotion m = agj_procrustes(a2, b2, n_used);
        free(a2);
        for (size_t v = 0; v < nv; v++) { double q[2]; agj_apply(&m, x+2*v, q); px->uvn[2*v] = used[v] ? q[0] : px->uv0[2*v]; px->uvn[2*v+1] = used[v] ? q[1] : px->uv0[2*v+1]; }
    }
    *used_lscm = 1; rc = 0;
done:
    Sparse_factor_free(&factor);
    Arena_restore(arena, mark);
    return rc;
}

/* whether the layout segment a -> b crosses a cut link: the grid lines it crosses, each at the link of the node the
 * crossing lies beyond (a vertical line x = i at height y crosses node (i, floor y)'s +j link; a horizontal line y = j
 * at x crosses node (floor x, j)'s +i link) */
static int agj_segment_crosses_cut(const AgjProxy *px, const uint8_t *cutmask, const double a[2], const double b[2])
{
    double ax = (a[0]-px->u0)/px->c, ay = (a[1]-px->v0)/px->c, bx = (b[0]-px->u0)/px->c, by = (b[1]-px->v0)/px->c;
    long W = (long)px->W, H = (long)px->H;
    double dx = bx-ax, dy = by-ay;
    if (fabs(dx) > 1e-12) {                                      /* the vertical grid lines between */
        long i0 = (long)floor(fmin(ax, bx))+1, i1 = (long)floor(fmax(ax, bx));
        for (long i = i0; i <= i1; i++) {
            if (i < 0 || i >= W) continue;
            double t = ((double)i-ax)/dx, y = ay+t*dy; long j = (long)floor(y);
            if (j < 0 || j+1 >= H) continue;
            if (cutmask[(size_t)j*(size_t)W+(size_t)i]&2) return 1;
        }
    }
    if (fabs(dy) > 1e-12) {                                      /* the horizontal grid lines between */
        long j0 = (long)floor(fmin(ay, by))+1, j1 = (long)floor(fmax(ay, by));
        for (long j = j0; j <= j1; j++) {
            if (j < 0 || j >= H) continue;
            double t = ((double)j-ay)/dy, x = ax+t*dx; long i = (long)floor(x);
            if (i < 0 || i+1 >= W) continue;
            if (cutmask[(size_t)j*(size_t)W+(size_t)i]&1) return 1;
        }
    }
    return 0;
}

static int agj_i32_order(const void *a, const void *b) { int32_t x = *(const int32_t *)a, y = *(const int32_t *)b; return (x > y)-(x < y); }
static int agj_f32_order(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x > y)-(x < y); }

/* The spanned holes' membranes as fill faces at the layout uv -- the solve's result, or (v11) the layout as it was when
 * the solve is refused: the hole is spanned in 3-D regardless, and v8h-v10 emitted nothing for a refused group (on the
 * 21^3 the groups laid over themselves held most of the spanned area).  (v8h) An opened trail closed by one surface now
 * -- left to the next round, the growth of both its sides met in it as interleaved fingers over the same papyrus
 * (gj24-gj26: combs of slits, own folds 0.20-0.23%).  A face whose layout strays past ASM_SOLID_FILL_SIGMA from an
 * isometry (a trail only partly opened) stays open for the next flatten.  Owned by the group's first source chart; (v11)
 * vertices by proxy vertex, so a slit's lips are two.  -1 on allocation failure. */
static int agj_emit_membranes(const AgjProxy *px, const uint8_t *state, const float *P, const double *uv, const size_t *charts, size_t n,
                              size_t n_source, AlfOut *mem, AgjSolidStats *ss)
{
    size_t W = px->W, H = px->H; int32_t owner = -1;
    for (size_t k = 0; k < n && owner < 0; k++) if (charts[k] < n_source) owner = (int32_t)charts[k];
    if (owner < 0) owner = (int32_t)charts[0];
    int32_t *outv = malloc((px->nv ? px->nv : 1)*sizeof *outv); if (!outv) return -1;
    for (size_t k = 0; k < px->nv; k++) outv[k] = -1;
    for (size_t j = 0; j+1 < H; j++) for (size_t i = 0; i+1 < W; i++) {
        size_t c4[4] = {j*W+i, j*W+i+1, (j+1)*W+i+1, (j+1)*W+i}; int span = 0, ok = 1; int32_t pv4[4];
        static const int quad[4] = {0, 1, 3, 2};            /* the corners' quadrants of this cell: NE, NW, SW, SE */
        for (int q = 0; q < 4; q++) { ok &= px->vid[c4[q]] >= 0; span |= state[c4[q]] == 4; }
        if (!ok || !span) continue;
        for (int q = 0; q < 4; q++) pv4[q] = agj_cell_vertex(px, c4[q], quad[q]);
        size_t tri[2][3] = {{c4[0], c4[1], c4[2]}, {c4[0], c4[2], c4[3]}}; int tv[2][3] = {{0, 1, 2}, {0, 2, 3}};
        for (int q = 0; q < 2; q++) {
            int32_t fv[3] = {pv4[tv[q][0]], pv4[tv[q][1]], pv4[tv[q][2]]}; double s1, s2, a;
            agj_face_sigma(px->xyz, fv, uv, &s1, &s2, &a);
            if (!(s1 <= ASM_SOLID_FILL_SIGMA && s2 >= 1.0/ASM_SOLID_FILL_SIGMA)) { ss->membrane_refused += a; ss->membrane_refused_faces++; continue; }
            if (alf_reserve(mem, 3, 1)) { free(outv); return -1; }
            int32_t ov[3];
            for (int e = 0; e < 3; e++) {
                size_t node = tri[q][e], pv = (size_t)fv[e];
                if (outv[pv] < 0) {
                    size_t v = mem->nv++; outv[pv] = (int32_t)v;
                    for (int d = 0; d < 3; d++) mem->xyz[3*v+(size_t)d] = P[3*node+(size_t)d];
                    mem->uv[2*v] = uv[2*pv]; mem->uv[2*v+1] = uv[2*pv+1]; mem->chart[v] = owner;
                }
                ov[e] = outv[pv];
            }
            for (int e = 0; e < 3; e++) mem->faces[3*mem->nf+(size_t)e] = ov[e];
            mem->nf++; ss->membrane_area += a;
        }
    }
    free(outv);
    return 0;
}

/* (2026-10-28, vesuvius-c-22) A hole's membrane relaxed by SOR, its nodes (queue[0..tail)) in queue order: each node's
 * neighbours on the membrane (state 1 or 3, apg_nb4's order) listed once, the state being fixed while it relaxes -- the
 * same sums in the same order as the loop this replaces (agj_selftest_membrane_sor), without apg_nb4's division per node
 * per sweep (agj_solid_group's own time was 11% of PHerc0211 32^3 round 1's SOLID samples).  The arena is restored. */
static void agj_membrane_sor(Arena_T arena, float *P, const uint8_t *state, size_t W, size_t H, const size_t *queue, size_t tail,
                             double h)
{
    Arena_Mark mark = Arena_save(arena);
    size_t *nbl = ARENA_ALLOC(arena, 4*(tail ? tail : 1)*sizeof *nbl); uint8_t *cnt = ARENA_ALLOC(arena, tail ? tail : 1);
    for (size_t q = 0; q < tail; q++) {
        size_t nb[4]; int m = apg_nb4(queue[q], W, H, nb), used = 0;
        for (int e = 0; e < m; e++) if (state[nb[e]] == 1 || state[nb[e]] == 3) nbl[4*q+(size_t)used++] = nb[e];
        cnt[q] = (uint8_t)used;
    }
    for (int sweep = 0; sweep < ASM_SOLID_SOR_SWEEPS; sweep++) {
        double change = 0;
        for (size_t q = 0; q < tail; q++) {
            size_t k = queue[q]; int used = cnt[q]; double acc[3] = {0, 0, 0}; const size_t *nq = nbl+4*q;
            for (int e = 0; e < used; e++) for (int d = 0; d < 3; d++) acc[d] += P[3*nq[e]+(size_t)d];
            if (!used) continue;
            for (int d = 0; d < 3; d++) {
                double next = (1-ASM_FILL_SOR_OMEGA)*P[3*k+(size_t)d]+ASM_FILL_SOR_OMEGA*acc[d]/used;
                change = fmax(change, fabs(next-P[3*k+(size_t)d])); P[3*k+(size_t)d] = (float)next;
            }
        }
        if (change < ASM_FILL_SOR_TOLERANCE*h) break;
    }
    Arena_restore(arena, mark);
}

/* Select the relations read by the three SOLID transfer guards once per
 * round.  Each directed observation keeps its original position relative
 * to the other incident relations. Both distinct endpoints receive the
 * edge. Include internal cuts even if not obligatory seams.
 *
 * Seam membership is decided by agj_fine_seams_new, as before. Keep a
 * slot outside each of the source/generated sets for a missing endpoint.
 * These slots have no membership and hence no offset, faces or vertices.
 * No outside geometry is read. The two classes matter for external versus
 * invalid seams. Real charts and all vertices retain their order.
 *
 * If an index cannot be built, use the unmodified full-run guards.
 * No indices persist across rounds, retries, or checkpoint loads. */
typedef struct AgjLocalLinks {
    int32_t *owner, *number;
    size_t *first;
    uint32_t *item;
    size_t groups, rows;
} AgjLocalLinks;

static void agj_links_release(AgjLocalLinks *s)
{
    free(s->owner); free(s->number); free(s->first); free(s->item);
    memset(s,0,sizeof *s);
}
static int agj_links_make(AgjLocalLinks *s, const AsmRun *run, size_t ns, size_t ng,
                          const size_t *members, const size_t *first)
{
    size_t *at = NULL;
    memset(s,0,sizeof *s);
    if (!ng || ng > INT32_MAX || !run || !run->n_charts || run->n_charts > INT32_MAX-2 ||
        ns > run->n_charts || run->n_rels > INT32_MAX || !first || first[0] || first[ng] > run->n_charts ||
        (!members && first[ng]) || (!run->rels && run->n_rels)) return 0;
    s->groups = ng;
    s->owner = malloc(run->n_charts*sizeof *s->owner);
    s->number = malloc(run->n_charts*sizeof *s->number);
    s->first = calloc(ng+1,sizeof *s->first);
    if (!s->owner || !s->number || !s->first) goto slow;
    for (size_t c=0;c<run->n_charts;c++) s->owner[c]=-1;
    for (size_t g=0;g<ng;g++) {
        if (first[g+1] < first[g] || first[g+1] > first[ng]) goto slow;
        for (size_t k=first[g];k<first[g+1];k++) {
            size_t c=members[k];
            if (c>=run->n_charts || s->owner[c]!=-1 || (k>first[g] && c<=members[k-1]) ||
                run->charts[c].id!=(int32_t)c) goto slow;
            s->owner[c]=(int32_t)g;
            s->number[c]=(int32_t)(k-first[g]+(c>=ns));
        }
    }
    for (size_t k=0;k<run->n_rels;k++) {
        const AsmRelation *e=run->rels+k;
        if ((size_t)e->a>=run->n_charts || (size_t)e->b>=run->n_charts ||
            ((e->continuity & ASM_CONT_INTRACHART_CUT) && e->a!=e->b)) goto slow;
        int32_t a=s->owner[e->a], b=s->owner[e->b];
        if (a>=0) s->first[(size_t)a+1]++;
        if (b>=0 && b!=a) s->first[(size_t)b+1]++;
    }
    for (size_t g=0;g<ng;g++) s->first[g+1]+=s->first[g];
    s->rows=s->first[ng];
    s->item=malloc((s->rows?s->rows:1)*sizeof *s->item);
    at=malloc(ng*sizeof *at);
    if (!s->item || !at) goto slow;
    memcpy(at,s->first,ng*sizeof *at);
    for (size_t k=0;k<run->n_rels;k++) {
        const AsmRelation *e=run->rels+k;
        int32_t a=s->owner[e->a], b=s->owner[e->b];
        if (a>=0) s->item[at[a]++]=(uint32_t)k;
        if (b>=0 && b!=a) s->item[at[b]++]=(uint32_t)k;
    }
    for (size_t g=0;g<ng;g++) if (at[g]!=s->first[g+1]) goto slow;
    free(at); return 1;
slow:
    free(at); agj_links_release(s); return 0;
}
static int32_t agj_near_chart(const AgjLocalLinks *s, int32_t g, int32_t c, size_t ns,
                               size_t sources, size_t n)
{
    if (s->owner[c]==g) return s->number[c];
    return (int32_t)((size_t)c<ns ? sources : n+1);
}
static int agj_guard_view(Arena_T arena, const AgjLocalLinks *s, const AsmRun *run, int32_t g,
                          const size_t *charts, size_t n, size_t ns, AsmRun *view,
                          const size_t **inside, size_t *limit)
{
    if (!s || !s->first || (size_t)g>=s->groups || !n) return 0;
    size_t start=s->first[g], count=s->first[g+1]-start, sources=0;
    /* Keep unusual giant groups on the original path. Only chart headers,
       relation headers and local ids are copied; no mesh or witnesses. */
    if ((n+2)*sizeof(AsmChart)+count*sizeof(AsmRelation)+n*sizeof(size_t) > 64u*1024u*1024u) return 0;
    for (size_t k=0;k<n;k++) {
        if (charts[k]>=run->n_charts || s->owner[charts[k]]!=g ||
            s->number[charts[k]]!=(int32_t)(k+(charts[k]>=ns))) return 0;
        sources+=charts[k]<ns;
    }
    size_t *id=ARENA_ALLOC(arena,n*sizeof *id);
    *view=*run;
    view->n_charts=view->cap_charts=n+2;
    view->charts=ARENA_CALLOC(arena,n+2,sizeof *view->charts);
    view->n_rels=view->cap_rels=count;
    view->rels=count ? ARENA_ALLOC(arena,count*sizeof *view->rels) : NULL;
    for (size_t k=0;k<n;k++) {
        size_t c=charts[k], j=id[k]=(size_t)s->number[c];
        view->charts[j]=run->charts[c];
        view->charts[j].id=(int32_t)j;
    }
    for (size_t k=0;k<count;k++) {
        AsmRelation *e=view->rels+k;
        *e=run->rels[s->item[start+k]];
        e->a=agj_near_chart(s,g,e->a,ns,sources,n);
        e->b=agj_near_chart(s,g,e->b,ns,sources,n);
    }
    *inside=id; *limit=sources+1;
    return 1;
}

static int agj_solid_group(Arena_T arena, AsmRun *run, const size_t *charts, size_t n, size_t n_source, int32_t g,
                           const ApgHash *hash, ZarrU8 *ct, int round, FILE *holes_log, FILE *groups_log, const ApgEvidence *fev,
                           FILE *fibre_log, FILE *cones_log, AgjSolidStats *ss, AlfOut *mem, int allow_cuts, const AgjLocalLinks *guard_index)
{
    /* allow_cuts (v11): the cone cuts may be made; a solve refused WITH cuts is redone without them, so the cuts never cost
     * a group its pass (on the 4x5x5 gj61 the biggest groups' cut solves were all refused for distortion) */
    int emitted = 0, retry_uncut = 0;                    /* (v11) the membranes went out with the solve; the retry */
    double t0 = ves_clock_sec(); int rc = -1; const char *verdict = "too_small";
    /* (v11) the fibre term: the group's turn to the term's rigid optimum, the turned start (base; NULL without the term)
     * and the term's measure before / after the solve */
    double *base = NULL, turn = 0, fib_w0 = 0, fib_in0 = 0, fib_deg0 = 0, fib_w1 = 0, fib_in1 = -1, fib_deg1 = -1; int fib_on = 0, start_moved = 0;
    int32_t *cell_face = NULL; size_t *cones = NULL; uint8_t *cutmask = NULL; float *cone_def = NULL; size_t slits = 0; int lscm = 0;   /* (v11) the cone cuts */
    Arena_Mark mark = Arena_save(arena);
    AgjProxy px; memset(&px, 0, sizeof px);
    size_t holes = 0, spanned = 0, guarded_h = 0, dark_h = 0, cut = 0; long ob = 0, oa = 0; double alpha = 0;
    int32_t owner_chart = -1;   /* (v11g) the group's first source chart: the hole ledger's key into region_pack.csv */
    for (size_t k = 0; k < n && owner_chart < 0; k++) if (charts[k] < n_source) owner_chart = (int32_t)charts[k];
    double e0 = 0, e1 = 0, bad0 = 0, bad1 = 0, worst = 0, ct_ref = -1;
    double bad_budget = 0;                    /* (relax pilot) the solve's proxy area outside the band may grow by this */
    AlaRow *welds = NULL; size_t n_welds = 0; /* (relax pilot) the seam welds of this solve */
    AgjMotion solve_frame = agj_identity();
    /* 1. the grid: the charts' layout box and the closing's margin */
    double u0 = INFINITY, v0 = INFINITY, u1 = -INFINITY, v1 = -INFINITY, area = 0;
    for (size_t k = 0; k < n; k++) {
        const AsmChart *c = run->charts+charts[k]; area += c->area3d;
        for (size_t v = 0; v < c->nv; v++) {
            double p[2]; AsmChart_point(c, v, p);
            u0 = fmin(u0, p[0]); u1 = fmax(u1, p[0]); v0 = fmin(v0, p[1]); v1 = fmax(v1, p[1]);
        }
    }
    if (!(u1 > u0) || !(v1 > v0)) { rc = 0; goto done; }
    double h = agj_proxy_cell_for(area, ASM_SOLID_TARGET_NODES), margin = ASM_SOLID_CLOSE_VOX+3*h;
    u0 -= margin; v0 -= margin; u1 += margin; v1 += margin;
    size_t W = (size_t)ceil((u1-u0)/h)+1, H = (size_t)ceil((v1-v0)/h)+1;
    if ((double)W*(double)H > (double)ASM_GJ_PROXY_MAX_NODES) { verdict = "past_the_cap"; rc = 0; goto done; }
    size_t N = W*H;
    float *P = ARENA_ALLOC(arena, 3*N*sizeof *P);
    uint8_t *state = ARENA_CALLOC(arena, N, 1), *srcf = ARENA_CALLOC(arena, N, 1), *bay = ARENA_ALLOC(arena, N);
    size_t *queue = ARENA_ALLOC(arena, N*sizeof *queue);
    int32_t *blk = ARENA_ALLOC(arena, N*sizeof *blk); float *boff = ARENA_ALLOC(arena, N*sizeof *boff);   /* (v11f) the guard's blocker per node */
    size_t *ct_nodes = ARENA_ALLOC(arena, (ASM_SOLID_CT_SAMPLES+2)*sizeof *ct_nodes);
    double *ct_vals = ARENA_ALLOC(arena, (ASM_SOLID_CT_SAMPLES+2)*sizeof *ct_vals);
    /* 2. rasterize: state 1 covered; where two charts cover a node the source's point wins */
    for (size_t k = 0; k < n; k++) {
        const AsmChart *c = run->charts+charts[k]; uint8_t is_src = charts[k] < n_source;
        for (size_t t = 0; t < c->nf; t++) {
            const int32_t *f = c->faces+3*t; double q[3][2];
            for (int a = 0; a < 3; a++) AsmChart_point(c, (size_t)f[a], q[a]);
            double det = (q[1][0]-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(q[1][1]-q[0][1]);
            if (!(fabs(det) > 1e-12)) continue;
            long i0 = (long)ceil((fmin(q[0][0], fmin(q[1][0], q[2][0]))-u0)/h), i1 = (long)floor((fmax(q[0][0], fmax(q[1][0], q[2][0]))-u0)/h);
            long j0 = (long)ceil((fmin(q[0][1], fmin(q[1][1], q[2][1]))-v0)/h), j1 = (long)floor((fmax(q[0][1], fmax(q[1][1], q[2][1]))-v0)/h);
            for (long j = j0 < 0 ? 0 : j0; j <= j1 && j < (long)H; j++) for (long i = i0 < 0 ? 0 : i0; i <= i1 && i < (long)W; i++) {
                size_t node = (size_t)j*W+(size_t)i;
                if (state[node] && (srcf[node] || !is_src)) continue;
                double x = u0+(double)i*h, y = v0+(double)j*h;
                double l1 = ((x-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(y-q[0][1]))/det;
                double l2 = ((q[1][0]-q[0][0])*(y-q[0][1])-(x-q[0][0])*(q[1][1]-q[0][1]))/det, l0 = 1-l1-l2;
                if (l0 < -1e-9 || l1 < -1e-9 || l2 < -1e-9) continue;
                for (int d = 0; d < 3; d++)
                    P[3*node+(size_t)d] = (float)(l0*c->xyz[3*(size_t)f[0]+(size_t)d]+l1*c->xyz[3*(size_t)f[1]+(size_t)d]+l2*c->xyz[3*(size_t)f[2]+(size_t)d]);
                state[node] = 1; srcf[node] = is_src;
            }
        }
    }
    /* 3. the holes: the closing keeps them from the outside flood (state 2); each spanned (4) or left open (2) */
    apg_allowed(arena, state, W, H, ASM_SOLID_CLOSE_VOX/h, bay);
    for (size_t k = 0; k < N; k++) bay[k] = (uint8_t)(bay[k] && !state[k]);
    {
        size_t head = 0, tail = 0;
        for (size_t k = 0; k < N; k++) {
            size_t i = k%W, j = k/W;
            if ((i == 0 || j == 0 || i+1 == W || j+1 == H) && !state[k] && !bay[k]) { state[k] = 2; queue[tail++] = k; }
        }
        while (head < tail) {
            size_t k = queue[head++], nb[4]; int m = apg_nb4(k, W, H, nb);
            for (int q = 0; q < m; q++) if (!state[nb[q]] && !bay[nb[q]]) { state[nb[q]] = 2; queue[tail++] = nb[q]; }
        }
    }
    for (size_t seed = 0; seed < N; seed++) {
        if (state[seed]) continue;
        size_t head = 0, tail = 0, rim = 0; double mean[3] = {0, 0, 0};
        state[seed] = 3; queue[tail++] = seed;
        while (head < tail) {
            size_t k = queue[head++], nb[4]; int m = apg_nb4(k, W, H, nb);
            for (int q = 0; q < m; q++) {
                if (!state[nb[q]]) { state[nb[q]] = 3; queue[tail++] = nb[q]; }
                else if (state[nb[q]] == 1) { for (int d = 0; d < 3; d++) mean[d] += P[3*nb[q]+(size_t)d]; rim++; }
            }
        }
        holes++;
        const char *why = "spanned"; size_t other = 0, self = 0, open_n = 0, dark_n = 0; double med = -1, dark_edges = -1;
        int32_t blocker = INT32_MIN; double bshare = 0, boff_p50 = NAN, boff_abs_p50 = NAN;   /* (v11f) the guard's dominant blocker */
        if (!rim) { for (size_t q = 0; q < tail; q++) state[queue[q]] = 2; why = "no_rim"; goto logged; }
        for (size_t q = 0; q < tail; q++) for (int d = 0; d < 3; d++) P[3*queue[q]+(size_t)d] = (float)(mean[d]/(double)rim);
        agj_membrane_sor(arena, P, state, W, H, queue, tail, h);
        if (agj_solid_cuts) {   /* (v11) a slit from an earlier round's cut: the lips coincide in 3-D, the membrane has no area */
            double a3 = 0; size_t cells = 0;
            for (size_t q = 0; q < tail; q++) {
                size_t k = queue[q], i = k%W, j = k/W; if (i+1 >= W || j+1 >= H) continue;
                size_t c4[4] = {k, k+1, k+W+1, k+W}; int ok = 1;
                for (int e = 0; e < 4; e++) ok &= state[c4[e]] == 1 || state[c4[e]] == 3;
                if (!ok) continue;
                for (int t = 0; t < 2; t++) {
                    const float *a = P+3*c4[0], *b = P+3*c4[t ? 2 : 1], *c = P+3*c4[t ? 3 : 2]; double e[3], dd[3], cr[3];
                    for (int d = 0; d < 3; d++) { e[d] = (double)b[d]-a[d]; dd[d] = (double)c[d]-a[d]; }
                    for (int d = 0; d < 3; d++) cr[d] = e[(d+1)%3]*dd[(d+2)%3]-e[(d+2)%3]*dd[(d+1)%3];
                    a3 += .5*sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
                }
                cells++;
            }
            if (agj_lscm_debug) fprintf(stderr, "    [slit?] hole of %zu nodes, %zu full cells: 3-D area %.0f against layout %.0f\n", tail, cells, a3, (double)cells*h*h);
            if (cells >= 4 && a3 < ASM_SOLID_SLIT_AREA_RATIO*(double)cells*h*h) {
                for (size_t q = 0; q < tail; q++) state[queue[q]] = 2;
                slits++; why = "slit"; open_n = tail; goto logged;
            }
        }
        /* (v9j) the membrane onto the CT ridge, and the continuity test: no bridge across two layers */
        size_t cut_n = 0;
        if (ct && agj_solid_snap) {
            if (ct_ref < 0) ct_ref = alf_ct_reference(ct, P, state, W, H, ct_nodes, ct_vals);
            if (ct_ref > 0) {
                if (agj_membrane_snap(ct, P, state, W, H, queue, tail, ASM_SOLID_CT_FRAC*ct_ref)) goto done;
                cut_n = agj_membrane_cut(ct, P, state, W, H, queue, tail, ASM_SOLID_CT_FRAC*ct_ref, 7, &dark_edges);
                if (cut_n == (size_t)-1) goto done;
            }
        }
        /* the guard: no membrane over material already shown, nor over the group's own fold */
        if (hash) for (size_t q = 0; q < tail; q++) {
            size_t k = queue[q]; double pt[3] = {P[3*k], P[3*k+1], P[3*k+2]}, nrm[3]; size_t hit = SIZE_MAX;
            int have = alf_normal(P, state, W, H, k, nrm) == 0;
            int w = apg_hash_conflict(hash, pt, have ? nrm : NULL, g, u0+(double)(k%W)*h, v0+(double)(k/W)*h, ASM_GROW_OTHER_VOX,
                                      ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, &hit);
            if (w == 1) other++; else if (w) self++;
            if (w) state[k] = 6;
            /* (v11f) the ledger: what blocked the node (a group; APG_ABSORBABLE for left-out material; the group itself for its own
             * fold) and the blocking point's signed offset from the membrane's plane -- an unjoined piece of the same sheet lies ON
             * the plane, a touching layer 2-4 vox off it.  The verdicts above are unchanged. */
            blk[k] = w == 1 && hit != SIZE_MAX ? hash->piece[hit] : w == 2 ? g : INT32_MIN;
            boff[k] = w == 1 && hit != SIZE_MAX && have ? (float)((hash->xyz[3*hit]-pt[0])*nrm[0]+(hash->xyz[3*hit+1]-pt[1])*nrm[1]+
                                                                  (hash->xyz[3*hit+2]-pt[2])*nrm[2]) : NAN;
            if (w == 2) ss->guard_self++;
            else if (w == 1) {
                if (blk[k] == APG_ABSORBABLE) ss->guard_leftout++;
                else if (!isfinite(boff[k])) ss->guard_unknown++;
                else if (fabs((double)boff[k]) <= ASM_SOLID_BLOCKER_SHEET_VOX) ss->guard_same++;
                else ss->guard_touch++;
            }
        }
        if (hash && other+self) {   /* (v11f) the hole's dominant blocker and the median offset of its hits */
            size_t m = 0; int32_t *bl = malloc(tail*sizeof *bl); float *bo = malloc(tail*sizeof *bo);
            if (!bl || !bo) { free(bl); free(bo); goto done; }
            for (size_t q = 0; q < tail; q++) if (state[queue[q]] == 6) bl[m++] = blk[queue[q]];
            qsort(bl, m, sizeof *bl, agj_i32_order);
            size_t best = 0, run_n = 0;
            for (size_t i = 0; i < m; i++) { run_n = i && bl[i] == bl[i-1] ? run_n+1 : 1; if (run_n > best) { best = run_n; blocker = bl[i]; } }
            bshare = m ? (double)best/(double)m : 0;
            size_t nb = 0;
            for (size_t q = 0; q < tail; q++) if (state[queue[q]] == 6 && blk[queue[q]] == blocker && isfinite(boff[queue[q]])) bo[nb++] = boff[queue[q]];
            if (nb) {
                qsort(bo, nb, sizeof *bo, agj_f32_order); boff_p50 = bo[nb/2];
                for (size_t i = 0; i < nb; i++) bo[i] = fabsf(bo[i]);
                qsort(bo, nb, sizeof *bo, agj_f32_order); boff_abs_p50 = bo[nb/2];
            }
            free(bl); free(bo);
        }
        if ((double)(other+self) > ASM_FILL_CONFLICT_FRAC*(double)tail) {
            for (size_t q = 0; q < tail; q++) state[queue[q]] = 2;
            guarded_h++; why = other >= self ? "guard_other" : "guard_own_fold"; open_n = tail; goto logged;
        }
        /* the CT gate (v9c, per NODE, as the fill's): a node whose own CT peak lies under ASM_SOLID_CT_NODE_FRAC of the
         * group's papyrus stays open, the rest spans (v8 held the whole hole open under 75% of the hole's median) */
        if (ct) {                                        /* (v9h) the hole's median (v8), then the node gate where it is on */
            if (ct_ref < 0) ct_ref = alf_ct_reference(ct, P, state, W, H, ct_nodes, ct_vals);
            med = alf_ct_median(ct, P, state, W, H, queue, tail, ct_vals);
            if (ct_ref > 0 && med >= 0 && med < ASM_SOLID_CT_FRAC*ct_ref) {
                for (size_t q = 0; q < tail; q++) state[queue[q]] = 2;
                dark_h++; why = "dark"; open_n = tail; goto logged;
            }
            if (ct_ref > 0 && alf_ct_node_frac > 0) {
                dark_n = alf_dark_nodes(ct, P, state, W, H, queue, tail, alf_ct_node_frac*ct_ref, 3, 7,
                                        (size_t)fmax(1.0, floor(ASM_SOLID_CT_NODE_STEP_VOX/h+0.5)));
                if (dark_n == (size_t)-1) goto done;
            }
        }
        /* the guarded nodes' margin (as the fill's), then the rest spanned */
        for (int ring = 0; ring < (other+self ? ASM_FILL_GUARD_MARGIN : 0); ring++) {
            uint8_t from = (uint8_t)(ring ? 10+ring-1 : 6), to = (uint8_t)(10+ring);
            for (size_t q = 0; q < tail; q++) {
                size_t k = queue[q], nb[4]; if (state[k] != 3) continue;
                int m = apg_nb4(k, W, H, nb);
                for (int e = 0; e < m; e++) if (state[nb[e]] == from) { state[k] = to; break; }
            }
        }
        {   /* (v9c) what still reaches the rim spans; the rest -- guarded, dark, or cut off by them -- stays open */
            size_t *q2 = malloc((tail ? tail : 1)*sizeof *q2); if (!q2) goto done;
            size_t reached = alf_reach_rim(state, W, H, queue, tail, 3, 8, q2);
            free(q2);
            for (size_t q = 0; q < tail; q++) {
                size_t k = queue[q];
                if (state[k] == 8) state[k] = 4; else { state[k] = 2; open_n++; }
            }
            if (!reached) {
                if (dark_n) { dark_h++; why = "dark"; } else { guarded_h++; why = other >= self ? "guard_other" : "guard_own_fold"; }
                goto logged;
            }
        }
        spanned++; ss->hole_nodes += tail-open_n;
        if (open_n) why = other+self ? (dark_n ? "spanned_but_guarded_and_dark_nodes" : "spanned_but_guarded_nodes")
                                     : (dark_n ? "spanned_but_dark_nodes" : cut_n ? "spanned_but_cut_at_dark_edges" : "spanned_but_cut_off");
logged:
        ss->open_nodes += open_n;
        if (holes_log) {
#pragma omp critical(agj_solid_log)
            fprintf(holes_log, "%d,%d,%zu,%.1f,%zu,%zu,%zu,%.1f,%.1f,%s,%.1f,%.1f,%.1f,%.4f,%d,%.3f,%.2f,%.2f,%zu,%zu,%d\n", round, (int)g, tail,
                    (double)tail*h*h, rim, other, self, med, ct_ref, why, rim ? mean[0]/(double)rim : -1.0, rim ? mean[1]/(double)rim : -1.0,
                    rim ? mean[2]/(double)rim : -1.0, dark_edges, blocker == INT32_MIN ? -1 : (int)blocker, bshare, boff_p50, boff_abs_p50,
                    open_n, tail-open_n, (int)owner_chart);
        }
    }
    /* 4. the solid mesh: the covered and spanned nodes, every full cell two faces -- never cut: a cut lets its two sides
     *    slide over each other (gj22: 2144 faces cut on the 4x5x5), and a 3-D jump between two charts opens in the layout
     *    as a stretched membrane does */
    {
        int32_t *vid = malloc(N*sizeof *vid); if (!vid) goto done;
        size_t nv = 0, nf = 0;
        for (size_t k = 0; k < N; k++) vid[k] = (state[k] == 1 || state[k] == 4) ? (int32_t)nv++ : -1;
        int32_t *faces = malloc(6*N*sizeof *faces); if (!faces) { free(vid); goto done; }
        if (allow_cuts) {                                            /* (v11) each cell's first face, for the cuts */
            cell_face = malloc(N*sizeof *cell_face); if (!cell_face) { free(vid); free(faces); goto done; }
            for (size_t k = 0; k < N; k++) cell_face[k] = -1;
        }
        for (size_t j = 0; j+1 < H; j++) for (size_t i = 0; i+1 < W; i++) {
            size_t c4[4] = {j*W+i, j*W+i+1, (j+1)*W+i+1, (j+1)*W+i};
            if (vid[c4[0]] < 0 || vid[c4[1]] < 0 || vid[c4[2]] < 0 || vid[c4[3]] < 0) continue;
            size_t tri[2][3] = {{c4[0], c4[1], c4[2]}, {c4[0], c4[2], c4[3]}};
            if (cell_face) cell_face[c4[0]] = (int32_t)nf;
            for (int q = 0; q < 2; q++) {
                for (int e = 0; e < 3; e++) faces[3*nf+(size_t)e] = vid[tri[q][e]];
                nf++;
            }
        }
        if (nf < ASM_GJ_PROXY_MIN_FACES) { free(vid); free(faces); rc = 0; goto done; }
        px.u0 = u0; px.v0 = v0; px.c = h; px.W = W; px.H = H; px.vid = vid; px.faces = faces; px.nv = nv; px.nf = nf;
        px.xyz = malloc(3*nv*sizeof *px.xyz); px.fixed = calloc(nv, 1);
        px.uv0 = malloc(2*nv*sizeof *px.uv0); px.uvn = malloc(2*nv*sizeof *px.uvn);
        if (!px.xyz || !px.fixed || !px.uv0 || !px.uvn) goto done;
        for (size_t k = 0; k < N; k++) if (vid[k] >= 0) {
            size_t v = (size_t)vid[k];
            for (int d = 0; d < 3; d++) px.xyz[3*v+(size_t)d] = P[3*k+(size_t)d];
            px.uv0[2*v] = u0+(double)(k%W)*h; px.uv0[2*v+1] = v0+(double)(k/W)*h;
        }
        memcpy(px.uvn, px.uv0, 2*nv*sizeof *px.uvn);
    }
    /* (v11) the cone cuts: the solid's cones, their paths to the border, the surgery (the header above) */
    if (allow_cuts && cell_face) {
        size_t n_cones = 4096; double first[2];
        cones = malloc(n_cones*sizeof *cones); if (!cones) goto done;
        if (agj_cones(&px, cell_face, srcf, h, cones, &n_cones, first, &cone_def)) goto done;
        if (n_cones) {
            px.cut = calloc(1, sizeof *px.cut); cutmask = calloc(N, 1); if (!px.cut || !cutmask) goto done;
            px.cut->cones = n_cones; px.cut->first_def = first[0]; px.cut->first_score = first[1];
            if (agj_cut_paths(&px, P, srcf, cone_def, h, cones, n_cones, cutmask, px.cut)) goto done;
            if (px.cut->cuts) {
                if (agj_cut_surgery(&px, cell_face, cutmask, px.cut)) goto done;
                if (agj_lscm_start(arena, &px, &lscm)) goto done;   /* the conformal start that opens the slits */
                if (lscm) start_moved = 1;
            }
        }
    }
    /* (v11) the fibre term: each face's axis and weight, and the group TURNED to the term's rigid optimum first (within
     * +-45 deg: its prior fibre-frame turn survives); the turned layout is the solve's start, the springs' anchor and the
     * rigid reference the solve is measured against */
    if (agj_proxy_fibre(&px, fev, agj_solid_fibre_lambda)) goto done;
    if (px.fib_w) {
        turn = agj_fibre_turn(&px, px.uvn);
        agj_fibre_measure(&px, px.uvn, &fib_w0, &fib_in0, &fib_deg0);
        if (fib_w0 > 0) {
            double cu = 0, cv = 0, ct_ = cos(turn), st = sin(turn);
            for (size_t v = 0; v < px.nv; v++) { cu += px.uvn[2*v]; cv += px.uvn[2*v+1]; }
            cu /= (double)px.nv; cv /= (double)px.nv;
            for (size_t v = 0; v < px.nv; v++) {
                double x = px.uvn[2*v]-cu, y = px.uvn[2*v+1]-cv;
                px.uvn[2*v] = cu+ct_*x-st*y; px.uvn[2*v+1] = cv+st*x+ct_*y;
            }
            fib_on = 1; start_moved = 1;
        }
    }
    if (start_moved) {                                   /* the solve's start, its springs' anchor and rigid reference */
        base = malloc(2*px.nv*sizeof *base); if (!base) goto done;
        memcpy(base, px.uvn, 2*px.nv*sizeof *base);
    }
    /* 5. the solve, its rigid part out (with the fibre term: only its translation, the turn is the term's), the gates */
    {
        const double *rb = base ? base : px.uv0;         /* the rigid reference */
        /* (v11) the lips of a cut may cross by a face or two where a slit's opening passes through zero (the apex, a
         * branch's root): the crossing budget grows with the cut */
        long overlap_margin = ASM_GJ_FIX_OVERLAP_FACES+(px.cut ? (long)(ASM_SOLID_CUT_CROSSING_FACES*px.cut->links) : 0);
        double total = 0; bad0 = agj_proxy_bad_area(&px, px.uv0, ASM_GJ_FLEX_BAND, &total);
        bad_budget = agj_relax_bad_frac()*total;
        if (agj_relax_level) {                        /* (relax pilot) the seam welds: material nodes only, never a cut lip */
            uint8_t *mat = calloc(px.nv ? px.nv : 1, 1); if (!mat) goto done;
            for (size_t k = 0; k < N; k++) if (px.vid[k] >= 0 && state[k] == 1) mat[px.vid[k]] = 1;
            if (px.cut) for (size_t s = 0; s < px.cut->n_seam; s++) {
                int32_t vn = px.vid[px.cut->node[s]]; if (vn >= 0) mat[vn] = 0;
                for (int q = 0; q < 4; q++) if (px.cut->copy[4*s+(size_t)q] >= 0) mat[px.cut->copy[4*s+(size_t)q]] = 0;
            }
            double rp50 = 0; int wrc = agj_weld_rows(arena, &px, mat, h, &welds, &n_welds, &rp50);
            free(mat);
            if (wrc) goto done;
            size_t geometric = n_welds, torn_rel = 0;
            if (agj_torn_weld_rows(&px, run, g, h, &welds, &n_welds, &torn_rel)) goto done;   /* the first pass's torn seams */
            if (n_welds) {
#pragma omp atomic
                agj_relax_welded_groups++;
#pragma omp atomic
                agj_relax_weld_rows += geometric;
#pragma omp atomic
                agj_relax_torn_weld_rows += n_welds-geometric;
#pragma omp atomic
                agj_relax_torn_weld_rels += torn_rel;
            }
        }
        ob = agj_layout_overlaps(&px, px.uv0, NULL); if (ob < 0) goto done;
        /* the solve, its rigid part out; then (v8f) the CROSSING-FREE SHARE of it: the largest alpha in 1, 1/2, ...,
         * 2^-ASM_SOLID_ALPHA_STEPS whose blend uv0 + alpha (uvn - uv0) lays the solid over itself no more than the start --
         * the solve's shape scaled back evenly, a trail opened part of the way (the next round's flatten opens it further).
         * v8d pinned the crossing faces instead: pinned nodes beside relaxed ones sheared the growth into combs of slits
         * and the next round grew folds there (gj24/gj25: own folds 0.21-0.23% vs 0.04% without pins) -- the standing
         * rule: a repair that treats nodes differently either side of a threshold makes seams at it. */
        AgjProxy *one = &px; AlaSlimStats sl; int solved = 0;
        const double *refs[1] = {px.uv0};             /* (v11) a moved start (the turn, the cuts' conformal map): judged against the old layout */
        if (agj_slim(arena, &one, 1, welds, n_welds, agj_solid_slim_iters, &sl, &solved, start_moved ? refs : NULL)) goto done;
        e0 = sl.energy_before; e1 = sl.energy_after;
        if (agj_lscm_debug) fprintf(stderr, "    [lscm] the solve: solved %d, energy %.5g -> %.5g, %d iterations\n", solved, e0, e1, sl.iterations);
        int can_retry = allow_cuts && px.cut && px.cut->cuts;   /* (v11) a refusal with cuts: the group again without them */
        if (solved != 1) {
            if (can_retry) { retry_uncut = 1; rc = 0; goto done; }
            verdict = solved == 2 ? "nothing_free" : "solve_refused"; ss->refused_solve++; rc = 0; goto done;
        }
        /* (v8i) the SOLVED nodes: those of a face.  A covered node in no full cell -- the ragged fringe of a growth -- never
         * moves in the solve; v8d-v8h still counted it: it biased the rigid part, seeded the extension and blended its
         * zero displacement into the fringe's vertices beside moved neighbours, shearing the fringe growth into combs of
         * slits along every re-flattened region's rim (gj24-gj28) */
        uint8_t *used = calloc(px.nv ? px.nv : 1, 1); if (!used) goto done;
        for (size_t q = 0; q < 3*px.nf; q++) used[px.faces[q]] = 1;
        {
            size_t nu = 0; double *a2 = malloc(4*(px.nv ? px.nv : 1)*sizeof *a2); if (!a2) { free(used); goto done; }
            double *b2 = a2+2*px.nv;
            for (size_t v = 0; v < px.nv; v++) if (used[v]) {
                a2[2*nu] = rb[2*v]; a2[2*nu+1] = rb[2*v+1]; b2[2*nu] = px.uvn[2*v]; b2[2*nu+1] = px.uvn[2*v+1]; nu++;
            }
            AgjMotion m = agj_procrustes(a2, b2, nu);
            if (fib_on) {                                /* (v11) the turn stays: only the mean translation comes out */
                double tu = 0, tv = 0;
                for (size_t q = 0; q < nu; q++) { tu += b2[2*q]-a2[2*q]; tv += b2[2*q+1]-a2[2*q+1]; }
                m = agj_identity(); m.tx = nu ? tu/(double)nu : 0; m.ty = nu ? tv/(double)nu : 0;
            }
            solve_frame = m;
            AgjMotion mi = agj_inverse(&m);
            free(a2);
            for (size_t v = 0; v < px.nv; v++) {
                if (!used[v]) { px.uvn[2*v] = rb[2*v]; px.uvn[2*v+1] = rb[2*v+1]; continue; }
                double q[2]; agj_apply(&mi, px.uvn+2*v, q); px.uvn[2*v] = q[0]; px.uvn[2*v+1] = q[1];
            }
        }
        double *full = malloc(2*(px.nv ? px.nv : 1)*sizeof *full); if (!full) { free(used); goto done; }
        memcpy(full, px.uvn, 2*px.nv*sizeof *full);
        /* (v8j) the LOCAL scale-back: where the whole solve crosses itself, the crossing faces' nodes are the seeds of a
         * distance field over the grid; the share of the solve a node takes eases from alpha_lo at a seed to 1 at
         * ASM_SOLID_ALPHA_RADIUS_VOX (smoothstep) -- a crossing at one rim no longer holds a trail elsewhere at an eighth
         * of its opening (gj29: the largest groups at 1/8 in most rounds).  Each try that still crosses adds its crossing
         * faces to the seeds and halves alpha_lo (1/2 .. 2^-ASM_SOLID_ALPHA_STEPS, then 0). */
        {
            uint8_t *marks = malloc(px.nf ? px.nf : 1); int32_t *dist = malloc((px.nv ? px.nv : 1)*sizeof *dist);
            size_t *pq = malloc((px.nv ? px.nv : 1)*sizeof *pq); int32_t *gof = malloc((px.nv ? px.nv : 1)*sizeof *gof);
            if (!marks || !dist || !pq || !gof) { free(marks); free(dist); free(pq); free(gof); free(full); free(used); goto done; }
            for (size_t k = 0; k < N; k++) if (px.vid[k] >= 0) gof[px.vid[k]] = (int32_t)k;
            if (px.cut) for (size_t s = 0; s < px.cut->n_seam; s++)   /* (v11) a seam node's copies sit on its node */
                for (int q = 0; q < 4; q++) if (px.cut->copy[4*s+(size_t)q] >= 0) gof[px.cut->copy[4*s+(size_t)q]] = px.cut->node[s];
            for (size_t v = 0; v < px.nv; v++) dist[v] = -1;
            long reach = (long)ceil(ASM_SOLID_ALPHA_RADIUS_VOX/h); double a_lo = 1; alpha = 1;
            for (int k = 0; ; k++) {
                if (k) {
                    for (size_t v = 0; v < px.nv; v++) {
                        double tt = dist[v] < 0 ? 1.0 : fmin(1.0, (double)dist[v]/(double)reach), s = tt*tt*(3-2*tt), w = a_lo+(1-a_lo)*s;
                        px.uvn[2*v] = rb[2*v]+w*(full[2*v]-rb[2*v]); px.uvn[2*v+1] = rb[2*v+1]+w*(full[2*v+1]-rb[2*v+1]);
                    }
                } else memcpy(px.uvn, full, 2*px.nv*sizeof *full);
                oa = agj_layout_overlaps(&px, px.uvn, marks);
                if (oa < 0) { free(marks); free(dist); free(pq); free(gof); free(full); free(used); goto done; }
                if (oa <= ob+overlap_margin || k > ASM_SOLID_ALPHA_STEPS) break;
                /* the seeds grow by this try's crossings; the distance field again (breadth-first over the grid) */
                size_t head = 0, tail = 0;
                for (size_t q = 0; q < px.nf; q++) if (marks[q]) for (int e = 0; e < 3; e++) {
                    size_t v = (size_t)px.faces[3*q+(size_t)e]; if (dist[v] != 0) { dist[v] = 0; }
                }
                for (size_t v = 0; v < px.nv; v++) { if (dist[v] == 0) pq[tail++] = v; else dist[v] = -1; }
                while (head < tail) {
                    size_t v = pq[head++]; if (dist[v] >= reach) continue;
                    size_t nb[4]; int m = apg_nb4((size_t)gof[v], W, H, nb);
                    for (int e = 0; e < m; e++) { int32_t w2 = px.vid[nb[e]]; if (w2 < 0 || dist[w2] >= 0) continue; dist[w2] = dist[v]+1; pq[tail++] = (size_t)w2; }
                }
                a_lo = k < ASM_SOLID_ALPHA_STEPS ? 0.5*(k ? a_lo : 1.0) : 0.0;
                ss->alpha_halvings++;
            }
            alpha = a_lo;                              /* the least share any node took */
            free(marks); free(dist); free(pq); free(gof);
        }
        free(full);
        worst = 0;
        for (size_t v = 0; v < px.nv; v++) if (used[v]) worst = fmax(worst, hypot(px.uvn[2*v]-rb[2*v], px.uvn[2*v+1]-rb[2*v+1]));
        /* the unsolved nodes out of the grid map: the displacement reaches them by the extension from solved ones */
        for (size_t k = 0; k < N; k++) if (px.vid[k] >= 0 && !used[px.vid[k]]) px.vid[k] = -1;
        free(used);
        bad1 = agj_proxy_bad_area(&px, px.uvn, ASM_GJ_FLEX_BAND, NULL);
        if (agj_lscm_debug) fprintf(stderr, "    [lscm] the gates: energy %.5g -> %.5g, overlaps %ld -> %ld, moved at most %.1f vox, bad area %.0f -> %.0f, alpha %.3f\n",
                                    e0, e1, ob, oa, worst, bad0, bad1, alpha);
        if (can_retry && (!(e1 < e0) || oa > ob+overlap_margin || worst > ASM_SOLID_MAX_MOVE_VOX || bad1 > bad0+bad_budget)) { retry_uncut = 1; rc = 0; goto done; }
        if (!(e1 < e0)) { verdict = "energy"; ss->refused_energy++; rc = 0; goto done; }
        if (oa > ob+overlap_margin) { verdict = "overlap"; ss->refused_overlap++; rc = 0; goto done; }
        if (worst > ASM_SOLID_MAX_MOVE_VOX) { verdict = "move"; ss->refused_move++; rc = 0; goto done; }
        if (bad1 > bad0+bad_budget) { verdict = "distortion"; ss->refused_distortion++; rc = 0; goto done; }
        if (bad1 > bad0) {
#pragma omp atomic
            agj_relax_bad_budgeted++;
        }
    }
    /* 6. every chart of the group by the solved displacement, carried over its own surface (v9c) */
    if (agj_proxy_extend(&px, NULL)) goto done;
    {
        float *sd = NULL; uint8_t *sh = NULL; double tol = ASM_SOLID_DISP_TOL_CELLS*h+ASM_SOLID_DISP_TOL_VOX;
        if (agj_surface_extend(&px, state, P, tol, &sd, &sh)) goto done;
        /* (relax pilot) the source charts' transfer completed harmonically at the proxy's rims (agj_solid_chart_disp) */
        size_t ccap = 0; double *cdisp = NULL; uint8_t *cbranch = NULL;
        if (agj_relax_level) {
            for (size_t k = 0; k < n; k++) if (charts[k] < n_source && run->charts[charts[k]].nv > ccap) ccap = run->charts[charts[k]].nv;
            if (ccap) { cdisp = ARENA_ALLOC(arena, 2*ccap*sizeof *cdisp); cbranch = ARENA_ALLOC(arena, ccap); }
        }
        /* Validate all source charts before the first mutation of any chart.
         * The same deterministic sampler is used below when committing. */
        {
            size_t capacity = 0;
            for (size_t k = 0; k < n; k++) if (run->charts[charts[k]].nv > capacity) capacity = run->charts[charts[k]].nv;
            double *trial = capacity ? ARENA_ALLOC(arena, 2*capacity*sizeof *trial) : NULL;
            AgjFineSeams source_seams;
            AsmRun guard_view;
            const AsmRun *guard_run=run;
            const size_t *guard_ids=charts;
            size_t source_end=n_source;
            if (agj_guard_view(arena,guard_index,run,g,charts,n,n_source,&guard_view,&guard_ids,&source_end)) guard_run=&guard_view;
            agj_fine_seams_new(arena,guard_run,source_end,guard_ids,n,NULL,0,&source_seams);
            AgjContactTransfer contact;AgjContactStats contact_result={0};
            if(agj_contact_new(arena,guard_run,guard_ids,n,NULL,0,&contact)){free(sd);free(sh);goto done;}
            AgjMaterialTransfer material;AgjMaterialStats material_result={0};
            if(agj_material_new(arena,guard_run,guard_ids,n,NULL,0,source_end,fev,&material)){free(sd);free(sh);goto done;}
            double share = 1; size_t first_bad = 0, first_metric = 0, first_seams = 0; int accepted = 0;
            FILE *wf = agj_fine_witness_file();                   /* (relax pilot) analysis only */
            uint8_t *wbranch = wf && capacity ? ARENA_ALLOC(arena, capacity) : NULL;
            double *wdisp = wf && capacity ? ARENA_ALLOC(arena, 2*capacity*sizeof *wdisp) : NULL;
            for (int attempt = 0; attempt <= ASM_SOLID_ALPHA_STEPS; attempt++) {
                AgjFineStats fine = {0};
                for (size_t k = 0; k < n; k++) {
                    const AsmChart *ch = run->charts+charts[k]; if (!ch->placed_uv) continue;
                    if (cdisp && charts[k] < n_source) {
                        size_t nfree = 0;
                        agj_solid_chart_disp(arena, &px, state, P, sd, sh, tol, ch, 1, cdisp, cbranch, &nfree);
                        for (size_t v = 0; v < 2*ch->nv; v++) trial[v] = ch->placed_uv[v]+cdisp[v];
                        if (wbranch) { memcpy(wbranch, cbranch, ch->nv); memcpy(wdisp, cdisp, 2*ch->nv*sizeof *wdisp); }
                        if (!attempt && nfree) {
#pragma omp atomic
                            agj_relax_harmonic_charts++;
#pragma omp atomic
                            agj_relax_harmonic_vertices += nfree;
                        }
                    } else
                    for (size_t v = 0; v < ch->nv; v++) {
                        const double *p = ch->placed_uv+2*v; double d[2] = {0, 0}; int b = 0;
                        agj_solid_disp_b(&px, state, P, sd, sh, tol, ch->xyz+3*v, p, d, wbranch ? &b : NULL);
                        trial[2*v] = p[0]+d[0]; trial[2*v+1] = p[1]+d[1];
                        if (wbranch) { wbranch[v] = (uint8_t)b; wdisp[2*v] = d[0]; wdisp[2*v+1] = d[1]; }
                    }
                    if(charts[k]<n_source){
                        agj_fine_check(ch, trial, 0, &fine);
                        agj_fine_seams_chart(&source_seams,guard_ids[k],trial,ch->nv);
                        if (wbranch) agj_fine_witness(wf, ch, charts[k], trial, wbranch, wdisp, g, attempt, share);
                    }
                    if(agj_contact_chart(&contact,guard_ids[k],trial,ch->nv)){free(sd);free(sh);goto done;}
                }
                agj_fine_seams_check(&source_seams,&fine);
                int contact_bad=agj_contact_check(&contact,&contact_result);
                int material_bad=agj_material_check(&material,&contact,0,&material_result);
                int fine_bad = agj_fine_failed(&fine), budgeted = fine_bad && agj_fine_within_budget(&fine);   /* (relax pilot) */
                if ((!fine_bad || budgeted) && !contact_bad && !material_bad) {
                    if (budgeted) {
#pragma omp atomic
                        agj_relax_fine_budgeted++;
                    }
                    accepted = 1; break;
                }
                if (!attempt) { first_bad = fine.new_bad; first_metric = fine.metric_new_bad+fine.metric_worsened+fine.metric_invalid+fine.charts_regressed;
                    first_seams = fine.seams_regressed+fine.seams_unmeasured+fine.seams_external; }
                double step = !attempt && fine.limited ? fine.step : .5;
                if (!ASM_GJ_FINE_TRANSFER_GUARD && !contact_bad && !material_bad) { agj_fine_report("solid", g, &fine); accepted = 1; break; }
                if (fine.nonfinite || fine.metric_invalid || fine.seams_unmeasured || fine.seams_external || contact_result.invalid || material_result.invalid_geometry || material_result.fibre_invalid || !(step > 0) || attempt == ASM_SOLID_ALPHA_STEPS) {
                    if(contact_bad)agj_contact_report("solid",&contact_result);
                    agj_fine_report("solid", g, &fine); break;
                }
                /* One share for the entire group, its proxy, extensions, cut
                 * copies and membranes. No per-vertex threshold discontinuity. */
                for (size_t v = 0; v < 2*px.nv; v++) px.uvn[v] = px.uv0[v]+step*(px.uvn[v]-px.uv0[v]);
                for (size_t k = 0; k < N; k++) for (int q = 0; q < 2; q++) {
                    px.disp[2*k+(size_t)q] = (float)(step*px.disp[2*k+(size_t)q]);
                    if (sh[k]) sd[2*k+(size_t)q] = (float)(step*sd[2*k+(size_t)q]);
                }
                share *= step; ss->alpha_halvings++;
            }
            agj_material_report("solid",&material_result,!accepted);
            if (accepted && share < 1) {
                /* A valid fine transfer still has to earn the original proxy
                 * objective, overlap and distortion acceptance after scaling. */
                double *scratch = ARENA_ALLOC(arena, 2*px.nv*sizeof *scratch);
                double before = e0;
                double after = agj_proxy_frame_energy(&px, px.uvn, base ? base : px.uv0, &solve_frame, scratch);
                long overlaps = agj_layout_overlaps(&px, px.uvn, NULL);
                long margin2 = ASM_GJ_FIX_OVERLAP_FACES+(px.cut ? (long)(ASM_SOLID_CUT_CROSSING_FACES*px.cut->links) : 0);
                double bad = agj_proxy_bad_area(&px, px.uvn, ASM_GJ_FLEX_BAND, NULL);
                accepted = isfinite(after) && after < before && overlaps >= 0 && overlaps <= ob+margin2 && bad <= bad0+bad_budget;
                if (accepted) { e0 = before; e1 = after; oa = overlaps; bad1 = bad; alpha *= share; worst *= share; }
#pragma omp critical(agj_fine_log)
                fprintf(stderr, "[fine transfer step] solid group %d: share %.9g, %zu initial new source reversals, "
                        "%zu metric regressions, %zu seam failures; %s\n",
                        (int)g, share, first_bad, first_metric, first_seams, accepted ? "accepted" : "proxy gates refused");
            }
            if (!accepted) {
                free(sd); free(sh); verdict = "source_transfer"; ss->refused_distortion++; rc = 0;
                retry_uncut = allow_cuts && px.cut && px.cut->cuts;
                goto done;
            }
        }
        if (fib_on) agj_fibre_measure(&px, px.uvn, &fib_w1, &fib_in1, &fib_deg1);
        for (size_t k = 0; k < n; k++) {
            AsmChart *ch = run->charts+charts[k]; if (!ch->placed_uv) continue;
            uint8_t *across_f = NULL;                        /* (v11) per face: an edge across a cut link, in the layout before the move */
            if (px.cut && px.cut->cuts && cutmask && charts[k] >= n_source && ch->nf) {
                across_f = calloc(ch->nf, 1); if (!across_f) { free(sd); free(sh); goto done; }
                for (size_t t = 0; t < ch->nf; t++) {
                    const int32_t *f = ch->faces+3*t;
                    for (int e = 0; e < 3 && !across_f[t]; e++)
                        across_f[t] = (uint8_t)agj_segment_crosses_cut(&px, cutmask, ch->placed_uv+2*(size_t)f[e], ch->placed_uv+2*(size_t)f[(e+1)%3]);
                }
            }
            if (cdisp && charts[k] < n_source) {             /* (relax pilot) the same completed field as validated */
                agj_solid_chart_disp(arena, &px, state, P, sd, sh, tol, ch, 1, cdisp, cbranch, NULL);
                for (size_t v = 0; v < 2*ch->nv; v++) ch->placed_uv[v] += cdisp[v];
            } else
            for (size_t v = 0; v < ch->nv; v++) {
                double p[2] = {ch->placed_uv[2*v], ch->placed_uv[2*v+1]}, d[2];
                agj_solid_disp(&px, state, P, sd, sh, tol, ch->xyz+3*v, p, d);
                ch->placed_uv[2*v] += d[0]; ch->placed_uv[2*v+1] += d[1];
            }
            ss->vertices_moved += ch->nv;
            if (across_f) {                                  /* a fill or growth face across a cut: dropped */
                size_t w = 0; double lost = 0;
                for (size_t t = 0; t < ch->nf; t++) {
                    const int32_t *f = ch->faces+3*t;
                    if (across_f[t]) {
                        const float *a = ch->xyz+3*(size_t)f[0], *b = ch->xyz+3*(size_t)f[1], *c = ch->xyz+3*(size_t)f[2];
                        double e[3], dd[3], cr[3];
                        for (int q = 0; q < 3; q++) { e[q] = (double)b[q]-a[q]; dd[q] = (double)c[q]-a[q]; }
                        for (int q = 0; q < 3; q++) cr[q] = e[(q+1)%3]*dd[(q+2)%3]-e[(q+2)%3]*dd[(q+1)%3];
                        lost += .5*sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]); px.cut->dropped++;
                        continue;
                    }
                    if (w != t) memcpy(ch->faces+3*w, f, 3*sizeof *f);
                    w++;
                }
                ch->nf = w; ch->area3d = fmax(0, ch->area3d-lost);
                free(across_f);
            }
        }
        free(sd); free(sh);
    }
    /* (v8h) the spanned holes' membranes ARE the fill, in the new layout: an opened trail closed by one surface now -- left
     * to the next round, the growth of both its sides met in it as interleaved fingers over the same papyrus (gj24-gj26:
     * combs of slits, own folds 0.20-0.23%).  A face whose new layout strays past ASM_SOLID_FILL_SIGMA from an isometry
     * (a trail only partly opened) stays open for the next flatten.  Owned by the group's first source chart. */
    if (mem && agj_emit_membranes(&px, state, P, px.uvn, charts, n, n_source, mem, ss)) goto done;
    emitted = 1;
    verdict = alpha < 1 ? "solved_partial" : "solved"; ss->solved++; ss->partial += alpha < 1; ss->energy_before += e0; ss->energy_after += e1; ss->bad_before += bad0; ss->bad_after += bad1;
    ss->max_move = fmax(ss->max_move, worst); rc = 0;
done:
    if (retry_uncut && rc == 0) {                        /* (v11) the cut solve refused: the same group once more, uncut */
        if (cones_log && px.cut) {
#pragma omp critical(agj_solid_log)
            fprintf(cones_log, "%d,%d,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%d,%s\n", round, (int)g, px.cut->cones, px.cut->cuts, px.cut->branches,
                    px.cut->links, px.cut->copies, px.cut->dropped, slits, lscm, "cut_refused");
        }
        ss->cut_retries++;
        agj_proxy_free(&px); free(base); free(cell_face); free(cones); free(cutmask); free(cone_def); free(welds);
        Arena_restore(arena, mark);
        return agj_solid_group(arena, run, charts, n, n_source, g, hash, ct, round, NULL, groups_log, fev, fibre_log, cones_log, ss, mem, 0, guard_index);
    }
    if (rc == 0 && mem && !emitted && px.nf && spanned) {   /* (v11) a refused solve: the membranes at the layout as it was */
        double before = ss->membrane_area;
        if (agj_emit_membranes(&px, state, P, px.uv0, charts, n, n_source, mem, ss)) rc = -1;
        else { ss->membrane_unsolved += ss->membrane_area-before; emitted = 1; }
    }
    if (rc == 0) {
        ss->groups++; ss->nodes += px.nv; ss->faces += px.nf; ss->cut_faces += cut; ss->holes += holes; ss->holes_spanned += spanned;
        ss->holes_guarded += guarded_h; ss->holes_dark += dark_h;
        if (fib_on) {                                    /* (v11) the fibre term's measure of this group (weighted sums) */
            double in1 = fib_in1 >= 0 ? fib_in1 : fib_in0, deg1 = fib_deg1 >= 0 ? fib_deg1 : fib_deg0;
            ss->fib_groups++; ss->fib_w += fib_w0; ss->fib_in0 += fib_w0*fib_in0; ss->fib_in1 += fib_w0*in1;
            ss->fib_deg0 += fib_w0*fib_deg0; ss->fib_deg1 += fib_w0*deg1; ss->fib_turn += fib_w0*fabs(turn);
            if (fibre_log) {
#pragma omp critical(agj_solid_log)
                fprintf(fibre_log, "%d,%d,%.3f,%.1f,%.4f,%.4f,%.2f,%.2f,%s\n", round, (int)g, turn*57.29577951308232, fib_w0, fib_in0, in1,
                        fib_deg0, deg1, verdict);
            }
        }
        if (px.cut || slits) {                           /* (v11) the cone cuts' ledger */
            size_t nc = px.cut ? px.cut->cones : 0, ncu = px.cut ? px.cut->cuts : 0, nl = px.cut ? px.cut->links : 0;
            size_t ncp = px.cut ? px.cut->copies : 0, nd = px.cut ? px.cut->dropped : 0, nbr = px.cut ? px.cut->branches : 0;
            ss->cones += nc; ss->cuts += ncu; ss->cut_links += nl; ss->cut_copies += ncp; ss->cut_dropped += nd; ss->slits += slits;
            ss->cut_rewrites += px.cut ? px.cut->rewrites : 0; ss->cut_branches += nbr;
            if (px.cut) { ss->cone_def += px.cut->first_def; ss->cone_score += px.cut->first_score; }
            if (cones_log) {
#pragma omp critical(agj_solid_log)
                fprintf(cones_log, "%d,%d,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%d,%s\n", round, (int)g, nc, ncu, nbr, nl, ncp, nd, slits, lscm, verdict);
            }
        }
        if (!px.nf && !strcmp(verdict, "too_small")) ss->small++;
        if (groups_log) {
#pragma omp critical(agj_solid_log)
            fprintf(groups_log, "%d,%d,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%.6g,%.6g,%.1f,%.1f,%ld,%ld,%.2f,%s,%.3f,%.4f\n", round, (int)g, n,
                    px.nv, px.nf, cut, holes, spanned, guarded_h, dark_h, e0, e1, bad0, bad1, ob, oa, worst, verdict, ves_clock_sec()-t0, alpha);
        }
    }
    agj_proxy_free(&px); free(base); free(cell_face); free(cones); free(cutmask); free(cone_def); free(welds);
    Arena_restore(arena, mark);
    ss->seconds += ves_clock_sec()-t0;
    return rc;
}

/* the round's hash (every laid-out surface by its group; the charts left out absorbable) -- the grow phase's and, after
 * the joins, the solid pass's guard.  compact (2026-11-28): 1 when the hash takes no more points (the SOLID pass's two),
 * so it is compacted into bucket order now; the round's own hash takes the fill's points first (alf_grow_all compacts it
 * after that merge, before the growth). */
static int agj_hash_build(const AsmRun *run, const int32_t *piece_of, const size_t *group, size_t n_source, ApgHash *hash,
                          int compact)
{
    size_t nc = run->n_charts, expect = 0, nr = 0;
    apg_hash_free(hash);
    for (size_t c = 0; c < nc; c++) if (run->charts[c].xyz) expect += run->charts[c].nv;
    /* (2026-11-28, an entire scroll) the arrays are allocated once at the points' size; the buckets stay sized by `expect`
     * (the same keys and chains), and the sealed hash is compacted into bucket order.  (gw4, 2026-11-29) the points as runs
     * in the order the serial build added them -- every registered piece chart's (its group, its layout point, grown when
     * an earlier round's fill or growth: its folds at SELF_UV_GROWN), then the unregistered source charts' (absorbable,
     * no layout point) -- built in parallel by apg_hash_build_runs, bit for bit the serial build */
    for (size_t c = 0; c < nc; c++) {
        const AsmChart *ch = run->charts+c;
        if ((piece_of[c] >= 0 && AsmChart_registered(ch)) || (c < n_source && !AsmChart_registered(ch) && ch->xyz)) nr++;
    }
    ApgRun *runs = (ApgRun *)malloc((nr ? nr : 1)*sizeof *runs);
    if (!runs) return -1;
    size_t k = 0;
    for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c)) {
        const AsmChart *ch = run->charts+c;
        runs[k].chart = ch; runs[k].xyz = ch->xyz; runs[k].nv = ch->nv; runs[k].piece = (int32_t)group[piece_of[c]];
        runs[k].grown = (uint8_t)(c >= n_source); k++;
    }
    for (size_t c = 0; c < n_source; c++) if (!AsmChart_registered(run->charts+c) && run->charts[c].xyz) {
        const AsmChart *ch = run->charts+c;
        runs[k].chart = NULL; runs[k].xyz = ch->xyz; runs[k].nv = ch->nv; runs[k].piece = APG_ABSORBABLE; runs[k].grown = 0; k++;
    }
    int rc = k == nr ? apg_hash_build_runs(hash, expect+1, ASM_GROW_HASH_CELL, runs, nr, compact, alf_threads()) : -1;
    free(runs);
    return rc;
}

/* ---- the non-rigid join (v7) ---------------------------------------------------------------------------------------
 * The user: "if we now have meshes that can be joined post-growth round ... join them. we should in this case obviously
 * prune the overlap and then make them behave nicely, and probably at that point just re-parameterize them after a
 * join".  Two grown pieces meet along fronts whose layouts disagree non-rigidly (each growth drifted from an isometry its
 * own way: on the 4x5x5 the rigid fits of the fronts had rms p50 6 vox, p75 14), so a rigid join refuses most of them.
 * agj_flex_join re-parameterizes both pieces around the seam: windows of ASM_GJ_FLEX_WINDOW_VOX past the records, each
 * a proxy (agj_proxy_build: the source fixed; a clipped window side fixed too, so the solve stays local), the other's
 * moved by the rigid fit; one joint SLIM with the records as seam rows -- a node of one proxy onto a point in a face of
 * the other, both ways, as the layer assembly's witness rows; the rows past ASM_GJ_FLEX_DROP x the median residual
 * dropped once (at most ASM_JOIN_TRIM of them) and the solve repeated.  Gates: the rows' rms within ASM_GJ_FLEX_RMS_VOX
 * and their 90th percentile within the seam bound ASM_JOIN_RMS_VOX; the windows' area outside the isometry band
 * ASM_GJ_FLEX_BAND grown by at most ASM_GJ_FLEX_BAD_FRAC of the smaller window; the caller then checks the overlap.
 * WHOLE (v9a): a pair the windowed join and the contact zones refuse -- the records' rigid fit too far to start a window
 * from (gj33: 39 of the 4x5x5's refused pairs, thousands of records each, rms 12-64 vox), the window's rigid rest laid
 * over the other group, or the window too small to absorb the seam's drift -- is joined over BOTH WHOLE GROUPS: proxies
 * without a window (ASM_GJ_WHOLE_TARGET_NODES each), every node free (the source too, as the solid pass), one joint SLIM
 * of ASM_GJ_WHOLE_ITERS with the same seam rows, a's rigid part taken out (a keeps its place), the same gates over the
 * whole groups.  Two layouts of one sheet that drifted apart along a long contact (each growth's own small stretch) close;
 * two layers that touch do not: their rows fight the metric, or the caller's overlap test refuses them. */
typedef struct AgjFlex {
    size_t rows, dropped, nodes_a, nodes_b; double rms, p90, bad_before, bad_after, window_area, seconds, t_build; int ok;
    double t_slim, t_factor, t_extend; size_t max_unknowns;
    const char *verdict;
} AgjFlex;

typedef struct AgjTarget { int32_t node; double u, v; } AgjTarget;
static int agj_target_cmp(const void *x, const void *y)
{ int32_t a = ((const AgjTarget *)x)->node, b = ((const AgjTarget *)y)->node; return (a > b)-(a < b); }
static int agj_double_cmp(const void *x, const void *y) { double a = *(const double *)x, b = *(const double *)y; return (a > b)-(a < b); }

/* the proxy node nearest a layout point within ASM_GJ_FLEX_REACH_CELLS rings of its grid node; -1 none */
static int32_t agj_proxy_nearest(const AgjProxy *px, const double p[2])
{
    double x = (p[0]-px->u0)/px->c, y = (p[1]-px->v0)/px->c; long ci = lround(x), cj = lround(y), reach = ASM_GJ_FLEX_REACH_CELLS;
    int32_t best = -1; double bd = INFINITY;
    for (long dj = -reach; dj <= reach; dj++) for (long di = -reach; di <= reach; di++) {
        long i = ci+di, j = cj+dj;
        if (i < 0 || j < 0 || i >= (long)px->W || j >= (long)px->H) continue;
        int32_t v = px->vid[(size_t)j*px->W+(size_t)i]; if (v < 0) continue;
        double r = ((double)i-x)*((double)i-x)+((double)j-y)*((double)j-y);
        if (r < bd) { bd = r; best = v; }
    }
    return best;
}

/* a seam row's residual (vox) over the two proxies' solved layouts (vertices of b after a's) */
static double agj_row_residual(const AlaRow *r, const AgjProxy *pa, const AgjProxy *pb)
{
    double ru = 0, rv = 0;
    for (int q = 0; q < 4; q++) {
        size_t v = (size_t)r->v[q]; const double *uv = v < pa->nv ? pa->uvn+2*v : pb->uvn+2*(v-pa->nv);
        ru += r->c[q]*uv[0]; rv += r->c[q]*uv[1];
    }
    return hypot(ru, rv);
}

/* The non-rigid join of the charts cb (group b) onto ca (group a), records qa / qb (n, current frames), t the rigid fit
 * of b's frame into a's.  fx->ok: pa / pb hold the solved proxies with their displacements (pb's relative to t of its
 * start, a function of b's own layout).  Returns -1 on allocation failure only; the caller frees pa / pb. */
static int agj_flex_join(Arena_T arena, const AsmRun *run, const size_t *ca, size_t na, const size_t *cb, size_t nb, size_t n_source,
                         const double *chart_box, AgjTriIndex *tri_index, const double *qa, const double *qb, size_t n, const AgjMotion *t, AgjProxy *pa,
                         AgjProxy *pb, AgjFlex *fx, int whole)
{
    double started = ves_clock_sec(); int rc = -1;
    /* A proposal owns all its seam witnesses and line-search scratch. The
     * returned proxies own heap storage; no arena pointer escapes this call.
     * Keeping the whole-join witnesses until the end of a million-pair round
     * made worker memory grow with every attempted join. */
    Arena_Mark proposal_mark = Arena_save(arena);
    memset(fx, 0, sizeof *fx); memset(pa, 0, sizeof *pa); memset(pb, 0, sizeof *pb); fx->verdict = "flex_small";
    AgjTarget *tg = NULL; AlaRow *rows = NULL; double *res = NULL, *sorted = NULL, *base_b = NULL;
    double *pin_a = NULL, *pin_b = NULL;
    AgjMotion solve_frame = agj_identity(); double solve_energy_before = 0;
    double wa[4] = {INFINITY, -INFINITY, INFINITY, -INFINITY}, wb[4] = {INFINITY, -INFINITY, INFINITY, -INFINITY};
    for (size_t i = 0; i < n; i++) {
        wa[0] = fmin(wa[0], qa[2*i]); wa[1] = fmax(wa[1], qa[2*i]); wa[2] = fmin(wa[2], qa[2*i+1]); wa[3] = fmax(wa[3], qa[2*i+1]);
        wb[0] = fmin(wb[0], qb[2*i]); wb[1] = fmax(wb[1], qb[2*i]); wb[2] = fmin(wb[2], qb[2*i+1]); wb[3] = fmax(wb[3], qb[2*i+1]);
    }
    for (int q = 0; q < 4; q++) { double s = (q%2 ? 1 : -1)*ASM_GJ_FLEX_WINDOW_VOX; wa[q] += s; wb[q] += s; }
    /* the windows' cell: ASM_GJ_PROXY_VOX, coarser past ASM_GJ_FLEX_TARGET_NODES (v7d: the 21^3's slowest attempts, 100-156 s,
     * were 400k-node windows of fronts spread over a whole region) */
    double h = agj_proxy_cell_for(fmax((wa[1]-wa[0])*(wa[3]-wa[2]), (wb[1]-wb[0])*(wb[3]-wb[2])), ASM_GJ_FLEX_TARGET_NODES);
    if (whole) {                                                   /* (v9a) each group whole: its area, its layout box's cells */
        double area[2] = {0, 0}, box_area[2] = {0, 0};
        for (int s = 0; s < 2; s++) {
            const size_t *cs = s ? cb : ca; size_t ns = s ? nb : na; double b[4] = {INFINITY, -INFINITY, INFINITY, -INFINITY};
            for (size_t k = 0; k < ns; k++) {
                area[s] += run->charts[cs[k]].area3d;
                if (chart_box) {
                    const double *x = chart_box+4*cs[k];
                    b[0] = fmin(b[0], x[0]); b[1] = fmax(b[1], x[1]); b[2] = fmin(b[2], x[2]); b[3] = fmax(b[3], x[3]);
                }
            }
            if (b[1] > b[0] && b[3] > b[2]) box_area[s] = (b[1]-b[0])*(b[3]-b[2]);
        }
        h = agj_proxy_cell_for(fmax(area[0], area[1]), ASM_GJ_WHOLE_TARGET_NODES);
        h = fmax(h, sqrt(fmax(box_area[0], box_area[1])/ASM_GJ_WHOLE_MAX_CELLS));   /* a sparse group's grid stays bounded */
    }
    double t_build0 = ves_clock_sec();
    if (agj_proxy_build(run, ca, na, n_source, h, whole ? NULL : wa, chart_box, tri_index, pa, NULL, !whole) ||
        agj_proxy_build(run, cb, nb, n_source, h, whole ? NULL : wb, chart_box, tri_index, pb, NULL, !whole)) goto done;
    fx->t_build = ves_clock_sec()-t_build0;                           /* (v9u) */
    if (!pa->nf || !pb->nf) { rc = 0; goto done; }
    fx->nodes_a = pa->nv; fx->nodes_b = pb->nv;
    double bad_b0 = 0, area_b0 = 0;
    if (t->m) bad_b0 = agj_proxy_bad_area(pb, pb->uv0, ASM_GJ_FLEX_BAND, &area_b0);   /* (v8g) before the re-winding */
    for (size_t v = 0; v < pb->nv; v++) agj_apply(t, pb->uv0+2*v, pb->uvn+2*v);   /* b into a's frame by the fit */
    if (t->m) for (size_t q = 0; q < pb->nf; q++) {                 /* reflected: its faces wound again counter-clockwise */
        int32_t x = pb->faces[3*q+1]; pb->faces[3*q+1] = pb->faces[3*q+2]; pb->faces[3*q+2] = x;
    }
    tg = malloc((n ? n : 1)*sizeof *tg); rows = malloc(2*(n ? n : 1)*sizeof *rows);
    res = malloc(2*(n ? n : 1)*sizeof *res); sorted = malloc(2*(n ? n : 1)*sizeof *sorted);
    base_b = malloc(2*pb->nv*sizeof *base_b);
    if (!tg || !rows || !res || !sorted || !base_b) goto done;
    memcpy(base_b, pb->uvn, 2*pb->nv*sizeof *base_b);
    if (whole) {
        pin_a = malloc(2*pa->nv*sizeof *pin_a); pin_b = malloc(2*pb->nv*sizeof *pin_b);
        if (!pin_a || !pin_b) goto done;
    }
    /* the seam rows: dir 0 a node of b onto a's faces, dir 1 a node of a onto b's (in b's own frame: barycentric weights
     * hold under the rigid motion) */
    size_t n_rows = 0; AgjMotion ti = agj_inverse(t);
    for (int dir = 0; dir < 2; dir++) {
        const AgjProxy *S = dir ? pa : pb, *O = dir ? pb : pa; const double *qs = dir ? qa : qb, *qo = dir ? qb : qa;
        const AgjMotion *R = dir ? &ti : t; size_t m = 0, offS = dir ? 0 : pa->nv, offO = dir ? pa->nv : 0;
        for (size_t i = 0; i < n; i++) {
            double p[2] = {qs[2*i], qs[2*i+1]}; int32_t node = agj_proxy_nearest(S, p); if (node < 0) continue;
            double off[2] = {S->uv0[2*(size_t)node]-p[0], S->uv0[2*(size_t)node+1]-p[1]};
            double ox = R->m ? -off[0] : off[0], oy = off[1];      /* the motion's linear part, its reflection too (v8g) */
            tg[m].node = node; tg[m].u = qo[2*i]+R->c*ox-R->s*oy; tg[m].v = qo[2*i+1]+R->s*ox+R->c*oy; m++;
        }
        qsort(tg, m, sizeof *tg, agj_target_cmp);
        for (size_t i = 0; i < m;) {
            size_t j = i; double su = 0, sv = 0;
            while (j < m && tg[j].node == tg[i].node) { su += tg[j].u; sv += tg[j].v; j++; }
            double p[2] = {su/(double)(j-i), sv/(double)(j-i)}; int32_t v3[3]; double lam[3];
            if (agj_proxy_locate(O, p, v3, lam) == 0) {
                AlaRow *r = rows+n_rows++;
                r->v[0] = (int32_t)(offS+(size_t)tg[i].node); r->c[0] = 1;
                for (int q = 0; q < 3; q++) { r->v[q+1] = (int32_t)(offO+(size_t)v3[q]); r->c[q+1] = -lam[q]; }
                r->w = .5*h*h;
            }
            i = j;
        }
    }
    if (n_rows < ASM_GJ_FLEX_MIN_ROWS) {
        static int told = 0;
        if (told < 6) {                                            /* the first few, for the record of why */
            told++;
            fprintf(stderr, "[grow join] flex rows: %zu of %zu records -> %zu rows; a's proxy %zu nodes over [%.1f, %.1f] x [%.1f, %.1f] "
                            "(cell %.1f), b's %zu over [%.1f, %.1f] x [%.1f, %.1f]; first record a (%.1f, %.1f) b (%.1f, %.1f)\n",
                    n_rows, n, n_rows, pa->nv, pa->u0, pa->u0+pa->c*(double)pa->W, pa->v0, pa->v0+pa->c*(double)pa->H, pa->c, pb->nv,
                    pb->u0, pb->u0+pb->c*(double)pb->W, pb->v0, pb->v0+pb->c*(double)pb->H, qa[0], qa[1], qb[0], qb[1]);
        }
        fx->verdict = "flex_rows"; rc = 0; goto done;
    }
    AgjProxy *two[2] = {pa, pb}; AlaSlimStats ss; int solved = 0;
    for (int pass = 0; pass < 2; pass++) {
        if (whole) { memcpy(pin_a, pa->uvn, 2*pa->nv*sizeof *pin_a); memcpy(pin_b, pb->uvn, 2*pb->nv*sizeof *pin_b); }
        int fail = agj_slim(arena, two, 2, rows, n_rows, whole ? ASM_GJ_WHOLE_ITERS : ASM_GJ_FLEX_ITERS, &ss, &solved, NULL);
        solve_energy_before = ss.energy_before;
        fx->t_slim += ss.seconds; fx->t_factor += ss.first_factor_s+ss.factor_s;
        if (ss.unknowns > fx->max_unknowns) fx->max_unknowns = ss.unknowns;
        if (fail) goto done;
        if (solved != 1) { fx->verdict = solved == 2 ? "flex_fixed" : "flex_solve"; rc = 0; goto done; }
        for (size_t r = 0; r < n_rows; r++) res[r] = agj_row_residual(rows+r, pa, pb);
        if (pass) break;
        memcpy(sorted, res, n_rows*sizeof *sorted); qsort(sorted, n_rows, sizeof *sorted, agj_double_cmp);
        double cut = fmax(ASM_GJ_FLEX_DROP*sorted[n_rows/2], ASM_GJ_FLEX_DROP_MIN_VOX); size_t kept = 0;
        for (size_t r = 0; r < n_rows; r++) if (res[r] <= cut) rows[kept++] = rows[r];
        fx->dropped = n_rows-kept;
        if ((double)fx->dropped > ASM_JOIN_TRIM*(double)n_rows) { fx->verdict = "flex_outliers"; rc = 0; goto done; }
        if (!fx->dropped) break;
        n_rows = kept;
    }
    fx->rows = n_rows;
    if (whole) {                                                   /* (v9a) a's rigid part out of both: a keeps its place */
        double *a2 = malloc(4*pa->nv*sizeof *a2); if (!a2) goto done;
        for (size_t v = 0; v < pa->nv; v++) {
            a2[2*v] = pa->uv0[2*v]; a2[2*v+1] = pa->uv0[2*v+1]; a2[2*(pa->nv+v)] = pa->uvn[2*v]; a2[2*(pa->nv+v)+1] = pa->uvn[2*v+1];
        }
        AgjMotion m = agj_procrustes(a2, a2+2*pa->nv, pa->nv), mi = agj_inverse(&m);
        solve_frame = m;
        free(a2);
        for (int s = 0; s < 2; s++) {
            AgjProxy *p = s ? pb : pa;
            for (size_t v = 0; v < p->nv; v++) { double q[2]; agj_apply(&mi, p->uvn+2*v, q); p->uvn[2*v] = q[0]; p->uvn[2*v+1] = q[1]; }
        }
    }
    {
        double s2 = 0; for (size_t r = 0; r < n_rows; r++) s2 += res[r]*res[r];
        memcpy(sorted, res, n_rows*sizeof *sorted); qsort(sorted, n_rows, sizeof *sorted, agj_double_cmp);
        fx->rms = sqrt(s2/(double)n_rows); fx->p90 = sorted[(size_t)floor(0.9*(double)(n_rows-1))];
    }
    if (fx->rms > ASM_GJ_FLEX_RMS_VOX || fx->p90 > ASM_JOIN_RMS_VOX) { fx->verdict = "flex_rms"; rc = 0; goto done; }
    {
        double ta = 0, tb = 0;
        fx->bad_before = agj_proxy_bad_area(pa, pa->uv0, ASM_GJ_FLEX_BAND, &ta)+
                         (t->m ? bad_b0 : agj_proxy_bad_area(pb, pb->uv0, ASM_GJ_FLEX_BAND, &tb));
        if (t->m) tb = area_b0;
        fx->bad_after = agj_proxy_bad_area(pa, pa->uvn, ASM_GJ_FLEX_BAND, NULL)+agj_proxy_bad_area(pb, pb->uvn, ASM_GJ_FLEX_BAND, NULL);
        fx->window_area = fmin(ta, tb);
        if (fx->bad_after-fx->bad_before > ASM_GJ_FLEX_BAD_FRAC*fx->window_area) { fx->verdict = "flex_distortion"; rc = 0; goto done; }
    }
    {
        double start = ves_clock_sec(); int fail = agj_proxy_extend(pa, NULL) || agj_proxy_extend(pb, base_b);
        fx->t_extend += ves_clock_sec()-start; if (fail) goto done;
    }
    if (whole) {
        pa->c1 = pb->c1 = agj_relax_level > 0;           /* (relax pilot) its source transfer and commit by the C1 field */
        AgjFineSeams source_seams;
        agj_fine_seams_new(arena,run,n_source,ca,na,cb,nb,&source_seams);
        double share = 1; size_t first_bad = 0, first_metric = 0, first_seams = 0; int accepted = 0;
        for (int attempt = 0; attempt <= ASM_SOLID_ALPHA_STEPS; attempt++) {
            AgjFineStats fa = {0}, fb = {0};
            agj_fine_group(arena, run, ca, na, n_source, NULL, pa, &source_seams, &fa);
            agj_fine_group(arena, run, cb, nb, n_source, t, pb, &source_seams, &fb);
            agj_fine_seams_check(&source_seams,&fa);
            if ((!agj_fine_failed(&fa) || agj_fine_within_budget(&fa)) && (!agj_fine_failed(&fb) || agj_fine_within_budget(&fb))) {
                if (agj_fine_failed(&fa) || agj_fine_failed(&fb)) {      /* (relax pilot) within the round's budget */
#pragma omp atomic
                    agj_relax_fine_budgeted++;
                }
                accepted = 1; break;
            }
            if (!attempt) { first_bad = fa.new_bad+fb.new_bad;
                first_metric = fa.metric_new_bad+fa.metric_worsened+fa.metric_invalid+fa.charts_regressed+
                               fb.metric_new_bad+fb.metric_worsened+fb.metric_invalid+fb.charts_regressed;
                first_seams = fa.seams_regressed+fa.seams_unmeasured+fa.seams_external; }
            if (!ASM_GJ_FINE_TRANSFER_GUARD) { accepted = 1; break; }
            double step = attempt ? .5 : fmin(fa.limited ? fa.step : 1, fb.limited ? fb.step : 1);
            if (step >= 1) step = .5; /* a metric/seam refusal need not approach an orientation singularity */
            if (fa.nonfinite || fb.nonfinite || fa.metric_invalid || fb.metric_invalid || fa.seams_unmeasured || fa.seams_external ||
                !(step > 0 && step < 1) || attempt == ASM_SOLID_ALPHA_STEPS) {
                agj_fine_report("whole_a", na ? (int32_t)ca[0] : -1, &fa);
                agj_fine_report("whole_b", nb ? (int32_t)cb[0] : -1, &fb); break;
            }
            for (int side = 0; side < 2; side++) {
                AgjProxy *p = side ? pb : pa; const double *base_uv = side ? base_b : pa->uv0;
                for (size_t v = 0; v < 2*p->nv; v++) p->uvn[v] = base_uv[v]+step*(p->uvn[v]-base_uv[v]);
                for (size_t v = 0; v < 2*p->W*p->H; v++) p->disp[v] = (float)(step*p->disp[v]);
            }
            share *= step;
        }
        if (accepted && share < 1) {
            size_t cap = pa->nv > pb->nv ? pa->nv : pb->nv;
            double *scratch = ARENA_ALLOC(arena, 2*cap*sizeof *scratch);
            double before = solve_energy_before;
            double after = agj_proxy_frame_energy(pa, pa->uvn, pin_a, &solve_frame, scratch);
            after += agj_proxy_frame_energy(pb, pb->uvn, pin_b, &solve_frame, scratch); double s2 = 0;
            for (size_t r = 0; r < n_rows; r++) {
                double now = agj_row_residual(rows+r, pa, pb); res[r] = now; s2 += now*now;
                after += ASM_LAYER_SEAM_WEIGHT*rows[r].w*now*now;
            }
            memcpy(sorted, res, n_rows*sizeof *sorted); qsort(sorted, n_rows, sizeof *sorted, agj_double_cmp);
            fx->rms = sqrt(s2/(double)n_rows); fx->p90 = sorted[(size_t)floor(.9*(double)(n_rows-1))];
            fx->bad_after = agj_proxy_bad_area(pa, pa->uvn, ASM_GJ_FLEX_BAND, NULL)+agj_proxy_bad_area(pb, pb->uvn, ASM_GJ_FLEX_BAND, NULL);
            accepted = isfinite(after) && after < before && fx->rms <= ASM_GJ_FLEX_RMS_VOX && fx->p90 <= ASM_JOIN_RMS_VOX &&
                       fx->bad_after-fx->bad_before <= ASM_GJ_FLEX_BAD_FRAC*fx->window_area;
#pragma omp critical(agj_fine_log)
            fprintf(stderr, "[fine transfer step] whole charts %zu/%zu: share %.9g, %zu initial new source reversals, "
                    "%zu metric regressions, %zu source seam failures, join RMS %.6g p90 %.6g; %s\n",
                    na ? ca[0] : 0, nb ? cb[0] : 0, share, first_bad, first_metric, first_seams,
                    fx->rms, fx->p90, accepted ? "accepted" : "proxy gates refused");
        }
        if (!accepted) { fx->verdict = "source_transfer"; rc = 0; goto done; }
    }
    pa->solved = pb->solved = 1; fx->ok = 1; fx->verdict = "flex_ok"; rc = 0;
done:
    fx->seconds = ves_clock_sec()-started;
    free(tg); free(rows); free(res); free(sorted); free(base_b); free(pin_a); free(pin_b);
    Arena_restore(arena, proposal_mark);
    return rc;
}

/* cells (ASM_JOIN_CELL_VOX) moved by t (nullable) and a proxy's displacement (a function of the unmoved position) */
static int agj_cells_moved(const AgjCells *in, const AgjMotion *t, const AgjProxy *px, AgjCells *out)
{
    const double h = ASM_JOIN_CELL_VOX; size_t n = in->n; out->n = 0;
    if (out->cap < n) {
        int64_t *k = realloc(out->k, n*sizeof *k); if (!k) return -1;
        out->k = k; out->cap = n;
    }
    long ln = (long)n, i = 0;
#pragma omp parallel for schedule(static) num_threads(alf_threads()) if(n >= AGJ_PAR_MIN)
    for (i = 0; i < ln; i++) {                                    /* (v9u) on the team, each key in its input slot */
        double p[2] = {((double)agj_key_i(in->k[i])+0.5)*h, ((double)agj_key_j(in->k[i])+0.5)*h}, q[2] = {p[0], p[1]}, d[2];
        if (t) agj_apply(t, p, q);
        agj_proxy_disp(px, p, d);
        out->k[i] = agj_key((long)floor((q[0]+d[0])/h), (long)floor((q[1]+d[1])/h));
    }
    out->n = n;
    agj_cells_unique(out); return 0;
}

/* (v9t2) a group's cell points moved as agj_cells_moved moves its cells (the 3-D points travel with them); only (when
 * `only` is not null) those landing on a key of `only` */
static int agj_pts_moved(const AgjCellPts *in, const AgjMotion *t, const AgjProxy *px, const AgjCells *only, AgjCellPts *out)
{
    const double h = ASM_JOIN_CELL_VOX; size_t n = in ? in->n : 0, m = 0; out->n = 0;
    if (!n) return agj_pts_unique(out);
    int64_t *key = malloc(n*sizeof *key); uint8_t *keep = malloc(n);
    if (!key || !keep) { free(key); free(keep); return -1; }
    long ln = (long)n, i = 0;
#pragma omp parallel for schedule(static) num_threads(alf_threads()) if(n >= AGJ_PAR_MIN)
    for (i = 0; i < ln; i++) {                                    /* (v9u) on the team; the rows kept in order below */
        double p[2] = {((double)agj_key_i(in->k[i])+0.5)*h, ((double)agj_key_j(in->k[i])+0.5)*h}, q[2] = {p[0], p[1]}, d[2];
        if (t) agj_apply(t, p, q);
        agj_proxy_disp(px, p, d);
        key[i] = agj_key((long)floor((q[0]+d[0])/h), (long)floor((q[1]+d[1])/h));
        keep[i] = (uint8_t)(!only || agj_cells_has(only, key[i]));
    }
    for (size_t k = 0; k < n; k++) m += (size_t)keep[k];
    if (out->cap < m) {
        int64_t *nk = realloc(out->k, m*sizeof *nk); if (!nk) { free(key); free(keep); return -1; } out->k = nk;
        float *np = realloc(out->p, 3*m*sizeof *np); if (!np) { free(key); free(keep); return -1; } out->p = np;
        out->cap = m;
    }
    for (size_t k = 0; k < n; k++) if (keep[k]) {
        out->k[out->n] = key[k]; for (int d = 0; d < 3; d++) out->p[3*out->n+(size_t)d] = in->p[3*k+(size_t)d];
        out->n++;
    }
    free(key); free(keep);
    return agj_pts_unique(out);
}

/* the charts of group g (registered, with a piece) */
/* (2026-10-27, join_fast_v1) the join round's member index: each piece's charts in chart order (start/list) and each group's
 * pieces from its root (gnext), so a group's charts are listed in its own size -- the scan below visited every chart of the
 * run (1.43M on the 0358 32^3 round 1) twice per proposal and again per non-rigid try.  agj_join_round sets it for its own
 * lifetime (its gnext is kept by the merges); start NULL elsewhere. */
typedef struct AgjMemberIndex { const size_t *gnext, *start, *list; } AgjMemberIndex;
static AgjMemberIndex agj_member_index;

/* (2026-10-27, join_fast_v1) the run's intrachart cut relations by chart (start[n_charts+1], list in relation order), for the
 * transactions' material maps (AgjContactOpt; AsmField_material_map_rels); agj_join_round sets it for its own lifetime, as
 * agj_member_index.  The join step adds and changes no relation. */
typedef struct AgjCutIndex { const size_t *start, *list; } AgjCutIndex;
static AgjCutIndex agj_cut_index;

/* -1 where AsmField_material_map refuses whatever the charts (a cut relation off the run's charts, or between two) */
static int agj_cut_index_build(const AsmRun *run, size_t **start, size_t **list)
{
    size_t nc = run->n_charts, n = 0;
    *list = NULL; *start = calloc(nc+1, sizeof **start);
    if (!*start) return -1;
    for (size_t i = 0; i < run->n_rels; i++) {
        const AsmRelation *r = run->rels+i;
        if (!(r->continuity & ASM_CONT_INTRACHART_CUT)) continue;
        if (r->a < 0 || r->a != r->b || (size_t)r->a >= nc) return -1;
        (*start)[r->a+1]++; n++;
    }
    for (size_t c = 0; c < nc; c++) (*start)[c+1] += (*start)[c];
    size_t *fill = malloc((nc ? nc : 1)*sizeof *fill); *list = malloc((n ? n : 1)*sizeof **list);
    if (!fill || !*list) { free(fill); return -1; }
    memcpy(fill, *start, nc*sizeof *fill);
    for (size_t i = 0; i < run->n_rels; i++)
        if (run->rels[i].continuity & ASM_CONT_INTRACHART_CUT) (*list)[fill[run->rels[i].a]++] = i;
    free(fill);
    return 0;
}

static int agj_size_order(const void *a, const void *b) { size_t x = *(const size_t *)a, y = *(const size_t *)b; return (x > y)-(x < y); }

static size_t agj_members(const AsmRun *run, const int32_t *piece_of, const size_t *group, size_t g, size_t *out)
{
    size_t m = 0;
    const AgjMemberIndex *ix = &agj_member_index;
    if (ix->start && ix->gnext && ix->list) {
        for (size_t p = g; p != SIZE_MAX; p = ix->gnext[p])
            for (size_t k = ix->start[p]; k < ix->start[p+1]; k++)
                if (AsmChart_registered(run->charts+ix->list[k])) out[m++] = ix->list[k];
        if (ASM_GJ_MEMBERS_SORTED && m > 1) qsort(out, m, sizeof *out, agj_size_order);   /* the scan's chart order (optional:
                                                                       * every reader is order-free; a giant group's sort per pair was the tail) */
        return m;
    }
    for (size_t c = 0; c < run->n_charts; c++)
        if (piece_of[c] >= 0 && group[piece_of[c]] == g && AsmChart_registered(run->charts+c)) out[m++] = c;
    return m;
}

typedef struct AgjStats {
    size_t pairs, considered, joined, refused_few, refused_rms, refused_mirror, refused_unimodal, refused_short,
           refused_overlap, refused_parallel, same_group, inconsistent, flex_tried, flex_joined, rigid_joined, stale, zone_joined, mirror_joined,
           whole_tried, whole_joined, memo_skipped, trim_joined, trim_faces, waves, waves_single;
    double flex_seconds, whole_seconds, trim_area;
    double t_join, t_prep, t_eval, t_eval_single, t_merge, t_merge_move, t_merge_cells, t_merge_pts, t_merge_records,
           t_try_build, t_try_cells, t_try_trim;     /* (v9u) the join step's wall (s) by part, its tries' CPU by part */
    double t_try_slim, t_try_factor, t_try_extend; size_t max_unknowns;
} AgjStats;

/* (2026-10-27, join_fast_v1) the join step's pair CPU by stage, one round's: NOT in AgjStats, whose layout is part of the
 * checkpoint header's ABI (a bench resumes another engine's checkpoint).  Summed in the merges (sequential), reported with the
 * round's join step line. */
typedef struct AgjProfile {
    double proposal, flex, whole, members, contact, material;
    double local, copy, map, tree, base, group, check;            /* (join_fast_v1) the contact transactions by part */
    size_t evaluated, checked, rigid_checked, contact_charts, all_charts, rigid_first, swapped, tx_team;
} AgjProfile;
static AgjProfile agj_prof;
/* (2026-10-27, join_fast_v1) ASM_GJ_CONTACT_MOVING and ASM_GJ_TX_TEAM_MAX as variables, so the selftests run both ways */
static int agj_gj_contact_moving = ASM_GJ_CONTACT_MOVING;
static int agj_tx_team_max = ASM_GJ_TX_TEAM_MAX;

static void agj_prof_report(int round, const AgjStats *js)
{
    const AgjProfile *p = &agj_prof;
    fprintf(stderr, "[grow join] round %d: pair CPU by stage (s): proposals %.1f (non-rigid solves %.1f, whole %.1f), member lists %.1f, "
                    "contact transactions %.1f (%zu of %zu charts held, local for rigid joins: %d), material checks %.1f; %zu pairs "
                    "evaluated, %zu final transactions (%zu rigid), %zu rigid-first joins proposed\n", round, p->proposal, p->flex,
            p->whole, p->members, p->contact, p->contact_charts, p->all_charts, ASM_GJ_LOCAL_CONTACT, p->material, p->evaluated,
            p->checked, p->rigid_checked, p->rigid_first);
    fprintf(stderr, "[grow join] round %d: contact transactions by part (s): local selection %.1f, copies %.1f, material maps %.1f, "
                    "trees %.1f, baseline walks %.1f, moves %.1f, trial walks %.1f; %zu run alone on the team (moving side only %d, "
                    "cut index %d)\n", round, p->local, p->copy, p->map, p->tree, p->base, p->group, p->check, p->tx_team,
            agj_gj_contact_moving, ASM_GJ_CUT_INDEX);
    if (js)   /* the step's wall so far: waves (evaluations) against merges, by part */
        fprintf(stderr, "[grow join] round %d: wall so far: %zu waves, evaluations %.1f s, merges %.1f s (charts %.1f, records %.1f, cells %.1f, "
                        "points %.1f); %zu joined (%zu rigid merges moved a into b, the smaller)\n", round, js->waves, js->t_eval,
                js->t_merge, js->t_merge_move, js->t_merge_records, js->t_merge_cells, js->t_merge_pts, js->joined, p->swapped);
}

/* every record side in group g moved: by t (nullable) and then a proxy's displacement (nullable; a function of the
 * unmoved position).  side 0 the a side, 1 the b side. */
static void agj_records_move(ApgFronts *fr, const size_t *group, size_t g, const AgjMotion *t, const AgjProxy *px)
{
    long n = (long)fr->n, i = 0;
#pragma omp parallel for schedule(static) num_threads(alf_threads()) if(fr->n >= AGJ_PAR_MIN)
    for (i = 0; i < n; i++) {                                     /* (v9u) on the team: each record its own */
        ApgFront *f = fr->f+i;
        for (int side = 0; side < 2; side++) {
            int32_t piece = side ? f->b : f->a; if (piece < 0 || group[piece] != g) continue;
            float *u = side ? &f->ub : &f->ua, *v = side ? &f->vb : &f->va;
            double p[2] = {*u, *v}, q[2] = {p[0], p[1]}, d[2] = {0, 0};
            if (t) agj_apply(t, p, q);
            if (px) agj_proxy_disp(px, p, d);
            *u = (float)(q[0]+d[0]); *v = (float)(q[1]+d[1]);
        }
    }
}

/* (2026-10-27, join_fast_v1) agj_records_move over group g's own records: g's pieces (gnext from its root) and each piece's
 * records (pr_start / pr_list, a record listed under both its pieces); the side whose piece is the listing piece moves, so a
 * record with both sides in g moves each once, as the scan moved them.  The scan visited every record of the round per merge
 * (225,685,447 on the 0306B 32^3 round 1). */
static void agj_records_move_group(ApgFronts *fr, const size_t *gnext, const size_t *pr_start, const uint32_t *pr_list, size_t g,
                                   const AgjMotion *t, const AgjProxy *px)
{
    for (size_t p = g; p != SIZE_MAX; p = gnext[p])
        for (size_t k = pr_start[p]; k < pr_start[p+1]; k++) {
            ApgFront *f = fr->f+pr_list[k];
            for (int side = 0; side < 2; side++) {
                int32_t piece = side ? f->b : f->a; if (piece < 0 || (size_t)piece != p) continue;
                float *u = side ? &f->ub : &f->ua, *v = side ? &f->vb : &f->va;
                double q0[2] = {*u, *v}, q[2] = {q0[0], q0[1]}, d[2] = {0, 0};
                if (t) agj_apply(t, q0, q);
                if (px) agj_proxy_disp(px, q0, d);
                *u = (float)(q[0]+d[0]); *v = (float)(q[1]+d[1]);
            }
        }
}

/* One pair's evaluation (agj_join_round, parallel within a wave of pairs on distinct groups): the fits, the non-rigid
 * join, the rigid gates -- nothing moves.  action: 0 refused, 1 non-rigid merge (xa, xb, ca2, cb2 hold it), 2 rigid. */
enum { AGJ_R_NONE, AGJ_R_FEW, AGJ_R_RMS, AGJ_R_MIRROR, AGJ_R_UNIMODAL, AGJ_R_SHORT, AGJ_R_OVERLAP, AGJ_R_LOOP, AGJ_R_LOOP_BAD,
       AGJ_R_PARALLEL /* (v11i) the other group runs beside this one: the next wrap, no join */ };
typedef struct AgjEval {
    size_t k, ga, gb, n_all, over, b_cells; int32_t pa, pb;
    double rms, rms_m, dv, dd, ddisp, extent; AgjMotion t; AgjFlex fx, wf; AgjProxy xa, xb; AgjCells ca2, cb2;
    int action, refused, tried_flex, zone_join, zones_tried, mirror_join, tried_whole, whole_join; const char *verdict;
    AgjCells sa2, sb2, drop_a, drop_b; size_t over_conflict; int trim;   /* (v9t) the source cells moved; the cells to trim */
    double t_build, t_cells, t_trim;                       /* elapsed spans of this pair */
    double t_proposal, t_members, t_contact, t_material;   /* (join_fast_v1) the pair's stages (agj_prof) */
    double t_local, t_copy, t_map, t_tree, t_base, t_group, t_check;   /* (join_fast_v1) its contact transaction by part */
    size_t contact_charts, all_charts; int checked, rigid_first;   /* (join_fast_v1) the final transaction's charts of all;
                                                                    * it ran; the rigid join proposed before any solve */
    int tx_team;                                           /* (join_fast_v1) the transaction ran alone, on the team */
    double t_slim, t_factor, t_extend; size_t max_unknowns;
    double layer_share, layer_off;                         /* (v11i) the parallel-layer test: records with the other group off the plane, median offset */
} AgjEval;

typedef struct AgjWorker {
    Arena_T arena; size_t *mem_a, *mem_b; double *qa, *qb, *scratch, *za, *zb; int32_t *zone; AgjCells seam, zseam;
    AgjCells seam_b;                                      /* (join_fast_v1) the seam band in b's frame (agj_overlap_small) */
    AgjTriIndex *tri_index;                               /* chart-local, disjoint groups in each wave */
    const ApgHash *hash;                                   /* (v11i) the round's surfaces by group, for the parallel-layer test (nullable) */
    ApgEvidence evidence;                                /* private chunk handles for fine material observations */
} AgjWorker;

static void agj_eval_free(AgjEval *e)
{
    agj_proxy_free(&e->xa); agj_proxy_free(&e->xb); free(e->ca2.k); free(e->cb2.k);
    memset(&e->ca2, 0, sizeof e->ca2); memset(&e->cb2, 0, sizeof e->cb2);
    free(e->sa2.k); free(e->sb2.k); free(e->drop_a.k); free(e->drop_b.k);
    memset(&e->sa2, 0, sizeof e->sa2); memset(&e->sb2, 0, sizeof e->sb2);
    memset(&e->drop_a, 0, sizeof e->drop_a); memset(&e->drop_b, 0, sizeof e->drop_b);
    e->over_conflict = 0; e->trim = 0;
}

static int agj_f64_order(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y)-(x < y); }

/* (v11i) the points of `piece` within r of q in the surface hash, up to cap of them (their xyz into out); the count found */
static size_t agj_hash_gather(const ApgHash *h, const double q[3], double r, int32_t piece, float *out, size_t cap)
{
    long a0 = (long)floor((q[0]-r)/h->cell), a1 = (long)floor((q[0]+r)/h->cell);
    long b0 = (long)floor((q[1]-r)/h->cell), b1 = (long)floor((q[1]+r)/h->cell);
    long c0 = (long)floor((q[2]-r)/h->cell), c1 = (long)floor((q[2]+r)/h->cell);
    size_t n = 0;
    for (long a = a0; a <= a1 && n < cap; a++) for (long b = b0; b <= b1 && n < cap; b++) for (long c = c0; c <= c1 && n < cap; c++) {
        size_t end = 0; for (size_t i = apg_hash_range(h, apg_cell_key(h, a, b, c), &end); i != SIZE_MAX && n < cap; i = apg_hash_step(h, i, end)) {
            if (h->piece[i] != piece) continue;
            const float *p = h->xyz+3*i;
            double d2 = (p[0]-q[0])*(p[0]-q[0])+(p[1]-q[1])*(p[1]-q[1])+(p[2]-q[2])*(p[2]-q[2]);
            if (d2 > r*r) continue;
            for (int d = 0; d < 3; d++) out[3*n+(size_t)d] = p[d];
            n++;
        }
    }
    return n;
}

/* (v11i) the unit normal of a point cloud: the eigenvector of its covariance's smallest eigenvalue (cyclic Jacobi on 3 x 3).
 * -1 with fewer than 3 points or a degenerate cloud. */
static int agj_pca_normal(const float *pts, size_t n, double nrm[3])
{
    if (n < 3) return -1;
    double m[3] = {0, 0, 0}, a[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, v[3][3];
    for (size_t k = 0; k < n; k++) for (int d = 0; d < 3; d++) m[d] += pts[3*k+(size_t)d];
    for (int d = 0; d < 3; d++) m[d] /= (double)n;
    for (size_t k = 0; k < n; k++) {
        double e[3] = {pts[3*k]-m[0], pts[3*k+1]-m[1], pts[3*k+2]-m[2]};
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) a[i][j] += e[i]*e[j];
    }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) v[i][j] = i == j;
    for (int sweep = 0; sweep < 16; sweep++) {
        if (fabs(a[0][1])+fabs(a[0][2])+fabs(a[1][2]) < 1e-12*(fabs(a[0][0])+fabs(a[1][1])+fabs(a[2][2])+1e-300)) break;
        for (int p = 0; p < 2; p++) for (int q = p+1; q < 3; q++) {
            if (fabs(a[p][q]) < 1e-300) continue;
            double theta = (a[q][q]-a[p][p])/(2*a[p][q]), t = (theta >= 0 ? 1 : -1)/(fabs(theta)+sqrt(theta*theta+1)), c = 1/sqrt(t*t+1), s = t*c;
            for (int k = 0; k < 3; k++) { double akp = a[k][p], akq = a[k][q]; a[k][p] = c*akp-s*akq; a[k][q] = s*akp+c*akq; }
            for (int k = 0; k < 3; k++) { double apk = a[p][k], aqk = a[q][k]; a[p][k] = c*apk-s*aqk; a[q][k] = s*apk+c*aqk; }
            for (int k = 0; k < 3; k++) { double vkp = v[k][p], vkq = v[k][q]; v[k][p] = c*vkp-s*vkq; v[k][q] = s*vkp+c*vkq; }
        }
    }
    int lo = a[1][1] < a[0][0] ? 1 : 0; if (a[2][2] < a[lo][lo]) lo = 2;
    int hi = a[1][1] > a[0][0] ? 1 : 0; if (a[2][2] > a[hi][hi]) hi = 2;
    if (!(a[hi][hi] > 1e-9)) return -1;
    double l = 0; for (int d = 0; d < 3; d++) { nrm[d] = v[d][lo]; l += nrm[d]*nrm[d]; }
    if (!(l > 1e-18)) return -1;
    l = sqrt(l); for (int d = 0; d < 3; d++) nrm[d] /= l;
    return 0;
}

/* (v11i) A pair whose other group runs BESIDE this one -- the next wrap pressed against it, not a neighbour piece of the
 * same sheet.  At the records (the contact), the other group's surface points within ASM_JOIN_PARALLEL_REACH_VOX lie
 * mostly OFF the plane of this group's surface (median |offset| >= ASM_JOIN_PARALLEL_OFF_VOX); a same-sheet neighbour's
 * points at its seam lie ON it.  Measured on the 4x5x5 (2026-10-23): every pair the SLIM joins refused for rms /
 * whole_stacked was such a layer (50-70% of the other group 4-16 vox beside this one, a CT trough between), and on the
 * 21^3 those refusals took 94% of the join step's 19 CPU-h of solves.  Up to 192 records sampled evenly: for each, this
 * group's points within 2 cells give the plane (PCA), the other group's within REACH the offsets.  share = of the records
 * with enough of the other group near them, those off the plane; off = the median of their median offsets.  1 = a
 * parallel layer (the solves are skipped; verdict "parallel_layer").  Not for a mirrored fit: a fold's two layers are
 * parallel too and join through the mirror path. */
static int agj_parallel_layer(const ApgHash *h, const AgjCellPts *pts_a, const double *qa, size_t n, size_t ga, size_t gb,
                              double *share_out, double *off_out)
{
    enum { CAP = 96, SAMPLES = 192 };
    const double hcell = ASM_JOIN_CELL_VOX, reach = ASM_JOIN_PARALLEL_REACH_VOX;
    float pts[3*CAP]; double offs[CAP], med[SAMPLES]; size_t judged = 0, with = 0, parallel = 0, m = 0;
    size_t step = n > SAMPLES ? (n+SAMPLES-1)/SAMPLES : 1;
    *share_out = 0; *off_out = 0;
    if (!h || !pts_a || !pts_a->n) return 0;
    for (size_t i = 0; i < n && m < SAMPLES; i += step) {
        int64_t key = agj_key((long)floor(qa[2*i]/hcell), (long)floor(qa[2*i+1]/hcell));
        long at = agj_pts_find(pts_a, key); if (at < 0) continue;
        double p[3] = {pts_a->p[3*at], pts_a->p[3*at+1], pts_a->p[3*at+2]}, nrm[3];
        size_t na = agj_hash_gather(h, p, 2*hcell, (int32_t)ga, pts, CAP);
        if (na < 6 || agj_pca_normal(pts, na, nrm)) continue;
        judged++;
        size_t nb = agj_hash_gather(h, p, reach, (int32_t)gb, pts, CAP);
        if (nb < 3) continue;
        with++;
        for (size_t k = 0; k < nb; k++) offs[k] = fabs((pts[3*k]-p[0])*nrm[0]+(pts[3*k+1]-p[1])*nrm[1]+(pts[3*k+2]-p[2])*nrm[2]);
        qsort(offs, nb, sizeof *offs, agj_f64_order);
        med[m++] = offs[nb/2];
        if (offs[nb/2] >= ASM_JOIN_PARALLEL_OFF_VOX) parallel++;
    }
    if (with) *share_out = (double)parallel/(double)with;
    if (m) { qsort(med, m, sizeof *med, agj_f64_order); *off_out = med[m/2]; }
    return judged >= ASM_JOIN_PARALLEL_MIN_RECORDS && 4*with >= judged && *share_out >= ASM_JOIN_PARALLEL_SHARE;
}

static const int agj_trim_overlap = ASM_GJ_TRIM_OVERLAP;   /* v9t: a variable, so the tests are not constants */
static size_t agj_moved_overlap(const AgjCells *ca2, const AgjCells *cb2, const AgjCells *seam);

/* (v9t) The overlap of a join that the groups' provisional material makes; (v9t2) only where it shows the SAME papyrus.
 * e->ca2 / e->cb2: both groups' covered cells in the joined frame (a's moved by xa, b's by t then xb; null = no motion).
 * Every overlap cell (b's on a's, off the seam) is a duplicate when the two sides' 3-D points there lie within
 * ASM_GJ_TRIM_DUP_VOX and not both are source: its provisional copy goes -- b's (drop_b), or a's where b has source
 * (drop_a).  Any other overlap cell (two layers in one layout, or source on both sides) is a CONFLICT; past
 * ASM_JOIN_OVERLAP_FRAC of small of them -> 0, the join refuses as in v9s; else 1.  Without points (tc->pts null) every
 * overlap cell is a conflict.  -1 on allocation failure. */
static int agj_trim_test(const AgjTrimCtx *tc, size_t ga, size_t gb, const AgjMotion *t, const AgjProxy *xa, const AgjProxy *xb,
                         const AgjCells *seam, size_t small, AgjEval *e)
{
    if (!agj_trim_overlap || !tc || !tc->src) return 0;
    AgjCells over = {0}; AgjCellPts pa = {0}, pb = {0}; int rc = -1; size_t conflicts = 0;
    for (size_t i = 0; i < e->cb2.n; i++)
        if (agj_cells_has(&e->ca2, e->cb2.k[i]) && !agj_cells_has(seam, e->cb2.k[i]) && agj_cells_push(&over, e->cb2.k[i])) goto out;
    if (agj_cells_moved(tc->src+ga, NULL, xa, &e->sa2) || agj_cells_moved(tc->src+gb, t, xb, &e->sb2)) goto out;
    if (tc->pts && (agj_pts_moved(tc->pts+ga, NULL, xa, &over, &pa) || agj_pts_moved(tc->pts+gb, t, xb, &over, &pb))) goto out;
    e->drop_a.n = e->drop_b.n = 0;
    for (size_t i = 0; i < over.n; i++) {
        int64_t key = over.k[i];
        int a_src = agj_cells_has(&e->sa2, key), b_src = agj_cells_has(&e->sb2, key), dup = 0;
        long ia = tc->pts ? agj_pts_find(&pa, key) : -1, ib = tc->pts ? agj_pts_find(&pb, key) : -1;
        if (ia >= 0 && ib >= 0) {
            double d2 = 0;
            for (int d = 0; d < 3; d++) { double v = (double)pa.p[3*(size_t)ia+(size_t)d]-(double)pb.p[3*(size_t)ib+(size_t)d]; d2 += v*v; }
            dup = d2 <= ASM_GJ_TRIM_DUP_VOX*ASM_GJ_TRIM_DUP_VOX;
        }
        if (!dup || (a_src && b_src)) { conflicts++; continue; }
        if (agj_cells_push(b_src ? &e->drop_a : &e->drop_b, key)) goto out;
    }
    e->over_conflict = conflicts;
    rc = (double)conflicts <= ASM_JOIN_OVERLAP_FRAC*(double)small ? 1 : 0;
    agj_cells_unique(&e->drop_a); agj_cells_unique(&e->drop_b);
out:
    free(over.k); agj_pts_free(&pa); agj_pts_free(&pb);
    return rc;
}

/* (v9t) A join's trim at the merge: among charts[0..n), the provisional ones' (index >= n_source) faces whose layout
 * centroid lies in a drop cell go (their vertices stay; the export keeps only used vertices).  Counts into js. */
static void agj_trim_apply(AsmRun *run, const size_t *charts, size_t n, size_t n_source, const AgjCells *drop, AgjStats *js)
{
    if (!drop->n) return;
    const double h = ASM_JOIN_CELL_VOX;
    for (size_t m = 0; m < n; m++) {
        if (charts[m] < n_source) continue;
        AsmChart *ch = run->charts+charts[m]; if (!ch->nf || !ch->placed_uv) continue;
        size_t kept = 0;
        for (size_t t = 0; t < ch->nf; t++) {
            const int32_t *f = ch->faces+3*t; double q[3][2];
            for (int a = 0; a < 3; a++) AsmChart_point(ch, (size_t)f[a], q[a]);
            double cx = (q[0][0]+q[1][0]+q[2][0])/3, cy = (q[0][1]+q[1][1]+q[2][1])/3;
            if (agj_cells_has(drop, agj_key((long)floor(cx/h), (long)floor(cy/h)))) {
                double e1[3], e2[3], cr[3];
                for (int d = 0; d < 3; d++) {
                    e1[d] = (double)ch->xyz[3*(size_t)f[1]+(size_t)d]-ch->xyz[3*(size_t)f[0]+(size_t)d];
                    e2[d] = (double)ch->xyz[3*(size_t)f[2]+(size_t)d]-ch->xyz[3*(size_t)f[0]+(size_t)d];
                }
                cr[0] = e1[1]*e2[2]-e1[2]*e2[1]; cr[1] = e1[2]*e2[0]-e1[0]*e2[2]; cr[2] = e1[0]*e2[1]-e1[1]*e2[0];
                js->trim_faces++; js->trim_area += .5*sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
                continue;
            }
            if (kept != t) memcpy(ch->faces+3*kept, f, 3*sizeof *f);
            kept++;
        }
        ch->nf = kept;
    }
}

static const int agj_join_mirror = ASM_JOIN_MIRROR;   /* v8g: a variable, so the tests are not constants */
static int agj_gj_flex = ASM_GJ_FLEX;                  /* (join_fast_v1) the non-rigid and zone tries; the selftests set it */
static int agj_gj_whole = ASM_GJ_WHOLE;                /* v9a: the whole join; (relax pilot) on in relaxed rounds, targeted */
static int agj_whole_all = 0;                           /* (2026-11-01, flex2) VESUVIUS_GJ_WHOLE=1: whole joins in every round */
static int agj_relax_memo_level = -1;                   /* (relax pilot) the level the join memo's refusals were made at */

/* (2026-10-30) VESUVIUS_GJ_WHOLE_PER_ROUND=<n>: a relaxed round's whole-join budget instead of ASM_RELAX_WHOLE_PER_ROUND
 * (0 since pe22: the approved pe20z ran without whole joins).  PHerc0306B 32^3 pe18's first relaxed round: 20,704 whole tries, 83,757 CPU-s, 58 joins (2,293
 * rigid joins beside them), and every one of the 10,000 best-supported tries (>= 1,500 records, taken first) failed.
 * agj_whole_budget: v parsed as a count >= 0, else dflt. */
static size_t agj_whole_budget(const char *v, size_t dflt)
{
    if (!v) return dflt;
    char *end = NULL; long budget = strtol(v, &end, 10);
    return end != v && !*end && budget >= 0 ? (size_t)budget : dflt;
}

/* (2026-11-01, PHerc0358 fragmentation) VESUVIUS_GJ_FLEX=1 restores the join step's non-rigid (windowed SLIM) and contact-zone
 * tries that join_fast_v1 turned off (ASM_GJ_FLEX 0); =0 keeps them off; unset or anything else keeps ASM_GJ_FLEX.  Measured
 * 2026-11-01: the 10-24 grow-join gj11k2t built 0358's 100-200M vox^2 regions with them (its 412 joins of two groups of >= 1M
 * source vox^2: 397 non-rigid, 15 rigid), while pe20z's rigid-only rounds made 22 such joins in 4.2M evaluations.  The
 * measurement that turned them off (0306B, 14 non-rigid joins against 448 rigid) ran while ASM_GJ_JOIN_FIBRE refused ~all
 * non-rigid proposals.  Read once per grow-join run; the run restores the previous setting when it ends (the selftests set it
 * themselves).  agj_flex_switch: "1" -> 1, "0" -> 0, else dflt. */
static int agj_flex_switch(const char *v, int dflt)
{
    if (!v) return dflt;
    return !strcmp(v, "1") ? 1 : !strcmp(v, "0") ? 0 : dflt;
}

/* (2026-10-28, relax pilot) the round's relaxation (agj_relax_level, the whole join's switch and per-round budget), and its
 * tallies reset; VESUVIUS_RELAX_PILOT=0 keeps every round strict (the A/B control) */
static void agj_relax_set(int round)
{
    const char *v = getenv("VESUVIUS_RELAX_PILOT");
    agj_relax_level = agj_relax_level_for(round, !(v && !strcmp(v, "0")));
    agj_witness_round = round;
    agj_gj_whole = ASM_GJ_WHOLE || agj_relax_level > 0 || agj_whole_all;
    agj_relax_whole_left = agj_whole_all ? (size_t)ASM_GJ_WHOLE_SWITCH_BUDGET : (size_t)ASM_RELAX_WHOLE_PER_ROUND;   /* (flex2) */
    agj_relax_whole_left = agj_whole_budget(getenv("VESUVIUS_GJ_WHOLE_PER_ROUND"), agj_relax_whole_left);
    agj_relax_welded_groups = agj_relax_weld_rows = agj_relax_harmonic_charts = agj_relax_harmonic_vertices = 0;
    agj_relax_fine_budgeted = agj_relax_bad_budgeted = agj_relax_torn_weld_rows = agj_relax_torn_weld_rels = 0;
}

/* (relax pilot) one whole-join try from this round's budget: 1 granted, 0 deferred (the budget is spent) */
static int agj_relax_whole_take(void)
{
    int granted = 0;
#pragma omp critical(agj_relax_whole)
    {
        if (agj_relax_whole_left) { agj_relax_whole_left--; granted = 1; }
    }
    return granted;
}

/* the CONTACT ZONES of a pair's records (v7f): single-link clusters of the a side within ASM_JOIN_CLUSTER_VOX; zone[i] the
 * record's zone, numbered largest first; returns the number of zones */
static int agj_zones(const double *qa, size_t n, int32_t *zone, double *scratch)
{
    size_t *par = (size_t *)scratch;                              /* scratch holds 8n doubles: n size_t fit */
    for (size_t i = 0; i < n; i++) par[i] = i;
    const double L2 = ASM_JOIN_CLUSTER_VOX*ASM_JOIN_CLUSTER_VOX;
    for (size_t i = 0; i < n; i++) for (size_t j = i+1; j < n; j++) {
        double du = qa[2*i]-qa[2*j], dv = qa[2*i+1]-qa[2*j+1];
        if (du*du+dv*dv > L2) continue;
        size_t a = i, b = j;
        while (par[a] != a) a = par[a] = par[par[a]];
        while (par[b] != b) b = par[b] = par[par[b]];
        if (a != b) par[a > b ? a : b] = a < b ? a : b;
    }
    size_t *size = par+n; int nz = 0;
    for (size_t i = 0; i < n; i++) { size_t a = i; while (par[a] != a) a = par[a]; par[i] = a; size[i] = 0; }
    for (size_t i = 0; i < n; i++) size[par[i]]++;
    /* number the roots largest first */
    for (size_t i = 0; i < n; i++) zone[i] = -1;
    for (;;) {
        size_t best = SIZE_MAX, bs = 0;
        for (size_t i = 0; i < n; i++) if (par[i] == i && size[i] > bs && zone[i] < 0) { bs = size[i]; best = i; }
        if (best == SIZE_MAX) break;
        zone[best] = nz++;
        if (nz > 64) break;
    }
    for (size_t i = 0; i < n; i++) zone[i] = zone[par[i]];
    return nz;
}

/* the seam band of records q (a side, n): their cells (ASM_JOIN_CELL_VOX) dilated by ASM_JOIN_SEAM_BAND_VOX */
static int agj_seam_band(const double *q, size_t n, AgjCells *out)
{
    long band = (long)ceil(ASM_JOIN_SEAM_BAND_VOX/ASM_JOIN_CELL_VOX);
    out->n = 0;
    for (size_t i = 0; i < n; i++) {
        long ci = (long)floor(q[2*i]/ASM_JOIN_CELL_VOX), cj = (long)floor(q[2*i+1]/ASM_JOIN_CELL_VOX);
        for (long dj = -band; dj <= band; dj++) for (long di = -band; di <= band; di++) if (agj_cells_push(out, agj_key(ci+di, cj+dj))) return -1;
    }
    agj_cells_unique(out); return 0;
}

/* b's moved cells on a's moved cells, off the seam band */
static size_t agj_moved_overlap(const AgjCells *ca2, const AgjCells *cb2, const AgjCells *seam)
{
    size_t over = 0;
    for (size_t i = 0; i < cb2->n; i++) if (agj_cells_has(ca2, cb2->k[i]) && !agj_cells_has(seam, cb2->k[i])) over++;
    return over;
}

/* (v7f) The CONTACT ZONES of a pair whose whole record set does not join -- its rows disagree, no rigid fit of all of them
 * is near enough, or a reflection fits them better: the largest zones (agj_zones; >= ASM_JOIN_MIN_CORR records, at most
 * ASM_JOIN_MAX_ZONES) each tried alone, with its own rigid fit (never a reflection), its own seam band and the non-rigid
 * join's gates.  Two pieces that touch in places no one layout reconciles still continue each other at one of them (the
 * others become cuts of the joined layout); the overlap test still refuses stacked material.  e->action 1 when one joins;
 * e->fx keeps the whole set's verdict otherwise.  -1 on allocation failure only. */
static int agj_zone_join(AgjWorker *w, const AsmRun *run, const int32_t *piece_of, size_t n_source, const size_t *group,
                         const AgjCells *cells, const AgjTrimCtx *tc, const double *chart_box, size_t n, size_t small, AgjEval *e)
{
    int nz = agj_zones(w->qa, n, w->zone, w->scratch);
    for (int z = 0; nz >= 2 && z < nz && z < ASM_JOIN_MAX_ZONES; z++) {
        size_t m = 0;
        for (size_t i = 0; i < n; i++) if (w->zone[i] == z) {
            w->za[2*m] = w->qa[2*i]; w->za[2*m+1] = w->qa[2*i+1]; w->zb[2*m] = w->qb[2*i]; w->zb[2*m+1] = w->qb[2*i+1]; m++;
        }
        if (m < ASM_JOIN_MIN_CORR) break;                            /* zones come largest first */
        AgjMotion tz, tzm; double rz = INFINITY, rzm = INFINITY;
        if (agj_fit(w->za, w->zb, m, 0, &tz, &rz, w->scratch)) continue;
        if (agj_fit(w->za, w->zb, m, 1, &tzm, &rzm, w->scratch)) rzm = INFINITY;
        if (rzm < rz) {                                               /* (v8g) a fold at this zone */
            if (!agj_join_mirror) continue;
            tz = tzm; rz = rzm;
        }
        if (rz > ASM_JOIN_FLEX_MAX_RMS_VOX) continue;
        if (agj_seam_band(w->za, m, &w->zseam)) return -1;
        e->tried_flex = 1; e->zones_tried++;
        size_t na = agj_members(run, piece_of, group, e->ga, w->mem_a), nb = agj_members(run, piece_of, group, e->gb, w->mem_b);
        AgjFlex fz; double spent = e->fx.seconds;
        if (agj_flex_join(w->arena, run, w->mem_a, na, w->mem_b, nb, n_source, chart_box, w->tri_index, w->za, w->zb, m, &tz, &e->xa, &e->xb, &fz, 0))
            return -1;
        e->t_build += fz.t_build;
        e->t_slim += fz.t_slim; e->t_factor += fz.t_factor; e->t_extend += fz.t_extend;
        if (fz.max_unknowns > e->max_unknowns) e->max_unknowns = fz.max_unknowns;
        if (fz.ok) {
            double tc0 = ves_clock_sec();
            if (agj_cells_moved(cells+e->ga, NULL, &e->xa, &e->ca2) || agj_cells_moved(cells+e->gb, &tz, &e->xb, &e->cb2)) return -1;
            size_t over = agj_moved_overlap(&e->ca2, &e->cb2, &w->zseam);
            e->t_cells += ves_clock_sec()-tc0;
            int fits = (double)over <= ASM_JOIN_OVERLAP_FRAC*(double)small;
            if (!fits) {                                              /* (v9t) only provisional material in the way? */
                double tt0 = ves_clock_sec();
                int tr = agj_trim_test(tc, e->ga, e->gb, &tz, &e->xa, &e->xb, &w->zseam, small, e);
                e->t_trim += ves_clock_sec()-tt0;
                if (tr < 0) return -1;
                fits = e->trim = tr;
            }
            if (fits) {
                e->fx = fz; e->fx.seconds += spent; e->fx.verdict = "flex_ok_zone"; e->t = tz; e->rms = rz; e->over = over;
                e->action = 1; e->zone_join = 1; e->mirror_join = tz.m; e->refused = AGJ_R_NONE;
                e->verdict = e->trim ? (tz.m ? "flex_joined_zone_mirror_trim" : "flex_joined_zone_trim")
                                     : (tz.m ? "flex_joined_zone_mirror" : "flex_joined_zone");
                return 0;
            }
        }
        e->fx.seconds = spent+fz.seconds;
        agj_eval_free(e);
    }
    return 0;
}

/* (2026-10-27, join_fast_v1) agj_overlap from the SMALLER group: b's cells moved by t onto a's off a's seam band (as before),
 * or -- when b has more cells -- a's cells moved by t's inverse onto b's, off b's seam band (its records' cells): the same
 * overlap up to the cells' rounding, at the smaller side's cost (the step's tail paired a giant b, its tens of millions of
 * cells re-keyed, with one small group a wave).  w->seam (a's frame) is built either way: the trim test reads it. */
static int agj_overlap_small(AgjWorker *w, const AgjCells *ca, const AgjCells *cb, const AgjMotion *t, size_t n, size_t *over)
{
    if (agj_seam_band(w->qa, n, &w->seam)) return -1;
    if (!ASM_GJ_OVERLAP_SMALL || cb->n <= ca->n) { *over = agj_overlap(ca, cb, t, &w->seam); return 0; }
    AgjMotion ti = agj_inverse(t);
    if (agj_seam_band(w->qb, n, &w->seam_b)) return -1;
    *over = agj_overlap(cb, ca, &ti, &w->seam_b);
    return 0;
}

/* The 'few' gate's record minimum for a pair whose smaller group covers `small` cells: ASM_JOIN_MIN_CORR_SCALE x sqrt(small),
 * clamped to [ASM_JOIN_MIN_CORR_SMALL, ASM_JOIN_MIN_CORR] (ASM_JOIN_SMALL_PIECES; else ASM_JOIN_MIN_CORR); the evidence
 * gates' AGJ_EV_EXTENT uses ASM_JOIN_EVIDENCE_MIN_RECORDS, AGJ_EV_CAP16 clamps it at ASM_JOIN_EVIDENCE_MIN_CORR_CAP. */
static size_t agj_min_corr(size_t small, int evidence)
{
    size_t min_corr = ASM_JOIN_MIN_CORR;
    if (ASM_JOIN_SMALL_PIECES) {
        double mc = ASM_JOIN_MIN_CORR_SCALE*sqrt((double)small);
        min_corr = (size_t)fmax((double)ASM_JOIN_MIN_CORR_SMALL, fmin((double)ASM_JOIN_MIN_CORR, mc));
    }
    if (evidence & AGJ_EV_EXTENT) min_corr = ASM_JOIN_EVIDENCE_MIN_RECORDS;
    if ((evidence & AGJ_EV_CAP16) && min_corr > ASM_JOIN_EVIDENCE_MIN_CORR_CAP) min_corr = ASM_JOIN_EVIDENCE_MIN_CORR_CAP;
    return min_corr;
}

static int agj_pair_eval_proposal(AgjWorker *w, const AsmRun *run, const int32_t *piece_of, size_t n_source, const size_t *group,
                         const ApgFronts *fr, const size_t *start, const AgjCells *cells, const AgjTrimCtx *tc,
                         const double *chart_box, AgjEval *e)
{
    size_t k = e->k, s0 = start[k], cap = ASM_JOIN_MAX_CORR;
    e->n_all = start[k+1]-s0; e->pa = fr->f[s0].a; e->pb = fr->f[s0].b; e->ga = group[e->pa]; e->gb = group[e->pb];
    e->rms = e->rms_m = INFINITY; e->t = agj_identity(); e->fx.verdict = "-"; e->wf.verdict = "-"; e->verdict = "joined";
    e->ddisp = e->extent = -1;
    e->trim = 0; e->over_conflict = 0;
    size_t n = e->n_all < cap ? e->n_all : cap;                   /* an even subsample of at most ASM_JOIN_MAX_CORR */
    for (size_t i = 0; i < n; i++) {
        const ApgFront *f = fr->f+s0+(e->n_all <= cap ? i : (i*e->n_all)/n);
        w->qa[2*i] = f->ua; w->qa[2*i+1] = f->va; w->qb[2*i] = f->ub; w->qb[2*i+1] = f->vb;
    }
    if (e->ga == e->gb) {                                          /* a loop: consistent within the seam bound? */
        double worst = 0;
        for (size_t i = 0; i < n; i++) worst = fmax(worst, hypot(w->qa[2*i]-w->qb[2*i], w->qa[2*i+1]-w->qb[2*i+1]));
        e->refused = worst > 2*ASM_JOIN_RMS_VOX ? AGJ_R_LOOP_BAD : AGJ_R_LOOP;
        e->verdict = worst > 2*ASM_JOIN_RMS_VOX ? "loop_inconsistent" : "loop"; return 0;
    }
    e->b_cells = cells[e->gb].n;
    size_t small = e->b_cells < cells[e->ga].n ? e->b_cells : cells[e->ga].n;
    /* (2026-10-24, the user: the size filter never removes pieces from attachment consideration -- nor may the join's record
     * minimum) the minimum seam records scale with the SMALLER piece: ASM_JOIN_MIN_CORR_SCALE * sqrt(its cells), clamped to
     * [ASM_JOIN_MIN_CORR_SMALL, ASM_JOIN_MIN_CORR]; = the old 40 at the old 40,000 vox^2 minimum piece (2,500 cells of 4 vox) */
    size_t min_corr = agj_min_corr(small, agj_evidence);   /* (2026-10-30: with AGJ_EV_EXTENT the extent decides below) */
    if (e->n_all < min_corr) { e->refused = AGJ_R_FEW; e->verdict = "few"; return 0; }
    AgjMotion tm;
    if (agj_fit(w->qa, w->qb, n, 0, &e->t, &e->rms, w->scratch)) { e->refused = AGJ_R_RMS; e->verdict = "fit"; return 0; }
    e->extent = agj_extent_vox(w->qa, n);
    if ((agj_evidence & AGJ_EV_EXTENT) && e->extent < ASM_JOIN_EVIDENCE_MIN_EXTENT_VOX) { e->refused = AGJ_R_FEW; e->verdict = "few_extent"; return 0; }
    if (agj_fit(w->qa, w->qb, n, 1, &tm, &e->rms_m, w->scratch)) e->rms_m = INFINITY;
    int mirror = e->rms_m < e->rms;
    /* (2026-10-28, relax pilot) the round's gates (agj_gate_*: the strict constants at level 0); a reflected fit better by under
     * ASM_RELAX_MIRROR_TIE of a proper fit within the gate is a tie (records near one line fit both): the proper fit goes on */
    const double gate_rms = agj_gate_rms(), gate_uv = agj_gate_uni_vox(), gate_ud = agj_gate_uni_deg(), gate_ov = agj_gate_overlap();
    if (mirror && agj_relax_level && e->rms <= gate_rms && e->rms_m >= ASM_RELAX_MIRROR_TIE*e->rms) mirror = 0;
    e->layer_share = 0; e->layer_off = 0;
    if (!(ASM_JOIN_PARALLEL_GATE || ASM_JOIN_PARALLEL_MEASURE)) { e->layer_share = -1; e->layer_off = -1; }   /* (join_fast_v1) */
    else if (!mirror && w->hash && tc && tc->pts) {     /* (v11j) measured for EVERY pair (v11im's gate flag short-circuited the
                                                         * measure itself: the 21^3 of 2026-10-23 ledgered 0 for all 22,924 pairs) */
        int layer = agj_parallel_layer(w->hash, tc->pts+e->ga, w->qa, n, e->ga, e->gb, &e->layer_share, &e->layer_off);
        if (ASM_JOIN_PARALLEL_GATE && layer) {
            e->refused = AGJ_R_PARALLEL; e->verdict = "parallel_layer"; return 0;   /* (v11i) the next wrap beside this one */
        }
    }
    /* (2026-10-27, join_fast_v1) RIGID FIRST: the proper fit within the seam bound, its thirds agreeing and its moved cells off
     * the other group's beyond the seam band -- the rigid join, no solve (the non-rigid tries below ran first for every pair
     * within ASM_JOIN_FLEX_MAX_RMS_VOX).  Otherwise the full order below decides, the rigid gates last as before. */
    int over_known = 0;                                           /* (join_fast_v1) e->over and w->seam of the proper fit */
    /* (relax pilot) the thirds: 0 agree, 1 disagree, 2 too short for 8 records a third -- judged by the rms gate alone when
     * relaxed (ASM_RELAX_SHORT; the thirds test re-imposed a 24-record minimum over the small-piece rule of 8) */
    int thirds = -1;
    if (!mirror && e->rms <= gate_rms) {
        thirds = agj_unimodal(w->qa, w->qb, n, &e->t, &e->dv, &e->dd, &e->ddisp, (size_t)(agj_evidence & AGJ_EV_THIRD3 ? ASM_JOIN_EVIDENCE_THIRD_MIN : 8),
                              w->scratch) ? 2 : agj_evidence & AGJ_EV_THIRDS ? (e->ddisp <= gate_uv ? 0 : 1) : (e->dv <= gate_uv && e->dd <= gate_ud ? 0 : 1);
        if (thirds == 2 && agj_relax_level && ASM_RELAX_SHORT) thirds = 0;
    }
    if (ASM_GJ_RIGID_FIRST && !mirror && e->rms <= gate_rms && thirds == 0) {
        double tc0 = ves_clock_sec();
        if (agj_overlap_small(w, cells+e->ga, cells+e->gb, &e->t, n, &e->over)) return -1;
        e->t_cells += ves_clock_sec()-tc0;
        if ((double)e->over <= gate_ov*(double)small) { e->action = 2; e->rigid_first = 1; return 0; }
        over_known = 1;
    }
    /* the non-rigid join (it re-parameterizes the seam) from each fit near enough to start from, the closer first: the
     * proper fit, and (v8g) the reflected one where mirror joins are on -- a FOLD (a crushed loop's two layers reach the
     * ribbon as mirror images), and a seam-only front (its records on one line) fits both equally, so only the overlap
     * test tells which side the other piece lies on.  Without mirror joins a better mirrored fit refuses (v6). */
    AgjMotion proper = e->t, cand[2]; double proper_rms = e->rms, crms[2]; int nc = 0;
    if (!agj_gj_flex) {}                                           /* (join_fast_v1) no non-rigid tries (ASM_GJ_FLEX) */
    else if (agj_join_mirror) {
        if (e->rms <= ASM_JOIN_FLEX_MAX_RMS_VOX) { cand[nc] = proper; crms[nc++] = e->rms; }
        if (e->rms_m <= ASM_JOIN_FLEX_MAX_RMS_VOX) { cand[nc] = tm; crms[nc++] = e->rms_m; }
        if (nc == 2 && crms[1] < crms[0]) { AgjMotion x = cand[0]; cand[0] = cand[1]; cand[1] = x; double y = crms[0]; crms[0] = crms[1]; crms[1] = y; }
    } else if (!mirror && e->rms <= ASM_JOIN_FLEX_MAX_RMS_VOX) { cand[nc] = proper; crms[nc++] = e->rms; }
    if (nc && agj_seam_band(w->qa, n, &w->seam)) return -1;
    for (int ci = 0; ci < nc; ci++) {
        e->tried_flex = 1;
        size_t na = agj_members(run, piece_of, group, e->ga, w->mem_a), nb = agj_members(run, piece_of, group, e->gb, w->mem_b);
        double spent = e->fx.seconds;
        if (agj_flex_join(w->arena, run, w->mem_a, na, w->mem_b, nb, n_source, chart_box, w->tri_index, w->qa, w->qb, n, cand+ci, &e->xa, &e->xb, &e->fx, 0))
            return -1;
        e->fx.seconds += spent; e->t_build += e->fx.t_build;
        e->t_slim += e->fx.t_slim; e->t_factor += e->fx.t_factor; e->t_extend += e->fx.t_extend;
        if (e->fx.max_unknowns > e->max_unknowns) e->max_unknowns = e->fx.max_unknowns;
        if (e->fx.ok) {
            double tc0 = ves_clock_sec();
            if (agj_cells_moved(cells+e->ga, NULL, &e->xa, &e->ca2) || agj_cells_moved(cells+e->gb, cand+ci, &e->xb, &e->cb2)) return -1;
            e->over = agj_moved_overlap(&e->ca2, &e->cb2, &w->seam);
            e->t_cells += ves_clock_sec()-tc0;
            int fits = (double)e->over <= ASM_JOIN_OVERLAP_FRAC*(double)small;
            if (!fits) {                                              /* (v9t) only provisional material in the way? */
                double tt0 = ves_clock_sec();
                int tr = agj_trim_test(tc, e->ga, e->gb, cand+ci, &e->xa, &e->xb, &w->seam, small, e);
                e->t_trim += ves_clock_sec()-tt0;
                if (tr < 0) return -1;
                fits = e->trim = tr;
            }
            if (fits) {
                e->t = cand[ci]; e->rms = crms[ci]; e->mirror_join = cand[ci].m;
                e->action = 1;
                e->verdict = e->trim ? (cand[ci].m ? "flex_joined_mirror_trim" : "flex_joined_trim")
                                     : (cand[ci].m ? "flex_joined_mirror" : "flex_joined");
                return 0;
            }
            e->fx.verdict = "flex_overlap";
        }
        agj_eval_free(e);
    }
    e->t = proper; e->rms = proper_rms;
    /* (v9a) the WHOLE join (agj_flex_join's header): both groups re-flattened together from the proper fit.  (relax pilot) in a
     * relaxed round only for a seam the rigid gates refused on its rms or its thirds, ASM_RELAX_WHOLE_MIN_RECORDS records at
     * least, from the round's budget (largest support first; the rest deferred to the next round, not refused) */
    if (agj_gj_whole && !mirror && n >= 2*ASM_JOIN_MIN_CORR && e->rms <= ASM_GJ_WHOLE_MAX_RMS_VOX &&
        ((!agj_relax_level && !agj_whole_all) ||                  /* (flex2) VESUVIUS_GJ_WHOLE=1: every round as relaxed ones */
         ((e->rms > gate_rms || thirds == 1) && e->n_all >= ASM_RELAX_WHOLE_MIN_RECORDS && agj_relax_whole_take()))) {
        if (agj_seam_band(w->qa, n, &w->seam)) return -1;
        /* (v9b) STACKED already as the rigid fit places them: two layers that touch, not one sheet -- no solve */
        const AgjCells *pre = agj_trim_overlap && tc && tc->src ? tc->src : cells;   /* (v9t) a stack of SOURCE */
        if ((double)agj_overlap(pre+e->ga, pre+e->gb, &e->t, &w->seam) > ASM_GJ_WHOLE_PRE_OVERLAP*(double)small) {
            e->wf.verdict = "whole_stacked"; goto zones;
        }
        e->tried_whole = 1;
        size_t na = agj_members(run, piece_of, group, e->ga, w->mem_a), nb = agj_members(run, piece_of, group, e->gb, w->mem_b);
        if (agj_flex_join(w->arena, run, w->mem_a, na, w->mem_b, nb, n_source, chart_box, w->tri_index, w->qa, w->qb, n, &e->t, &e->xa, &e->xb, &e->wf, 1))
            return -1;
        e->t_build += e->wf.t_build;
        e->t_slim += e->wf.t_slim; e->t_factor += e->wf.t_factor; e->t_extend += e->wf.t_extend;
        if (e->wf.max_unknowns > e->max_unknowns) e->max_unknowns = e->wf.max_unknowns;
        if (e->wf.ok) {
            double tc0 = ves_clock_sec();
            if (agj_cells_moved(cells+e->ga, NULL, &e->xa, &e->ca2) || agj_cells_moved(cells+e->gb, &e->t, &e->xb, &e->cb2)) return -1;
            e->over = agj_moved_overlap(&e->ca2, &e->cb2, &w->seam);
            e->t_cells += ves_clock_sec()-tc0;
            int fits = (double)e->over <= gate_ov*(double)small;
            if (!fits) {                                              /* (v9t) only provisional material in the way? */
                double tt0 = ves_clock_sec();
                int tr = agj_trim_test(tc, e->ga, e->gb, &e->t, &e->xa, &e->xb, &w->seam, small, e);
                e->t_trim += ves_clock_sec()-tt0;
                if (tr < 0) return -1;
                fits = e->trim = tr;
            }
            if (fits) {
                e->action = 1; e->whole_join = 1; e->refused = AGJ_R_NONE; e->verdict = e->trim ? "whole_joined_trim" : "whole_joined";
                return 0;
            }
            e->wf.verdict = "whole_overlap";
        }
        agj_eval_free(e);
    }
zones:
    /* (v7f) the contact zones, where the whole record set does not join through its rows */
    if (agj_gj_flex && n >= 2*ASM_JOIN_MIN_CORR && (mirror || e->rms > ASM_JOIN_FLEX_MAX_RMS_VOX || !strcmp(e->fx.verdict, "flex_outliers") ||
                                     !strcmp(e->fx.verdict, "flex_rms") || !strcmp(e->fx.verdict, "flex_rows"))) {
        if (agj_zone_join(w, run, piece_of, n_source, group, cells, tc, chart_box, n, small, e)) return -1;
        if (e->action) return 0;
    }
    if (mirror) { e->refused = AGJ_R_MIRROR; e->verdict = "mirror"; return 0; }
    /* the rigid join (v6) where the non-rigid one refused; (relax pilot) the round's gates, the thirds measured above (the same
     * proper fit: the tries between keep e->t) */
    if (e->rms > gate_rms) { e->refused = AGJ_R_RMS; e->verdict = "rms"; return 0; }
    if (thirds == 2) { e->refused = AGJ_R_SHORT; e->verdict = "short"; return 0; }
    if (thirds == 1) { e->refused = AGJ_R_UNIMODAL; e->verdict = "unimodal"; return 0; }
    double tc0 = ves_clock_sec();
    /* (join_fast_v1) also builds w->seam; rigid first measured it already at this motion when no try ran between */
    if (!(over_known && !agj_gj_flex && !agj_gj_whole) && agj_overlap_small(w, cells+e->ga, cells+e->gb, &e->t, n, &e->over)) return -1;
    e->t_cells += ves_clock_sec()-tc0;
    if ((double)e->over > gate_ov*(double)small) {
        int tr = 0;
        if (agj_trim_overlap) {                                       /* (v9t) only provisional material in the way? */
            double tt0 = ves_clock_sec();
            agj_eval_free(e);
            if (agj_cells_moved(cells+e->ga, NULL, NULL, &e->ca2) || agj_cells_moved(cells+e->gb, &e->t, NULL, &e->cb2)) return -1;
            tr = agj_trim_test(tc, e->ga, e->gb, &e->t, NULL, NULL, &w->seam, small, e);
            e->t_trim += ves_clock_sec()-tt0;
            if (tr < 0) return -1;
        }
        if (!tr) { e->refused = AGJ_R_OVERLAP; e->verdict = "overlap"; return 0; }
        e->trim = 1; e->verdict = "joined_trim";
    }
    e->action = 2; return 0;
}

/* (join_fast_v1) the round's records sorted by pair (agj_front_cmp) on the team: equal slices sorted at once, then merged in
 * pairs of runs, each merge on its own thread; the order is the sort's (agj_front_cmp orders every field, so any correct sort
 * gives the same array).  The single qsort took the prep's longest serial span after the support order. */
static int agj_front_sort(ApgFronts *fr)
{
    size_t n = fr->n, T = (size_t)alf_threads(), parts = 1;
    while (parts < T && parts < 64) parts *= 2;
    if (n < 2*AGJ_PAR_MIN || parts < 2) { qsort(fr->f, n, sizeof *fr->f, agj_front_cmp_total); return 0; }
    ApgFront *tmp = malloc(n*sizeof *tmp); size_t *cut = malloc((parts+1)*sizeof *cut);
    if (!tmp || !cut) { free(tmp); free(cut); return -1; }
    for (size_t k = 0; k <= parts; k++) cut[k] = (n*k)/parts;
    long lp = (long)parts, k = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(alf_threads())
    for (k = 0; k < lp; k++) qsort(fr->f+cut[k], cut[k+1]-cut[k], sizeof *fr->f, agj_front_cmp_total);
    ApgFront *src = fr->f, *dst = tmp;
    for (size_t width = 1; width < parts; width *= 2) {
        long lm = (long)(parts/(2*width)), m = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(alf_threads())
        for (m = 0; m < lm; m++) {
            size_t lo = cut[2*(size_t)m*width], mid = cut[(2*(size_t)m+1)*width], hi = cut[(2*(size_t)m+2)*width], i = lo, j = mid, o = lo;
            while (i < mid && j < hi) dst[o++] = agj_front_cmp_total(src+j, src+i) < 0 ? src[j++] : src[i++];
            while (i < mid) dst[o++] = src[i++];
            while (j < hi) dst[o++] = src[j++];
        }
        ApgFront *swap = src; src = dst; dst = swap;
    }
    if (src != fr->f) memcpy(fr->f, src, n*sizeof *fr->f);
    free(tmp); free(cut);
    return 0;
}

/* (join_fast_v1) the pairs' support, larger first, the pair index breaking ties (qsort; the join step is sequential here) */
static const double *agj_support_key;
static int agj_support_order(const void *x, const void *y)
{
    size_t a = *(const size_t *)x, b = *(const size_t *)y; double sa = agj_support_key[a], sb = agj_support_key[b];
    return sa != sb ? (sa < sb)-(sa > sb) : (a > b)-(a < b);
}

typedef struct AgjTileEnt { int64_t key; size_t k; } AgjTileEnt;   /* a box's tile, for agj_local_charts */
static int agj_tile_ent_order(const void *x, const void *y)
{
    const AgjTileEnt *a = x, *b = y;
    return a->key != b->key ? (a->key > b->key)-(a->key < b->key) : (a->k > b->k)-(a->k < b->k);
}

/* (2026-10-27, join_fast_v1) a RIGID join's contact transaction needs only the charts that can touch the other group once b
 * is moved: a's charts whose layout box comes within the contact reach of a b chart's box moved by t, and those b charts.  A
 * contact between the groups needs a face of each, and a rigid motion keeps every contact within a group (the same pairs and
 * areas before and after), so the transaction over these charts gives the full one's verdict.  The smaller side's boxes are
 * bucketed in 64-vox tiles and the larger side's probe them (each first against the smaller side's whole box).  The selected
 * charts are moved to the front of mem_a / mem_b in their order, *ka / *kb their counts.  Arena scratch (the caller's mark). */
static void agj_local_charts(Arena_T arena, const double *chart_box, size_t *mem_a, size_t na, size_t *mem_b, size_t nb,
                             const AgjMotion *t, size_t *ka, size_t *kb)
{
    const double reach = AsmContacts_material_tolerance()+2.0, tile = 64.0;   /* each box grown: pairs within 2*reach */
    const long big = 4096;                                                       /* a box over this many tiles: probed whole */
    size_t n = na+nb, s0 = na <= nb ? 0 : na, sn = na <= nb ? na : nb, l0 = na <= nb ? na : 0, ln = na <= nb ? nb : na;
    *ka = *kb = 0;
    if (!na || !nb) return;
    double *box = ARENA_ALLOC(arena, 4*n*sizeof *box), sb[4] = {INFINITY, -INFINITY, INFINITY, -INFINITY};
    uint8_t *hit = ARENA_CALLOC(arena, n, 1);
    for (size_t k = 0; k < n; k++) {                  /* a's boxes as they lie, b's moved by t (their corners' hull), grown */
        const double *b0 = chart_box+4*(k < na ? mem_a[k] : mem_b[k-na]); double *o = box+4*k;
        o[0] = o[2] = INFINITY; o[1] = o[3] = -INFINITY;
        if (!(b0[0] <= b0[1]) || !(b0[2] <= b0[3])) continue;          /* no layout: no contact (an empty box) */
        if (k < na) { o[0] = b0[0]; o[1] = b0[1]; o[2] = b0[2]; o[3] = b0[3]; }
        else for (int c = 0; c < 4; c++) {
            double p[2] = {b0[c&1], b0[2+(c>>1)]}, q[2]; agj_apply(t, p, q);
            o[0] = fmin(o[0], q[0]); o[1] = fmax(o[1], q[0]); o[2] = fmin(o[2], q[1]); o[3] = fmax(o[3], q[1]);
        }
        o[0] -= reach; o[1] += reach; o[2] -= reach; o[3] += reach;
    }
    size_t n_ent = 0, n_big = 0;
    for (size_t k = s0; k < s0+sn; k++) {
        const double *o = box+4*k; if (!(o[0] <= o[1])) continue;
        sb[0] = fmin(sb[0], o[0]); sb[1] = fmax(sb[1], o[1]); sb[2] = fmin(sb[2], o[2]); sb[3] = fmax(sb[3], o[3]);
        double tiles = (floor(o[1]/tile)-floor(o[0]/tile)+1)*(floor(o[3]/tile)-floor(o[2]/tile)+1);
        if (tiles > (double)big) n_big++; else n_ent += (size_t)tiles;
    }
    AgjTileEnt *ent = ARENA_ALLOC(arena, (n_ent ? n_ent : 1)*sizeof *ent);
    size_t *bigk = ARENA_ALLOC(arena, (n_big ? n_big : 1)*sizeof *bigk);
    size_t m = 0, mb = 0;
    for (size_t k = s0; k < s0+sn; k++) {
        const double *o = box+4*k; if (!(o[0] <= o[1])) continue;
        long i0 = (long)floor(o[0]/tile), i1 = (long)floor(o[1]/tile), j0 = (long)floor(o[2]/tile), j1 = (long)floor(o[3]/tile);
        if ((double)(i1-i0+1)*(double)(j1-j0+1) > (double)big) { bigk[mb++] = k; continue; }
        for (long j = j0; j <= j1; j++) for (long i = i0; i <= i1; i++) { ent[m].key = agj_key(i, j); ent[m].k = k; m++; }
    }
    qsort(ent, m, sizeof *ent, agj_tile_ent_order);
    for (size_t l = l0; l < l0+ln; l++) {
        const double *o = box+4*l;
        if (!(o[0] <= o[1]) || o[1] < sb[0] || o[0] > sb[1] || o[3] < sb[2] || o[2] > sb[3]) continue;
        for (size_t q = 0; q < mb; q++) {
            const double *x = box+4*bigk[q];
            if (!(o[1] < x[0] || o[0] > x[1] || o[3] < x[2] || o[2] > x[3])) { hit[l] = 1; hit[bigk[q]] = 1; }
        }
        /* the probe's tiles clipped to the smaller side's box (no entry lies outside it) */
        long i0 = (long)floor(fmax(o[0], sb[0])/tile), i1 = (long)floor(fmin(o[1], sb[1])/tile);
        long j0 = (long)floor(fmax(o[2], sb[2])/tile), j1 = (long)floor(fmin(o[3], sb[3])/tile);
        for (long j = j0; j <= j1; j++) for (long i = i0; i <= i1; i++) {
            int64_t key = agj_key(i, j); size_t lo = 0, hi = m;
            while (lo < hi) { size_t md = lo+(hi-lo)/2; if (ent[md].key < key) lo = md+1; else hi = md; }
            for (; lo < m && ent[lo].key == key; lo++) {
                const double *x = box+4*ent[lo].k;
                if (!(o[1] < x[0] || o[0] > x[1] || o[3] < x[2] || o[2] > x[3])) { hit[l] = 1; hit[ent[lo].k] = 1; }
            }
        }
    }
    for (size_t k = 0; k < na; k++) if (hit[k]) mem_a[(*ka)++] = mem_a[k];
    for (size_t k = 0; k < nb; k++) if (hit[na+k]) mem_b[(*kb)++] = mem_b[k];
}

/* All rigid/FLEX/WHOLE/zone proposals pass through the same exact final
 * before/trial material transaction before a merge can mutate any chart.
 * (join_fast_v1) agj_pair_eval_tx is that transaction, after the proposal: `threads` its tree's and walks' team -- 1 inside
 * a parallel wave, the round's team where it runs alone (the answer does not depend on it). */
static int agj_pair_eval_tx(AgjWorker *w, const AsmRun *run, const int32_t *piece_of, size_t n_source, const size_t *group,
                            const double *chart_box, int threads, AgjEval *e)
{
    double t0=ves_clock_sec();
    size_t na=agj_members(run,piece_of,group,e->ga,w->mem_a),nb=agj_members(run,piece_of,group,e->gb,w->mem_b);
    e->t_members+=ves_clock_sec()-t0;
    /* (join_fast_v1) a rigid join without the fibre measure: the local charts only (agj_local_charts), no material check -- a
     * rigid motion keeps every face's metric and orientation (a mirror join's flip is the fold's own) -- and the walks keep
     * the pairs with a face of the moved group b only (AgjContactOpt.moving_two) */
    int rigid=e->action==2,local=ASM_GJ_LOCAL_CONTACT && rigid && !agj_join_fibre,material_on=!rigid || agj_join_fibre;
    Arena_Mark mark=Arena_save(w->arena);AgjContactTransfer contact;AgjContactStats result;
    t0=ves_clock_sec();
    size_t ca=na,cb=nb;
    if(local)agj_local_charts(w->arena,chart_box,w->mem_a,na,w->mem_b,nb,&e->t,&ca,&cb);
    double t1=ves_clock_sec();e->t_local=t1-t0;
    e->contact_charts=ca+cb;e->all_charts=na+nb;e->checked=1;e->tx_team=threads>1;
    AgjContactOpt opt={rigid && !material_on && agj_gj_contact_moving,threads,agj_cut_index.start,agj_cut_index.list};
    if(agj_contact_new_opt(w->arena,run,w->mem_a,ca,w->mem_b,cb,&opt,&contact)){Arena_restore(w->arena,mark);return -1;}
    e->t_copy=contact.t_copy;e->t_map=contact.t_map;e->t_tree=contact.t_tree;e->t_base=contact.t_base;
    double t2=ves_clock_sec();
    agj_contact_group(&contact,run,w->mem_a,ca,n_source,e->whole_join,NULL,e->action==1?&e->xa:NULL);
    agj_contact_group(&contact,run,w->mem_b,cb,n_source,e->whole_join,&e->t,e->action==1?&e->xb:NULL);
    if(agj_gen_polish_on && e->action==1){                    /* (2026-11-02, flex4) the generated material's polish, first */
        for(int side=0;side<2;side++){
            const size_t *mem=side?w->mem_b:w->mem_a;size_t nm=side?cb:ca;AgjProxy *px=side?&e->xb:&e->xa;
            for(size_t k=0;k<nm;k++){
                size_t id=mem[k];
                if(id<n_source || id>=contact.n_charts || contact.offset[id]==SIZE_MAX)continue;   /* source: agj_fine_polish */
                const AsmChart *ch=run->charts+id;
                const double *before=contact.before+2*contact.offset[id];double *trial=contact.trial+2*contact.offset[id];
                if(!memcmp(before,trial,2*ch->nv*sizeof *before))continue;
                if(agj_gen_polish(w->arena,ch,before,trial,side && e->t.m,id,px)<0){Arena_restore(w->arena,mark);return -1;}
            }
            if(px->n_ovr>1)qsort(px->ovr,px->n_ovr,sizeof *px->ovr,agj_ovr_cmp);
        }
    }
    double t3=ves_clock_sec();e->t_group=t3-t2;
    int refused=agj_contact_check(&contact,&result);
    e->t_check=ves_clock_sec()-t3;
    e->t_contact=ves_clock_sec()-t0;
    if(refused)agj_contact_report(e->action==2?"rigid join":e->whole_join?"whole join":"flex join",&result);
    int material_bad=0;
    if(material_on){
        t0=ves_clock_sec();
        AgjMaterialTransfer material;AgjMaterialStats ms;
        if(agj_material_new(w->arena,run,w->mem_a,na,w->mem_b,nb,n_source,&w->evidence,&material)){Arena_restore(w->arena,mark);return -1;}
        material_bad=agj_material_check(&material,&contact,e->t.m,&ms);
        agj_material_report(e->action==2?"rigid join":e->whole_join?"whole join":"flex join",&ms,material_bad);
        e->t_material=ves_clock_sec()-t0;
    }
    refused|=material_bad;
    Arena_restore(w->arena,mark);
    if(refused){agj_eval_free(e);e->action=0;e->refused=AGJ_R_OVERLAP;e->verdict=material_bad?"fine_material_metric_fibre":"fine_material_contact";}
    return 0;
}

/* the proposal, then its transaction (`threads` as above) */
static int agj_pair_eval_threads(AgjWorker *w, const AsmRun *run, const int32_t *piece_of, size_t n_source, const size_t *group,
                                 const ApgFronts *fr, const size_t *start, const AgjCells *cells, const AgjTrimCtx *tc,
                                 const double *chart_box, int threads, AgjEval *e)
{
    double t0=ves_clock_sec();
    int rc=agj_pair_eval_proposal(w,run,piece_of,n_source,group,fr,start,cells,tc,chart_box,e);
    e->t_proposal=ves_clock_sec()-t0;
    if(rc || !e->action)return rc;
    return agj_pair_eval_tx(w,run,piece_of,n_source,group,chart_box,threads,e);
}

static int agj_pair_eval(AgjWorker *w, const AsmRun *run, const int32_t *piece_of, size_t n_source, const size_t *group,
                         const ApgFronts *fr, const size_t *start, const AgjCells *cells, const AgjTrimCtx *tc,
                         const double *chart_box, AgjEval *e)
{
    return agj_pair_eval_threads(w,run,piece_of,n_source,group,fr,start,cells,tc,chart_box,1,e);
}

/* a chart's layout box [u_lo, u_hi, v_lo, v_hi] */
static void agj_chart_box(const AsmChart *c, double *b)
{
    b[0] = b[2] = INFINITY; b[1] = b[3] = -INFINITY;
    if (!c->placed_uv && !c->uv) return;                          /* a chart outside the layout has no box */
    for (size_t v = 0; v < c->nv; v++) {
        double p[2]; AsmChart_point(c, v, p);
        b[0] = fmin(b[0], p[0]); b[1] = fmax(b[1], p[0]); b[2] = fmin(b[2], p[1]); b[3] = fmax(b[3], p[1]);
    }
}

/* The join step of one round.  piece_of[c] (chart -> its piece's dense index), n_pieces; group/motion per piece
 * (in/out: the union-find over pieces, each piece's rigid motion into its group root's frame -- region_pack.csv's); fr:
 * the round's records in their groups' current frames (piece ids dense), kept current through every merge.  The pairs,
 * largest support first, in WAVES of pairs on distinct groups: each wave's pairs evaluated in parallel (agj_pair_eval:
 * the rigid fit, never a reflection; the NON-RIGID join, agj_flex_join, v7; where it refuses the rigid one under the v6
 * gates), then merged in order.  A merge moves the other group's charts at once: the rigid motion for its source charts,
 * the motion and the seam's displacement for its fill and growth (and the displacement for this group's fill and
 * growth). */
/* (v9c) The join MEMO: a pair refused in an earlier round is not evaluated again while its pieces stay in the same groups,
 * neither group has joined another since (gver, bumped at every merge) and its records have grown by under
 * ASM_GJ_MEMO_GROWTH (gj35: rounds 2-4 evaluated the same ~98 pairs again, 239-267 s of solves a round, and joined none) */
typedef struct AgjMemoRow { int32_t pa, pb; size_t ga, gb, n; uint32_t va, vb; } AgjMemoRow;
typedef struct AgjMemo { AgjMemoRow *row; size_t n, cap; } AgjMemo;

static int agj_memo_cmp(const void *x, const void *y)
{
    const AgjMemoRow *a = x, *b = y;
    return a->pa != b->pa ? (a->pa > b->pa)-(a->pa < b->pa) : (a->pb > b->pb)-(a->pb < b->pb);
}

static const AgjMemoRow *agj_memo_find(const AgjMemo *m, int32_t pa, int32_t pb)
{
    AgjMemoRow key; memset(&key, 0, sizeof key); key.pa = pa; key.pb = pb;
    return m && m->n ? bsearch(&key, m->row, m->n, sizeof *m->row, agj_memo_cmp) : NULL;
}

static int agj_memo_skip(const AgjMemoRow *r, size_t ga, size_t gb, const uint32_t *gver, size_t n_all)
{
    return r && r->ga == ga && r->gb == gb && r->va == gver[ga] && r->vb == gver[gb] &&
           (double)n_all <= (1+ASM_GJ_MEMO_GROWTH)*(double)r->n;
}

static int agj_memo_push(AgjMemo *m, const AgjMemoRow *r)
{
    if (m->n == m->cap) {
        size_t cap = m->cap ? 2*m->cap : 256; AgjMemoRow *x = realloc(m->row, cap*sizeof *x); if (!x) return -1;
        m->row = x; m->cap = cap;
    }
    m->row[m->n++] = *r; return 0;
}

static int agj_join_round(Arena_T arena, AsmRun *run, const int32_t *piece_of, size_t n_pieces, size_t n_source, size_t *group,
                          AgjMotion *motion, ApgFronts *fr, int round, FILE *ledger, AgjStats *js, AgjMemo *memo, uint32_t *gver,
                          const ApgHash *hash, AgtState *tgt, const ApgEvidence *fev)
{
    /* (fill mode) tgt (nullable): the target's pairs are never memo-skipped, every verdict of theirs is noted, and its root
     * follows the merges (asm_grow_target.inc) */
    (void)arena;
    double t_start = ves_clock_sec();                             /* (v9u) the step's wall by part, into js */
    AgjMemo next_memo; memset(&next_memo, 0, sizeof next_memo);
    /* (2026-10-28, relax pilot) a refusal made under stricter gates does not stand: a new relaxation level evaluates every pair
     * again (level 0 keeps the memo exactly as before) */
    if (memo && agj_relax_level > 0 && agj_relax_level != agj_relax_memo_level) {
        fprintf(stderr, "[relax] round %d: level %d: the join memo's %zu standing refusals are evaluated again under the new gates\n",
                round, agj_relax_level, memo->n);
        memo->n = 0;
    }
    agj_relax_memo_level = agj_relax_level;
    int rc = -1; size_t nc = run->n_charts, n_threads = alf_threads();
    AgjTriIndex *tri_index = calloc(nc ? nc : 1, sizeof *tri_index);
    AgjCells *cells = calloc(n_pieces ? n_pieces : 1, sizeof *cells);
    AgjCells *cells_src = calloc(n_pieces ? n_pieces : 1, sizeof *cells_src);   /* (v9t) the source charts' alone */
    AgjCellPts *pts = calloc(n_pieces ? n_pieces : 1, sizeof *pts);              /* (v9t2) each cell's 3-D point */
    AgjTrimCtx tctx; tctx.src = cells_src; tctx.pts = pts;
    size_t *gnext = malloc((n_pieces ? n_pieces : 1)*sizeof *gnext), *gtail = malloc((n_pieces ? n_pieces : 1)*sizeof *gtail);
    size_t *mem = malloc((nc ? nc : 1)*sizeof *mem), *start = NULL, *order = NULL, *pending = NULL, *next = NULL;
    double *support = NULL, *chart_box = malloc(4*(nc ? nc : 1)*sizeof *chart_box);
    uint8_t *busy = calloc(n_pieces ? n_pieces : 1, 1);
    size_t *pc_start = NULL, *pc_list = NULL;                     /* (join_fast_v1) agj_member_index's arrays */
    size_t *cut_start = NULL, *cut_list = NULL;                   /* (join_fast_v1) agj_cut_index's */
    size_t *pr_start = NULL; uint32_t *pr_list = NULL;            /* (join_fast_v1) each piece's records (agj_records_move_group) */
    AgjWorker *wk = calloc(n_threads, sizeof *wk); AgjEval *ev = NULL;
    for (size_t i = 0; wk && i < n_threads; i++) { wk[i].hash = hash; wk[i].tri_index = tri_index; }   /* (v11i) the parallel-layer test's surfaces */
    if (!tri_index || !cells || !cells_src || !pts || !gnext || !gtail || !mem || !chart_box || !busy || !wk) goto done;
    for (size_t i = 0; i < n_threads; i++) {
        if(fev && apg_evidence_clone(fev,&wk[i].evidence))goto done;
        wk[i].arena = Arena_new(); wk[i].mem_a = malloc((nc ? nc : 1)*sizeof *wk[i].mem_a); wk[i].mem_b = malloc((nc ? nc : 1)*sizeof *wk[i].mem_b);
        wk[i].qa = malloc(2*ASM_JOIN_MAX_CORR*sizeof *wk[i].qa); wk[i].qb = malloc(2*ASM_JOIN_MAX_CORR*sizeof *wk[i].qb);
        wk[i].scratch = malloc(8*ASM_JOIN_MAX_CORR*sizeof *wk[i].scratch);
        wk[i].za = malloc(2*ASM_JOIN_MAX_CORR*sizeof *wk[i].za); wk[i].zb = malloc(2*ASM_JOIN_MAX_CORR*sizeof *wk[i].zb);
        wk[i].zone = malloc(ASM_JOIN_MAX_CORR*sizeof *wk[i].zone);
        if (!wk[i].mem_a || !wk[i].mem_b || !wk[i].qa || !wk[i].qb || !wk[i].scratch || !wk[i].za || !wk[i].zb || !wk[i].zone) goto done;
    }
    for (size_t p = 0; p < n_pieces; p++) { gnext[p] = SIZE_MAX; gtail[p] = p; }
    for (size_t p = 0; p < n_pieces; p++) {                       /* the group member lists (earlier rounds): root -> ... */
        size_t r = group[p];
        if (r != p) { gnext[gtail[r]] = p; gtail[r] = p; }
    }
    memset(&agj_prof, 0, sizeof agj_prof);                        /* (join_fast_v1) the round's stage profile */
    pc_start = calloc(n_pieces+1, sizeof *pc_start); pc_list = malloc((nc ? nc : 1)*sizeof *pc_list);
    if (!pc_start || !pc_list) goto done;
    for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && (size_t)piece_of[c] < n_pieces) pc_start[piece_of[c]+1]++;
    for (size_t p = 0; p < n_pieces; p++) pc_start[p+1] += pc_start[p];
    {
        size_t *fill = malloc((n_pieces ? n_pieces : 1)*sizeof *fill); if (!fill) goto done;
        memcpy(fill, pc_start, n_pieces*sizeof *fill);
        for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && (size_t)piece_of[c] < n_pieces) pc_list[fill[piece_of[c]]++] = c;
        free(fill);
    }
    agj_member_index.gnext = gnext; agj_member_index.start = pc_start; agj_member_index.list = pc_list;
    if (ASM_GJ_CUT_INDEX) {                                       /* (join_fast_v1) the transactions' material maps */
        if (agj_cut_index_build(run, &cut_start, &cut_list)) goto done;
        agj_cut_index.start = cut_start; agj_cut_index.list = cut_list;
    }
    double tp_index = ves_clock_sec();                            /* (join_fast_v1) the prep's parts, reported below */
    {   /* (join_fast_v1) the chart boxes and the records on the team (each its own) */
        long lnc = (long)nc, c = 0, nfr = (long)fr->n, i = 0;
#pragma omp parallel for schedule(dynamic, 256) num_threads(alf_threads()) if(nc >= 4096)
        for (c = 0; c < lnc; c++) agj_chart_box(run->charts+c, chart_box+4*c);
        /* the records, normalized */
#pragma omp parallel for schedule(static) num_threads(alf_threads()) if(fr->n >= AGJ_PAR_MIN)
        for (i = 0; i < nfr; i++) {
            ApgFront *f = fr->f+i;
            if (f->a > f->b) { int32_t t = f->a; f->a = f->b; f->b = t; float x = f->ua; f->ua = f->ub; f->ub = x; x = f->va; f->va = f->vb; f->vb = x; }
        }
    }
    double tp_boxes = ves_clock_sec();
    /* every group's covered cells in its current frame; (v9u) the groups on the team, each over its own charts in chart
     * order -- the arrays one pass over every chart made */
    {
        size_t *gat = calloc(n_pieces+1, sizeof *gat), *glist = malloc((nc ? nc : 1)*sizeof *glist);
        size_t *gfill = malloc((n_pieces ? n_pieces : 1)*sizeof *gfill);
        int bad = 0;
        if (!gat || !glist || !gfill) { free(gat); free(glist); free(gfill); goto done; }
        for (size_t c = 0; c < nc; c++)
            if (AsmChart_registered(run->charts+c) && piece_of[c] >= 0) gat[group[piece_of[c]]+1]++;
        for (size_t p = 0; p < n_pieces; p++) gat[p+1] += gat[p];
        memcpy(gfill, gat, n_pieces*sizeof *gfill);
        for (size_t c = 0; c < nc; c++)
            if (AsmChart_registered(run->charts+c) && piece_of[c] >= 0) glist[gfill[group[piece_of[c]]]++] = c;
        long np = (long)n_pieces, g = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(alf_threads())
        for (g = 0; g < np; g++) {
            if (bad || gat[g] == gat[g+1]) continue;
            int fail = 0;
            for (size_t k = gat[g]; k < gat[g+1] && !fail; k++) {
                size_t c = glist[k];
                fail = agj_chart_cells_pts(run->charts+c, cells+g, agj_trim_overlap ? pts+g : NULL) ||
                       (c < n_source && agj_chart_cells(run->charts+c, cells_src+g));
            }
            if (!fail) { agj_cells_unique(cells+g); agj_cells_unique(cells_src+g); fail = agj_pts_unique(pts+g) != 0; }
            if (fail) {
#pragma omp atomic
                bad |= 1;
            }
        }
        free(gat); free(glist); free(gfill);
        if (bad) goto done;
    }
    double tp_cells = ves_clock_sec();
    {   /* STALE records out: a side more than 2 cells off its own group's covered layout -- a growth front the resolution
         * later pruned (a larger piece's growth shows that papyrus), so the piece's material no longer reaches it; on the
         * 4x5x5 a third of round 1's records (41,674 a sides, 76,423 b sides of 288,833) and most of some pairs' */
        size_t kept = 0, stale = 0; long nfr = (long)fr->n, i = 0;
        uint8_t *okf = malloc(fr->n ? fr->n : 1); if (!okf) goto done;
#pragma omp parallel for schedule(static) num_threads(alf_threads()) if(fr->n >= AGJ_PAR_MIN)
        for (i = 0; i < nfr; i++) {                               /* (v9u) on the team; the records kept in order below */
            const ApgFront *f = fr->f+i; int ok = 1;
            if (f->a < 0 || f->b < 0 || (size_t)f->a >= n_pieces || (size_t)f->b >= n_pieces) ok = 0;
            for (int side = 0; ok && side < 2; side++) {
                const AgjCells *cs = cells+group[side ? f->b : f->a]; double u = side ? f->ub : f->ua, v = side ? f->vb : f->va;
                long ci = (long)floor(u/ASM_JOIN_CELL_VOX), cj = (long)floor(v/ASM_JOIN_CELL_VOX); int hit = 0;
                for (long dj = -2; dj <= 2 && !hit; dj++) for (long di = -2; di <= 2 && !hit; di++) hit = agj_cells_has(cs, agj_key(ci+di, cj+dj));
                ok = hit;
            }
            okf[i] = (uint8_t)ok;
        }
        for (size_t k = 0; k < fr->n; k++) { if (okf[k]) fr->f[kept++] = fr->f[k]; else stale++; }
        free(okf);
        fr->n = kept; js->stale += stale;
    }
    double tp_stale = ves_clock_sec();
    if (agj_front_sort(fr)) goto done;                            /* (join_fast_v1) on the team: sorted runs, merged */
    if (fr->n < (size_t)UINT32_MAX) {                             /* (join_fast_v1) each piece's records, a record under both pieces */
        pr_start = calloc(n_pieces+1, sizeof *pr_start); pr_list = malloc(2*(fr->n ? fr->n : 1)*sizeof *pr_list);
        size_t *cur = malloc((n_pieces ? n_pieces : 1)*sizeof *cur);
        if (!pr_start || !pr_list || !cur) { free(cur); goto done; }
        for (size_t i = 0; i < fr->n; i++) {
            const ApgFront *f = fr->f+i;
            if (f->a >= 0 && (size_t)f->a < n_pieces) pr_start[f->a+1]++;
            if (f->b >= 0 && (size_t)f->b < n_pieces && f->b != f->a) pr_start[f->b+1]++;
        }
        for (size_t q = 0; q < n_pieces; q++) pr_start[q+1] += pr_start[q];
        memcpy(cur, pr_start, n_pieces*sizeof *cur);
        for (size_t i = 0; i < fr->n; i++) {
            const ApgFront *f = fr->f+i;
            if (f->a >= 0 && (size_t)f->a < n_pieces) pr_list[cur[f->a]++] = (uint32_t)i;
            if (f->b >= 0 && (size_t)f->b < n_pieces && f->b != f->a) pr_list[cur[f->b]++] = (uint32_t)i;
        }
        free(cur);
    }
    double tp_sort = ves_clock_sec();
    size_t n_pairs = 0;
    start = malloc((fr->n+1)*sizeof *start); order = malloc((fr->n+1)*sizeof *order); support = malloc((fr->n+1)*sizeof *support);
    pending = malloc((fr->n+1)*sizeof *pending); next = malloc((fr->n+1)*sizeof *next);
    ev = calloc(ASM_GJ_WAVE_PAIRS, sizeof *ev);
    if (!start || !order || !support || !pending || !next || !ev) goto done;
    for (size_t i = 0; i < fr->n; i++) if (i == 0 || fr->f[i].a != fr->f[i-1].a || fr->f[i].b != fr->f[i-1].b) start[n_pairs++] = i;
    start[n_pairs] = fr->n;
    for (size_t k = 0; k < n_pairs; k++) { order[k] = k; support[k] = (double)(start[k+1]-start[k]); }
    /* largest support first; (join_fast_v1) qsort with the pair index as the tie-break = the stable insertion sort's order
     * (that was quadratic: ~10^11 shifts over the 32^3 round 1's 864,123 pairs) */
    agj_support_key = support;
    qsort(order, n_pairs, sizeof *order, agj_support_order);
    agj_support_key = NULL;
    js->pairs += n_pairs;
    size_t n_pending = 0;
    for (size_t q = 0; q < n_pairs; q++) {                        /* (v9c) refusals that stand are not evaluated again */
        size_t k = order[q], n_all = start[k+1]-start[k]; int32_t pa = fr->f[start[k]].a, pb = fr->f[start[k]].b;
        const AgjMemoRow *r = agj_memo_find(memo, pa, pb);
        if (gver && agj_memo_skip(r, group[pa], group[pb], gver, n_all) && !(tgt && (group[pa] == tgt->root || group[pb] == tgt->root))) {
            if (agj_memo_push(&next_memo, r)) goto done;
            js->memo_skipped++;
            if (ledger && fprintf(ledger, "%d,%d,%d,%zu,-1,-1,0,0,0,0,0,0,0,memo,-,0,0,0,0,0,0,0,0,0,-,0,0,0,0,0,0,0,0,0,0,0,0,0\n", round, pa, pb, n_all) < 0)
                goto done;
            continue;
        }
        pending[n_pending++] = k;
    }
    js->t_prep = ves_clock_sec()-t_start;
    fprintf(stderr, "[grow join] round %d: join prep %.1f s: member index %.1f, chart boxes and records %.1f, cells %.1f, stale %.1f, "
                    "record sort %.1f, pairs, order and memo %.1f (%zu records, %zu pairs, %zu pending)\n", round, js->t_prep,
            tp_index-t_start, tp_boxes-tp_index, tp_cells-tp_boxes, tp_stale-tp_cells, tp_sort-tp_stale, ves_clock_sec()-tp_sort,
            fr->n, n_pairs, n_pending);
    char jlabel[96];
    snprintf(jlabel, sizeof jlabel, "grow join round %d: join pairs (waves, largest support first)", round);
    AsmProgress jprog;
    AsmProgress_begin(&jprog, jlabel, n_pending);
    double t_prof_last = ves_clock_sec();                         /* (join_fast_v1) the stage profile every 2 minutes */
    while (n_pending) {
        /* the wave: pairs in order whose groups no earlier pair of it touches */
        size_t n_wave = 0, n_next = 0;
        for (size_t q = 0; q < n_pending; q++) {
            size_t k = pending[q], ga = group[fr->f[start[k]].a], gb = group[fr->f[start[k]].b];
            if (n_wave == ASM_GJ_WAVE_PAIRS || busy[ga] || busy[gb]) { next[n_next++] = k; continue; }
            memset(ev+n_wave, 0, sizeof *ev); ev[n_wave].k = k; n_wave++; busy[ga] = busy[gb] = 1;
        }
        int bad = 0; long nw = (long)n_wave, wq = 0; double tw = ves_clock_sec();
        js->waves++;
        if (nw == 1) {      /* (v9u) one pair -- the tail: a giant group's pairs, one a wave -- with its loops on the team;
                             * (join_fast_v1) its transaction's tree and walks too */
            js->waves_single++;
            if (agj_pair_eval_threads(wk, run, piece_of, n_source, group, fr, start, cells, &tctx, chart_box, (int)n_threads, ev)) bad = 1;
        } else {
            /* (join_fast_v1) the proposals on the team, then the transactions: one each on the team where the wave holds many;
             * one at a time, each with the team (its tree and walks), where it holds at most agj_tx_team_max -- the step's tail,
             * a giant group's pairs in waves of their own with one large transaction each.  The pairs' groups are distinct and
             * nothing moves before the merges, so the order and the teams change no answer. */
#pragma omp parallel for schedule(dynamic, 1) num_threads(alf_threads())
            for (wq = 0; wq < nw; wq++) {
                if (bad) continue;
                AgjWorker *w = wk+omp_get_thread_num();
                double tq0 = ves_clock_sec();
                int prc = agj_pair_eval_proposal(w, run, piece_of, n_source, group, fr, start, cells, &tctx, chart_box, ev+wq);
                ev[wq].t_proposal = ves_clock_sec()-tq0;
                if (prc) {
#pragma omp atomic
                    bad |= 1;
                }
            }
            size_t n_tx = 0;
            for (size_t q = 0; q < n_wave; q++) n_tx += (size_t)(ev[q].action != 0);
            if (!bad && n_tx && n_tx <= (size_t)agj_tx_team_max) {
                for (size_t q = 0; q < n_wave && !bad; q++)
                    if (ev[q].action && agj_pair_eval_tx(wk, run, piece_of, n_source, group, chart_box, (int)n_threads, ev+q)) bad = 1;
            } else if (!bad && n_tx) {
                /* (gw4, 2026-11-29) the cores a wave's finished transactions leave idle go to the contact walks and tree builds
                 * of those still running (ves_pool.h; bit-identical, as the bottom-up's waves): at 64 threads the join step kept
                 * ~6 cores busy, the rest waiting for each wave's last transactions */
                const int pool_saved = VesPool_cores();
                VesPool_configure(alf_threads());
#pragma omp parallel for schedule(dynamic, 1) num_threads(alf_threads())
                for (wq = 0; wq < nw; wq++) {
                    if (bad || !ev[wq].action) continue;
                    AgjWorker *w = wk+omp_get_thread_num();
                    VesPool_job_enter();
                    const int trc = agj_pair_eval_tx(w, run, piece_of, n_source, group, chart_box, 1, ev+wq);
                    VesPool_job_leave();
                    if (trc) {
#pragma omp atomic
                        bad |= 1;
                    }
                }
                VesPool_configure(pool_saved);
            }
        }
        {
            double te = ves_clock_sec()-tw; js->t_eval += te;
            if (nw == 1) js->t_eval_single += te;
        }
        if (bad) { for (size_t q = 0; q < n_wave; q++) agj_eval_free(ev+q); goto done; }
        /* the merges, in order */
        double tmg = ves_clock_sec();
        for (size_t q = 0; q < n_wave; q++) {
            AgjEval *e = ev+q; size_t ga = e->ga, gb = e->gb;
            busy[ga] = busy[gb] = 0;
            js->considered++; js->flex_tried += (size_t)e->tried_flex; js->flex_seconds += e->fx.seconds;
            agj_prof.evaluated++; agj_prof.proposal += e->t_proposal; agj_prof.flex += e->fx.seconds; agj_prof.whole += e->wf.seconds;
            agj_prof.members += e->t_members; agj_prof.contact += e->t_contact; agj_prof.material += e->t_material;
            agj_prof.local += e->t_local; agj_prof.copy += e->t_copy; agj_prof.map += e->t_map; agj_prof.tree += e->t_tree;
            agj_prof.base += e->t_base; agj_prof.group += e->t_group; agj_prof.check += e->t_check; agj_prof.tx_team += (size_t)e->tx_team;
            agj_prof.contact_charts += e->contact_charts; agj_prof.all_charts += e->all_charts;
            agj_prof.checked += (size_t)e->checked; agj_prof.rigid_checked += (size_t)(e->checked && (e->action == 2 || e->rigid_first));
            agj_prof.rigid_first += (size_t)e->rigid_first;
            js->whole_tried += (size_t)e->tried_whole; js->whole_seconds += e->wf.seconds;
            js->t_try_build += e->t_build; js->t_try_cells += e->t_cells; js->t_try_trim += e->t_trim;
            js->t_try_slim += e->t_slim; js->t_try_factor += e->t_factor; js->t_try_extend += e->t_extend;
            if (e->max_unknowns > js->max_unknowns) js->max_unknowns = e->max_unknowns;
            if (tgt && (ga == tgt->root || gb == tgt->root)) {       /* (fill mode) every verdict of the target's pairs, for the record */
                size_t og = ga == tgt->root ? gb : ga; int32_t op = ga == tgt->root ? e->pb : e->pa;
                if (agt_note_join(tgt, op, og, e->verdict, round, e->action)) goto done;
            }
            if (!e->action) {                                      /* (v9c) a refusal: remembered with its groups' versions */
                AgjMemoRow r; memset(&r, 0, sizeof r);
                r.pa = e->pa; r.pb = e->pb; r.ga = ga; r.gb = gb; r.n = e->n_all;
                r.va = gver ? gver[ga] : 0; r.vb = gver ? gver[gb] : 0;
                if (agj_memo_push(&next_memo, &r)) goto done;
            }
            switch (e->refused) {
                case AGJ_R_FEW: js->refused_few++; break;
                case AGJ_R_RMS: js->refused_rms++; break;
                case AGJ_R_MIRROR: js->refused_mirror++; break;
                case AGJ_R_UNIMODAL: js->refused_unimodal++; break;
                case AGJ_R_SHORT: js->refused_short++; break;
                case AGJ_R_OVERLAP: js->refused_overlap++; break;
                case AGJ_R_PARALLEL: js->refused_parallel++; break;
                case AGJ_R_LOOP: js->same_group++; break;
                case AGJ_R_LOOP_BAD: js->same_group++; js->inconsistent++; break;
                default: break;
            }
            if (e->action == 1) {
                /* MERGE (non-rigid): a's fill and growth by its displacement, b's charts by t (and the displacement for
                 * its fill and growth), the records with them, the cells, the union-find.  (v9u) The charts and records on
                 * the team, the cell sets joined by linear merges of the sorted sets (the sets pushing and sorting made) */
                double tq0 = ves_clock_sec();
                size_t na = agj_members(run, piece_of, group, ga, mem);
                long lna = (long)na, m = 0;
#pragma omp parallel for schedule(dynamic, 8) num_threads(alf_threads()) if(na >= 64)
                for (m = 0; m < lna; m++) {
                    AsmChart *ch = run->charts+mem[m]; if ((mem[m] < n_source && !e->whole_join) || !ch->placed_uv) continue;
                    for (size_t v = 0; v < ch->nv; v++) {
                        double p[2] = {ch->placed_uv[2*v], ch->placed_uv[2*v+1]}, d[2]; agj_proxy_disp(&e->xa, p, d);
                        ch->placed_uv[2*v] += d[0]; ch->placed_uv[2*v+1] += d[1];
                    }
                    agj_fine_ovr_apply(&e->xa, mem[m], ch->placed_uv);   /* (flex2 source in whole joins, flex4 generated) */
                    agj_chart_box(ch, chart_box+4*mem[m]); agj_tri_forget(tri_index+mem[m]);
                }
                if (e->trim) agj_trim_apply(run, mem, na, n_source, &e->drop_a, js);     /* (v9t) in the joined frame */
                size_t nb = agj_members(run, piece_of, group, gb, mem);
                long lnb = (long)nb;
#pragma omp parallel for schedule(dynamic, 8) num_threads(alf_threads()) if(nb >= 64)
                for (m = 0; m < lnb; m++) {
                    AsmChart *ch = run->charts+mem[m]; if (!ch->placed_uv) continue; int grown = mem[m] >= n_source || e->whole_join;
                    for (size_t v = 0; v < ch->nv; v++) {
                        double p[2] = {ch->placed_uv[2*v], ch->placed_uv[2*v+1]}, d[2] = {0, 0}, x[2]; agj_apply(&e->t, p, x);
                        if (grown) agj_proxy_disp(&e->xb, p, d);
                        ch->placed_uv[2*v] = x[0]+d[0]; ch->placed_uv[2*v+1] = x[1]+d[1];
                    }
                    agj_fine_ovr_apply(&e->xb, mem[m], ch->placed_uv);   /* (flex2 source in whole joins, flex4 generated) */
                    agj_chart_box(ch, chart_box+4*mem[m]); agj_tri_forget(tri_index+mem[m]);
                }
                if (e->trim) { agj_trim_apply(run, mem, nb, n_source, &e->drop_b, js); js->trim_joined++; }
                double tq1 = ves_clock_sec(); js->t_merge_move += tq1-tq0;
                if (pr_start) { agj_records_move_group(fr, gnext, pr_start, pr_list, ga, NULL, &e->xa);
                                agj_records_move_group(fr, gnext, pr_start, pr_list, gb, &e->t, &e->xb); }
                else { agj_records_move(fr, group, ga, NULL, &e->xa); agj_records_move(fr, group, gb, &e->t, &e->xb); }
                double tq2 = ves_clock_sec(); js->t_merge_records += tq2-tq1;
                {
                    AgjCells u = {0};
                    if (agj_cells_union(&e->ca2, &e->cb2, &u)) { free(u.k); goto done; }
                    free(cells[ga].k); cells[ga] = u; free(cells[gb].k); memset(cells+gb, 0, sizeof cells[gb]);
                }
                {   /* (v9t) the source cells move with them */
                    AgjCells sa = {0}, sb = {0}, u = {0};
                    int fail = agj_cells_moved(cells_src+ga, NULL, &e->xa, &sa) || agj_cells_moved(cells_src+gb, &e->t, &e->xb, &sb) ||
                               agj_cells_union(&sa, &sb, &u);
                    free(sa.k); free(sb.k);
                    if (fail) { free(u.k); goto done; }
                    free(cells_src[ga].k); cells_src[ga] = u; free(cells_src[gb].k); memset(cells_src+gb, 0, sizeof cells_src[gb]);
                }
                double tq3 = ves_clock_sec(); js->t_merge_cells += tq3-tq2;
                if (agj_trim_overlap) {   /* (v9t2) and the cells' 3-D points */
                    AgjCellPts qa = {0}, qb = {0}, u = {0};
                    int fail = agj_pts_moved(pts+ga, NULL, &e->xa, NULL, &qa) || agj_pts_moved(pts+gb, &e->t, &e->xb, NULL, &qb) ||
                               agj_pts_union(&qa, &qb, &u);
                    agj_pts_free(&qa); agj_pts_free(&qb);
                    if (fail) { agj_pts_free(&u); goto done; }
                    agj_pts_free(pts+ga); pts[ga] = u; agj_pts_free(pts+gb);
                }
                js->t_merge_pts += ves_clock_sec()-tq3;
                for (size_t p = gb; p != SIZE_MAX; p = gnext[p]) { motion[p] = agj_compose(&e->t, motion+p); group[p] = ga; }
                gnext[gtail[ga]] = gb; gtail[ga] = gtail[gb];
                if (tgt && gb == tgt->root) tgt->root = ga;        /* (fill mode) the target's group lives on under a's root */
                js->joined++; js->flex_joined++; js->zone_joined += (size_t)e->zone_join; js->mirror_joined += (size_t)e->mirror_join;
                js->whole_joined += (size_t)e->whole_join;
                if (gver) gver[ga]++;
            } else if (e->action == 2) {
                /* MERGE (rigid): b's group into a's, its charts, records and cells with it ((v9u) on the team, the sets
                 * merged; a cell moved by t alone keys as agj_apply's point did: the displacement of no proxy is 0).
                 * (join_fast_v1) UNION BY SIZE: the group with fewer cells moves into the other's frame -- b by t, or a by
                 * t's inverse (b's root then keeps the group); a trim join keeps the old order (its drop sets lie in a's frame) */
                double tq0 = ves_clock_sec();
                int swap = ASM_GJ_UNION_BY_SIZE && !e->trim && cells[ga].n < cells[gb].n;
                size_t gk = swap ? gb : ga, gm = swap ? ga : gb;
                AgjMotion tm = swap ? agj_inverse(&e->t) : e->t;
                if (e->trim) agj_trim_apply(run, mem, agj_members(run, piece_of, group, ga, mem), n_source, &e->drop_a, js);
                size_t nb = agj_members(run, piece_of, group, gm, mem);
                long lnb = (long)nb, m = 0;
#pragma omp parallel for schedule(dynamic, 8) num_threads(alf_threads()) if(nb >= 64)
                for (m = 0; m < lnb; m++) {
                    AsmChart *ch = run->charts+mem[m]; if (!ch->placed_uv) continue;
                    for (size_t v = 0; v < ch->nv; v++) { double p[2] = {ch->placed_uv[2*v], ch->placed_uv[2*v+1]}; agj_apply(&tm, p, ch->placed_uv+2*v); }
                    agj_chart_box(ch, chart_box+4*mem[m]); agj_tri_forget(tri_index+mem[m]);
                }
                if (e->trim) { agj_trim_apply(run, mem, nb, n_source, &e->drop_b, js); js->trim_joined++; }
                double tq1 = ves_clock_sec(); js->t_merge_move += tq1-tq0;
                if (pr_start) agj_records_move_group(fr, gnext, pr_start, pr_list, gm, &tm, NULL);
                else agj_records_move(fr, group, gm, &tm, NULL);
                double tq2 = ves_clock_sec(); js->t_merge_records += tq2-tq1;
                {
                    AgjCells mb = {0}, u = {0}, sb = {0}, us = {0};
                    int fail = agj_cells_moved(cells+gm, &tm, NULL, &mb) || agj_cells_union(cells+gk, &mb, &u) ||
                               agj_cells_moved(cells_src+gm, &tm, NULL, &sb) || agj_cells_union(cells_src+gk, &sb, &us);
                    free(mb.k); free(sb.k);
                    if (fail) { free(u.k); free(us.k); goto done; }
                    free(cells[gk].k); cells[gk] = u; free(cells[gm].k); memset(cells+gm, 0, sizeof cells[gm]);
                    free(cells_src[gk].k); cells_src[gk] = us; free(cells_src[gm].k); memset(cells_src+gm, 0, sizeof cells_src[gm]);
                }
                double tq3 = ves_clock_sec(); js->t_merge_cells += tq3-tq2;
                if (agj_trim_overlap) {   /* (v9t2) and the cells' 3-D points */
                    AgjCellPts qb = {0}, u = {0};
                    int fail = agj_pts_moved(pts+gm, &tm, NULL, NULL, &qb) || agj_pts_union(pts+gk, &qb, &u);
                    agj_pts_free(&qb);
                    if (fail) { agj_pts_free(&u); goto done; }
                    agj_pts_free(pts+gk); pts[gk] = u; agj_pts_free(pts+gm);
                }
                js->t_merge_pts += ves_clock_sec()-tq3;
                for (size_t p = gm; p != SIZE_MAX; p = gnext[p]) { motion[p] = agj_compose(&tm, motion+p); group[p] = gk; }
                gnext[gtail[gk]] = gm; gtail[gk] = gtail[gm];
                if (tgt && gm == tgt->root) tgt->root = gk;        /* (fill mode) */
                js->joined++; js->rigid_joined++; agj_prof.swapped += (size_t)swap;
                if (gver) gver[gk]++;
            }
            if (ledger && fprintf(ledger, "%d,%d,%d,%zu,%.4f,%.4f,%.4f,%.4f,%zu,%zu,%.6f,%.4f,%.4f,%s,%s,%zu,%zu,%.4f,%.4f,%.1f,%.1f,%.1f,%.3f,%d,"
                                          "%s,%zu,%zu,%.4f,%.4f,%.1f,%.1f,%.1f,%.3f,%zu,%zu,%zu,%.3f,%.2f,%.4f,%.4f\n",
                                  round, e->pa, e->pb, e->n_all, isfinite(e->rms) ? e->rms : -1.0, isfinite(e->rms_m) ? e->rms_m : -1.0,
                                  e->dv, e->dd, e->over, e->b_cells, atan2(e->t.s, e->t.c)*180/AGJ_PI, e->t.tx, e->t.ty, e->verdict,
                                  e->fx.verdict, e->fx.rows, e->fx.dropped, e->fx.rms, e->fx.p90, e->fx.bad_before, e->fx.bad_after,
                                  e->fx.window_area, e->fx.seconds, e->zones_tried, e->wf.verdict, e->wf.rows, e->wf.dropped, e->wf.rms,
                                  e->wf.p90, e->wf.bad_before, e->wf.bad_after, e->wf.window_area, e->wf.seconds, e->over_conflict,
                                  e->trim ? e->drop_a.n : 0, e->trim ? e->drop_b.n : 0, e->layer_share, e->layer_off, e->ddisp, e->extent) < 0) goto done;
            agj_eval_free(e);
        }
        js->t_merge += ves_clock_sec()-tmg;
        AsmProgress_step(&jprog, n_wave);
        if (ves_clock_sec()-t_prof_last >= 120) { agj_prof_report(round, js); t_prof_last = ves_clock_sec(); }
        memcpy(pending, next, n_next*sizeof *pending); n_pending = n_next;
    }
    AsmProgress_end(&jprog);
    if (memo) {
        qsort(next_memo.row, next_memo.n, sizeof *next_memo.row, agj_memo_cmp);
        free(memo->row); *memo = next_memo; memset(&next_memo, 0, sizeof next_memo);
    }
    rc = 0;
done:
    fprintf(stderr, "[grow join] solver spans: SLIM %.3f s (factor %.3f), harmonic extension %.3f s; largest SLIM %zu unknowns\n",
            js->t_try_slim, js->t_try_factor, js->t_try_extend, js->max_unknowns);
    js->t_join = ves_clock_sec()-t_start;
    free(next_memo.row);
    for (size_t p = 0; cells && p < n_pieces; p++) free(cells[p].k);
    for (size_t p = 0; cells_src && p < n_pieces; p++) free(cells_src[p].k);
    for (size_t p = 0; pts && p < n_pieces; p++) agj_pts_free(pts+p);
    free(cells_src); free(pts);
    memset(&agj_member_index, 0, sizeof agj_member_index); free(pc_start); free(pc_list);   /* (join_fast_v1) */
    memset(&agj_cut_index, 0, sizeof agj_cut_index); free(cut_start); free(cut_list);
    free(pr_start); free(pr_list);
    for (size_t i = 0; wk && i < n_threads; i++) {
        apg_evidence_free(&wk[i].evidence);
        if (wk[i].arena) Arena_dispose(&wk[i].arena);
        free(wk[i].mem_a); free(wk[i].mem_b); free(wk[i].qa); free(wk[i].qb); free(wk[i].scratch); free(wk[i].seam.k);
        free(wk[i].za); free(wk[i].zb); free(wk[i].zone); free(wk[i].zseam.k); free(wk[i].seam_b.k);
    }
    free(cells); free(gnext); free(gtail); free(mem); free(start); free(order); free(support); free(pending); free(next);
    if (tri_index) {
        size_t builds = 0, built = 0, queries = 0, skipped = 0, visited = 0;
        for (size_t c = 0; c < nc; c++) {
            builds += tri_index[c].builds; built += tri_index[c].built_faces; queries += tri_index[c].queries;
            skipped += tri_index[c].skipped_faces; visited += tri_index[c].visited_faces;
            agj_tri_forget(tri_index+c);
        }
        fprintf(stderr, "[grow join] triangle windows: %zu builds over %zu faces; %zu queries skipped %zu face visits, examined %zu\n",
                builds, built, queries, skipped, visited);
        free(tri_index);
    }
    free(chart_box); free(busy); free(wk); free(ev);
    return rc;
}

/* One row of region_pack.csv (asm_region_pack.inc: ribbon = R(cosine, sine) m(uv - origin) + shift, m mirroring u). */
typedef struct AgjPackRow {
    size_t chart, region, sequence, supported; double du, dv, ou, ov, cosine, sine, turn_lo, turn_hi; int mirror; int used;
} AgjPackRow;

static int agj_read_pack(const char *path, size_t nc, AgjPackRow *rows)
{
    FILE *fp = fopen(path, "rb"); if (!fp) return -1;
    char line[4096]; int rc = -1;
    if (!fgets(line, sizeof line, fp)) goto done;                  /* the header */
    while (fgets(line, sizeof line, fp)) {
        AgjPackRow r; memset(&r, 0, sizeof r); unsigned long long ch = 0, rg = 0, sq = 0, sp = 0; int mi = 0;
        if (sscanf(line, "%llu,%llu,%lf,%lf,%lf,%lf,%lf,%lf,%llu,%lf,%lf,%llu,%d", &ch, &rg, &r.du, &r.dv, &r.ou, &r.ov, &r.cosine,
                   &r.sine, &sq, &r.turn_lo, &r.turn_hi, &sp, &mi) != 13) goto done;
        if (ch >= nc) goto done;
        r.chart = (size_t)ch; r.region = (size_t)rg; r.sequence = (size_t)sq; r.supported = (size_t)sp; r.mirror = mi; r.used = 1;
        rows[ch] = r;
    }
    rc = 0;
done:
    fclose(fp); return rc;
}

/* A round's fill or growth (an AlfOut, vertices owned by source charts) as in-memory charts, one per piece: registered,
 * their layout the round's (placed_uv), so the next round grows from them and the hash and the joins see them.
 * vown (per chart beyond n_source, its vertices' owning source charts) keeps the exports' chart ids. */
typedef struct AgjSurface { int32_t *vown; int kind; float *owned_xyz; double *owned_uv; int32_t *owned_faces; } AgjSurface;   /* kind 1 fill, 2 growth, 3 SOLID membrane (exported as fill) */

static int agj_push_surface(AsmRun *run, const AlfOut *o, const int32_t *piece_of_source, size_t n_pieces, int kind,
                            AgjSurface **surf, size_t *n_surf, size_t n_source)
{
    if (!o->nv) return 0;
    int rc = -1;
    size_t *count_v = calloc(n_pieces ? n_pieces : 1, sizeof *count_v), *count_f = calloc(n_pieces ? n_pieces : 1, sizeof *count_f);
    int32_t *vpiece = malloc(o->nv*sizeof *vpiece), *vmap = malloc(o->nv*sizeof *vmap);
    size_t *chart_of = malloc((n_pieces ? n_pieces : 1)*sizeof *chart_of);
    if (!count_v || !count_f || !vpiece || !vmap || !chart_of) goto done;
    for (size_t v = 0; v < o->nv; v++) {
        int32_t c = o->chart[v];
        vpiece[v] = (c >= 0 && (size_t)c < n_source) ? piece_of_source[c] : -1;
        if (vpiece[v] >= 0) vmap[v] = (int32_t)count_v[vpiece[v]]++;
    }
    for (size_t t = 0; t < o->nf; t++) { int32_t p = vpiece[o->faces[3*t]]; if (p >= 0) count_f[p]++; }
    for (size_t p = 0; p < n_pieces; p++) {
        chart_of[p] = SIZE_MAX;
        if (!count_v[p] || !count_f[p]) continue;
        AsmChart c; memset(&c, 0, sizeof c);
        c.id = (int32_t)run->n_charts; c.cube = -1; c.comp = -1; c.parent = -1; c.component = -1;
        c.placed = 1; c.placement_state = ASM_PLACE_ROOT; c.placement_group = -1; c.placement_parent = -1;
        c.nv = count_v[p]; c.nf = 0;
        c.xyz = ARENA_ALLOC(run->arena, 3*c.nv*sizeof *c.xyz); c.nrm = ARENA_CALLOC(run->arena, 3*c.nv, sizeof *c.nrm);
        c.uv = ARENA_ALLOC(run->arena, 2*c.nv*sizeof *c.uv); c.placed_uv = ARENA_ALLOC(run->arena, 2*c.nv*sizeof *c.placed_uv);
        c.faces = ARENA_ALLOC(run->arena, 3*count_f[p]*sizeof *c.faces); c.boundary = ARENA_CALLOC(run->arena, c.nv, 1);
        size_t idx = AsmRun_push_chart(run, &c); chart_of[p] = idx;
        AgjSurface *ns = realloc(*surf, (*n_surf+1)*sizeof **surf); if (!ns) goto done; *surf = ns;
        memset(*surf+*n_surf,0,sizeof **surf);
        (*surf)[*n_surf].kind = kind; (*surf)[*n_surf].vown = malloc(c.nv*sizeof(int32_t)); if (!(*surf)[*n_surf].vown) goto done;
        (*n_surf)++;
    }
    for (size_t v = 0; v < o->nv; v++) {
        int32_t p = vpiece[v]; if (p < 0 || chart_of[p] == SIZE_MAX) continue;
        AsmChart *c = run->charts+chart_of[p]; size_t w = (size_t)vmap[v];
        for (int d = 0; d < 3; d++) c->xyz[3*w+(size_t)d] = o->xyz[3*v+(size_t)d];
        c->placed_uv[2*w] = o->uv[2*v]; c->placed_uv[2*w+1] = o->uv[2*v+1];
        c->uv[2*w] = (float)o->uv[2*v]; c->uv[2*w+1] = (float)o->uv[2*v+1];
        (*surf)[chart_of[p]-n_source].vown[w] = o->chart[v];
    }
    size_t lost_unowned = 0, lost_across = 0;
    for (size_t t = 0; t < o->nf; t++) {
        int32_t p = vpiece[o->faces[3*t]]; if (p < 0 || chart_of[p] == SIZE_MAX) { lost_unowned++; continue; }
        AsmChart *c = run->charts+chart_of[p]; int ok = 1;
        for (int k = 0; k < 3; k++) ok &= vpiece[o->faces[3*t+(size_t)k]] == p;
        if (!ok) { lost_across++; continue; }
        for (int k = 0; k < 3; k++) c->faces[3*c->nf+(size_t)k] = vmap[o->faces[3*t+(size_t)k]];
        c->nf++;
    }
    if (lost_unowned || lost_across)
        fprintf(stderr, "[grow join] %s: %zu of %zu faces not carried (%zu with an unowned first vertex, %zu across two pieces' owners)\n",
                kind == 2 ? "growth" : kind == 3 ? "membranes" : "fill", lost_unowned+lost_across, o->nf, lost_unowned, lost_across);
    /* normals, area and centroid of each new chart */
    for (size_t p = 0; p < n_pieces; p++) {
        if (chart_of[p] == SIZE_MAX) continue;
        AsmChart *c = run->charts+chart_of[p]; double area = 0, cen[3] = {0, 0, 0};
        for (size_t t = 0; t < c->nf; t++) {
            const int32_t *f = c->faces+3*t; const float *a = c->xyz+3*(size_t)f[0], *b = c->xyz+3*(size_t)f[1], *e = c->xyz+3*(size_t)f[2];
            double u[3] = {b[0]-a[0], b[1]-a[1], b[2]-a[2]}, w[3] = {e[0]-a[0], e[1]-a[1], e[2]-a[2]};
            double n[3] = {u[1]*w[2]-u[2]*w[1], u[2]*w[0]-u[0]*w[2], u[0]*w[1]-u[1]*w[0]};
            area += 0.5*sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
            for (int k = 0; k < 3; k++) for (int d = 0; d < 3; d++) c->nrm[3*(size_t)f[k]+(size_t)d] += (float)n[d];
        }
        for (size_t v = 0; v < c->nv; v++) {
            float *n = c->nrm+3*v; double l = sqrt((double)n[0]*n[0]+(double)n[1]*n[1]+(double)n[2]*n[2]);
            if (l > 0) for (int d = 0; d < 3; d++) n[d] = (float)(n[d]/l);
            for (int d = 0; d < 3; d++) cen[d] += c->xyz[3*v+(size_t)d];
        }
        c->area3d = area;
        for (int d = 0; d < 3; d++) c->centroid[d] = cen[d]/(double)c->nv;
    }
    rc = 0;
done:
    free(count_v); free(count_f); free(vpiece); free(vmap); free(chart_of);
    return rc;
}

#include "asm_surface_transfer.inc"
#include "asm_surface_transfer_test.inc"

static void agj_fill_stats_add(AlfStats *to, const AlfStats *s)
{
    alf_stats_add_outcomes(to, s);
    to->pieces += s->pieces; to->holes += s->holes; to->holes_filled += s->holes_filled; to->holes_too_large += s->holes_too_large;
    to->fill_nodes += s->fill_nodes; to->fill_faces += s->fill_faces; to->fill_area += s->fill_area; to->large_area += s->large_area;
    to->holes_guarded += s->holes_guarded; to->guarded_nodes += s->guarded_nodes; to->guarded_area += s->guarded_area;
    to->fill_dropped += s->fill_dropped;
    to->guard_other += s->guard_other; to->guard_self += s->guard_self;
    to->holes_stretched += s->holes_stretched; to->stretched_area += s->stretched_area;
    to->holes_dark += s->holes_dark; to->dark_area += s->dark_area;
}

static int agj_write_mesh(const char *dir, const char *name, const AlfOut *o)
{
    char path[2048];
    snprintf(path, sizeof path, "%s/%s.vmesh", dir, name);
    if (o->nf && MeshBin_write_uv64(path, o->xyz, o->nv, o->faces, o->nf, o->uv)) return -1;
    snprintf(path, sizeof path, "%s/%s_chart.i32", dir, name);
    FILE *fp = fopen(path, "wb"); if (!fp) return -1;
    int ok = o->nv == 0 || fwrite(o->chart, sizeof *o->chart, o->nv, fp) == o->nv;
    if (fclose(fp)) ok = 0;
    return ok ? 0 : -1;
}

#include "asm_render_stream.inc"
#include "asm_export_stream.inc"

/* ---- DEDUP (v8l) ---------------------------------------------------------------------------------------------------
 * The user, 2026-10-22: "This is an iterative algorithm, so we should be able to handle that case gracefully possibly by
 * resplitting and remerging."  After each round's flatten (and once before the export), every group's fill and growth
 * faces whose papyrus the group already shows ELSEWHERE -- a vertex of it within ASM_DEDUP_VOX in 3-D but more than
 * ASM_DEDUP_UV away in the layout from the face's centre -- are dropped, the earlier copy kept: source before any round's
 * charts, an earlier chart before a later one, within one chart the lower vertices first.  Tears, double growth into a
 * trail from both its sides and membranes over shown papyrus all made such copies (gj24-gj31: own folds 0.21-0.37%,
 * 82% within one chart's growth); whatever made them, the next round's fill, growth and joins work the gap left open
 * in the better layout.  Source faces are never dropped. */
/* (2026-11-28, an entire scroll: docs/growjoin_whole_scroll_plan_20261128.md) what lies behind a "[grow join] memory"
 * line: the bytes the charts' own arrays hold (source and generated charts apart, every chart that holds arrays), the
 * surface hash and the front records.  Counted from their sizes; reading only, nothing changes. */
static void agj_mem_breakdown(const AsmRun *run, size_t n_source, const ApgHash *h, const ApgFronts *fr, int round,
                              const char *what)
{
    const double G = 1024.0*1024.0*1024.0;
    double vb[2] = {0, 0}, fb[2] = {0, 0}, nrm[2] = {0, 0}, puv[2] = {0, 0};
    size_t nv[2] = {0, 0}, nf[2] = {0, 0}, n[2] = {0, 0};
    for (size_t c = 0; c < run->n_charts; c++) {
        const AsmChart *ch = run->charts+c; const int k = c >= n_source;
        if (!ch->xyz && !ch->faces) continue;
        const double per = (ch->vid ? 4.0 : 0) + (ch->xyz ? 12.0 : 0) + (ch->nrm ? 12.0 : 0) + (ch->uv ? 8.0 : 0) +
                           (ch->placed_uv ? 16.0 : 0) + (ch->boundary ? 1.0 : 0) + (ch->repaired ? 1.0 : 0);
        vb[k] += per*(double)ch->nv; fb[k] += (ch->faces ? 12.0 : 0)*(double)ch->nf;
        nrm[k] += (ch->nrm ? 12.0 : 0)*(double)ch->nv; puv[k] += (ch->placed_uv ? 16.0 : 0)*(double)ch->nv;
        nv[k] += ch->nv; nf[k] += ch->nf; n[k]++;
    }
    const size_t buckets = h->mask ? h->mask+1 : 0;
    const double hpoints = (double)h->cap*((h->next ? (double)sizeof *h->next : 0) +
                                           (double)(3*sizeof *h->xyz + 2*sizeof *h->uv + sizeof *h->piece + sizeof *h->grown));
    const double hbuckets = (h->head ? (double)buckets*(double)sizeof *h->head : 0) +
                            (double)h->bucket_cap*(double)(sizeof *h->bucket_key + sizeof *h->bucket_head) +
                            (h->bucket_bits ? (double)buckets/8.0 +
                                              (double)(h->bucket_used+(size_t)h->compact)*(double)sizeof(size_t) : 0) +
                            (h->bucket_rank ? (double)buckets/64.0*(double)sizeof *h->bucket_rank : 0);
    const double frb = fr ? (double)fr->cap*(double)sizeof *fr->f : 0;
    fprintf(stderr, "[grow join] memory breakdown, round %d %s: charts %.1f GiB = source %zu charts (%zu vertices %.1f GiB, of "
                    "them normals %.1f and placed uv %.1f; %zu faces %.1f GiB) + generated %zu charts (%zu vertices %.1f GiB, "
                    "normals %.1f, placed uv %.1f; %zu faces %.1f GiB; %.1f B a vertex with its faces); surface hash %.1f GiB (%zu "
                    "points of %zu held%s: %.1f GiB; %zu buckets: %.1f GiB); front records %.2f GiB (%zu of %zu)\n",
            round, what, (vb[0]+fb[0]+vb[1]+fb[1])/G, n[0], nv[0], vb[0]/G, nrm[0]/G, puv[0]/G, nf[0], fb[0]/G,
            n[1], nv[1], vb[1]/G, nrm[1]/G, puv[1]/G, nf[1], fb[1]/G, nv[1] ? (vb[1]+fb[1])/(double)nv[1] : 0.0,
            (hpoints+hbuckets)/G, h->n, h->cap, h->compact ? ", in bucket order" : "", hpoints/G,
            buckets, hbuckets/G, frb/G, fr ? fr->n : 0, fr ? fr->cap : 0);
}

typedef struct AgjDedupStats { size_t groups, faces, dropped; double dropped_area; } AgjDedupStats;

static int agj_dedup_group(AsmRun *run, const size_t *charts, size_t n, size_t n_source, AgjDedupStats *ds)
{
    size_t nv = 0, any = 0;
    for (size_t k = 0; k < n; k++) { nv += run->charts[charts[k]].nv; any |= charts[k] >= n_source; }
    /* (2026-11-28, an entire scroll) no int32 ceiling on a group: a point's group-local number is the hash's own size_t
     * index (a fresh hash numbers points 0, 1, ... in apg_hash_add order); cid / vix hold a chart's place in the group
     * and a vertex within its chart, both int32.  Before: a group of more than INT32_MAX vertices was skipped silently. */
    if (!any || !nv || n > (size_t)INT32_MAX || nv > SIZE_MAX/sizeof(int32_t)) return 0;
    int rc = -1; ApgHash h; memset(&h, 0, sizeof h);
    int32_t *cid = malloc(nv*sizeof *cid), *vix = malloc(nv*sizeof *vix);
    /* (2026-11-28) sparse heads past ASM_GROW_SPARSE_HASH_MIN_POINTS (a dense head array is 16-32 B a point; the same
     * chains, and the test below asks only whether an earlier copy exists) and the point arrays at their size */
    if (!cid || !vix || apg_hash_init_surface(&h, nv+1, ASM_GROW_HASH_CELL) || apg_hash_reserve(&h, nv)) goto done;
    {
        size_t gid = 0;
        for (size_t k = 0; k < n; k++) {
            const AsmChart *ch = run->charts+charts[k];
            if (ch->nv > (size_t)INT32_MAX) goto done;
            for (size_t v = 0; v < ch->nv; v++, gid++) {
                double p[2]; AsmChart_point(ch, v, p);
                if (apg_hash_add(&h, ch->xyz+3*v, p[0], p[1], 0) || h.n != gid+1) goto done;
                cid[gid] = (int32_t)k; vix[gid] = (int32_t)v;
            }
        }
    }
    /* (v8m) by VERTEX: a vertex is a copy when an earlier one of the group lies within ASM_DEDUP_VOX in 3-D but past
     * ASM_DEDUP_UV from it in the layout; a face with two copied vertices goes (v8l tested the face's centre, which on
     * the growth's 4 x 4 cells sat farther than ASM_DEDUP_VOX from the other copy's vertices: 0.13% own folds kept) */
    const double r = ASM_DEDUP_VOX, r2 = r*r, uv2 = ASM_DEDUP_UV*ASM_DEDUP_UV;
    for (size_t k = 0; k < n; k++) {
        AsmChart *ch = run->charts+charts[k]; if (charts[k] < n_source || !ch->nf) continue;
        uint8_t *copy = calloc(ch->nv ? ch->nv : 1, 1); if (!copy) goto done;
        for (size_t v = 0; v < ch->nv; v++) {
            const float *qv = ch->xyz+3*v; double pu[2]; AsmChart_point(ch, v, pu);
            long a0 = (long)floor((qv[0]-r)/h.cell), a1 = (long)floor((qv[0]+r)/h.cell);
            long b0 = (long)floor((qv[1]-r)/h.cell), b1 = (long)floor((qv[1]+r)/h.cell);
            long c0 = (long)floor((qv[2]-r)/h.cell), c1 = (long)floor((qv[2]+r)/h.cell);
            int dup = 0;
            for (long a = a0; a <= a1 && !dup; a++) for (long b = b0; b <= b1 && !dup; b++) for (long c = c0; c <= c1 && !dup; c++)
                for (size_t end = 0, i = apg_hash_range(&h, apg_cell_key(&h, a, b, c), &end); i != SIZE_MAX && !dup; i = apg_hash_step(&h, i, end)) {
                    const float *p = h.xyz+3*i;
                    double d2 = ((double)p[0]-qv[0])*((double)p[0]-qv[0])+((double)p[1]-qv[1])*((double)p[1]-qv[1])+((double)p[2]-qv[2])*((double)p[2]-qv[2]);
                    if (d2 > r2) continue;
                    double du = h.uv[2*i]-pu[0], dv = h.uv[2*i+1]-pu[1];
                    if (du*du+dv*dv <= uv2) continue;
                    size_t g2 = i; size_t kc = (size_t)cid[g2];            /* the point's group-local number */
                    if (charts[kc] < charts[k] || (kc == k && (size_t)vix[g2] < v)) dup = 1;   /* an earlier copy shows it */
                }
            copy[v] = (uint8_t)dup;
        }
        size_t kept = 0;
        for (size_t t2 = 0; t2 < ch->nf; t2++) {
            const int32_t *fc = ch->faces+3*t2;
            if (copy[fc[0]]+copy[fc[1]]+copy[fc[2]] >= 2) {
                double e1[3], e2[3], cr[3];
                for (int d = 0; d < 3; d++) {
                    e1[d] = (double)ch->xyz[3*(size_t)fc[1]+(size_t)d]-ch->xyz[3*(size_t)fc[0]+(size_t)d];
                    e2[d] = (double)ch->xyz[3*(size_t)fc[2]+(size_t)d]-ch->xyz[3*(size_t)fc[0]+(size_t)d];
                }
                cr[0] = e1[1]*e2[2]-e1[2]*e2[1]; cr[1] = e1[2]*e2[0]-e1[0]*e2[2]; cr[2] = e1[0]*e2[1]-e1[1]*e2[0];
                ds->dropped++; ds->dropped_area += .5*sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
                continue;
            }
            if (kept != t2) memcpy(ch->faces+3*kept, fc, 3*sizeof *fc);
            kept++;
        }
        free(copy);
        ds->faces += ch->nf; ch->nf = kept;
    }
    ds->groups++; rc = 0;
done:
    apg_hash_free(&h); free(cid); free(vix);
    return rc;
}

/* one dedup pass over every group (in parallel): the group lists rebuilt from piece_of / group */
static int agj_dedup_round(AsmRun *run, const int32_t *piece_of, size_t n_pieces, size_t n_source, const size_t *group,
                           const char *what, size_t **count_p, size_t **first_p, size_t **members_p, size_t **fillp_p)
{
    double t0 = ves_clock_sec(); size_t nc = run->n_charts;
    size_t *members = realloc(*members_p, (nc ? nc : 1)*sizeof *members); if (!members) return -1; *members_p = members;
    size_t *count = *count_p, *first = *first_p, *fillp = *fillp_p;
    memset(count, 0, n_pieces*sizeof *count);
    for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c)) count[group[piece_of[c]]]++;
    first[0] = 0; for (size_t p = 0; p < n_pieces; p++) first[p+1] = first[p]+count[p];
    memcpy(fillp, first, n_pieces*sizeof *fillp);
    for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c)) members[fillp[group[piece_of[c]]]++] = c;
    AgjDedupStats ds; memset(&ds, 0, sizeof ds); int bad = 0; long ng = (long)n_pieces;
#pragma omp parallel num_threads(alf_threads())
    {
        AgjDedupStats mine; memset(&mine, 0, sizeof mine); long p = 0;
#pragma omp for schedule(dynamic, 1)
        for (p = 0; p < ng; p++) {
            if (bad || !count[p]) continue;
            if (agj_dedup_group(run, members+first[p], count[p], n_source, &mine)) {
#pragma omp atomic
                bad |= 1;
            }
        }
#pragma omp critical(agj_dedup_sum)
        { ds.groups += mine.groups; ds.faces += mine.faces; ds.dropped += mine.dropped; ds.dropped_area += mine.dropped_area; }
    }
    if (bad) return -1;
    fprintf(stderr, "[grow join] %s: DEDUP: %zu of %zu fill and growth faces showed papyrus their group shows elsewhere (within %.0f "
                    "vox in 3-D, past %.0f in the layout): dropped, %.0f vox^2; %.1f s\n", what, ds.dropped, ds.faces,
            (double)ASM_DEDUP_VOX, (double)ASM_DEDUP_UV, ds.dropped_area, ves_clock_sec()-t0);
    return 0;
}

static const int agj_solid_pass = ASM_SOLID_PASS;   /* a variable, so the round's test is not a constant */

#include "asm_generated_birth.inc"
#include "asm_grow_checkpoint.inc"

/* (2026-10-29, relax pilot; the user: "improve mesh quality after each round by a combination of edge collapse, flips, and
 * laplacian (our friends surazhsky and gotsman). We're *already* insanely dense, triangle-wise" and "we have a *lot* of
 * remeshing machinery") the SOURCE charts' MESH QUALITY before a relaxed round's SOLID pass, by the mesher's own post-weld
 * cleanup (src/remesh/weld_cleanup.c): Surazhsky-Gotsman min-angle flips, then the guarded collapse of the slivers left (link
 * condition, normal guard, a length cap, a boundary vertex always the survivor).  No vertex moves; a collapsed one is
 * orphaned, so every per-vertex array and correspondence keeps its index.  A chart whose new faces would fold or collapse in
 * its layout keeps its old ones.  The trims of the changed charts' correspondences are rebuilt from the new faces
 * (AsmContinuity_retrim).  Tangential Laplacian relaxation would move source vertices: not in this pass.  Returns -1 on
 * failure. */
static int agj_relax_mesh_quality(AsmRun *run, const int32_t *piece_of, size_t n_source, int round, size_t *n_changed)
{
    double t0 = ves_clock_sec(); size_t nc = run->n_charts, ns = nc < n_source ? nc : n_source;
    uint8_t *changed = calloc(nc ? nc : 1, 1); if (!changed) return -1;
    WeldCleanupParams wp; WeldCleanup_default_params(&wp);
    wp.sliver_min_alt = ASM_RELAX_QUALITY_SLIVER_ALT; wp.max_collapse_len = ASM_RELAX_QUALITY_MAX_COLLAPSE_VOX;
    size_t charts = 0, flips = 0, collapses = 0, faces_in = 0, faces_out = 0, targets_in = 0, targets_out = 0, folded = 0;
    long lns = (long)ns, c = 0;
#pragma omp parallel num_threads(alf_threads()) reduction(+:charts,flips,collapses,faces_in,faces_out,targets_in,targets_out,folded)
    {
        Arena_T a = Arena_new();
#pragma omp for schedule(dynamic, 64)
        for (c = 0; c < lns; c++) {
            AsmChart *ch = run->charts+c;
            if (piece_of[c] < 0 || !AsmChart_registered(ch) || !ch->placed_uv || ch->nf < 2) continue;
            Arena_Mark m = Arena_save(a);
            ComponentMesh cm; memset(&cm, 0, sizeof cm);
            cm.verts = ch->xyz; cm.nv = ch->nv; cm.nf = ch->nf; cm.vert_normals = ch->nrm; cm.self = &cm;
            cm.faces = ARENA_ALLOC(a, 3*ch->nf*sizeof *cm.faces); memcpy(cm.faces, ch->faces, 3*ch->nf*sizeof *cm.faces);
            WeldCleanupStats st; memset(&st, 0, sizeof st);
            if (WeldCleanup_process(a, &cm, &wp, &st) || (!st.n_flips && !st.n_collapses) || cm.nf > ch->nf) { Arena_restore(a, m); continue; }
            double signed_area = 0;                          /* the chart's orientation in its layout, as the fine check reads it */
            for (size_t t = 0; t < ch->nf; t++) {
                const int32_t *f = ch->faces+3*t; double tol = 0, d = agj_fine_det(ch->placed_uv, f, &tol);
                if (isfinite(d) && fabs(d) > tol) signed_area += d;
            }
            double orientation = signed_area < 0 ? -1 : 1; size_t bad_before = 0, bad_after = 0;
            for (size_t t = 0; t < ch->nf; t++) {            /* folded or collapsed in the layout, before and after */
                double tol = 0, d = agj_fine_det(ch->placed_uv, ch->faces+3*t, &tol);
                bad_before += !(isfinite(d) && orientation*d > tol);
            }
            for (size_t t = 0; t < cm.nf; t++) {
                double tol = 0, d = agj_fine_det(ch->placed_uv, cm.faces+3*t, &tol);
                bad_after += !(isfinite(d) && orientation*d > tol);
            }
            if (bad_after > bad_before) { folded++; Arena_restore(a, m); continue; }
            memcpy(ch->faces, cm.faces, 3*cm.nf*sizeof *ch->faces); ch->nf = cm.nf;
            double area = 0;
            for (size_t t = 0; t < ch->nf; t++) {
                const int32_t *f = ch->faces+3*t; double e[3], d[3], x[3];
                for (int q = 0; q < 3; q++) {
                    e[q] = (double)ch->xyz[3*(size_t)f[1]+(size_t)q]-ch->xyz[3*(size_t)f[0]+(size_t)q];
                    d[q] = (double)ch->xyz[3*(size_t)f[2]+(size_t)q]-ch->xyz[3*(size_t)f[0]+(size_t)q];
                }
                for (int q = 0; q < 3; q++) x[q] = e[(q+1)%3]*d[(q+2)%3]-e[(q+2)%3]*d[(q+1)%3];
                area += .5*sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);
            }
            ch->area3d = area; changed[c] = 1;
            charts++; flips += st.n_flips; collapses += st.n_collapses; faces_in += st.faces_in; faces_out += st.faces_out;
            targets_in += st.targets_in; targets_out += st.targets_out;
            Arena_restore(a, m);
        }
        Arena_dispose(&a);
    }
    size_t trims = 0; int rc = 0;
    if (charts) {
        Arena_T a = Arena_new();
        rc = AsmContinuity_retrim(a, run, changed, &trims);
        Arena_dispose(&a);
    }
    free(changed);
    if (n_changed) *n_changed = charts;
    fprintf(stderr, "[relax] round %d: mesh quality (weld_cleanup): %zu source charts changed: %zu flips, %zu collapses, faces %zu -> %zu, "
                    "slivers %zu -> %zu; %zu kept their faces (a fold in the layout); %zu correspondence trims rebuilt; %.1f s\n", round,
            charts, flips, collapses, faces_in, faces_out, targets_in, targets_out, folded, trims, ves_clock_sec()-t0);
    return rc ? -1 : 0;
}

/* the solid pass of one round (agj_solid_group over every group, in parallel), after its joins: the group lists rebuilt,
 * the hash rebuilt with the round's fill and growth under the joined groups, the logs appended in dir */
static int agj_solid_round(AsmRun *run, const int32_t *piece_of, size_t n_pieces, size_t n_source, const size_t *group,
                           const ApgEvidence *ev, ApgHash *hash, int round, int fresh, const char *dir, size_t **count_p, size_t **first_p,
                           size_t **members_p, size_t **fillp_p, AlfBatch *mem_out, const uint8_t *gactive,AgcState *checkpoint)
{
    /* (fill mode) gactive (nullable, by group root): the frozen groups keep their layout and skip the pass */
    /* fresh: the run's first solid pass, which starts the ledgers (v11: round 0 with the join-first order, else round 1) */
    double t0 = ves_clock_sec(); size_t nc = run->n_charts; char path[2048]; int rc = -1;
    FILE *hl = NULL, *gl = NULL, *fl = NULL, *cl = NULL; AlfOut *mems = NULL;uint8_t *incomplete=NULL;
    size_t *torn_first = NULL, *torn_list = NULL;               /* (relax pilot) the torn relations inside each group */
    int restoring=checkpoint && checkpoint->h.phase==AGC_SOLID && checkpoint->h.round==round;
    if(restoring)fresh=0;
    if (agj_relax_level && !restoring) {                       /* (relax pilot) the source charts' mesh quality first */
        size_t n_changed = 0;
        if (agj_relax_mesh_quality(run, piece_of, n_source, round, &n_changed)) return -1;
    }
    size_t *members = realloc(*members_p, (nc ? nc : 1)*sizeof *members); if (!members) return -1; *members_p = members;
    size_t *count = *count_p, *first = *first_p, *fillp = *fillp_p;
    memset(count, 0, n_pieces*sizeof *count);
    for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c)) count[group[piece_of[c]]]++;
    first[0] = 0; for (size_t p = 0; p < n_pieces; p++) first[p+1] = first[p]+count[p];
    memcpy(fillp, first, n_pieces*sizeof *fillp);
    for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c)) members[fillp[group[piece_of[c]]]++] = c;
    /* every chart moved gets a placed layout of its own here, serially (the arena is not the threads') */
    for (size_t c = 0; c < nc; c++) {
        AsmChart *ch = run->charts+c;
        if (piece_of[c] < 0 || !AsmChart_registered(ch) || ch->placed_uv || !ch->nv) continue;
        double *pu = ARENA_ALLOC(run->arena, 2*ch->nv*sizeof *pu);
        for (size_t v = 0; v < ch->nv; v++) AsmChart_point(ch, v, pu+2*v);
        ch->placed_uv = pu;
    }
    if (agj_hash_build(run, piece_of, group, n_source, hash, 1)) return -1;
    snprintf(path, sizeof path, "%s/solid_holes.csv", dir);
    hl = fopen(path, fresh ? "wb" : "ab");
    snprintf(path, sizeof path, "%s/solid_groups.csv", dir); gl = fopen(path, fresh ? "wb" : "ab");
    if (!hl || !gl) goto done;
    if (fresh && (fprintf(hl, "round,group,nodes,area,rim,guard_other,guard_own_fold,ct_median,ct_reference,verdict,rim_z,rim_y,rim_x,dark_edges,"
                              "blocker,blocker_share,offset_p50,offset_abs_p50,open_nodes,kept_nodes,owner_chart\n") < 0 ||
                  fprintf(gl, "round,group,charts,nodes,faces,cut_faces,holes,spanned,guarded,dark,energy_before,energy_after,"
                              "bad_area_before,bad_area_after,overlaps_before,overlaps_after,max_move,verdict,seconds,alpha\n") < 0)) goto done;
    if (agj_solid_fibre_lambda > 0 && ev && ev->fp) {   /* (v11) the fibre term's ledger, only with the term on */
        snprintf(path, sizeof path, "%s/solid_fibre.csv", dir); fl = fopen(path, fresh ? "wb" : "ab");
        if (!fl) goto done;
        if (fresh && fprintf(fl, "round,group,turn_deg,weight,within10_before,within10_after,mean_deg_before,mean_deg_after,verdict\n") < 0) goto done;
    }
    if (agj_solid_cuts) {                                /* (v11) the cone cuts' ledger, only with the cuts on */
        snprintf(path, sizeof path, "%s/solid_cones.csv", dir); cl = fopen(path, fresh ? "wb" : "ab");
        if (!cl) goto done;
        if (fresh && fprintf(cl, "round,group,cones,cut,branches,links,copies,faces_dropped,slits,conformal_start,verdict\n") < 0) goto done;
    }
    AgjSolidStats ss; memset(&ss, 0, sizeof ss); int bad = 0; long ng = (long)n_pieces;
    if (agj_relax_level && !restoring) {
        torn_first = calloc(n_pieces+1, sizeof *torn_first); if (!torn_first) goto done;
        for (size_t i = 0; i < run->n_rels; i++) {
            const AsmRelation *r = run->rels+i;
            if (agj_torn_usable(run, piece_of, r) && group[piece_of[r->a]] == group[piece_of[r->b]]) torn_first[group[piece_of[r->a]]+1]++;
        }
        for (size_t q = 0; q < n_pieces; q++) torn_first[q+1] += torn_first[q];
        torn_list = malloc((torn_first[n_pieces] ? torn_first[n_pieces] : 1)*sizeof *torn_list);
        size_t *at = malloc((n_pieces ? n_pieces : 1)*sizeof *at);
        if (!torn_list || !at) { free(at); free(torn_list); free(torn_first); goto done; }
        memcpy(at, torn_first, n_pieces*sizeof *at);
        for (size_t i = 0; i < run->n_rels; i++) {
            const AsmRelation *r = run->rels+i;
            if (agj_torn_usable(run, piece_of, r) && group[piece_of[r->a]] == group[piece_of[r->b]]) torn_list[at[group[piece_of[r->a]]]++] = i;
        }
        free(at);
        agj_torn_first = torn_first; agj_torn_list = torn_list;
    }
    if(restoring){
        mems=checkpoint->mems;incomplete=checkpoint->incomplete;ss=checkpoint->h.solid;
        checkpoint->mems=NULL;checkpoint->incomplete=NULL;
        fprintf(stderr,"[checkpoint] round %d SOLID restored; continuing with generated births\n",round);
    }else{
    mems = calloc(n_pieces ? n_pieces : 1, sizeof *mems); if (!mems) goto done;
    incomplete=calloc(n_pieces?n_pieces:1,1);if(!incomplete)goto done;
    size_t n_solid = 0;
    for (long q = 0; q < ng; q++) if (count[q] && (!gactive || gactive[q])) n_solid++;
    char slabel[64];
    snprintf(slabel, sizeof slabel, "grow join round %d: SOLID pass groups", round);
    size_t *sorder = NULL, n_sorder = 0;                    /* (gw4) largest first: agj_groups_largest_first */
    if (agj_groups_largest_first(run, members, first, count, gactive, (size_t)ng, &sorder, &n_sorder)) goto done;
    const long n_sq = (long)n_sorder;
    AsmProgress sprog;
    AgjLocalLinks guard_index;
    const int indexed = agj_links_make(&guard_index,run,n_source,n_pieces,members,first);
    fprintf(stderr,"[group links] %d ready=%d groups=%zu charts=%zu relations=%zu rows=%zu\n",
            round,indexed,n_pieces,run->n_charts,run->n_rels,guard_index.rows);
    AsmProgress_begin(&sprog, slabel, n_solid);
#pragma omp parallel num_threads(alf_threads())
    {
        Arena_T a = Arena_new(); AgjSolidStats mine; memset(&mine, 0, sizeof mine); long sq = 0; ApgEvidence cev;
        if (agj_solid_clone(ev, &cev)) {                 /* (v11) the CT and, with the fibre term, the fibre field */
#pragma omp atomic
            bad |= 1;
        }
#pragma omp for schedule(dynamic, 1)
        for (sq = 0; sq < n_sq; sq++) {
            const long p = (long)sorder[sq];
            if (bad) continue;
            size_t prior_refused=mine.membrane_refused_faces;
            if (agj_solid_group(a, run, members+first[p], count[p], n_source, (int32_t)p, hash, cev.ct, round, hl, gl, &cev, fl, cl, &mine,
                                mem_out ? mems+p : NULL, agj_solid_cuts, &guard_index)) {
#pragma omp atomic
                bad |= 1;
            }
            incomplete[p]=(uint8_t)(mine.membrane_refused_faces>prior_refused);
            alf_arena_renew(&a);                     /* (v9t2m) */
            AsmProgress_step(&sprog, 1);
        }
#pragma omp critical(agj_solid_sum)
        agj_solid_stats_add(&ss, &mine);
        apg_evidence_free(&cev); Arena_dispose(&a);
    }
    AsmProgress_end(&sprog);
    agj_links_release(&guard_index);
    free(sorder); sorder = NULL;
    agj_torn_first = agj_torn_list = NULL; free(torn_first); free(torn_list); torn_first = torn_list = NULL;
    if (bad) goto done;
    if(checkpoint){
        checkpoint->h.solid=ss;checkpoint->mems=mems;checkpoint->incomplete=incomplete;
        if((hl&&agc_sync_file(hl))||(gl&&agc_sync_file(gl))||(fl&&agc_sync_file(fl))||(cl&&agc_sync_file(cl)) ||
           agc_write(run,dir,checkpoint,AGC_SOLID,round))goto done;
    }
    }
    if(mem_out){
        /* Every group solve has finished: the guard must see CURRENT reading
         * coordinates, not the hash captured before SOLID moved its charts. */
        if(agj_hash_build(run,piece_of,group,n_source,hash,1))goto done;
        size_t n_birth = 0;
        for (size_t q = 0; q < n_pieces; q++) if (count[q] && !(gactive && !gactive[q]) && (mems[q].nf || incomplete[q])) n_birth++;
        char blabel[64];
        snprintf(blabel, sizeof blabel, "grow join round %d: generated birth groups", round);
        AsmProgress bprog;
        AsmProgress_begin(&bprog, blabel, n_birth);
        int birth_bad=n_birth && agj_birth_groups(run,n_pieces,members,first,count,ev,hash,mems,incomplete,gactive,&bprog);
        AsmProgress_end(&bprog);
        if(birth_bad)goto done;
    }
    /* the membranes, in group order: (gw5) one part a group, no whole-round vertex index (agj_membrane_batch) */
    if (mem_out && agj_membrane_batch(mems, n_pieces, mem_out)) goto done;
    fprintf(stderr, "[grow join] round %d: SOLID pass: membranes filled %.0f vox^2 (%.0f vox^2 of them at the layout as it was, their "
                    "group's solve refused; %.0f vox^2 of membrane past the stretch limit left open)\n", round, ss.membrane_area,
            ss.membrane_unsolved, ss.membrane_refused);
    if (ss.guard_same+ss.guard_touch+ss.guard_leftout+ss.guard_self+ss.guard_unknown)   /* (v11f) what the guard's nodes ran into */
        fprintf(stderr, "[grow join] round %d: SOLID pass: guarded membrane nodes %zu: %zu beside another group's surface ON the membrane's "
                        "plane (|offset| <= %.1f vox: an unjoined piece of the same sheet), %zu a touching layer (farther), %zu left-out "
                        "material off the plane, %zu the group's own fold, %zu of unknown offset\n", round,
                ss.guard_same+ss.guard_touch+ss.guard_leftout+ss.guard_self+ss.guard_unknown, ss.guard_same, (double)ASM_SOLID_BLOCKER_SHEET_VOX,
                ss.guard_touch, ss.guard_leftout, ss.guard_self, ss.guard_unknown);
    fprintf(stderr, "[grow join] round %d: SOLID pass: %zu groups, %zu re-flattened whole (refused: solve %zu, energy %zu, laid over "
                    "itself %zu, moved past %.0f vox %zu, more distortion %zu; too small %zu); %zu holes, %zu spanned (%zu nodes), %zu open "
                    "by the guard, %zu dark (%zu nodes open); %zu proxy nodes / %zu faces (%zu cut at a 3-D jump); symmetric Dirichlet "
                    "%.4g -> %.4g; area outside the %.0f%% band %.0f -> %.0f; at most %.1f vox moved; %zu vertices moved; %zu of them "
                    "scaled back to stay uncrossed (%zu halvings); %.1f s\n", round,
            ss.groups, ss.solved, ss.refused_solve, ss.refused_energy, ss.refused_overlap, (double)ASM_SOLID_MAX_MOVE_VOX, ss.refused_move,
            ss.refused_distortion, ss.small, ss.holes, ss.holes_spanned, ss.hole_nodes, ss.holes_guarded, ss.holes_dark, ss.open_nodes,
            ss.nodes, ss.faces, ss.cut_faces, ss.energy_before, ss.energy_after, 100*ASM_GJ_FLEX_BAND, ss.bad_before, ss.bad_after,
            ss.max_move, ss.vertices_moved, ss.partial, ss.alpha_halvings, ves_clock_sec()-t0);
    if (ss.fib_groups && ss.fib_w > 0)                   /* (v11) */
        fprintf(stderr, "[grow join] round %d: SOLID pass: fibre term (lambda %.3g): %zu groups, weighted area within 10 deg of an axis "
                        "%.1f%% -> %.1f%%, mean angle %.2f -> %.2f deg, mean |turn| %.2f deg\n", round, agj_solid_fibre_lambda, ss.fib_groups,
                100*ss.fib_in0/ss.fib_w, 100*ss.fib_in1/ss.fib_w, ss.fib_deg0/ss.fib_w, ss.fib_deg1/ss.fib_w, 57.29577951308232*ss.fib_turn/ss.fib_w);
    if (agj_solid_cuts)                                  /* (v11) */
        fprintf(stderr, "[grow join] round %d: SOLID pass: cone cuts: %zu cones, %zu cut to the border with %zu branches over %zu links "
                        "(%zu vertices copied), %zu fill/growth faces across a slit dropped, %zu slits of earlier cuts left open; %zu groups' "
                        "cut solves refused and redone uncut\n", round, ss.cones, ss.cuts, ss.cut_branches, ss.cut_links, ss.cut_copies,
                ss.cut_dropped, ss.slits, ss.cut_retries);
    if (agj_relax_level)                                 /* (2026-10-28, relax pilot) */
        fprintf(stderr, "[relax] round %d: SOLID pass at level %d: %zu groups welded: %zu geometric seam rows, %zu rows from %zu torn first-pass relations; %zu source charts moved "
                        "by the C1 field with per-vertex fallbacks avoided (%zu vertices); %zu transfers within the fine budget (%.0e of their faces), %zu solves "
                        "within the distortion budget (%.2f%% of the proxy)\n", round, agj_relax_level, agj_relax_welded_groups,
                agj_relax_weld_rows, agj_relax_torn_weld_rows, agj_relax_torn_weld_rels, agj_relax_harmonic_charts, agj_relax_harmonic_vertices, agj_relax_fine_budgeted,
                agj_relax_fine_frac(), agj_relax_bad_budgeted, 100*agj_relax_bad_frac());
    rc = 0;
done:
    agj_torn_first = agj_torn_list = NULL; free(torn_first); free(torn_list);   /* (relax pilot) */
    if(checkpoint){checkpoint->mems=NULL;checkpoint->incomplete=NULL;}
    for (size_t p = 0; mems && p < n_pieces; p++) { free(mems[p].xyz); free(mems[p].uv); free(mems[p].faces); free(mems[p].chart); }
    free(mems);free(incomplete);
    if (hl && fclose(hl)) rc = -1;
    if (gl && fclose(gl)) rc = -1;
    if (fl && fclose(fl)) rc = -1;
    if (cl && fclose(cl)) rc = -1;
    return rc;
}

/* The grow-join rounds (v6; the header above).  On return run holds its source charts again (the rounds' fill and
 * growth charts are written out and dropped); *regions_out the ribbon's regions after the joins. */
/* (v11) Round 0's contact records, from the source charts' boundary vertices: a vertex whose tangent plane holds another
 * group's surface within the contact bound (apg_hash_conflict, the test a growth front passes) gives one record -- the
 * hit's position in this chart's layout (the vertex's, plus the hit's in-plane offset through the frame of one of the
 * vertex's faces) and in the other group's (the hash's).  Counts the boundary vertices seen and the records made.
 * -1 on allocation failure. */
static int agj_boundary_fronts(const AsmRun *run, const int32_t *piece_of, const size_t *group, size_t n_source, const ApgHash *hash,
                               ApgFronts *fr, size_t *n_verts, size_t *n_hits, const uint8_t *gactive)
{
    /* (fill mode) gactive (nullable, by group root): only the active groups' rims make records */
    *n_verts = *n_hits = 0;
    for (size_t c = 0; c < n_source && c < run->n_charts; c++) {
        const AsmChart *ch = run->charts+c;
        if (piece_of[c] < 0 || !AsmChart_registered(ch) || !ch->boundary || !ch->nrm || !ch->nf) continue;
        int32_t g = (int32_t)group[piece_of[c]];
        if (gactive && !gactive[g]) continue;
        int32_t *vf = malloc((ch->nv ? ch->nv : 1)*sizeof *vf); if (!vf) return -1;   /* one face per vertex, its frame */
        for (size_t v = 0; v < ch->nv; v++) vf[v] = -1;
        for (size_t t = 0; t < ch->nf; t++) for (int e = 0; e < 3; e++) { int32_t v = ch->faces[3*t+(size_t)e]; if (vf[v] < 0) vf[v] = (int32_t)t; }
        for (size_t v = 0; v < ch->nv; v++) {
            if (!ch->boundary[v] || vf[v] < 0) continue;
            (*n_verts)++;
            double q[3] = {ch->xyz[3*v], ch->xyz[3*v+1], ch->xyz[3*v+2]}, nn[3] = {ch->nrm[3*v], ch->nrm[3*v+1], ch->nrm[3*v+2]}, p[2];
            AsmChart_point(ch, v, p);
            size_t hit = SIZE_MAX;
            int w = apg_hash_conflict(hash, q, nn, g, p[0], p[1], ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, &hit);
            if (w != 1 || hit == SIZE_MAX || hash->piece[hit] < 0 || hash->piece[hit] == g) continue;
            const float *ph = hash->xyz+3*hit; double d[3] = {ph[0]-q[0], ph[1]-q[1], ph[2]-q[2]};
            if (fabs(d[0]*nn[0]+d[1]*nn[1]+d[2]*nn[2]) > ASM_GROW_ABSORB_VOX) continue;   /* in the tangent plane, as a front */
            const int32_t *f = ch->faces+3*(size_t)vf[v];
            const float *a = ch->xyz+3*(size_t)f[0], *b = ch->xyz+3*(size_t)f[1], *cc = ch->xyz+3*(size_t)f[2];
            double e[3], dd[3], cr[3], l2 = 0, dot = 0, du = 0, dv = 0;
            for (int k = 0; k < 3; k++) { e[k] = (double)b[k]-a[k]; dd[k] = (double)cc[k]-a[k]; l2 += e[k]*e[k]; dot += e[k]*dd[k]; }
            for (int k = 0; k < 3; k++) cr[k] = e[(k+1)%3]*dd[(k+2)%3]-e[(k+2)%3]*dd[(k+1)%3];
            double len = sqrt(l2), a2 = sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
            if (len > 1e-6 && a2 > 1e-6) {           /* the face's rest frame and its Jacobian to the layout (as ala_slim's) */
                double e1[3], e2[3], fn[3], pa[2], pb[2], pc[2], gx[3], gy[3], j[4] = {0, 0, 0, 0};
                for (int k = 0; k < 3; k++) { e1[k] = e[k]/len; fn[k] = cr[k]/a2; }
                for (int k = 0; k < 3; k++) e2[k] = fn[(k+1)%3]*e1[(k+2)%3]-fn[(k+2)%3]*e1[(k+1)%3];
                AsmChart_point(ch, (size_t)f[0], pa); AsmChart_point(ch, (size_t)f[1], pb); AsmChart_point(ch, (size_t)f[2], pc);
                AsmMetricFace m = {len, dot/len, a2/len, .5*a2}; const double *P3[3] = {pa, pb, pc};
                ala_gradients(&m, gx, gy);
                for (int k = 0; k < 3; k++) { j[0] += gx[k]*P3[k][0]; j[1] += gy[k]*P3[k][0]; j[2] += gx[k]*P3[k][1]; j[3] += gy[k]*P3[k][1]; }
                double r1 = d[0]*e1[0]+d[1]*e1[1]+d[2]*e1[2], r2 = d[0]*e2[0]+d[1]*e2[1]+d[2]*e2[2];
                du = j[0]*r1+j[1]*r2; dv = j[2]*r1+j[3]*r2;
            }
            if (apg_front_push(fr, g, hash->piece[hit], p[0]+du, p[1]+dv, hash->uv[2*hit], hash->uv[2*hit+1])) { free(vf); return -1; }
            (*n_hits)++;
        }
        free(vf);
    }
    return 0;
}

#include "asm_grow_target.inc"   /* (fill mode, 2026-10-24) one user-tagged target rectangle for the rounds */
#include "asm_grow_target_cert.inc"   /* (fill mode) its per-pixel certificate, after the rounds */
static void agj_test_grid(Arena_T arena, AsmChart *ch, int K, float z0, float y0, float x0, double theta, double su, double sv,
                          double tu, double tv);
#include "asm_grow_crumbs.inc"   /* (2026-11-24, pherc1545 fragmentation; adopted 2026-11-25) the crumb pass after the rounds */

static int alf_run_growjoin(AsmRun *run, const char *dir, const ApgEvidence *ev, double ribbon_gap, double *width, double *height,
                            size_t *regions_out, const AgtTargetIn *tgt)
{
    double started = ves_clock_sec(); int rc = -1; char path[2048];
    alf_n_piece_recs = 0;                                /* (v11) the per-piece records start afresh */
    int flex_was = agj_gj_flex;                          /* (2026-11-01) VESUVIUS_GJ_FLEX for this run (agj_flex_switch) */
    agj_gj_flex = agj_flex_switch(getenv("VESUVIUS_GJ_FLEX"), agj_gj_flex);
    fprintf(stderr, "[grow join] non-rigid and zone join tries: %s (ASM_GJ_FLEX %d, VESUVIUS_GJ_FLEX %s)\n", agj_gj_flex ? "ON" : "off",
            ASM_GJ_FLEX, getenv("VESUVIUS_GJ_FLEX") ? getenv("VESUVIUS_GJ_FLEX") : "unset");
    int whole_all_was = agj_whole_all, polish_was = agj_fine_polish_on;   /* (2026-11-01, flex2) the same for these two */
    agj_whole_all = agj_flex_switch(getenv("VESUVIUS_GJ_WHOLE"), agj_whole_all);
    agj_fine_polish_on = agj_flex_switch(getenv("VESUVIUS_GJ_FINE_POLISH"), agj_fine_polish_on);
    memset(&agj_polish_tally, 0, sizeof agj_polish_tally);
    int crumbs_was = agj_crumb_pass_on;                      /* (2026-11-24) the crumb pass after the rounds */
    agj_crumb_pass_on = agj_flex_switch(getenv("VESUVIUS_GJ_CRUMBS"), agj_crumb_pass_on);
    double crumb_area_was = agj_crumb_max_area;
    {   /* VESUVIUS_GJ_CRUMB_MAX_AREA=<vox^2> (A/B only): a number in (0, 1e7], else the constant */
        const char *v = getenv("VESUVIUS_GJ_CRUMB_MAX_AREA"); char *end = NULL; double x = v ? strtod(v, &end) : 0;
        agj_crumb_max_area = v && end != v && !*end && x > 0 && x <= 1e7 ? x : ASM_GJ_CRUMB_MAX_AREA;
    }
    AgjCrumbStats crumb_st; memset(&crumb_st, 0, sizeof crumb_st);
    fprintf(stderr, "[grow join] crumb pass after the rounds: %s (ASM_GJ_CRUMB_PASS %d, VESUVIUS_GJ_CRUMBS %s; crumbs at most %.0f vox^2, "
                    "touch %.1f vox in plane, motion rms %.1f vox)\n", agj_crumb_pass_on ? "ON" : "off", ASM_GJ_CRUMB_PASS,
            getenv("VESUVIUS_GJ_CRUMBS") ? getenv("VESUVIUS_GJ_CRUMBS") : "unset", agj_crumb_max_area, ASM_GJ_CRUMB_REACH_VOX,
            ASM_GJ_CRUMB_RMS_VOX);
    int gen_polish_was = agj_gen_polish_on;                  /* (2026-11-02, flex4) the generated-material polish */
    agj_gen_polish_on = agj_flex_switch(getenv("VESUVIUS_GJ_GEN_POLISH"), agj_gen_polish_on);
    memset(&agj_gen_polish_tally, 0, sizeof agj_gen_polish_tally);
    fprintf(stderr, "[grow join] generated-material polish in non-rigid joins' transactions: %s (ASM_GJ_GEN_POLISH %d, VESUVIUS_GJ_GEN_POLISH %s)\n",
            agj_gen_polish_on ? "ON" : "off", ASM_GJ_GEN_POLISH, getenv("VESUVIUS_GJ_GEN_POLISH") ? getenv("VESUVIUS_GJ_GEN_POLISH") : "unset");
    fprintf(stderr, "[grow join] whole joins in every round: %s (VESUVIUS_GJ_WHOLE %s; per-round budget %s); whole-join fine polish: %s "
                    "(VESUVIUS_GJ_FINE_POLISH %s; %d rings, %d SLIM iterations, patches of at most %d faces)\n",
            agj_whole_all ? "ON" : "off", getenv("VESUVIUS_GJ_WHOLE") ? getenv("VESUVIUS_GJ_WHOLE") : "unset",
            getenv("VESUVIUS_GJ_WHOLE_PER_ROUND") ? getenv("VESUVIUS_GJ_WHOLE_PER_ROUND") : "default",
            agj_fine_polish_on ? "ON" : "off", getenv("VESUVIUS_GJ_FINE_POLISH") ? getenv("VESUVIUS_GJ_FINE_POLISH") : "unset",
            ASM_GJ_FINE_POLISH_RINGS, ASM_GJ_FINE_POLISH_ITERS, ASM_GJ_FINE_POLISH_MAX_FACES);
    size_t n_source = run->n_charts, nr = run->n_rels, n_pieces = 0, n_surf = 0, rounds = 0;
    Arena_T scratch = Arena_new();
    AlfStats st; memset(&st, 0, sizeof st); ApgStats gst; memset(&gst, 0, sizeof gst); AgjStats js; memset(&js, 0, sizeof js);
    AgjSurface *surf = NULL; int32_t *piece_of = NULL, *owner_map = NULL, *gsrc = NULL; size_t *group = NULL, *root_chart = NULL;
    AgjMotion *motion = NULL; AgjPackRow *rows = NULL; FILE *ledger = NULL;
    AgjMemo memo; memset(&memo, 0, sizeof memo); uint32_t *gver = NULL;   /* (v9c) the join memo across rounds */
    size_t *count = NULL, *first = NULL, *members = NULL, *fillp = NULL; double *order = NULL, *shift = NULL, *ext = NULL;
    size_t *gorder = NULL;
    ApgHash hash; memset(&hash, 0, sizeof hash);
    AlfBatch fill_parts, grow_parts; memset(&fill_parts,0,sizeof fill_parts); memset(&grow_parts,0,sizeof grow_parts);
    ApgFronts fr; memset(&fr, 0, sizeof fr);
    AgtState tg; memset(&tg, 0, sizeof tg); tg.in = tgt; int have_tgt = tgt != NULL;   /* (fill mode) the target, resolved in the first round */
    double *order_t = NULL;
    size_t round_grown[ASM_GROWJOIN_ROUNDS+1], round_joins[ASM_GROWJOIN_ROUNDS+1], round_fronts[ASM_GROWJOIN_ROUNDS+1];
    double round_seconds[ASM_GROWJOIN_ROUNDS+1];
    for (int k = 0; k <= ASM_GROWJOIN_ROUNDS; k++) { round_grown[k] = round_joins[k] = round_fronts[k] = 0; round_seconds[k] = 0; }
    AgcState checkpoint={0};checkpoint.target=&tg;
    int checkpoints=agc_header(run,&checkpoint.h)==0;
    int resumed=checkpoints&&checkpoint.h.loop,saved_phase=resumed?checkpoint.h.phase:-1,saved_round=resumed?checkpoint.h.round:0;
#define AGC_CAPTURE() do { \
    checkpoint.h.loop=1;checkpoint.h.n_source=n_source;checkpoint.h.n_pieces=n_pieces;checkpoint.h.n_surf=n_surf; \
    checkpoint.h.rounds=rounds;checkpoint.h.have_tgt=have_tgt;checkpoint.h.target_present=tgt!=NULL;checkpoint.h.st=st;checkpoint.h.gst=gst;checkpoint.h.js=js; \
    checkpoint.h.n_fronts=fr.n;checkpoint.h.n_memo=memo.n;checkpoint.h.n_records=alf_n_piece_recs; \
    checkpoint.h.elapsed=ves_clock_sec()-started;checkpoint.h.width=width?*width:0;checkpoint.h.height=height?*height:0; \
    memcpy(checkpoint.h.round_grown,round_grown,sizeof round_grown);memcpy(checkpoint.h.round_joins,round_joins,sizeof round_joins); \
    memcpy(checkpoint.h.round_fronts,round_fronts,sizeof round_fronts);memcpy(checkpoint.h.round_seconds,round_seconds,sizeof round_seconds); \
    checkpoint.piece_of=piece_of;checkpoint.owner_map=owner_map;checkpoint.group=group;checkpoint.root_chart=root_chart; \
    checkpoint.motion=motion;checkpoint.rows=rows;checkpoint.gver=gver;checkpoint.surf=surf;checkpoint.memo=memo;checkpoint.fronts=fr; \
} while(0)
#define AGC_SAVE(phase) do { if(checkpoints){AGC_CAPTURE();checkpoint.h.final_fill=final_fill; \
    checkpoint.h.gr=gr;checkpoint.h.sr=sr;checkpoint.h.jr=jr;checkpoint.h.kept=kept;checkpoint.h.n_groups=n_groups; \
    checkpoint.h.shown=shown;checkpoint.h.round_elapsed=ves_clock_sec()-t0; \
    if((ledger&&agc_sync_file(ledger)) || agc_write(run,dir,&checkpoint,(phase),round))goto done;}}while(0)
    ves_mkdir(dir);
    if(resumed){
        int bad=agc_restore(run,&checkpoint);AgcHeader *h=&checkpoint.h;
        n_source=h->n_source;n_pieces=h->n_pieces;n_surf=h->n_surf;rounds=h->rounds;
        piece_of=checkpoint.piece_of;owner_map=checkpoint.owner_map;group=checkpoint.group;root_chart=checkpoint.root_chart;
        motion=checkpoint.motion;rows=checkpoint.rows;gver=checkpoint.gver;surf=checkpoint.surf;memo=checkpoint.memo;fr=checkpoint.fronts;
        st=h->st;gst=h->gst;js=h->js;have_tgt=h->have_tgt;started-=h->elapsed;
        memcpy(round_grown,h->round_grown,sizeof round_grown);memcpy(round_joins,h->round_joins,sizeof round_joins);
        memcpy(round_fronts,h->round_fronts,sizeof round_fronts);memcpy(round_seconds,h->round_seconds,sizeof round_seconds);
        if(bad || (!agc_bench && agc_restore_logs(dir,&checkpoint)))goto done;
        if(agc_bench)checkpoint.h.identity[0]=0;   /* (join_fast_v1) BENCH: agc_write writes nothing without an identity */
        gsrc=malloc((n_source?n_source:1)*sizeof *gsrc);if(!gsrc)goto done;
    }else{
    /* 1. the pieces: charts joined by passing required seams (as the fill and the audit count them), dense */
    AsmSeamMeasure *m = ARENA_CALLOC(scratch, nr ? nr : 1, sizeof *m);
    if (AsmField_measure_source_seams(run, m)) goto done;
    size_t *parent = ARENA_ALLOC(scratch, (n_source ? n_source : 1)*sizeof *parent);
    for (size_t c = 0; c < n_source; c++) parent[c] = c;
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        if (r->a < 0 || r->b < 0 || r->a == r->b || !m[i].pass || !AsmField_relation_required(r)) continue;
        if ((size_t)r->a >= n_source || (size_t)r->b >= n_source) continue;
        if (!AsmChart_registered(run->charts+r->a) || !AsmChart_registered(run->charts+r->b)) continue;
        size_t a = apr_root(parent, (size_t)r->a), b = apr_root(parent, (size_t)r->b); if (a != b) parent[a > b ? a : b] = a < b ? a : b;
    }
    size_t *pidx = ARENA_ALLOC(scratch, (n_source ? n_source : 1)*sizeof *pidx);
    for (size_t c = 0; c < n_source; c++) pidx[c] = SIZE_MAX;
    for (size_t c = 0; c < n_source; c++) if (AsmChart_registered(run->charts+c)) { size_t r = apr_root(parent, c); if (pidx[r] == SIZE_MAX) pidx[r] = n_pieces++; }
    piece_of = malloc((n_source ? n_source : 1)*sizeof *piece_of); owner_map = malloc((n_source ? n_source : 1)*sizeof *owner_map);
    gsrc = malloc((n_source ? n_source : 1)*sizeof *gsrc);
    group = malloc((n_pieces ? n_pieces : 1)*sizeof *group); root_chart = malloc((n_pieces ? n_pieces : 1)*sizeof *root_chart);
    motion = malloc((n_pieces ? n_pieces : 1)*sizeof *motion); rows = calloc(n_source ? n_source : 1, sizeof *rows);
    gver = calloc(n_pieces ? n_pieces : 1, sizeof *gver);
    if (!piece_of || !owner_map || !gsrc || !group || !root_chart || !motion || !rows || !gver) goto done;
    for (size_t c = 0; c < n_source; c++) {
        piece_of[c] = AsmChart_registered(run->charts+c) ? (int32_t)pidx[apr_root(parent, c)] : -1; owner_map[c] = -1;
        if (piece_of[c] >= 0 && apr_root(parent, c) == c) root_chart[piece_of[c]] = c;
    }
    for (size_t p = 0; p < n_pieces; p++) { group[p] = p; motion[p] = agj_identity(); }
    {   /* (2026-11-24, pherc1545 fragmentation) the ledger's piece index -> its root chart, for analysis (grow_pieces.csv) */
        snprintf(path, sizeof path, "%s/grow_pieces.csv", dir); FILE *gp = fopen(path, "wb");
        if (gp) {
            int ok = fprintf(gp, "piece,root_chart\n") > 0;
            for (size_t p = 0; ok && p < n_pieces; p++) ok = fprintf(gp, "%zu,%zu\n", p, root_chart[p]) > 0;
            if (fclose(gp) || !ok) fprintf(stderr, "[grow join] grow_pieces.csv: write failed (analysis only)\n");
        }
    }
    snprintf(path, sizeof path, "%s/region_pack.csv", dir);
    if (agj_read_pack(path, n_source, rows)) { fprintf(stderr, "[grow join] cannot read %s\n", path); goto done; }
    }
    agj_evidence_init();
    snprintf(path, sizeof path, "%s/grow_joins.csv", dir); ledger = fopen(path, resumed && !agc_bench?"ab":"wb"); if (!ledger) goto done;
    if ((!resumed || agc_bench) && fprintf(ledger, "round,a,b,records,rms,rms_mirror,unimodal_vox,unimodal_deg,overlap_cells,b_cells,theta_deg,tx,ty,verdict,"
                        "flex_verdict,flex_rows,flex_dropped,flex_rms,flex_p90,flex_bad_before,flex_bad_after,flex_window_area,"
                        "flex_seconds,zones,whole_verdict,whole_rows,whole_dropped,whole_rms,whole_p90,whole_bad_before,whole_bad_after,"
                        "whole_area,whole_seconds,over_conflict,trim_cells_a,trim_cells_b,layer_share,layer_off,unimodal_disp_vox,extent_vox\n") < 0) goto done;
    /* 2. the rounds, then one FILL-ONLY pass (v7): the last round's growth leaves trails and holes that no later round's
     *    fill phase closes */
    int final_fill = 0, first_round = agj_join_first ? 0 : 1;   /* (v11) round 0: the source pieces joined before any growth */
    if(resumed)final_fill=checkpoint.h.final_fill;
    if(resumed && agc_continue && saved_phase==AGC_BIRTHS && final_fill){   /* (2026-10-28) CONTINUE (asm_grow_checkpoint.inc) */
        final_fill=0;
        fprintf(stderr,"[checkpoint] CONTINUE: the final fill-only pass after round %d is undone; the rounds go on from round %d "
                       "(to round %d at most, or a stall, or a new STOP)\n",saved_round,saved_round+1,ASM_GROWJOIN_ROUNDS);
    }
    if(resumed && agc_finish){                  /* (2026-10-27) FINISH: no more joins (asm_grow_checkpoint.inc) */
        if(saved_phase==AGC_GROWTH){
            agc_finish_dropped=fr.n;
            fprintf(stderr,"[checkpoint] FINISH: round %d's %zu join front records dropped: its joins are skipped\n",saved_round,fr.n);
            fr.n=0;
        }
        if(saved_phase==AGC_BIRTHS){
            final_fill=1;
            fprintf(stderr,"[checkpoint] FINISH: round %d ended (births); the final fill-only pass follows\n",saved_round);
        }
    }
    else if(!resumed && checkpoints){AGC_CAPTURE();if(agc_sync_file(ledger)||agc_write(run,dir,&checkpoint,AGC_LOAD,first_round))goto done;}
    if(resumed && saved_phase==AGC_FINAL)goto repack;
    for (int round = resumed?saved_round+(saved_phase==AGC_BIRTHS):first_round; ; round++) {
        double t0 = ves_clock_sec(); size_t nc = run->n_charts; int fill_only = final_fill, join_only = round == 0;
        int continuing=resumed && round==saved_round && saved_phase!=AGC_LOAD;
        agj_relax_set(round);                            /* (2026-10-28, relax pilot) this round's gates */
        if (agj_relax_level)
            fprintf(stderr, "[relax] round %d: level %d: rigid rms %.1f vox, thirds %.1f vox / %.0f deg, overlap %.0f%%, mirror ties and "
                            "short fronts judged by the rms, whole joins for refused seams of %d+ records (at most %d), fine budget %.0e, "
                            "distortion budget %.2f%%, seam welds and harmonic rims in the SOLID pass\n", round, agj_relax_level,
                    agj_gate_rms(), agj_gate_uni_vox(), agj_gate_uni_deg(), 100*agj_gate_overlap(), ASM_RELAX_WHOLE_MIN_RECORDS,
                    (int)agj_relax_whole_left, agj_relax_fine_frac(), 100*agj_relax_bad_frac());   /* the budget in force (VESUVIUS_GJ_WHOLE_PER_ROUND) */
        ApgStats gr={0};AlfStats sr={0};AgjStats jr={0};size_t kept=0;
        if(continuing){gr=checkpoint.h.gr;sr=checkpoint.h.sr;jr=checkpoint.h.jr;kept=checkpoint.h.kept;t0-=checkpoint.h.round_elapsed;}
        size_t *nc_count = realloc(count, n_pieces*sizeof *count); if (!nc_count) goto done; count = nc_count;
        size_t *nf_first = realloc(first, (n_pieces+1)*sizeof *first); if (!nf_first) goto done; first = nf_first;
        size_t *nm = realloc(members, (nc ? nc : 1)*sizeof *members); if (!nm) goto done; members = nm;
        size_t *nfl = realloc(fillp, (n_pieces ? n_pieces : 1)*sizeof *fillp); if (!nfl) goto done; fillp = nfl;
        double *no = realloc(order, 2*(n_pieces ? n_pieces : 1)*sizeof *order); if (!no) goto done; order = no;
        memset(count, 0, n_pieces*sizeof *count);
        for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c)) count[group[piece_of[c]]]++;
        first[0] = 0; for (size_t p = 0; p < n_pieces; p++) first[p+1] = first[p]+count[p];
        memcpy(fillp, first, n_pieces*sizeof *fillp);
        for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c)) members[fillp[group[piece_of[c]]]++] = c;
        size_t n_groups = 0; double shown = 0;
        for (size_t p = 0; p < n_pieces; p++) if (count[p]) {
            double a = 0; for (size_t k = 0; k < count[p]; k++) a += run->charts[members[first[p]+k]].area3d;
            order[2*n_groups] = a; order[2*n_groups+1] = (double)p; n_groups++; shown += a;
        }
        qsort(order, n_groups, 2*sizeof *order, apg_area_order);
        /* the hash: every laid-out surface by its group, and the charts left out (absorbable, v5d) */
        if (agj_hash_build(run, piece_of, group, n_source, &hash, 0)) goto done;
        fprintf(stderr, "[grow join] %s %d: %zu pieces in %zu groups, %.0f vox^2 shown, %zu points in the hash\n",
                join_only ? "join-first round" : fill_only ? "final fill after round" : "round", fill_only ? round-1 : round, n_pieces, n_groups,
                shown, hash.n);
        /* (fill mode) the target: resolved once (its group, its anchors), the rect re-placed from the anchors every round, the
         * active groups and the growth order (the target first) */
        size_t n_groups_t = n_groups; const double *ord = order;
        if (have_tgt && round == first_round && !continuing) {
            int rr = agt_resolve(&tg, run, piece_of, group, root_chart, n_pieces, n_source);
            if (rr < 0) goto done;
            if (rr > 0) have_tgt = 0;                   /* unresolved: the run goes on as without a target; the record says so */
        }
        if (have_tgt && !continuing) {
            if (agt_refit(&tg, run, piece_of, group))
                fprintf(stderr, "[target] round %d: too few anchors in the target group for a re-fit: the last placement stands\n", round);
            agt_group_active(&tg, group, n_pieces);
            double *no_t = realloc(order_t, 2*(n_groups ? n_groups : 1)*sizeof *order_t); if (!no_t) goto done; order_t = no_t;
            n_groups_t = agt_order(&tg, order, n_groups, order_t); ord = order_t;
            if (round == first_round) {
                if (agt_coverage(&tg, run, piece_of, group, &tg.cover_inside, &tg.cover0)) {
                    snprintf(tg.state, sizeof tg.state, "grid_too_large");
                    fprintf(stderr, "[target] B past %.0f px or unplaced: no coverage measured\n", (double)ASM_TARGET_MAX_PX);
                }
                tg.cover_prev = tg.cover_now = tg.cover0;
            }
            tg.hook.root = tg.root; if (!fill_only) { tg.hook.rows.n = 0; tg.hook.n_abs = 0; }   /* the final pass grows nothing: the rows stand */
            fprintf(stderr, "[target] round %d: target group root %zu, %zu of %zu groups active, B [%.0f, %.0f] x [%.0f, %.0f] (%.0f px inside "
                            "the rect, %.0f covered = %.1f%%)\n", round, tg.root, n_groups_t, n_groups, tg.hook.box[0], tg.hook.box[1],
                    tg.hook.box[2], tg.hook.box[3], tg.cover_inside, tg.cover_prev, tg.cover_inside > 0 ? 100*tg.cover_prev/tg.cover_inside : 0.0);
        }
        /* grow every group (round 0 of the join-first order grows nothing: its records come from the source charts' rims) */
        if(!continuing || saved_phase<AGC_GROWTH){
        fr.n = 0;
        if (join_only) {
            size_t nbv = 0, nbh = 0;
            if (agj_boundary_fronts(run, piece_of, group, n_source, &hash, &fr, &nbv, &nbh, have_tgt ? tg.gactive : NULL)) goto done;
            fprintf(stderr, "[grow join] join-first round 0: %zu boundary vertices of the source charts, %zu records of another "
                            "piece's surface in their tangent plane\n", nbv, nbh);
        } else {
            FILE *rl = NULL;                             /* (v11) the rim ledger: the last growth round's stands */
            if (!fill_only) {
                snprintf(path, sizeof path, "%s/grow_rims.csv", dir); rl = fopen(path, "wb");
                if (!rl || fprintf(rl, "round,chart,why,z,y,x,u,v\n") < 0) { if (rl) fclose(rl); goto done; }
            }
            /* (2026-11-02) the final fill-only pass bridges (GrowPatch's standard); the rounds' fills keep the CT-gated closing */
            int closing = fill_only ? ALF_CLOSE_BRIDGE : round > 1 ? ALF_CLOSE_TRAILS : ALF_CLOSE_NONE;
            int grc = alf_grow_all(run, ev, ord, n_groups_t, members, first, count, &hash, NULL, &sr, NULL, &gr, started,
                                   ribbon_gap > 0, owner_map, &fr, closing, fill_only, round, rl, &fill_parts, &grow_parts, have_tgt ? &tg.hook : NULL, dir);
            if (rl && fclose(rl)) grc = -1;
            if (grc) goto done;
            kept = gr.nodes+gr.gap_filled-gr.resolved_overlap-gr.resolved_detached;
            apg_stats_add(&gst, &gr); agj_fill_stats_add(&st, &sr);
            /* the round's fill and growth become charts of their groups */
            for (size_t c = 0; c < n_source; c++) gsrc[c] = piece_of[c] >= 0 ? (int32_t)group[piece_of[c]] : -1;
            size_t before = run->n_charts;
            if (agj_push_batch(run,&fill_parts,gsrc,n_pieces,1,&surf,&n_surf,n_source) ||
                agj_push_batch(run,&grow_parts,gsrc,n_pieces,2,&surf,&n_surf,n_source)) goto done;
            alf_batch_free(&fill_parts); alf_batch_free(&grow_parts);
            int32_t *np = realloc(piece_of, run->n_charts*sizeof *piece_of); if (!np) goto done; piece_of = np;
            int32_t *no2 = realloc(owner_map, run->n_charts*sizeof *owner_map); if (!no2) goto done; owner_map = no2;
            for (size_t c = before; c < run->n_charts; c++) {
                int32_t own = surf[c-n_source].vown[0];
                piece_of[c] = gsrc[own]; owner_map[c] = own;
            }
            if (have_tgt && tg.hook.absorb_prov && agt_trim_foreign(&tg, run, piece_of, group, n_source, before)) goto done;   /* (fill mode) */
        }
        if (fill_only) {
            if (agj_dedup_round(run, piece_of, n_pieces, n_source, group, "final fill", &count, &first, &members, &fillp)) goto done;
            fprintf(stderr, "[grow join] final fill: %zu holes filled (%.0f vox^2), %zu kept open by the guard (%.0f vox^2; its nodes over "
                            "another piece %zu, over the piece's own fold %zu), %zu by the stretch gate, %zu by the CT gate (%.0f vox^2); "
                            "%.1f s\n", sr.holes_filled, sr.fill_area, sr.holes_guarded, sr.guarded_area, sr.guard_other, sr.guard_self,
                    sr.holes_stretched, sr.holes_dark, sr.dark_area, ves_clock_sec()-t0);
            AGC_SAVE(AGC_FINAL);
            break;
        }
        /* the distortion fix: every group's badly stretched growth and fill re-flattened on its proxy (in parallel), the
         * round's records carried along.  LOCAL (v7b): only the nodes within ASM_GJ_FIX_REACH_VOX of a face outside the
         * ASM_GJ_FIX_BAND band move; the GLOBAL relaxation of v6b/v7 (every free node) laid 45 of 54 groups of the 4x5x5
         * over themselves (gj6) and swung arms by up to 374 vox (gj5) */
        AgjFlatStats fsr; memset(&fsr, 0, sizeof fsr);
        if (agj_fix_groups) {
            size_t nc2 = run->n_charts;
            size_t *nm2 = realloc(members, (nc2 ? nc2 : 1)*sizeof *members); if (!nm2) goto done; members = nm2;
            memset(count, 0, n_pieces*sizeof *count);
            for (size_t c = 0; c < nc2; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c)) count[group[piece_of[c]]]++;
            first[0] = 0; for (size_t p = 0; p < n_pieces; p++) first[p+1] = first[p]+count[p];
            memcpy(fillp, first, n_pieces*sizeof *fillp);
            for (size_t c = 0; c < nc2; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c)) members[fillp[group[piece_of[c]]]++] = c;
            AgjProxy *px = calloc(n_pieces ? n_pieces : 1, sizeof *px); if (!px) goto done;
            long n_flat = (long)n_pieces; int bad = 0; double tf = ves_clock_sec();
#pragma omp parallel num_threads(alf_threads())
            {
                Arena_T a = Arena_new(); AgjFlatStats mine; memset(&mine, 0, sizeof mine); long p = 0;
                ApgEvidence fine_evidence={0};
                if(ev && apg_evidence_clone(ev,&fine_evidence)){
#pragma omp atomic
                    bad |= 1;
                }
#pragma omp for schedule(dynamic, 1)
                for (p = 0; p < n_flat; p++) {
                    if (bad || !count[p]) continue;
                    if (agj_fix_group(a, run, members+first[p], count[p], n_source, px+p, &mine, &fine_evidence)) {
#pragma omp atomic
                        bad |= 1;
                    }
                    alf_arena_renew(&a);             /* (v9t2m) */
                }
#pragma omp critical(agj_flat)
                {
                    fsr.groups += mine.groups; fsr.solved += mine.solved; fsr.failed += mine.failed; fsr.nodes += mine.nodes;
                    fsr.faces += mine.faces; fsr.energy_before += mine.energy_before; fsr.energy_after += mine.energy_after;
                    fsr.conflicts += mine.conflicts; fsr.unchanged += mine.unchanged; fsr.fixed += mine.fixed; fsr.moved += mine.moved;
                    fsr.max_move = fmax(fsr.max_move, mine.max_move); fsr.overlapped += mine.overlapped;
                }
                Arena_dispose(&a);
                apg_evidence_free(&fine_evidence);
            }
            fsr.seconds = ves_clock_sec()-tf;
            for (size_t i = 0; !bad && i < fr.n; i++) {
                ApgFront *f = fr.f+i;
                if (f->a < 0 || f->b < 0 || (size_t)f->a >= n_pieces || (size_t)f->b >= n_pieces) continue;
                double pa[2] = {f->ua, f->va}, pb[2] = {f->ub, f->vb}, da[2], db[2];
                agj_proxy_disp(px+group[f->a], pa, da); agj_proxy_disp(px+group[f->b], pb, db);
                f->ua = (float)(pa[0]+da[0]); f->va = (float)(pa[1]+da[1]); f->ub = (float)(pb[0]+db[0]); f->vb = (float)(pb[1]+db[1]);
            }
            for (size_t p = 0; p < n_pieces; p++) agj_proxy_free(px+p);
            free(px);
            if (bad) goto done;
            fprintf(stderr, "[grow join] round %d: distortion fix: %zu groups re-flattened (%zu refused, %zu laid over themselves so "
                            "kept, %zu with nothing free) on %zu "
                            "proxy nodes (%zu held: the source) / %zu faces, symmetric Dirichlet %.4g -> %.4g per proxy area unit; %zu "
                            "conflicting nodes left out; %zu fill and growth vertices moved, at most %.1f vox; %.1f s\n", round,
                    fsr.solved, fsr.failed, fsr.overlapped, fsr.unchanged, fsr.nodes, fsr.fixed, fsr.faces,
                    fsr.faces ? fsr.energy_before/(double)fsr.faces : 0.0, fsr.faces ? fsr.energy_after/(double)fsr.faces : 0.0,
                    fsr.conflicts, fsr.moved, fsr.max_move, fsr.seconds);
        }
        AGC_SAVE(AGC_GROWTH);
        }
        if(continuing && saved_phase>=AGC_GROWTH){n_groups=checkpoint.h.n_groups;shown=checkpoint.h.shown;}
        alf_mem_log(round, "before the joins");                     /* (v9u) */
        agj_mem_breakdown(run, n_source, &hash, &fr, round, "before the joins");
        /* the joins */
        if(!continuing || saved_phase<AGC_JOIN){
        if (agj_relax_level) {                          /* (relax pilot) the first pass's torn seams between groups as records */
            size_t torn_rels = 0; long torn = agj_torn_records(run, piece_of, group, &fr, &torn_rels);
            if (torn < 0) goto done;
            fprintf(stderr, "[relax] round %d: %zu torn first-pass relations between groups -> %ld join records\n", round, torn_rels, torn);
        }
        if (fr.n && agj_join_round(scratch, run, piece_of, n_pieces, n_source, group, motion, &fr, round, ledger, &jr, &memo, gver, &hash,
                                   have_tgt ? &tg : NULL, ev)) goto done;
        js.pairs += jr.pairs; js.considered += jr.considered; js.joined += jr.joined; js.refused_few += jr.refused_few;
        js.refused_rms += jr.refused_rms; js.refused_mirror += jr.refused_mirror; js.refused_unimodal += jr.refused_unimodal; js.refused_parallel += jr.refused_parallel;
        js.refused_short += jr.refused_short; js.refused_overlap += jr.refused_overlap; js.same_group += jr.same_group;
        js.inconsistent += jr.inconsistent; js.flex_tried += jr.flex_tried; js.flex_joined += jr.flex_joined;
        js.rigid_joined += jr.rigid_joined; js.flex_seconds += jr.flex_seconds; js.stale += jr.stale; js.zone_joined += jr.zone_joined; js.mirror_joined += jr.mirror_joined;
        js.whole_tried += jr.whole_tried; js.whole_joined += jr.whole_joined; js.whole_seconds += jr.whole_seconds;
        js.memo_skipped += jr.memo_skipped;
        js.trim_joined += jr.trim_joined; js.trim_faces += jr.trim_faces; js.trim_area += jr.trim_area;   /* (v9t) */
        AGC_SAVE(AGC_JOIN);
        }
        alf_mem_log(round, "after the joins");                      /* (v9u) */
        agj_mem_breakdown(run, n_source, &hash, &fr, round, "after the joins");
        if (agc_bench && continuing) {                               /* (join_fast_v1) BENCH: the replayed join step, then the end */
            fprintf(stderr, "[bench] round %d join step: %zu pairs, %zu JOINED (%zu rigid, %zu non-rigid of %zu tried in %.1f s, %zu whole "
                            "of %zu tried in %.1f s); %zu refusals standing; refused: few %zu, rms %zu, mirror %zu, unimodal %zu, short %zu, "
                            "overlap %zu (incl. the final transaction), parallel layer %zu; loops %zu\n", round, jr.pairs, jr.joined,
                    jr.rigid_joined, jr.flex_joined, jr.flex_tried, jr.flex_seconds, jr.whole_joined, jr.whole_tried, jr.whole_seconds,
                    jr.memo_skipped, jr.refused_few, jr.refused_rms, jr.refused_mirror, jr.refused_unimodal, jr.refused_short,
                    jr.refused_overlap, jr.refused_parallel, jr.same_group);
            fprintf(stderr, "[bench] round %d join step %.1f s wall: prep %.1f s; %zu waves (%zu of one pair, %.1f s), evaluations %.1f s; "
                            "merges %.1f s (charts %.1f, records %.1f, cells %.1f, points %.1f)\n", round, jr.t_join, jr.t_prep, jr.waves,
                    jr.waves_single, jr.t_eval_single, jr.t_eval, jr.t_merge, jr.t_merge_move, jr.t_merge_records, jr.t_merge_cells,
                    jr.t_merge_pts);
            agj_prof_report(round, &jr);
            fprintf(stderr, "[bench] done: the process ends here (nothing else is written)\n");
            if (ledger) fflush(ledger);
            fflush(stderr); fflush(stdout);
            exit(0);
        }
        /* the SOLID pass (v8): every group one surface, its holes spanned where the papyrus is, re-flattened whole */
        if (agj_solid_pass) {
            AlfBatch mem; memset(&mem, 0, sizeof mem);               /* (gw5) the groups' membranes, one part a group */
            if (have_tgt) agt_group_active(&tg, group, n_pieces);   /* (fill mode) the frozen groups skip the pass */
            if (agj_solid_round(run, piece_of, n_pieces, n_source, group, ev, &hash, round, round == first_round, dir, &count, &first,
                                &members, &fillp, &mem, have_tgt ? tg.gactive : NULL,checkpoints?&checkpoint:NULL)) {
                alf_batch_free(&mem); goto done;
            }
            if (mem.n) {                                              /* (v8h) the membranes become fill charts of their groups */
                for (size_t c = 0; c < n_source; c++) gsrc[c] = piece_of[c] >= 0 ? (int32_t)group[piece_of[c]] : -1;
                size_t before2 = run->n_charts;
                int pr = agj_push_batch(run, &mem, gsrc, n_pieces, 3, &surf, &n_surf, n_source);   /* kind 3: a membrane (exports as fill) */
                alf_batch_free(&mem);
                if (pr) goto done;
                int32_t *np2 = realloc(piece_of, run->n_charts*sizeof *piece_of); if (!np2) goto done; piece_of = np2;
                int32_t *no3 = realloc(owner_map, run->n_charts*sizeof *owner_map); if (!no3) goto done; owner_map = no3;
                for (size_t c = before2; c < run->n_charts; c++) {
                    int32_t own = surf[c-n_source].vown[0];
                    piece_of[c] = gsrc[own]; owner_map[c] = own;
                }
            } else alf_batch_free(&mem);
        }
        {   /* (v8l) the round's copies of shown papyrus out */
            char what[64]; snprintf(what, sizeof what, "round %d", round);
            if (agj_dedup_round(run, piece_of, n_pieces, n_source, group, what, &count, &first, &members, &fillp)) goto done;
        }
        alf_mem_log(round, "after the SOLID pass and DEDUP");      /* (v9u) */
        agj_mem_breakdown(run, n_source, &hash, &fr, round, "after the SOLID pass and DEDUP");
        if (have_tgt) {   /* (fill mode) B's coverage after the round, and the stall rule */
            double ins = 0, cov = 0;
            if (!agt_refit(&tg, run, piece_of, group) && !agt_coverage(&tg, run, piece_of, group, &ins, &cov)) { tg.cover_inside = ins; tg.cover_now = cov; }
            double gain = tg.cover_now-tg.cover_prev;
            tg.stalled = gain < ASM_TARGET_STALL_FRAC*tg.cover_inside ? tg.stalled+1 : 0;
            if (tg.n_cover < ASM_GROWJOIN_ROUNDS+2) { tg.cover_round[tg.n_cover] = tg.cover_now; tg.round_of[tg.n_cover] = round; tg.n_cover++; }
            fprintf(stderr, "[target] round %d: B covered %.0f of %.0f px (%.1f%%), %+.0f px this round (%s); %d round(s) under the stall gain\n",
                    round, tg.cover_now, tg.cover_inside, tg.cover_inside > 0 ? 100*tg.cover_now/tg.cover_inside : 0.0, gain,
                    gain < 0 ? "a loss: cuts, trims or dedup" : "gain", tg.stalled);
            tg.cover_prev = tg.cover_now;
            /* (2026-10-24) the round's SNAPSHOT of the deliverable: the target piece and its record into <dir>/rounds/round_N/, so
             * the run can be inspected while it runs and keeps its last round after a kill (orch 20688: four rounds, nothing
             * written); the pack rows are left out (no re-pack yet), the final records at <dir>/ are unchanged */
            if (tg.resolved) {
                char rdir[2048]; double ts = ves_clock_sec();
                snprintf(rdir, sizeof rdir, "%s/rounds", dir); ves_mkdir(rdir);
                snprintf(rdir, sizeof rdir, "%s/rounds/round_%d", dir, round); ves_mkdir(rdir);
                if (agt_write_piece(&tg, run, piece_of, group, surf, n_source, owner_map, rdir, NULL, motion, NULL, n_pieces) ||
                    agt_write_json(&tg, rdir, (size_t)round, root_chart, n_pieces))
                    fprintf(stderr, "[target] round %d: the snapshot in %s failed (the run goes on)\n", round, rdir);
                else
                    fprintf(stderr, "[target] round %d: snapshot written to %s (%.1f s)\n", round, rdir, ves_clock_sec()-ts);
            }
        }
        round_grown[round] = kept; round_joins[round] = jr.joined; round_fronts[round] = fr.n; round_seconds[round] = ves_clock_sec()-t0;
        rounds = (size_t)round;
        if (gr.ct_band || gr.refused_ct_fibre)   /* (v11h) */
            fprintf(stderr, "[grow join] round %d: CT band where F0 is silent: %zu nodes accepted at the acceptance step, %zu refused for no fibre "
                            "presence\n", round, gr.ct_band, gr.refused_ct_fibre);
        fprintf(stderr, "[grow join] round %d: %zu stale front records dropped (a side off its piece's final layout)\n", round, jr.stale);
        fprintf(stderr, "[grow join] round %d: grew %zu vox^2; %zu front records (%zu growing, %zu from the resolution), %zu pairs, "
                        "%zu JOINED (%zu non-rigid of %zu tried in %.1f s, %zu of them at one contact zone, %zu across a fold, %zu whole of %zu tried "
                        "in %.1f s; %zu rigid; %zu refusals standing, not evaluated again; %zu trimmed: %zu fill/growth faces, %.0f vox^2); "
                        "refused: few %zu, rms %zu, mirror %zu, "
                        "unimodal %zu, short %zu, overlap %zu, parallel layer %zu (no solve); loops %zu (%zu inconsistent); %.1f s\n", round, kept, fr.n, gr.fronts,
                gr.resolution_fronts, jr.pairs, jr.joined, jr.flex_joined, jr.flex_tried, jr.flex_seconds, jr.zone_joined, jr.mirror_joined,
                jr.whole_joined, jr.whole_tried, jr.whole_seconds, jr.rigid_joined, jr.memo_skipped, jr.trim_joined, jr.trim_faces, jr.trim_area,
                jr.refused_few, jr.refused_rms, jr.refused_mirror, jr.refused_unimodal, jr.refused_short, jr.refused_overlap, jr.refused_parallel,
                jr.same_group, jr.inconsistent, round_seconds[round]);
        fprintf(stderr, "[grow join] round %d: join step %.1f s: prep %.1f s; %zu waves (%zu of one pair, %.1f s), evaluations %.1f s "
                        "(their CPU: proxy builds %.1f s, moved cells %.1f s, trim tests %.1f s); merges %.1f s (charts %.1f, records "
                        "%.1f, cells %.1f, points %.1f)\n", round, jr.t_join, jr.t_prep, jr.waves, jr.waves_single, jr.t_eval_single,
                jr.t_eval, jr.t_try_build, jr.t_try_cells, jr.t_try_trim, jr.t_merge, jr.t_merge_move, jr.t_merge_records,
                jr.t_merge_cells, jr.t_merge_pts);
        agj_prof_report(round, &jr);                                 /* (join_fast_v1) */
        if (agj_fine_polish_on || agj_whole_all) {                   /* (2026-11-01, flex2) */
            const AgjPolishTally *pt = &agj_polish_tally;
            fprintf(stderr, "[fine polish] round %d: %zu whole joins of %zu tried (%.1f s); %zu source charts failed a whole try's transfer "
                            "check, %zu polished (%zu target faces, %zu patch faces, %zu free vertices, %zu moved; %zu untangled first), "
                            "%zu left to the check (invalid 3-D face), %zu untangling failed, %zu SLIM refused, %zu reverted, %zu patches "
                            "too large; %.1f CPU-s\n", round,
                    jr.whole_joined, jr.whole_tried, jr.whole_seconds, pt->charts, pt->polished, pt->target_faces, pt->patch_faces,
                    pt->free_vertices, pt->moved, pt->untangled, pt->unpolishable, pt->untangle_failed, pt->slim_refused, pt->reverted,
                    pt->too_large, pt->seconds);
            memset(&agj_polish_tally, 0, sizeof agj_polish_tally);
        }
        if (agj_gen_polish_on) {                                     /* (2026-11-02, flex4) */
            const AgjPolishTally *pt = &agj_gen_polish_tally;
            fprintf(stderr, "[gen polish] round %d: %zu generated charts failed a non-rigid join's material test, %zu polished (%zu target "
                            "faces, %zu patch faces, %zu moved; %zu untangled first), %zu left to the check, %zu untangling failed, %zu SLIM "
                            "refused, %zu reverted, %zu too large; %.1f CPU-s; non-rigid joins %zu (whole %zu)\n", round, pt->charts,
                    pt->polished, pt->target_faces, pt->patch_faces, pt->moved, pt->untangled, pt->unpolishable, pt->untangle_failed,
                    pt->slim_refused, pt->reverted, pt->too_large, pt->seconds, jr.flex_joined, jr.whole_joined);
            memset(&agj_gen_polish_tally, 0, sizeof agj_gen_polish_tally);
        }
        /* (v11i) the rounds end when a round joins under ASM_GROWJOIN_MIN_JOIN_FRAC of the groups AND grows under MIN_GAIN of the
         * area (v9t2m's 21^3 round 3: 7 joins of 1,050 groups and +0.5% for 1.4 h; the old rule needed zero joins) */
        /* (2026-10-24) never on round 0 itself: the join-first round grows nothing, so a run whose round 0 joins no pair ended
         * before any growth (a single piece, an area with no contact: the candidate fill mode's runs) */
        if (have_tgt) {   /* (fill mode) the target's own rule: B's coverage stalled ASM_TARGET_STALL_ROUNDS rounds in a row */
            if ((!join_only && tg.stalled >= ASM_TARGET_STALL_ROUNDS) || round == ASM_GROWJOIN_ROUNDS) final_fill = 1;
        } else if ((!join_only && (double)jr.joined <= ASM_GROWJOIN_MIN_JOIN_FRAC*(double)n_groups && (double)kept < ASM_GROWJOIN_MIN_GAIN*shown) ||
                   round == ASM_GROWJOIN_ROUNDS) final_fill = 1;
        /* (2026-10-24) a graceful STOP: a file <dir>/STOP, seen between the rounds, makes the next round the final fill-only pass;
         * the certificate, the target piece and the records follow as on a natural stall (the orchestrator's stop action touches
         * the file; a kill loses the run, as orch 20688's did after four rounds) */
        if (!final_fill && !fill_only) {
            char stopp[2048]; snprintf(stopp, sizeof stopp, "%s/STOP", dir); FILE *sf = fopen(stopp, "rb");
            if (sf) { fclose(sf); final_fill = 1; fprintf(stderr, "[grow join] round %d: STOP file found (%s): the final fill-only pass follows\n", round, stopp); }
        }
        AGC_SAVE(AGC_BIRTHS);
    }
repack:
    if (agj_crumb_pass_on && !tgt) {   /* (2026-11-24) the crumbs into the sheets they continue (asm_grow_crumbs.inc) */
        if (agj_crumb_pass(run, piece_of, n_pieces, n_source, group, motion, gver, &hash, ledger, (int)rounds+1, &crumb_st)) goto done;
        if (ledger) fflush(ledger);
        fprintf(stderr, "[grow join] crumb pass (%zu sweeps): %zu crumbs (%.0f vox^2, %zu vertices), %zu JOINED (%.0f vox^2; %zu by a reflection: wound "
                        "against the target; %zu islands in a hole of their target); refused: nothing in reach %zu, "
                        "off every candidate's plane %zu, ambiguous %zu, duplicate %zu, covered by fill or growth %zu, few points %zu, points along a line %zu, "
                        "local fit %zu, reflected fit %zu, "
                        "fit %zu, unplaced %zu; %.1f s\n", crumb_st.sweeps, crumb_st.crumbs, crumb_st.area, crumb_st.vertices, crumb_st.verdict[AGJ_CRUMB_JOINED],
                crumb_st.area_joined, crumb_st.mirrored_joined, crumb_st.islands_joined, crumb_st.verdict[AGJ_CRUMB_NONE], crumb_st.verdict[AGJ_CRUMB_STACKED], crumb_st.verdict[AGJ_CRUMB_AMBIGUOUS],
                crumb_st.verdict[AGJ_CRUMB_DUPLICATE], crumb_st.verdict[AGJ_CRUMB_COVERED], crumb_st.verdict[AGJ_CRUMB_FEW], crumb_st.verdict[AGJ_CRUMB_LINE],
                crumb_st.verdict[AGJ_CRUMB_LOCAL], crumb_st.verdict[AGJ_CRUMB_MIRROR], crumb_st.verdict[AGJ_CRUMB_FIT],
                crumb_st.verdict[AGJ_CRUMB_UNPLACED], crumb_st.seconds);
        js.joined += crumb_st.verdict[AGJ_CRUMB_JOINED];
    }
    /* 3. the re-pack: every group (all its charts) along the row in its root region's reading order */
    {
        size_t nc = run->n_charts, ng = 0;
        ext = malloc(4*(n_pieces ? n_pieces : 1)*sizeof *ext); shift = calloc(2*(n_pieces ? n_pieces : 1), sizeof *shift);
        gorder = malloc((n_pieces ? n_pieces : 1)*sizeof *gorder);
        if (!ext || !shift || !gorder) goto done;
        for (size_t p = 0; p < n_pieces; p++) { ext[4*p] = ext[4*p+2] = INFINITY; ext[4*p+1] = ext[4*p+3] = -INFINITY; }
        for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c)) {
            double *e = ext+4*group[piece_of[c]];
            for (size_t v = 0; v < run->charts[c].nv; v++) {
                double p[2]; AsmChart_point(run->charts+c, v, p);
                e[0] = fmin(e[0], p[0]); e[1] = fmax(e[1], p[0]); e[2] = fmin(e[2], p[1]); e[3] = fmax(e[3], p[1]);
            }
        }
        for (size_t p = 0; p < n_pieces; p++) if (group[p] == p && isfinite(ext[4*p]) && isfinite(ext[4*p+2])) gorder[ng++] = p;
        for (size_t i = 1; i < ng; i++) {                           /* by the root region's sequence */
            size_t r = gorder[i], j = i; size_t sr = rows[root_chart[r]].sequence;
            while (j > 0 && rows[root_chart[gorder[j-1]]].sequence > sr) { gorder[j] = gorder[j-1]; j--; }
            gorder[j] = r;
        }
        double cursor = 0, hmax = 0;
        for (size_t i = 0; i < ng; i++) {
            size_t g = gorder[i]; const double *e = ext+4*g;
            shift[2*g] = cursor-e[0]; shift[2*g+1] = -e[2];
            cursor += (e[1]-e[0])+ribbon_gap; hmax = fmax(hmax, e[3]-e[2]);
        }
        for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c) && run->charts[c].placed_uv) {
            AsmChart *ch = run->charts+c; const double *s = shift+2*group[piece_of[c]];
            for (size_t v = 0; v < ch->nv; v++) { ch->placed_uv[2*v] += s[0]; ch->placed_uv[2*v+1] += s[1]; }
        }
        if (width) *width = ng ? cursor-ribbon_gap : 0;
        if (height) *height = hmax;
        if (regions_out) {                                       /* the distinct region ids region_pack.csv will carry */
            size_t *ids = malloc((ng ? ng : 1)*sizeof *ids), n_ids = 0;
            if (!ids) goto done;
            for (size_t i = 0; i < ng; i++) ids[i] = rows[root_chart[gorder[i]]].region;
            for (size_t i = 1; i < ng; i++) { size_t t = ids[i], j = i; while (j > 0 && ids[j-1] > t) { ids[j] = ids[j-1]; j--; } ids[j] = t; }
            for (size_t i = 0; i < ng; i++) n_ids += i == 0 || ids[i] != ids[i-1];
            free(ids); *regions_out = n_ids;
        }
        /* region_pack.csv: each source chart's row with its group's region and sequence and its piece's whole motion (the
         * joins', then the re-pack's) composed into the pack's: ribbon = R(phi + theta) m(uv - origin) + R(phi) shift + t */
        snprintf(path, sizeof path, "%s/region_pack.csv", dir);
        FILE *fp = fopen(path, "wb"); if (!fp) goto done;
        int okay = fprintf(fp, "chart,protected_region,du,dv,origin_u,origin_v,cosine,sine,sequence,approx_turn_lo,approx_turn_hi,"
                               "source_supported_charts,mirror\n") >= 0;
        for (size_t c = 0; c < n_source && okay; c++) {
            const AgjPackRow *r = rows+c; if (!r->used) continue;
            AgjMotion mo = piece_of[c] >= 0 ? motion[piece_of[c]] : agj_identity();
            size_t g = piece_of[c] >= 0 ? group[piece_of[c]] : SIZE_MAX;
            double tx = mo.tx+(g != SIZE_MAX ? shift[2*g] : 0), ty = mo.ty+(g != SIZE_MAX ? shift[2*g+1] : 0);
            const AgjPackRow *root = g != SIZE_MAX ? rows+root_chart[g] : r;
            /* (v8g) a reflected motion: R_mo M (R(phi) m (uv - o) + d) + t = R_mo R(-phi) (M m) (uv - o) + R_mo M d + t */
            double du = mo.m ? -r->du : r->du, rs = mo.m ? -r->sine : r->sine;
            okay = fprintf(fp, "%zu,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%zu,%.17g,%.17g,%zu,%d\n", r->chart, root->region,
                           mo.c*du-mo.s*r->dv+tx, mo.s*du+mo.c*r->dv+ty, r->ou, r->ov, mo.c*r->cosine-mo.s*rs,
                           mo.s*r->cosine+mo.c*rs, root->sequence, r->turn_lo, r->turn_hi, r->supported, r->mirror^mo.m) >= 0;
        }
        if (fclose(fp)) okay = 0;
        if (!okay) goto done;
        fprintf(stderr, "[grow join] ribbon re-packed: %zu regions (from %zu pieces), %.1f x %.1f vox\n", ng, n_pieces,
                width ? *width : 0.0, height ? *height : 0.0);
    }
    if (tgt) {   /* (fill mode) the record and the deliverable, in the final frame */
        if (have_tgt) {
            double ins = 0, cov = 0;
            if (!agt_refit(&tg, run, piece_of, group) && !agt_coverage(&tg, run, piece_of, group, &ins, &cov)) { tg.cover_inside = ins; tg.cover_now = cov; }
            AgtCert cert;                                            /* the per-pixel certificate (asm_grow_target_cert.inc) */
            int crc = agt_certify(&tg, run, piece_of, group, surf, n_source, ev, dir, &cert); agt_cert_free(&cert);
            if (crc) goto done;
            if (agt_write_piece(&tg, run, piece_of, group, surf, n_source, owner_map, dir, rows, motion, shift, n_pieces)) goto done;
        }
        if (agt_write_json(&tg, dir, rounds, root_chart, n_pieces)) goto done;
    }
    /* 4. the exports: the fill alone, the growth alone, the render mesh (registered sources, the fill, the growth); (fill mode)
     *    skipped with a target unless ASM_TARGET_EXPORT_RIBBON: the lane reads the target piece and the records only */
    if (tgt && !ASM_TARGET_EXPORT_RIBBON) {
        fprintf(stderr, "[target] the whole-ribbon meshes are not written (ASM_TARGET_EXPORT_RIBBON 0): the target piece and the records stand\n");
        goto reports;
    }
    if (agj_stream_exports(run,surf,n_source,dir)) goto done;
    /* 5. the reports */
reports:
    st.seconds = gst.seconds = ves_clock_sec()-started;
    {
        size_t grown_total = 0; for (size_t r = 1; r <= rounds; r++) grown_total += round_grown[r];
        snprintf(path, sizeof path, "%s/piece_grow.json", dir); FILE *gj = fopen(path, "wb"); if (!gj) goto done;
        int gok = fprintf(gj, "{\"schema\":\"native-piece-grow-v3\",\"doc\":\"grow-join rounds (asm_grow_join.inc): every piece grows "
            "(asm_piece_grow.inc), the round's fill and growth become charts of their piece, pieces whose surfaces meet in their tangent "
            "plane are joined rigidly where the gates pass (grow_joins.csv), and the next round grows the joined pieces\","
            "\"pieces\":%zu,\"regions_after\":%zu,\"rounds\":%zu,\"grown_area\":%zu,\"fill_area\":%.6f,\"joins\":%zu,\"zone_joins\":%zu,"
            "\"join_pairs\":%zu,\"join_refused\":{\"few\":%zu,\"rms\":%zu,\"mirror\":%zu,\"unimodal\":%zu,\"short\":%zu,\"overlap\":%zu},"
            "\"loops\":%zu,\"loops_inconsistent\":%zu,", n_pieces, regions_out ? *regions_out : 0, rounds, grown_total,
            st.fill_area, js.joined, js.zone_joined, js.pairs, js.refused_few, js.refused_rms, js.refused_mirror, js.refused_unimodal, js.refused_short,
            js.refused_overlap, js.same_group, js.inconsistent) >= 0;
        if (gok) {   /* (2026-11-24) the crumb pass (asm_grow_crumbs.inc); "on":0 and zeros when it did not run */
            gok = fprintf(gj, "\"crumb_pass\":{\"on\":%d,\"max_area\":%g,\"crumbs\":%zu,\"area\":%.1f,\"vertices\":%zu,\"joined\":%zu,"
                              "\"area_joined\":%.1f,\"mirrored_joined\":%zu,\"refused\":{", agj_crumb_pass_on && !tgt, agj_crumb_max_area, crumb_st.crumbs,
                          crumb_st.area, crumb_st.vertices, crumb_st.verdict[AGJ_CRUMB_JOINED], crumb_st.area_joined, crumb_st.mirrored_joined) >= 0;
            for (int k = AGJ_CRUMB_NONE; k < AGJ_CRUMB_KINDS && gok; k++)
                gok = fprintf(gj, "%s\"%s\":%zu", k > AGJ_CRUMB_NONE ? "," : "", agj_crumb_name[k]+6, crumb_st.verdict[k]) >= 0;
            if (gok) gok = fprintf(gj, "},\"seconds\":%.3f},\"per_round\":[", crumb_st.seconds) >= 0;
        }
        for (size_t r = (size_t)first_round; r <= rounds && gok; r++)   /* (v11) round 0 with the join-first order */
            gok = fprintf(gj, "%s{\"round\":%zu,\"grown\":%zu,\"fronts\":%zu,\"joins\":%zu,\"seconds\":%.3f}", r > (size_t)first_round ? "," : "", r,
                          round_grown[r], round_fronts[r], round_joins[r], round_seconds[r]) >= 0;
        if (gok) gok = fprintf(gj, "],\"per_piece\":[") >= 0;           /* (v11) a group's growth per round, by its first chart */
        for (size_t r = 0; r < alf_n_piece_recs && gok; r++) {
            const AlfPieceRec *pr = alf_piece_recs+r;
            gok = fprintf(gj, "%s{\"chart\":%d,\"round\":%d,\"grown\":%zu,\"candidates\":%zu,\"refused\":{\"no_ridge\":%zu,\"ridge_too_far\":%zu,"
                              "\"ambiguous\":%zu,\"merged_band\":%zu,\"ct_gap\":%zu,\"fibre_turn\":%zu,\"other_piece\":%zu,\"self_stack\":%zu,"
                              "\"stretch\":%zu,\"strips_far\":%zu,\"ct_no_fibre\":%zu},\"ct_band\":%zu}", r ? "," : "", pr->chart, pr->round, pr->grown, pr->candidates, pr->refused[0],
                          pr->refused[1], pr->refused[2], pr->refused[3], pr->refused[4], pr->refused[5], pr->refused[6], pr->refused[7], pr->refused[8],
                          pr->refused[9], pr->refused[10], pr->ct_band) >= 0;
        }
        if (gok) gok = fprintf(gj, "]") >= 0;
        if (gok) gok = fprintf(gj, ",\"growth\":{\"solves\":%zu,\"solves_failed\":%zu,\"refused\":{\"no_ridge\":%zu,\"ridge_too_far\":%zu,"
            "\"ambiguous\":%zu,\"merged_band\":%zu,\"ct_gap\":%zu,\"fibre_turn\":%zu,\"other_piece\":%zu,\"self_stack\":%zu,\"stretch\":%zu},"
            "\"resolved_overlap\":%zu,\"resolved_detached\":%zu,\"gap_filled\":%zu,\"gap_refused\":%zu},"
            "\"constants\":{\"rounds\":%d,\"min_gain\":%g,\"min_corr\":%d,\"max_corr\":%d,\"trim\":%g,\"rms_vox\":%g,"
            "\"unimodal_vox\":%g,\"unimodal_deg\":%g,\"cell_vox\":%g,\"seam_band_vox\":%g,\"overlap_frac\":%g,\"absorb_vox\":%g,"
            "\"other_vox\":%g,\"self_uv_grown\":%g},\"seconds\":%.3f}\n", gst.solves, gst.solve_failed, gst.refused_none, gst.refused_far,
            gst.refused_ambig, gst.refused_thick, gst.refused_gap, gst.refused_fibre, gst.refused_other, gst.refused_self,
            gst.refused_stretch, gst.resolved_overlap, gst.resolved_detached, gst.gap_filled, gst.gap_refused, (int)ASM_GROWJOIN_ROUNDS,
            (double)ASM_GROWJOIN_MIN_GAIN, (int)ASM_JOIN_MIN_CORR, (int)ASM_JOIN_MAX_CORR, (double)ASM_JOIN_TRIM,
            (double)ASM_JOIN_RMS_VOX, (double)ASM_JOIN_UNIMODAL_VOX, (double)ASM_JOIN_UNIMODAL_DEG, (double)ASM_JOIN_CELL_VOX,
            (double)ASM_JOIN_SEAM_BAND_VOX, (double)ASM_JOIN_OVERLAP_FRAC, (double)ASM_GROW_ABSORB_VOX, (double)ASM_GROW_OTHER_VOX,
            (double)ASM_GROW_SELF_UV_GROWN, gst.seconds) >= 0;
        if (fclose(gj)) gok = 0;
        if (!gok) goto done;
        fprintf(stderr, "[grow join] %zu rounds: %zu pieces -> %zu regions, %zu joins, %zu vox^2 grown, %.0f vox^2 filled; %.1f s\n",
                rounds, n_pieces, regions_out ? *regions_out : 0, js.joined, grown_total, st.fill_area, gst.seconds);
        snprintf(path, sizeof path, "%s/layer_fill.json", dir); FILE *fj = fopen(path, "wb"); if (!fj) goto done;
        int okay = alf_write_stats(fj, &st);
        if (fclose(fj)) okay = 0;
        if (!okay) goto done;
    }
    rc = 0;
done:
    if(checkpoint.mems){for(size_t p=0;p<checkpoint.h.n_pieces;p++)alf_out_free(checkpoint.mems+p);free(checkpoint.mems);}
    free(checkpoint.incomplete);
    if (ev) {
        const ZarrU8 *volumes[5] = {ev->prob,ev->ct,ev->fp,ev->fx,ev->fy};
        const char *names[5] = {"prob","ct","fibre_presence","fibre_x","fibre_y"};
        for (int k = 0; k < 5; k++) if (volumes[k]) {
            ZarrU8CacheStats cs; ZarrU8_cache_stats(volumes[k],&cs);
            fprintf(stderr,"[shared evidence] %s: %zu loads, %zu shared hits, peak %zu chunks / %.3f MiB; now %zu chunks / %.3f MiB\n",
                    names[k],cs.loads,cs.shared_hits,cs.peak_chunks,cs.peak_bytes/1048576.0,cs.chunks,cs.bytes/1048576.0);
        }
    }
    run->n_charts = n_source;                                      /* the rounds' charts end here (their arrays are the arena's) */
    if (ledger) fclose(ledger);
    for (size_t k = 0; surf && k < n_surf; k++) agj_surface_release(surf+k);
    free(surf); free(piece_of); free(owner_map); free(gsrc); free(group); free(root_chart); free(motion); free(rows);
    free(count); free(first); free(members); free(fillp); free(order); free(shift); free(ext); free(gorder);
    alf_batch_free(&fill_parts); alf_batch_free(&grow_parts);
    apg_fronts_free(&fr); apg_hash_free(&hash);
    free(memo.row); free(gver);
    agj_relax_level = 0; agj_gj_whole = ASM_GJ_WHOLE; agj_relax_memo_level = -1;   /* (relax pilot) strict outside a run's rounds */
    agj_gj_flex = flex_was;                              /* (2026-11-01) the setting before this run's VESUVIUS_GJ_FLEX */
    agj_whole_all = whole_all_was; agj_fine_polish_on = polish_was;   /* (flex2) */
    agj_gen_polish_on = gen_polish_was;                                 /* (flex4) */
    agj_crumb_pass_on = crumbs_was; agj_crumb_max_area = crumb_area_was;       /* (2026-11-24) */
    agt_state_free(&tg); free(order_t);
    Arena_dispose(&scratch);
#undef AGC_CAPTURE
#undef AGC_SAVE
    return rc;
}

/* ---- selftests (v7) ------------------------------------------------------------------------------------------------ */

/* a flat K x K grid chart in the plane z = z0 with 3-D (y, x) = (y0 + j, x0 + i) and layout R(theta) (s_u i, s_v j) + t */
static void agj_test_grid(Arena_T arena, AsmChart *ch, int K, float z0, float y0, float x0, double theta, double su, double sv,
                          double tu, double tv)
{
    memset(ch, 0, sizeof *ch);
    ch->nv = (size_t)(K*K); ch->xyz = ARENA_ALLOC(arena, 3*ch->nv*sizeof *ch->xyz); ch->uv = ARENA_ALLOC(arena, 2*ch->nv*sizeof *ch->uv);
    ch->placed_uv = ARENA_ALLOC(arena, 2*ch->nv*sizeof *ch->placed_uv); ch->faces = ARENA_ALLOC(arena, 6*(size_t)((K-1)*(K-1))*sizeof *ch->faces);
    double c = cos(theta), s = sin(theta);
    for (int j = 0; j < K; j++) for (int i = 0; i < K; i++) {
        size_t v = (size_t)(j*K+i); double a = su*i, b = sv*j;
        ch->xyz[3*v] = z0; ch->xyz[3*v+1] = y0+(float)j; ch->xyz[3*v+2] = x0+(float)i;
        ch->placed_uv[2*v] = c*a-s*b+tu; ch->placed_uv[2*v+1] = s*a+c*b+tv;
        ch->uv[2*v] = (float)ch->placed_uv[2*v]; ch->uv[2*v+1] = (float)ch->placed_uv[2*v+1];
    }
    for (int j = 0; j+1 < K; j++) for (int i = 0; i+1 < K; i++) {
        int32_t a = j*K+i, b = a+1, cc = a+K+1, d = a+K, t[6] = {a, b, cc, a, cc, d};
        /* counter-clockwise in the layout (the rotation keeps the orientation) */
        memcpy(ch->faces+3*ch->nf, t, sizeof t); ch->nf += 2;
    }
    ch->placed = 1; ch->placement_state = ASM_PLACE_ROOT;
}

/* The non-rigid join: two flat sheets meeting along x = 60 in 3-D, b's layout turned 30 deg and stretched 5% across the
 * seam's direction, so no rigid motion maps one onto the other within a vox; the joint solve closes the seam to well
 * under a vox without spoiling the windows' isometry, and a mirrored partner is refused before any solve. */
/* (2026-10-30) The evidence gates.  Two straight runs and a cluster between them turned 45 deg (its records a vox across):
 * the rotation test calls it two motions, the displacement test one; the middle run shifted 6 vox (a sheet switch) is two
 * motions to the displacement test too.  Nine records: thirds of three for the evidence gates, none for the legacy eight.
 * The extent: eight records within 1.5 vox of a point are a point contact, twelve 5 vox apart a front 5 sqrt(143) = 59.8 vox. */
static int agj_selftest_evidence(void)
{
    enum { N = 30 };
    double qa[2*N], qb[2*N], scratch[6*N], dv = 0, dd = 0, dp = 0, th = 0, tx = 0, ty = 0, r = 0;
    int fails = 0;
    double c45 = cos(-AGJ_PI/4), s45 = sin(-AGJ_PI/4);
    for (int i = 0; i < 10; i++) {
        qa[2*i] = qb[2*i] = 3.0*i; qa[2*i+1] = qb[2*i+1] = 0;
        qa[2*(20+i)] = qb[2*(20+i)] = 93.0+3.0*i; qa[2*(20+i)+1] = qb[2*(20+i)+1] = 0;
        double a = 2*AGJ_PI*i/10, cx = 60+0.5*cos(a), cy = 0.5*sin(a);
        qa[2*(10+i)] = cx; qa[2*(10+i)+1] = cy;
        qb[2*(10+i)] = 60+c45*(cx-60)-s45*cy; qb[2*(10+i)+1] = s45*(cx-60)+c45*cy;
    }
    AgjMotion whole = agj_identity();
    if (AsmRelate_rigid_fit(qa, qb, NULL, N, &th, &tx, &ty, &r)) fails++;
    whole.c = cos(th); whole.s = sin(th); whole.tx = tx; whole.ty = ty;
    int split = agj_unimodal(qa, qb, N, &whole, &dv, &dd, &dp, 8, scratch);
    int turned = !split && !(dv <= ASM_JOIN_UNIMODAL_VOX && dd <= ASM_JOIN_UNIMODAL_DEG), moved = !split && dp > ASM_JOIN_UNIMODAL_VOX;
    fails += !turned || moved;
    for (int i = 0; i < 10; i++) { qa[2*(10+i)] = qb[2*(10+i)] = 45.0+3.0*i; qa[2*(10+i)+1] = 0; qb[2*(10+i)+1] = 6; }
    if (AsmRelate_rigid_fit(qa, qb, NULL, N, &th, &tx, &ty, &r)) fails++;
    whole.c = cos(th); whole.s = sin(th); whole.tx = tx; whole.ty = ty;
    fails += agj_unimodal(qa, qb, N, &whole, &dv, &dd, &dp, 3, scratch) != 0 || !(dp > ASM_JOIN_UNIMODAL_VOX);
    fails += agj_unimodal(qa, qb, 9, &whole, &dv, &dd, &dp, 3, scratch) != 0 || agj_unimodal(qa, qb, 9, &whole, &dv, &dd, &dp, 8, scratch) != -1;
    double cl[16], line[24];
    for (int i = 0; i < 8; i++) { cl[2*i] = 1.5*cos(2*AGJ_PI*i/8); cl[2*i+1] = 1.5*sin(2*AGJ_PI*i/8); }
    for (int i = 0; i < 12; i++) { line[2*i] = 5.0*i; line[2*i+1] = 0; }
    fails += !(agj_extent_vox(cl, 8) < ASM_JOIN_EVIDENCE_MIN_EXTENT_VOX) || !(fabs(agj_extent_vox(line, 12)-5*sqrt(143.0)) < 1e-9);
    fprintf(stderr, "  grow-join evidence gates (a turned cluster is one motion, a 6-vox switch two; thirds of three; the extent): %s\n",
            fails ? "FAIL" : "ok");
    return fails;
}

/* (2026-10-30) The whole-join budget override: unset, garbage or negative keep the default; a count replaces it. */
static int agj_selftest_whole_budget(void)
{
    int fails = agj_whole_budget(NULL, 40000) != 40000 || agj_whole_budget("0", 40000) != 0 || agj_whole_budget("17", 40000) != 17 ||
                agj_whole_budget("-3", 40000) != 40000 || agj_whole_budget("abc", 40000) != 40000 || agj_whole_budget("12x", 40000) != 40000 ||
                agj_whole_budget(NULL, ASM_RELAX_WHOLE_PER_ROUND) != 0;   /* (pe22) the approved pe20z: no whole joins by default */
    fprintf(stderr, "  grow-join whole-join budget override (unset/garbage/negative keep the default, a count replaces it; "
            "default 0): %s\n",
            fails ? "FAIL" : "ok");
    return fails;
}

/* (2026-11-01) The non-rigid join switch: unset or anything but "0"/"1" keeps the default, "1" on, "0" off; production off. */
static int agj_selftest_flex_switch(void)
{
    int fails = agj_flex_switch(NULL, 0) != 0 || agj_flex_switch(NULL, 1) != 1 || agj_flex_switch("1", 0) != 1 ||
                agj_flex_switch("0", 1) != 0 || agj_flex_switch("", 1) != 1 || agj_flex_switch("yes", 0) != 0 ||
                agj_flex_switch("10", 0) != 0 || agj_flex_switch(NULL, ASM_GJ_FLEX) != 0;   /* production: rigid joins only */
    fprintf(stderr, "  grow-join non-rigid switch VESUVIUS_GJ_FLEX (\"1\" on, \"0\" off, else the default; default off): %s\n",
            fails ? "FAIL" : "ok");
    return fails;
}

/* (2026-10-30) The record minimum: a 40,000 vox^2 piece (2,500 cells) needs 40 records, 16 with the cap; a 1,600 vox^2 one
 * (100 cells) 8 either way; the extent gates need 8. */
static int agj_selftest_min_corr(void)
{
    int fails = !ASM_JOIN_SMALL_PIECES ? agj_min_corr(2500, 0) != ASM_JOIN_MIN_CORR :
                agj_min_corr(2500, 0) != 40 || agj_min_corr(2500, AGJ_EV_CAP16) != 16 || agj_min_corr(100, 0) != 8 ||
                agj_min_corr(100, AGJ_EV_CAP16) != 8 || agj_min_corr(2500, AGJ_EV_EXTENT) != ASM_JOIN_EVIDENCE_MIN_RECORDS;
    fprintf(stderr, "  grow-join record minimum (40 at 2,500 cells, 16 with the cap, 8 for small pieces): %s\n", fails ? "FAIL" : "ok");
    return fails;
}

static int agj_selftest_flex(void)
{
    enum { K = 61 };
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch[2];
    agj_test_grid(arena, ch+0, K, 20, 0, 0, 0, 1, 1, 0, 0);                           /* a: x 0..60 */
    agj_test_grid(arena, ch+1, K, 20, 0, 60, 30*AGJ_PI/180, 1, 1.05, 500, 300);       /* b: x 60..120, v stretched */
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 2;
    /* records: the seam's points (3-D x = 60, y = j) in both layouts */
    double qa[2*K], qb[2*K], scratch[8*K]; size_t n = 0;
    for (int j = 0; j < K; j++, n++) {
        qa[2*n] = ch[0].placed_uv[2*(size_t)(j*K+K-1)]; qa[2*n+1] = ch[0].placed_uv[2*(size_t)(j*K+K-1)+1];
        qb[2*n] = ch[1].placed_uv[2*(size_t)(j*K)]; qb[2*n+1] = ch[1].placed_uv[2*(size_t)(j*K)+1];
    }
    AgjMotion t, tm; double rms = 0, rms_m = 0;
    if (agj_fit(qa, qb, n, 0, &t, &rms, scratch) || agj_fit(qa, qb, n, 1, &tm, &rms_m, scratch)) fails++;
    if (!(rms > 0.3) || !(rms_m >= rms)) fails++;                 /* the rigid fit cannot close it; no mirror is better */
    size_t ca = 0, cb = 1; AgjProxy pa, pb; AgjFlex fx;
    if (agj_flex_join(arena, &run, &ca, 1, &cb, 1, 0, NULL, NULL, qa, qb, n, &t, &pa, &pb, &fx, 0)) fails++;
    if (!fx.ok || !(fx.rms < 0.25) || !(fx.p90 < 0.5)) fails++;
    if (!(fx.bad_after <= fx.bad_before+ASM_GJ_FLEX_BAD_FRAC*fx.window_area)) fails++;
    /* the solved displacement carries a's seam point onto b's (b by t and its displacement) */
    if (fx.ok) {
        double worst = 0;
        for (size_t i = 0; i < n; i += 6) {
            double p[2] = {qa[2*i], qa[2*i+1]}, q[2] = {qb[2*i], qb[2*i+1]}, da[2], db[2], w[2];
            agj_proxy_disp(&pa, p, da); agj_proxy_disp(&pb, q, db); agj_apply(&t, q, w);
            worst = fmax(worst, hypot(p[0]+da[0]-w[0]-db[0], p[1]+da[1]-w[1]-db[1]));
        }
        if (!(worst < 1.0)) fails++;
        fprintf(stderr, "[grow join selftest] non-rigid join: rigid rms %.2f -> %.3f vox (p90 %.3f, worst carried %.3f), %zu rows; bad area "
                        "%.0f -> %.0f of %.0f\n", rms, fx.rms, fx.p90, worst, fx.rows, fx.bad_before, fx.bad_after, fx.window_area);
    }
    agj_proxy_free(&pa); agj_proxy_free(&pb);
    Arena_dispose(&arena);
    return fails;
}

/* The springs: a held node stays put through a SLIM that moves its free neighbours; a group's fix that would lay its
 * layout over itself is refused (agj_proxy_overlaps). */
static int agj_selftest_springs(void)
{
    enum { K = 21 };
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch; agj_test_grid(arena, &ch, K, 5, 0, 0, 0, 1.15, 1, 0, 0);            /* layout stretched 15% in u */
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = &ch; run.n_charts = 1;
    size_t only = 0; AgjProxy px;
    /* n_source 1: the chart is a source, so every node is held: nothing free */
    if (agj_proxy_build(&run, &only, 1, 1, 4.0, NULL, NULL, NULL, &px, NULL, 1) || !px.nf) fails++;
    AgjProxy *one = &px; AlaSlimStats ss; int solved = -1;
    if (agj_slim(arena, &one, 1, NULL, 0, 8, &ss, &solved, NULL) || solved != 2) fails++;
    agj_proxy_free(&px);
    /* n_source 0: free, one node held by hand */
    if (agj_proxy_build(&run, &only, 1, 0, 4.0, NULL, NULL, NULL, &px, NULL, 1) || !px.nf) fails++;
    if (px.nv) {
        px.fixed[0] = 1; double u0 = px.uvn[0], v0 = px.uvn[1];
        if (agj_slim(arena, &one, 1, NULL, 0, 16, &ss, &solved, NULL) || solved != 1) fails++;
        if (!(hypot(px.uvn[0]-u0, px.uvn[1]-v0) < 1e-2)) fails++;
        if (!(ss.energy_after < ss.energy_before)) fails++;
        if (agj_proxy_overlaps(&px, px.uvn) != 0) fails++;
    }
    agj_proxy_free(&px);
    Arena_dispose(&arena);
    return fails;
}

/* The fold guard over an earlier round's growth: own material 12 grid steps away in the layout and within 2 vox in 3-D
 * is a fold over grown material (ASM_GROW_SELF_UV_GROWN) but not over the laid-out source (ASM_GROW_SELF_UV). */
static int agj_selftest_grown_flag(void)
{
    int fails = 0; ApgHash h;
    if (apg_hash_init(&h, 16, ASM_GROW_HASH_CELL)) return 1;
    float p[3] = {10, 10, 10}; double q[3] = {10, 10, 11};
    apg_hash_add(&h, p, 0, 0, 3);
    if (apg_hash_conflict(&h, q, NULL, 3, 12, 0, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, NULL) != 0) fails++;
    h.grown[0] = 1;
    if (apg_hash_conflict(&h, q, NULL, 3, 12, 0, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, NULL) != 2) fails++;
    if (apg_hash_conflict(&h, q, NULL, 4, 12, 0, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, NULL) != 1) fails++;
    /* (v8j) the duplicate test: own source material 1 vox away in 3-D but 6 cells away in the frame -- under ASM_GROW_SELF_UV,
     * so not a fold by distance, but nearer in 3-D than the layout allows the same surface (6 > 1.5 x 1 + 2); 2 cells away it
     * is the surface's own neighbourhood */
    h.grown[0] = 0;
    if (apg_hash_conflict(&h, q, NULL, 3, 6, 0, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, NULL) != 0) fails++;
    if (apg_hash_conflict_dup(&h, q, NULL, 3, 6, 0, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, ASM_GROW_DUP_RATIO, NULL) != 2) fails++;
    if (apg_hash_conflict_dup(&h, q, NULL, 3, 2, 0, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, ASM_GROW_DUP_RATIO, NULL) != 0) fails++;
    apg_hash_free(&h);
    return fails;
}

/* The fill's closing and guard: a sheet with a 4-node channel open at one end -- not a hole to the plain flood -- fills
 * through the closing (the worm trail), and stays open when another piece's surface lies over the channel. */
static int agj_selftest_trail(void)
{
    enum { K = 41 };
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch; agj_test_grid(arena, &ch, K, 30, 0, 0, 0, 1, 1, 0, 0);
    size_t nf = 0;                                                 /* the channel: cells 18..21 in u, v from 10 to the edge */
    for (size_t t = 0; t < ch.nf; t++) {
        const int32_t *f = ch.faces+3*t; int i = f[0]%K, j = f[0]/K;
        if (i >= 18 && i < 22 && j >= 10) continue;
        memmove(ch.faces+3*nf, f, 3*sizeof *f); nf++;
    }
    ch.nf = nf;
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = &ch; run.n_charts = 1;
    size_t only = 0; AlfOut out; memset(&out, 0, sizeof out); AlfStats st; memset(&st, 0, sizeof st);
    AlfStats outcomes; memset(&outcomes, 0, sizeof outcomes);
    if (alf_piece(arena, &run, &only, 1, &out, &st, NULL, NULL, NULL, 0, NULL, NULL, 0, NULL, 1) || st.holes_filled < 1 || !(st.fill_area > 60)) fails++;
    if (st.holes != 1 || st.holes_complete != 1 || st.holes_partial || st.holes_unfilled || st.open_nodes || st.open_area) fails++;
    agj_fill_stats_add(&outcomes, &st);
    double area_open = st.fill_area;
    free(out.xyz); free(out.uv); free(out.faces); free(out.chart); memset(&out, 0, sizeof out); memset(&st, 0, sizeof st);
    ApgHash h;
    if (apg_hash_init(&h, 1024, ASM_GROW_HASH_CELL)) { Arena_dispose(&arena); return fails+1; }
    for (int j = 10; j < K; j++) for (int i = 18; i <= 22; i++) { float p[3] = {33, (float)j, (float)i}; apg_hash_add(&h, p, 0, 0, 7); }
    if (alf_piece(arena, &run, &only, 1, &out, &st, NULL, &h, NULL, 0, NULL, NULL, 0, NULL, 1) || st.holes_guarded < 1 || st.fill_area > 0) fails++;
    if (st.holes != 1 || st.holes_unfilled != 1 || st.holes_filled || st.holes_complete || st.holes_partial ||
        st.open_nodes == 0 || fabs(st.open_area-area_open) > 1e-9) fails++;
    agj_fill_stats_add(&outcomes, &st);
    fprintf(stderr, "[grow join selftest] worm trail: %.0f vox^2 filled through the closing; with another piece over it %zu hole(s) kept "
                    "open, %.0f filled\n", area_open, st.holes_guarded, st.fill_area);
    free(out.xyz); free(out.uv); free(out.faces); free(out.chart); apg_hash_free(&h);
    /* (v7c) another piece over the channel's top 6 rows only: under ASM_FILL_CONFLICT_FRAC of the hole, so it fills but for
     * those nodes and an ASM_FILL_GUARD_MARGIN margin below them */
    memset(&out, 0, sizeof out); memset(&st, 0, sizeof st);
    if (apg_hash_init(&h, 1024, ASM_GROW_HASH_CELL)) { Arena_dispose(&arena); return fails+1; }
    for (int j = K-6; j < K+4; j++) for (int i = 18; i <= 22; i++) { float p[3] = {33, (float)j, (float)i}; apg_hash_add(&h, p, 0, 0, 7); }
    if (alf_piece(arena, &run, &only, 1, &out, &st, NULL, &h, NULL, 0, NULL, NULL, 0, NULL, 1) || st.holes_guarded != 0 || st.holes_filled < 1 ||
        !(st.fill_area > 0.3*area_open) || !(st.fill_area < area_open) || st.guard_other == 0) fails++;
    if (st.holes != 1 || st.holes_partial != 1 || st.holes_complete || st.holes_unfilled || st.open_nodes == 0 ||
        st.open_nodes != st.guarded_nodes || fabs(st.fill_area+st.open_area-area_open) > 1e-9) fails++;
    agj_fill_stats_add(&outcomes, &st);
    double near_worst = INFINITY;                               /* no fill vertex within the guard's reach of that piece */
    for (size_t v = 0; v < out.nv; v++) {
        double dy = (double)out.xyz[3*v+1]-(double)(K-6); if (dy > 0) dy = 0;
        near_worst = fmin(near_worst, hypot(dy, 3.0));
    }
    if (out.nv && !(near_worst > ASM_GROW_OTHER_VOX)) fails++;
    fprintf(stderr, "[grow join selftest] worm trail, another piece over its top: %.0f of %.0f vox^2 filled, %zu nodes left open (%zu over it), "
                    "nearest fill vertex %.1f vox from it\n", st.fill_area, area_open, st.guarded_nodes, st.guard_other, near_worst);
    {   /* The same writer is used by one-pass fill and grow/join. A partial fill
         * belongs to both legacy any-fill and left-open counts, only once each. */
        int bad = outcomes.holes != 3 || outcomes.holes_filled != 2 || outcomes.holes_complete != 1 ||
            outcomes.holes_partial != 1 || outcomes.holes_unfilled != 1 ||
            fabs(outcomes.fill_area+outcomes.open_area-3*area_open) > 1e-9;
        char dir[512], path[640], text[2048] = {0};
        if (ves_selftest_dir(dir, sizeof dir, "asm_hole_outcomes")) bad = 1;
        else {
            snprintf(path, sizeof path, "%s/layer_fill.json", dir);
            FILE *fp = fopen(path, "wb");
            if (!fp) bad = 1;
            else { if (!alf_write_stats(fp, &outcomes)) bad = 1; if (fclose(fp)) bad = 1; }
            fp = fopen(path, "rb");
            if (!fp) bad = 1;
            else {
                size_t got = fread(text, 1, sizeof text-1, fp); text[got] = 0;
                if (ferror(fp)) bad = 1;
                if (fclose(fp)) bad = 1;
                bad |= !strstr(text, "\"schema\":\"native-layer-fill-v2\"") || !strstr(text, "\"holes\":3,") ||
                    !strstr(text, "\"holes_filled\":2,") || !strstr(text, "\"holes_complete\":1,") ||
                    !strstr(text, "\"holes_partial\":1,") || !strstr(text, "\"holes_unfilled\":1,") ||
                    !strstr(text, "\"holes_left_open\":2,");
            }
            if (!bad) ves_selftest_clean(dir);
        }
        fails += bad;
        fprintf(stderr, "[grow join selftest] hole outcomes: complete / partial / unfilled, both open cases reported: %s\n",
                bad ? "FAIL" : "ok");
    }
    free(out.xyz); free(out.uv); free(out.faces); free(out.chart); apg_hash_free(&h);
    Arena_dispose(&arena);
    return fails;
}

/* (v8) The solid pass: two sheets of one group 30 vox apart in 3-D but 10 apart in the layout (a trail whose sides the
 * layout holds too close: the 4x5x5's trail 7x148 had 56 vox across 10 px) -- the trail is spanned and the whole solid
 * re-flattened, so the layout gap opens to the papyrus' width with no face flipped; with another group's sheet lying in
 * the gap the trail stays open and the layout is kept. */
static int agj_selftest_solid(void)
{
    enum { K = 41 };
    int fails = 0;
    {   /* the overlap test: two faces crossing with no shared vertex count, a neighbour does not, a flipped face does */
        AgjProxy q; memset(&q, 0, sizeof q); q.c = 4;
        int32_t fz[9] = {0, 1, 2, 3, 4, 5, 0, 2, 6}, fz2[9] = {0, 1, 2, 3, 4, 5, 0, 6, 2};
        double uv[14] = {0, 0, 4, 0, 0, 4, 1, 1, 5, 1, 1, 5, -4, 4};
        q.faces = fz; q.nf = 3;
        long o1 = agj_layout_overlaps(&q, uv, NULL);
        q.faces = fz2;
        long o2 = agj_layout_overlaps(&q, uv, NULL);
        if (o1 != 2 || o2 != 3) fails++;
        fprintf(stderr, "[grow join selftest] layout overlaps: crossing pair %ld (2), with a flipped neighbour %ld (3)\n", o1, o2);
    }
    for (int guard = 0; guard < 2; guard++) {
        Arena_T arena = Arena_new();
        AsmChart ch[2];
        agj_test_grid(arena, ch+0, K, 20, 0, 0, 0, 1, 1, 0, 0);       /* a: x 0..40, layout u 0..40 */
        agj_test_grid(arena, ch+1, K, 20, 0, 70, 0, 1, 1, 50, 0);     /* b: x 70..110, layout u 50..90 */
        for (int c = 0; c < 2; c++) {
            double a = 0; const float *x = ch[c].xyz;
            for (size_t t = 0; t < ch[c].nf; t++) {
                const int32_t *f = ch[c].faces+3*t; double e[3], d[3];
                for (int q = 0; q < 3; q++) { e[q] = (double)x[3*(size_t)f[1]+(size_t)q]-x[3*(size_t)f[0]+(size_t)q]; d[q] = (double)x[3*(size_t)f[2]+(size_t)q]-x[3*(size_t)f[0]+(size_t)q]; }
                double cr[3] = {e[1]*d[2]-e[2]*d[1], e[2]*d[0]-e[0]*d[2], e[0]*d[1]-e[1]*d[0]};
                a += .5*sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
            }
            ch[c].area3d = a;
        }
        AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 2;
        ApgHash hh;
        if (apg_hash_init(&hh, 8*K*K, ASM_GROW_HASH_CELL)) { Arena_dispose(&arena); return fails+1; }
        for (int c = 0; c < 2; c++) for (size_t v = 0; v < ch[c].nv; v++) {
            double p[2]; AsmChart_point(ch+c, v, p); apg_hash_add(&hh, ch[c].xyz+3*v, p[0], p[1], 0);
        }
        if (guard) for (int j = 0; j < K; j++) for (int x = 40; x <= 70; x++) { float q[3] = {20, (float)j, (float)x}; apg_hash_add(&hh, q, 0, 0, 7); }
        size_t charts[2] = {0, 1}; AgjSolidStats ss; memset(&ss, 0, sizeof ss);
        double gap0 = 0, gap = 0;
        for (int j = 0; j < K; j++) gap0 += ch[1].placed_uv[2*(size_t)(j*K)]-ch[0].placed_uv[2*(size_t)(j*K+K-1)];
        gap0 /= K;
        double *before = malloc(2*(ch[0].nv+ch[1].nv)*sizeof *before);
        if (!before) { apg_hash_free(&hh); Arena_dispose(&arena); return fails+1; }
        memcpy(before, ch[0].placed_uv, 2*ch[0].nv*sizeof *before); memcpy(before+2*ch[0].nv, ch[1].placed_uv, 2*ch[1].nv*sizeof *before);
        AlfOut mem; memset(&mem, 0, sizeof mem);
        if (agj_solid_group(arena, &run, charts, 2, 2, 0, &hh, NULL, 0, NULL, NULL, NULL, NULL, NULL, &ss, &mem, 0, NULL)) fails++;
        for (int j = 0; j < K; j++) gap += ch[1].placed_uv[2*(size_t)(j*K)]-ch[0].placed_uv[2*(size_t)(j*K+K-1)];
        gap /= K;
        size_t flipped = 0;
        for (int c = 0; c < 2; c++) for (size_t t = 0; t < ch[c].nf; t++) {
            const int32_t *f = ch[c].faces+3*t; const double *p = ch[c].placed_uv;
            double s = (p[2*(size_t)f[1]]-p[2*(size_t)f[0]])*(p[2*(size_t)f[2]+1]-p[2*(size_t)f[0]+1])-(p[2*(size_t)f[2]]-p[2*(size_t)f[0]])*(p[2*(size_t)f[1]+1]-p[2*(size_t)f[0]+1]);
            if (!(s > 0)) flipped++;
        }
        /* (v8i) each sheet moves as one block: the spread of its vertices' displacements -- its rim's nodes are in no full
         * cell of the solid (outside beyond them), and v8d-v8h left them where they were while the sheet moved ~10 vox */
        double spread = 0;
        for (int c = 0; c < 2; c++) {
            double lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY}; const double *b0 = before+(c ? 2*ch[0].nv : 0);
            for (size_t v = 0; v < ch[c].nv; v++) for (int d = 0; d < 2; d++) {
                double dd = ch[c].placed_uv[2*v+(size_t)d]-b0[2*v+(size_t)d]; lo[d] = fmin(lo[d], dd); hi[d] = fmax(hi[d], dd);
            }
            spread = fmax(spread, fmax(hi[0]-lo[0], hi[1]-lo[1]));
        }
        free(before);
        if (!guard && !(spread < 1.0)) fails++;
        fprintf(stderr, "[grow join selftest] solid pass%s: each sheet moved as a block within %.2f vox\n", guard ? " (another group in the gap)" : "", spread);
        if (!guard && (ss.solved != 1 || ss.holes_spanned < 1 || !(gap > 24 && gap < 36) || flipped || !(ss.membrane_area > 0.6*30*40))) fails++;
        if (guard && (ss.holes_spanned != 0 || fabs(gap-gap0) > 1.0 || flipped || mem.nf)) fails++;
        fprintf(stderr, "[grow join selftest] solid pass%s: membrane filled %.0f vox^2 (%zu faces), %.0f left open past the stretch limit\n",
                guard ? " (another group in the gap)" : "", ss.membrane_area, mem.nf, ss.membrane_refused);
        free(mem.xyz); free(mem.uv); free(mem.faces); free(mem.chart);
        fprintf(stderr, "[grow join selftest] solid pass%s: layout gap %.1f -> %.1f vox (3-D 30), %zu of %zu holes spanned, %zu re-flattened, "
                        "%zu faces flipped\n", guard ? " (another group in the gap)" : "", gap0, gap, ss.holes_spanned, ss.holes, ss.solved, flipped);
        apg_hash_free(&hh); Arena_dispose(&arena);
    }
    return fails;
}

/* (v7f) The contact zones: the flex test's two sheets meeting along x = 60, plus a second cluster of records 60 vox
 * from the seam whose b sides disagree with it by 80 vox -- no rigid fit of all the records is near enough, but the
 * seam's zone joins alone (agj_pair_eval: action 1, a zone join); agj_zones numbers the larger cluster first. */
static int agj_selftest_zones(void)
{
    enum { K = 61, NB = 50 };
    Arena_T arena = Arena_new(); int fails = 0;
    {   /* the clustering alone */
        double q[2*30]; int32_t z[30]; double scratch[8*30];
        for (int i = 0; i < 30; i++) { q[2*i] = i < 10 ? i : 500+i; q[2*i+1] = 0; }
        int nz = agj_zones(q, 30, z, scratch);
        if (nz != 2 || z[0] != 1 || z[29] != 0) fails++;
    }
    AsmChart ch[2];
    agj_test_grid(arena, ch+0, K, 20, 0, 0, 0, 1, 1, 0, 0);
    agj_test_grid(arena, ch+1, K, 20, 0, 60, 30*AGJ_PI/180, 1, 1.05, 500, 300);
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 2;
    ApgFronts fr; memset(&fr, 0, sizeof fr);
    for (int j = 0; j < K; j++) {
        const double *a = ch[0].placed_uv+2*(size_t)(j*K+K-1), *b = ch[1].placed_uv+2*(size_t)(j*K);
        if (apg_front_push(&fr, 0, 1, a[0], a[1], b[0], b[1])) fails++;
    }
    for (int j = 0; j < NB; j++) {
        const double *a = ch[0].placed_uv+2*(size_t)(j*K+1), *b = ch[1].placed_uv+2*(size_t)(((j+5)%K)*K+30);
        if (apg_front_push(&fr, 0, 1, a[0], a[1], b[0]+80, b[1]-40)) fails++;
    }
    int32_t piece_of[2] = {0, 1}; size_t group[2] = {0, 1}, start[2] = {0, fr.n};
    AgjCells cells[2]; memset(cells, 0, sizeof cells);
    double box[8]; agj_chart_box(ch+0, box); agj_chart_box(ch+1, box+4);
    for (int c = 0; c < 2; c++) { if (agj_chart_cells(ch+c, cells+c)) fails++; agj_cells_unique(cells+c); }
    AgjWorker w; memset(&w, 0, sizeof w); w.arena = arena;
    w.mem_a = malloc(2*sizeof *w.mem_a); w.mem_b = malloc(2*sizeof *w.mem_b);
    w.qa = malloc(2*ASM_JOIN_MAX_CORR*sizeof *w.qa); w.qb = malloc(2*ASM_JOIN_MAX_CORR*sizeof *w.qb);
    w.scratch = malloc(8*ASM_JOIN_MAX_CORR*sizeof *w.scratch);
    w.za = malloc(2*ASM_JOIN_MAX_CORR*sizeof *w.za); w.zb = malloc(2*ASM_JOIN_MAX_CORR*sizeof *w.zb); w.zone = malloc(ASM_JOIN_MAX_CORR*sizeof *w.zone);
    AgjEval e; memset(&e, 0, sizeof e); e.k = 0;
    if (!w.mem_a || !w.mem_b || !w.qa || !w.qb || !w.scratch || !w.za || !w.zb || !w.zone) fails++;
    else { AgjTrimCtx tc0; tc0.src = cells; tc0.pts = NULL;
           if (agj_pair_eval(&w, &run, piece_of, 0, group, &fr, start, cells, &tc0, box, &e)) fails++; }
    if (e.action != 1 || !e.zone_join) fails++;
    fprintf(stderr, "[grow join selftest] contact zones: %zu records (whole-set rigid rms %.1f, mirror %.1f), verdict %s (%s, %d zone(s) tried, "
                    "rows rms %.3f)\n", e.n_all, isfinite(e.rms) ? e.rms : -1.0, isfinite(e.rms_m) ? e.rms_m : -1.0, e.verdict,
            e.fx.verdict ? e.fx.verdict : "-", e.zones_tried, e.fx.rms);
    agj_eval_free(&e);
    free(w.mem_a); free(w.mem_b); free(w.qa); free(w.qb); free(w.scratch); free(w.za); free(w.zb); free(w.zone); free(w.seam.k); free(w.zseam.k);
    for (int c = 0; c < 2; c++) free(cells[c].k);
    apg_fronts_free(&fr); Arena_dispose(&arena);
    return fails;
}

/* (v8g) A join across a FOLD: the flex test's two sheets, b's layout mirrored (u -> -u) as a crushed loop's second layer
 * reaches the ribbon -- the proper fit cannot close the seam, the mirrored fit can, and the evaluation joins them by the
 * non-rigid join from it; plus the reflected motions' algebra (apply of a composition, an inverse). */
static int agj_selftest_mirror(void)
{
    enum { K = 61 };
    int fails = 0;
    {   /* the algebra */
        AgjMotion a = {cos(0.3), sin(0.3), 5, -2, 1}, b = {cos(-1.1), sin(-1.1), -7, 3, 0}, c = {cos(2.0), sin(2.0), 1, 9, 1};
        double p[2] = {3.5, -4.25}, q[2], r[2], s[2];
        AgjMotion ab = agj_compose(&a, &b), ac = agj_compose(&a, &c), ia = agj_inverse(&a), ib = agj_inverse(&b);
        agj_apply(&b, p, q); agj_apply(&a, q, r); agj_apply(&ab, p, s);
        if (!(hypot(r[0]-s[0], r[1]-s[1]) < 1e-9) || ab.m != 1) fails++;
        agj_apply(&c, p, q); agj_apply(&a, q, r); agj_apply(&ac, p, s);
        if (!(hypot(r[0]-s[0], r[1]-s[1]) < 1e-9) || ac.m != 0) fails++;
        agj_apply(&a, p, q); agj_apply(&ia, q, r);
        if (!(hypot(r[0]-p[0], r[1]-p[1]) < 1e-9)) fails++;
        agj_apply(&b, p, q); agj_apply(&ib, q, r);
        if (!(hypot(r[0]-p[0], r[1]-p[1]) < 1e-9)) fails++;
    }
    Arena_T arena = Arena_new();
    AsmChart ch[2];
    agj_test_grid(arena, ch+0, K, 20, 0, 0, 0, 1, 1, 0, 0);
    agj_test_grid(arena, ch+1, K, 20, 0, 60, 30*AGJ_PI/180, 1, 1.05, 500, 300);
    for (size_t v = 0; v < ch[1].nv; v++) { ch[1].placed_uv[2*v] = -ch[1].placed_uv[2*v]; ch[1].uv[2*v] = (float)ch[1].placed_uv[2*v]; }
    for (size_t q = 0; q < ch[1].nf; q++) { int32_t x = ch[1].faces[3*q+1]; ch[1].faces[3*q+1] = ch[1].faces[3*q+2]; ch[1].faces[3*q+2] = x; }
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 2;
    ApgFronts fr; memset(&fr, 0, sizeof fr);
    for (int j = 0; j < K; j++) {
        const double *a = ch[0].placed_uv+2*(size_t)(j*K+K-1), *b = ch[1].placed_uv+2*(size_t)(j*K);
        if (apg_front_push(&fr, 0, 1, a[0], a[1], b[0], b[1])) fails++;
    }
    int32_t piece_of[2] = {0, 1}; size_t group[2] = {0, 1}, start[2] = {0, fr.n};
    AgjCells cells[2]; memset(cells, 0, sizeof cells);
    double box[8]; agj_chart_box(ch+0, box); agj_chart_box(ch+1, box+4);
    for (int c = 0; c < 2; c++) { if (agj_chart_cells(ch+c, cells+c)) fails++; agj_cells_unique(cells+c); }
    AgjWorker w; memset(&w, 0, sizeof w); w.arena = arena;
    w.mem_a = malloc(2*sizeof *w.mem_a); w.mem_b = malloc(2*sizeof *w.mem_b);
    w.qa = malloc(2*ASM_JOIN_MAX_CORR*sizeof *w.qa); w.qb = malloc(2*ASM_JOIN_MAX_CORR*sizeof *w.qb);
    w.scratch = malloc(8*ASM_JOIN_MAX_CORR*sizeof *w.scratch);
    w.za = malloc(2*ASM_JOIN_MAX_CORR*sizeof *w.za); w.zb = malloc(2*ASM_JOIN_MAX_CORR*sizeof *w.zb); w.zone = malloc(ASM_JOIN_MAX_CORR*sizeof *w.zone);
    AgjEval e; memset(&e, 0, sizeof e); e.k = 0;
    if (!w.mem_a || !w.mem_b || !w.qa || !w.qb || !w.scratch || !w.za || !w.zb || !w.zone) fails++;
    else { AgjTrimCtx tc0; tc0.src = cells; tc0.pts = NULL;
           if (agj_pair_eval(&w, &run, piece_of, 0, group, &fr, start, cells, &tc0, box, &e)) fails++; }
    if (agj_join_mirror && (e.action != 1 || !e.mirror_join || !e.t.m || !(e.fx.rms < 0.25))) fails++;
    if (!agj_join_mirror && e.action) fails++;
    if (e.action == 1) {                                          /* the joined seam: a's points onto b's, b reflected */
        double worst = 0;
        for (int j = 0; j < K; j += 6) {
            const double *pa = ch[0].placed_uv+2*(size_t)(j*K+K-1), *pb = ch[1].placed_uv+2*(size_t)(j*K); double da[2], db[2], x[2];
            agj_proxy_disp(&e.xa, pa, da); agj_proxy_disp(&e.xb, pb, db); agj_apply(&e.t, pb, x);
            worst = fmax(worst, hypot(pa[0]+da[0]-x[0]-db[0], pa[1]+da[1]-x[1]-db[1]));
        }
        if (!(worst < 1.0)) fails++;
        fprintf(stderr, "[grow join selftest] fold join: proper rms %.1f, mirrored %.2f -> verdict %s, rows rms %.3f, seam carried to %.3f vox\n",
                e.rms_m, e.rms, e.verdict, e.fx.rms, worst);
    } else fprintf(stderr, "[grow join selftest] fold join: verdict %s, last flex %s (rows %zu, rms %.3f, p90 %.3f, bad %.0f -> %.0f of %.0f), "
                           "proper rms %.2f, mirrored %.2f (mirror joins %s)\n", e.verdict, e.fx.verdict ? e.fx.verdict : "-", e.fx.rows,
                   e.fx.rms, e.fx.p90, e.fx.bad_before, e.fx.bad_after, e.fx.window_area, e.rms, e.rms_m, agj_join_mirror ? "on" : "off");
    agj_eval_free(&e);
    free(w.mem_a); free(w.mem_b); free(w.qa); free(w.qb); free(w.scratch); free(w.za); free(w.zb); free(w.zone); free(w.seam.k); free(w.zseam.k);
    for (int c = 0; c < 2; c++) free(cells[c].k);
    apg_fronts_free(&fr); Arena_dispose(&arena);
    return fails;
}

/* (2026-10-28, vesuvius-c-22) agj_proxy_extend before its node list: the reference of agj_selftest_extend's bitwise check */
static int agj_proxy_extend_ref(AgjProxy *px, const double *base)
{
    size_t N = px->W*px->H, W = px->W, head = 0, tail = 0;
    float *d = malloc(2*N*sizeof *d); size_t *queue = malloc(N*sizeof *queue); uint8_t *seen = calloc(N, 1);
    if (!d || !queue || !seen) { free(d); free(queue); free(seen); return -1; }
    for (size_t k = 0; k < 2*N; k++) d[k] = 0;
    for (size_t k = 0; k < N; k++) if (px->vid[k] >= 0) {
        size_t v = (size_t)px->vid[k]; const double *b = base ? base+2*v : px->uv0+2*v;
        d[2*k] = (float)(px->uvn[2*v]-b[0]); d[2*k+1] = (float)(px->uvn[2*v+1]-b[1]); seen[k] = 2; queue[tail++] = k;
    }
    while (head < tail) {
        size_t k = queue[head++], i = k%W, j = k/W, nb[4]; int m = 0;
        if (i > 0) nb[m++] = k-1;
        if (i+1 < W) nb[m++] = k+1;
        if (j > 0) nb[m++] = k-W;
        if (j+1 < px->H) nb[m++] = k+W;
        for (int q = 0; q < m; q++) if (!seen[nb[q]]) { seen[nb[q]] = 1; d[2*nb[q]] = d[2*k]; d[2*nb[q]+1] = d[2*k+1]; queue[tail++] = nb[q]; }
    }
    for (int sweep = 0; sweep < ASM_GJ_EXTEND_SWEEPS; sweep++) {
        double change = 0;
        for (size_t k = 0; k < N; k++) if (seen[k] == 1) {
            size_t i = k%W, j = k/W; double s0 = 0, s1 = 0; int m = 0;
            if (i > 0) { s0 += d[2*(k-1)]; s1 += d[2*(k-1)+1]; m++; }
            if (i+1 < W) { s0 += d[2*(k+1)]; s1 += d[2*(k+1)+1]; m++; }
            if (j > 0) { s0 += d[2*(k-W)]; s1 += d[2*(k-W)+1]; m++; }
            if (j+1 < px->H) { s0 += d[2*(k+W)]; s1 += d[2*(k+W)+1]; m++; }
            if (!m) continue;
            double n0 = (1-ASM_FILL_SOR_OMEGA)*d[2*k]+ASM_FILL_SOR_OMEGA*s0/m, n1 = (1-ASM_FILL_SOR_OMEGA)*d[2*k+1]+ASM_FILL_SOR_OMEGA*s1/m;
            change = fmax(change, fmax(fabs(n0-d[2*k]), fabs(n1-d[2*k+1])));
            d[2*k] = (float)n0; d[2*k+1] = (float)n1;
        }
        if (change < ASM_GJ_EXTEND_TOL_VOX) break;
    }
    free(px->disp); px->disp = d; free(queue); free(seen);
    return 0;
}

/* (v8k) The harmonic extension: two solved blocks of a 40 x 8 grid, the left one still and the right one moved 20 cells,
 * joined by an unsolved strip -- the strip's displacement runs smoothly between them (no step larger than 2 cells per
 * cell, where the nearest-node copy stepped the whole 20 at the strip's middle).  (2026-10-28) Then agj_proxy_extend
 * against agj_proxy_extend_ref, bit for bit: random grids (1 x 1 to 97 wide), solved blobs and lone nodes or none, with
 * and without a base, moves up to 30 cells and signed zeros. */
static int agj_selftest_extend(void)
{
    enum { WW = 40, HH = 8 };
    int fails = 0; AgjProxy px; memset(&px, 0, sizeof px);
    px.W = WW; px.H = HH; px.c = 1; px.vid = malloc(WW*HH*sizeof *px.vid);
    size_t nv = 0;
    for (size_t k = 0; k < WW*HH; k++) { size_t i = k%WW; px.vid[k] = (i < 8 || i >= 32) ? (int32_t)nv++ : -1; }
    px.nv = nv; px.uv0 = malloc(2*nv*sizeof *px.uv0); px.uvn = malloc(2*nv*sizeof *px.uvn);
    if (!px.vid || !px.uv0 || !px.uvn) { agj_proxy_free(&px); return 1; }
    for (size_t k = 0; k < WW*HH; k++) if (px.vid[k] >= 0) {
        size_t v = (size_t)px.vid[k], i = k%WW; px.uv0[2*v] = (double)i; px.uv0[2*v+1] = (double)(k/WW);
        px.uvn[2*v] = px.uv0[2*v]+(i >= 32 ? 20.0 : 0.0); px.uvn[2*v+1] = px.uv0[2*v+1];
    }
    if (agj_proxy_extend(&px, NULL)) fails++;
    double worst = 0;
    for (size_t j = 0; j < HH && px.disp; j++) for (size_t i = 0; i+1 < WW; i++) {
        size_t k = j*WW+i; worst = fmax(worst, fabs((double)px.disp[2*(k+1)]-(double)px.disp[2*k]));
    }
    if (!(worst < 2.0)) fails++;
    fprintf(stderr, "[grow join selftest] harmonic extension: largest step along the unsolved strip %.2f cells (the move 20)\n", worst);
    agj_proxy_free(&px);
    int differ = 0, grids = 0; uint64_t rng = 0x5DEECE66Dull;
    for (int trial = 0; trial < 60 && !differ; trial++) {
        AgjProxy a, b; memset(&a, 0, sizeof a); memset(&b, 0, sizeof b);
        rng = rng*6364136223846793005ull+1442695040888963407ull;
        size_t W = trial < 2 ? 1 : 1+(size_t)((rng >> 33)%97), H = trial < 1 ? 1 : 1+(size_t)((rng >> 13)%61), N = W*H, nv = 0;
        a.W = b.W = W; a.H = b.H = H; a.c = b.c = 1;
        a.vid = malloc(N*sizeof *a.vid); b.vid = malloc(N*sizeof *b.vid);
        if (!a.vid || !b.vid) { free(a.vid); free(b.vid); fails++; break; }
        size_t blobs = trial%7 == 3 ? 0 : 1+(size_t)((rng >> 40)%4);
        for (size_t k = 0; k < N; k++) a.vid[k] = -1;
        for (size_t q = 0; q < blobs; q++) {                    /* a few solved rectangles, and lone solved nodes */
            rng = rng*6364136223846793005ull+1442695040888963407ull;
            size_t i0 = (size_t)((rng >> 20)%W), j0 = (size_t)((rng >> 40)%H), w = 1+(size_t)((rng >> 8)%(W/3+1)), h = 1+(size_t)((rng >> 50)%(H/3+1));
            for (size_t j = j0; j < j0+h && j < H; j++) for (size_t i = i0; i < i0+w && i < W; i++) if (a.vid[j*W+i] < 0) a.vid[j*W+i] = (int32_t)nv++;
        }
        a.nv = b.nv = nv; a.uv0 = malloc(2*(nv ? nv : 1)*sizeof *a.uv0); a.uvn = malloc(2*(nv ? nv : 1)*sizeof *a.uvn);
        double *base = malloc(2*(nv ? nv : 1)*sizeof *base);
        if (!a.uv0 || !a.uvn || !base) { free(base); agj_proxy_free(&a); free(b.vid); fails++; break; }
        for (size_t v = 0; v < 2*nv; v++) {
            rng = rng*6364136223846793005ull+1442695040888963407ull;
            a.uv0[v] = (double)((rng >> 20)%1000)/7.0; a.uvn[v] = a.uv0[v]+((double)((rng >> 40)%6001)/100.0-30.0);
            base[v] = (rng >> 63) ? a.uv0[v] : a.uv0[v]+0.25;
            if ((rng >> 30)%13 == 0) a.uvn[v] = a.uv0[v];      /* no move: zero displacements */
        }
        memcpy(b.vid, a.vid, N*sizeof *a.vid); b.uv0 = a.uv0; b.uvn = a.uvn;
        const double *use = trial%2 ? base : NULL;
        int ra = agj_proxy_extend(&a, use), rb = agj_proxy_extend_ref(&b, use);
        if (ra != rb || (!ra && memcmp(a.disp, b.disp, 2*N*sizeof *a.disp))) differ++;
        grids++;
        b.uv0 = b.uvn = NULL; free(base); agj_proxy_free(&a); agj_proxy_free(&b);
    }
    fails += differ;
    fprintf(stderr, "[grow join selftest] harmonic extension from its node list == the whole-grid scan, bit for bit (%d grids): %s\n",
            grids, differ ? "FAIL" : "ok");
    return fails;
}

/* (2026-10-28) agj_membrane_sor against the loop it replaced, bit for bit: random grids with chart material (1), membrane
 * nodes (3) and others, membranes from a BFS of the empty nodes as agj_solid_group makes them, random starting points */
static int agj_selftest_membrane_sor(void)
{
    int differ = 0, holes = 0; uint64_t rng = 0x9E3779B97F4A7C15ull;
    Arena_T arena = Arena_new();
    for (int trial = 0; trial < 40 && !differ; trial++) {
        rng = rng*6364136223846793005ull+1442695040888963407ull;
        size_t W = 2+(size_t)((rng >> 33)%60), H = 2+(size_t)((rng >> 13)%50), N = W*H;
        uint8_t *state = calloc(N, 1); float *P0 = malloc(3*N*sizeof *P0), *P1 = malloc(3*N*sizeof *P1);
        size_t *queue = malloc(N*sizeof *queue);
        if (!state || !P0 || !P1 || !queue) { free(state); free(P0); free(P1); free(queue); differ++; break; }
        for (size_t k = 0; k < N; k++) {
            rng = rng*6364136223846793005ull+1442695040888963407ull;
            unsigned r = (unsigned)((rng >> 40)%10);
            state[k] = (uint8_t)(r < 5 ? 1 : r < 6 ? 2 : 0);
            for (int d = 0; d < 3; d++) P0[3*k+(size_t)d] = (float)((double)((rng >> (8*d+4))%20000)/100.0);
        }
        for (size_t seed = 0; seed < N; seed++) {                 /* each empty component a membrane (state 3), as the pass */
            if (state[seed]) continue;
            size_t head = 0, tail = 0; state[seed] = 3; queue[tail++] = seed;
            while (head < tail) {
                size_t k = queue[head++], nb[4]; int m = apg_nb4(k, W, H, nb);
                for (int q = 0; q < m; q++) if (!state[nb[q]]) { state[nb[q]] = 3; queue[tail++] = nb[q]; }
            }
            memcpy(P1, P0, 3*N*sizeof *P0);
            double h = 0.5+(double)(trial%3);
            agj_membrane_sor(arena, P1, state, W, H, queue, tail, h);
            for (int sweep = 0; sweep < ASM_SOLID_SOR_SWEEPS; sweep++) {   /* the loop agj_solid_group had */
                double change = 0;
                for (size_t q = 0; q < tail; q++) {
                    size_t k = queue[q], nb[4]; int m = apg_nb4(k, W, H, nb), used = 0; double acc[3] = {0, 0, 0};
                    for (int e = 0; e < m; e++) if (state[nb[e]] == 1 || state[nb[e]] == 3) { for (int d = 0; d < 3; d++) acc[d] += P0[3*nb[e]+(size_t)d]; used++; }
                    if (!used) continue;
                    for (int d = 0; d < 3; d++) {
                        double next = (1-ASM_FILL_SOR_OMEGA)*P0[3*k+(size_t)d]+ASM_FILL_SOR_OMEGA*acc[d]/used;
                        change = fmax(change, fabs(next-P0[3*k+(size_t)d])); P0[3*k+(size_t)d] = (float)next;
                    }
                }
                if (change < ASM_FILL_SOR_TOLERANCE*h) break;
            }
            if (memcmp(P0, P1, 3*N*sizeof *P0)) differ++;
            holes++;
        }
        free(state); free(P0); free(P1); free(queue);
    }
    Arena_dispose(&arena);
    fprintf(stderr, "[grow join selftest] hole membranes' SOR from their neighbour lists == the loop it replaced, bit for bit "
                    "(%d membranes): %s\n", holes, differ ? "FAIL" : "ok");
    return differ;
}

/* (v8l) The dedup: a source sheet and a growth chart showing the same papyrus 30 cells away in the layout -- every growth
 * face dropped; the same growth at the source's own place (layout 0 away) kept whole. */
static int agj_selftest_dedup(void)
{
    enum { K = 21 };
    int fails = 0;
    for (int away = 0; away < 2; away++) {
        Arena_T arena = Arena_new(); AsmChart ch[2];
        agj_test_grid(arena, ch+0, K, 10, 0, 0, 0, 1, 1, 0, 0);
        agj_test_grid(arena, ch+1, K, 10, 0, 0, 0, 1, 1, away ? 30 : 0, 0);
        AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 2;
        size_t charts[2] = {0, 1}, nf0 = ch[1].nf; AgjDedupStats ds; memset(&ds, 0, sizeof ds);
        if (agj_dedup_group(&run, charts, 2, 1, &ds)) fails++;
        if (away && ch[1].nf != 0) fails++;
        if (!away && ch[1].nf != nf0) fails++;
        if (ch[0].nf != (size_t)(2*(K-1)*(K-1))) fails++;
        fprintf(stderr, "[grow join selftest] dedup (%s): %zu of %zu growth faces kept, source untouched (%zu faces)\n",
                away ? "the copy 30 cells away" : "in place", ch[1].nf, nf0, ch[0].nf);
        Arena_dispose(&arena);
    }
    return fails;
}

/* (v9a) The whole join: two flat SOURCE sheets meeting along x = 120 in 3-D (121 rows of seam), b's layout turned 30 deg and
 * stretched 12% along the seam -- the rigid fit misses by ~4 vox rms and the windowed join holds every source node (refused:
 * nothing free); the whole join frees them, closes the seam under a vox, keeps a in place (its rigid part out) and keeps
 * both sheets' isometry within the gate. */
static int agj_selftest_whole(void)
{
    enum { K = 121 };
    Arena_T arena = Arena_new(); int fails = 0;
    AsmChart ch[2];
    agj_test_grid(arena, ch+0, K, 20, 0, 0, 0, 1, 1, 0, 0);                           /* a: x 0..120 */
    agj_test_grid(arena, ch+1, K, 20, 0, 120, 30*AGJ_PI/180, 1, 1.12, 700, 300);      /* b: x 120..240, v stretched */
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 2;
    double *qa = malloc(2*K*sizeof *qa), *qb = malloc(2*K*sizeof *qb), *scratch = malloc(8*K*sizeof *scratch); size_t n = 0;
    if (!qa || !qb || !scratch) { free(qa); free(qb); free(scratch); Arena_dispose(&arena); return 1; }
    for (int j = 0; j < K; j++, n++) {
        qa[2*n] = ch[0].placed_uv[2*(size_t)(j*K+K-1)]; qa[2*n+1] = ch[0].placed_uv[2*(size_t)(j*K+K-1)+1];
        qb[2*n] = ch[1].placed_uv[2*(size_t)(j*K)]; qb[2*n+1] = ch[1].placed_uv[2*(size_t)(j*K)+1];
    }
    AgjMotion t; double rms = 0;
    if (agj_fit(qa, qb, n, 0, &t, &rms, scratch)) fails++;
    if (!(rms > 2.0)) fails++;                                     /* no rigid motion closes it */
    size_t ca = 0, cb = 1; AgjProxy pa, pb; AgjFlex f0, fx;
    if (agj_flex_join(arena, &run, &ca, 1, &cb, 1, 2, NULL, NULL, qa, qb, n, &t, &pa, &pb, &f0, 0)) fails++;
    if (f0.ok) fails++;                                            /* windowed: every node a source's, held */
    agj_proxy_free(&pa); agj_proxy_free(&pb);
    if (agj_flex_join(arena, &run, &ca, 1, &cb, 1, 2, NULL, NULL, qa, qb, n, &t, &pa, &pb, &fx, 1)) fails++;
    if (!fx.ok || !(fx.rms < 0.25) || !(fx.p90 < 0.5)) fails++;
    if (!(fx.bad_after <= fx.bad_before+ASM_GJ_FLEX_BAD_FRAC*fx.window_area)) fails++;
    if (fx.ok) {
        double worst = 0, *a2 = malloc(4*pa.nv*sizeof *a2);
        for (size_t i = 0; i < n; i += 6) {
            double p[2] = {qa[2*i], qa[2*i+1]}, q[2] = {qb[2*i], qb[2*i+1]}, da[2], db[2], w[2];
            agj_proxy_disp(&pa, p, da); agj_proxy_disp(&pb, q, db); agj_apply(&t, q, w);
            worst = fmax(worst, hypot(p[0]+da[0]-w[0]-db[0], p[1]+da[1]-w[1]-db[1]));
        }
        if (!(worst < 1.0)) fails++;
        AgjMotion m = agj_identity();                              /* a in place: its best rigid motion is none */
        if (a2) {
            for (size_t v = 0; v < pa.nv; v++) {
                a2[2*v] = pa.uv0[2*v]; a2[2*v+1] = pa.uv0[2*v+1]; a2[2*(pa.nv+v)] = pa.uvn[2*v]; a2[2*(pa.nv+v)+1] = pa.uvn[2*v+1];
            }
            m = agj_procrustes(a2, a2+2*pa.nv, pa.nv); free(a2);
        } else fails++;
        if (!(fabs(m.tx) < 0.05 && fabs(m.ty) < 0.05 && fabs(m.s) < 1e-4)) fails++;
        fprintf(stderr, "[grow join selftest] whole join: rigid rms %.2f; windowed %s; whole %s -> %.3f vox (p90 %.3f, worst carried %.3f), "
                        "%zu rows, a's rigid part left (%.3f, %.3f, %.5f); bad area %.0f -> %.0f of %.0f\n", rms, f0.verdict, fx.verdict, fx.rms,
                fx.p90, worst, fx.rows, m.tx, m.ty, m.s, fx.bad_before, fx.bad_after, fx.window_area);
    } else fprintf(stderr, "[grow join selftest] whole join: refused (%s), windowed %s\n", fx.verdict, f0.verdict);
    agj_proxy_free(&pa); agj_proxy_free(&pb);
    free(qa); free(qb); free(scratch);
    Arena_dispose(&arena);
    return fails;
}

/* (v9c) The surface-carried displacement: a grid whose left columns lie on z = 0 and right columns on z = 50 (a trail the
 * solve opened between two sheets adjacent in the layout); the left's solved nodes moved +6 in u, the right's -6.  The
 * fringe columns either side of the jump (unsolved) take their own side's motion, and a vertex of either sheet in the cell
 * straddling the jump moves with its own sheet -- the full-grid extension (v8k) blended them toward 0. */
static int agj_selftest_surface(void)
{
    enum { W = 10, H = 6 };
    int fails = 0; size_t N = (size_t)(W*H);
    AgjProxy px; memset(&px, 0, sizeof px); px.W = W; px.H = H; px.u0 = 0; px.v0 = 0; px.c = 4;
    float *P = malloc(3*N*sizeof *P); uint8_t *state = malloc(N);
    px.vid = malloc(N*sizeof *px.vid); px.disp = malloc(2*N*sizeof *px.disp);
    if (!P || !state || !px.vid || !px.disp) { free(P); free(state); agj_proxy_free(&px); return 1; }
    for (size_t j = 0; j < (size_t)H; j++) for (size_t i = 0; i < (size_t)W; i++) {
        size_t k = j*(size_t)W+i; int right = i >= 5, solved = i <= 3 || i >= 6;      /* columns 4, 5: the fringe */
        P[3*k] = right ? 50.0f : 0.0f; P[3*k+1] = (float)(4*j); P[3*k+2] = (float)(4*i);
        state[k] = 1; px.vid[k] = solved ? (int32_t)k : -1;
        px.disp[2*k] = solved ? (right ? -6.0f : 6.0f) : 0.0f; px.disp[2*k+1] = 0;
    }
    float *sd = NULL; uint8_t *sh = NULL; double tol = ASM_SOLID_DISP_TOL_CELLS*px.c+ASM_SOLID_DISP_TOL_VOX;
    if (agj_surface_extend(&px, state, P, tol, &sd, &sh)) fails++;
    else {
        for (size_t j = 0; j < (size_t)H; j++)
            if (fabs(sd[2*(j*W+4)]-6.0) > 1e-3 || fabs(sd[2*(j*W+5)]+6.0) > 1e-3) fails++;
        float xl[3] = {0.0f, 8.0f, 18.0f}, xr[3] = {50.0f, 8.0f, 18.0f}; double p[2] = {4.5*px.c, 2.0*px.c}, dl[2], dr[2];
        agj_solid_disp(&px, state, P, sd, sh, tol, xl, p, dl); agj_solid_disp(&px, state, P, sd, sh, tol, xr, p, dr);
        if (fabs(dl[0]-6.0) > 1e-3 || fabs(dr[0]+6.0) > 1e-3) fails++;
        fprintf(stderr, "[grow join selftest] surface displacement: fringe columns %.2f / %.2f, in the straddling cell a left-sheet "
                        "vertex %.2f, a right-sheet one %.2f (their sheets' +6 / -6)\n", sd[2*(2*W+4)], sd[2*(2*W+5)], dl[0], dr[0]);
    }
    free(sd); free(sh); free(P); free(state); agj_proxy_free(&px);
    return fails;
}

/* (v9c) A hole's span reaches from its rim only: a 9 x 9 grid, the border covered, the inside a hole whose ring of dark
 * nodes around the centre cuts the 3 x 3 centre off -- the band between rim and ring spans, the centre stays open */
static int agj_selftest_reach(void)
{
    enum { W = 9, H = 9 };
    uint8_t state[W*H]; size_t nodes[W*H], q2[W*H], n = 0; int fails = 0;
    for (size_t j = 0; j < (size_t)H; j++) for (size_t i = 0; i < (size_t)W; i++) {
        size_t k = j*(size_t)W+i; int border = i == 0 || j == 0 || i == (size_t)W-1 || j == (size_t)H-1;
        int ring = i >= 2 && i <= 6 && j >= 2 && j <= 6 && !(i >= 3 && i <= 5 && j >= 3 && j <= 5);
        state[k] = (uint8_t)(border ? 1 : ring ? 7 : 3);
        if (!border) nodes[n++] = k;
    }
    size_t reached = alf_reach_rim(state, W, H, nodes, n, 3, 8, q2);
    if (reached != 24 || state[4*W+4] != 3 || state[1*W+1] != 8) fails++;
    fprintf(stderr, "[grow join selftest] hole reach: %zu of the hole's %zu nodes reached from the rim (24 expected), the cut-off "
                    "centre %s\n", reached, n, state[4*W+4] == 3 ? "left open" : "SPANNED");
    return fails;
}

/* (v9c) The join memo: a refusal stands while the pair's pieces keep their groups at the same versions and its records grow
 * under ASM_GJ_MEMO_GROWTH; a join into either group, 30% more records or a piece in another group re-opens it */
static int agj_selftest_memo(void)
{
    int fails = 0; AgjMemo m; memset(&m, 0, sizeof m); uint32_t gver[4] = {0, 0, 0, 0};
    AgjMemoRow r; memset(&r, 0, sizeof r); r.pa = 1; r.pb = 3; r.ga = 1; r.gb = 3; r.n = 100;
    if (agj_memo_push(&m, &r)) return 1;
    r.pa = 0; r.pb = 2; r.ga = 0; r.gb = 2; r.n = 50;
    if (agj_memo_push(&m, &r)) { free(m.row); return 1; }
    qsort(m.row, m.n, sizeof *m.row, agj_memo_cmp);
    const AgjMemoRow *f = agj_memo_find(&m, 1, 3);
    if (!f || !agj_memo_skip(f, 1, 3, gver, 120)) fails++;          /* +20% records: stands */
    if (agj_memo_skip(f, 1, 3, gver, 130)) fails++;                  /* +30%: evaluated again */
    if (agj_memo_skip(agj_memo_find(&m, 0, 2), 1, 2, gver, 50)) fails++;   /* piece 0 now in group 1 */
    gver[3]++;
    if (agj_memo_skip(f, 1, 3, gver, 100)) fails++;                  /* group 3 joined another */
    if (agj_memo_find(&m, 2, 3)) fails++;
    fprintf(stderr, "[grow join selftest] join memo: %d failure(s) (stands, more records, other group, joined, absent)\n", fails);
    free(m.row); return fails;
}

static int apg_test_zarr(const char *root, const uint8_t *vol);   /* asm_repair_layer_fill.inc's selftest volume */

/* (v9f) The node CT gate: a membrane at z = 40 over a sheet there (CT 60 + 80 at the sheet) for x < 70, and over a VOID for
 * x >= 70 where two sheets lie 3 vox above and below it (an opened trail's sides).  The gate (+-1 vox, the 3 x 3 median,
 * 0.75 of 140) opens the void's nodes and keeps the sheet's; a single dark pit under one node (x 20) stays filled.  At
 * +-3 vox (v9c's reach) the sides vouched for the void. */
static int agj_selftest_ctnodes(void)
{
    enum { W = 110, H = 20, Z0 = 40 };
    int fails = 0; char dir[512], root[700];
    if (ves_selftest_dir(dir, sizeof dir, "agj_ct_nodes")) return 1;
    uint8_t *ct = malloc((size_t)128*128*128), *state = malloc((size_t)(W*H));
    float *P = malloc(3*(size_t)(W*H)*sizeof *P); size_t *nodes = malloc((size_t)(W*H)*sizeof *nodes), n = 0;
    if (!ct || !P || !state || !nodes) { free(ct); free(P); free(state); free(nodes); return 1; }
    for (int z = 0; z < 128; z++) for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++) {
        double v = 60;
        if (x < 70) v += 80*exp(-(z-Z0)*(z-Z0)/(2*1.5*1.5));
        else v += 80*exp(-(z-Z0+3)*(z-Z0+3)/(2*1.5*1.5))+80*exp(-(z-Z0-3)*(z-Z0-3)/(2*1.5*1.5));
        if (x == 20 && y == 40 && z >= Z0-3 && z <= Z0+3) v = 60;     /* a one-node pit under node (20, 10) */
        ct[((size_t)z*128+(size_t)y)*128+(size_t)x] = (uint8_t)lrint(fmin(255.0, v));
    }
    snprintf(root, sizeof root, "%s/ct.zarr", dir);
    ZarrU8 zc; memset(&zc, 0, sizeof zc);
    if (apg_test_zarr(root, ct) || ZarrU8_open(&zc, root)) { free(ct); free(P); free(state); free(nodes); return 1; }
    free(ct);
    for (size_t j = 0; j < (size_t)H; j++) for (size_t i = 0; i < (size_t)W; i++) {
        size_t k = j*(size_t)W+i; P[3*k] = (float)Z0; P[3*k+1] = (float)(j+30); P[3*k+2] = (float)i; state[k] = 3; nodes[n++] = k;
    }
    size_t gap = (size_t)(10*W+90);
    double wide = alf_ct_peak_r(&zc, P, state, W, H, gap, 3), near_ = alf_ct_peak_r(&zc, P, state, W, H, gap, 1);
    size_t dark = alf_dark_nodes(&zc, P, state, W, H, nodes, n, 0.75*140, 3, 7, 1);   /* the gate itself, on or off in the run */
    size_t bad_void = 0, bad_sheet = 0;
    for (size_t j = 1; j+1 < (size_t)H; j++) for (size_t i = 1; i+1 < (size_t)W; i++) {
        uint8_t s = state[j*(size_t)W+i];
        if (i >= 72 && s != 7) bad_void++;
        if (i <= 67 && s != 3) bad_sheet++;
    }
    if (bad_void || bad_sheet || state[10*W+20] != 3 || !(wide >= 0.75*140) || !(near_ < 0.75*140)) fails++;
    fprintf(stderr, "[grow join selftest] CT node gate: %zu of %zu nodes open; void nodes kept %zu, sheet nodes opened %zu, the pit %s; "
                    "a void node's peak +-3 vox %.0f (vouched), +-1 vox %.0f (threshold %.0f)\n", dark, n, bad_void, bad_sheet,
            state[10*W+20] == 3 ? "filled" : "OPENED", wide, near_, 0.75*140);
    ZarrU8_close(&zc); free(P); free(state); free(nodes);
    if (!fails) ves_selftest_clean(dir);
    return fails;
}

/* (v9j) The membrane snap and cut: a hole between two lips 30 vox apart (columns 0 and 31; the rows outside) where the CT
 * sheet bows 6 vox off the straight line between them -- the snapped membrane follows the sheet (its middle within 1.5 vox
 * of it), nothing is cut and all of it reaches a lip; with two layers instead (z 60 under x < 55, z 68 past it, the lips one
 * on each), the cut opens the dark step, both sides still reach their own lip, and no spanned node lies next to one more
 * than 4 vox away (no face across the layers). */
static int agj_selftest_snap(void)
{
    enum { W = 32, H = 12 };
    int fails = 0; char dir[512], root[700];
    if (ves_selftest_dir(dir, sizeof dir, "agj_snap")) return 1;
    for (int layers = 0; layers < 2; layers++) {
        uint8_t *ct = malloc((size_t)128*128*128), state[W*H]; float P[3*W*H]; size_t nodes[W*H], q2[W*H], n = 0;
        if (!ct) return fails+1;
        for (int z = 0; z < 128; z++) for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++) {
            double xs = x-40.0, sheet = layers ? (xs < 15 ? 60.0 : 68.0) : 60.0+6.0*sin(3.14159265*fmin(fmax(xs, 0.0), 30.0)/30.0);
            double v = 60+90*exp(-(z-sheet)*(z-sheet)/(2*1.2*1.2));
            ct[((size_t)z*128+(size_t)y)*128+(size_t)x] = (uint8_t)lrint(fmin(255.0, v));
        }
        snprintf(root, sizeof root, "%s/ct%d.zarr", dir, layers);
        ZarrU8 zc; memset(&zc, 0, sizeof zc);
        if (apg_test_zarr(root, ct) || ZarrU8_open(&zc, root)) { free(ct); return fails+1; }
        free(ct);
        for (size_t j = 0; j < (size_t)H; j++) for (size_t i = 0; i < (size_t)W; i++) {
            size_t k = j*(size_t)W+i; double xs = 40.0+((double)i-1.0)*30.0/29.0;
            double zs = layers ? (i == (size_t)W-1 ? 68.0 : 60.0+8.0*(double)i/(double)(W-1)) : 60.0;
            P[3*k] = (float)zs; P[3*k+1] = (float)(50+j); P[3*k+2] = (float)xs;
            int lip = i == 0 || i == (size_t)W-1;
            state[k] = (uint8_t)(lip ? 1 : 3); if (!lip) nodes[n++] = k;
        }
        double share = -1; size_t cut = 0, reached = 0, across = 0;
        if (agj_membrane_snap(&zc, P, state, W, H, nodes, n, 112)) fails++;
        cut = agj_membrane_cut(&zc, P, state, W, H, nodes, n, 112, 7, &share);
        reached = alf_reach_rim(state, W, H, nodes, n, 3, 8, q2);
        for (size_t q = 0; q < n; q++) {
            size_t k = nodes[q], nb[4]; if (state[k] != 8) continue;
            int m = apg_nb4(k, W, H, nb);
            for (int e = 0; e < m; e++) if ((state[nb[e]] == 8 || state[nb[e]] == 1) && fabs((double)P[3*nb[e]]-(double)P[3*k]) > 4) across++;
        }
        size_t mid = (size_t)(H/2)*(size_t)W+(size_t)(W/2);
        double off = fabs((double)P[3*mid]-66.0);
        if (!layers && (!(off < 1.5) || cut != 0 || reached != n)) fails++;
        if (layers && (!cut || across || reached == 0 || reached == n)) fails++;
        fprintf(stderr, "[grow join selftest] membrane snap (%s): middle z %.2f, dark edges %.1f%%, %zu nodes cut, %zu of %zu reach a lip, "
                        "%zu spanned edges across > 4 vox\n", layers ? "two layers" : "one bent sheet", (double)P[3*mid], 100*share, cut,
                reached, n, across);
        ZarrU8_close(&zc);
    }
    if (!fails) ves_selftest_clean(dir);
    return fails;
}

/* (v9k) The band solve by blocks: a system of two uncoupled chains of 3 nodes (3 unknowns each) solved by its blocks equals
 * the one solve to 1e-9, and is counted as split into 2; a single chain stays one solve. */
static int agj_selftest_blocks(void)
{
    int fails = 0;
    for (int chains = 1; chains <= 2; chains++) {
        Arena_T arena = Arena_new(); ApgSystem s; memset(&s, 0, sizeof s); ApgStats st; memset(&st, 0, sizeof st);
        size_t nb = 6; double M[3][3] = {{0}}, C3[3][3] = {{0}}, x1[18], x2[18];
        s.b = malloc(3*nb*sizeof *s.b);
        if (!s.b) { Arena_dispose(&arena); return fails+1; }
        for (size_t v = 0; v < nb; v++) {
            for (int a = 0; a < 3; a++) { M[a][a] = 2.0+(double)v+0.1*a; C3[a][a] = -0.5; }
            if (apg_sys_diag(&s, v, M, 1.0)) fails++;
            if (v+1 < nb && (chains == 1 || v != 2) && apg_sys_off(&s, v+1, v, C3, 1.0)) fails++;
            for (int d = 0; d < 3; d++) { s.b[3*v+(size_t)d] = (double)(3*v+(size_t)d)+1.0; x1[3*v+(size_t)d] = x2[3*v+(size_t)d] = 0; }
        }
        int r1 = apg_solve_blocks(arena, nb, &s, x1, &st);
        int r2 = Sparse_solve_sym((int)(3*nb), (int)s.n, s.row, s.col, s.val, s.b, x2, SPARSE_SPD);
        double worst = 0; for (size_t k = 0; k < 3*nb; k++) worst = fmax(worst, fabs(x1[k]-x2[k]));
        if (r1 || r2 || !(worst < 1e-9) || st.solves_split != (size_t)(chains == 2) || (chains == 2 && st.solve_blocks != 2)) fails++;
        fprintf(stderr, "[grow join selftest] band solve by blocks (%d chain%s): %zu block(s), largest difference from the one solve %.1e\n",
                chains, chains > 1 ? "s" : "", chains == 2 ? st.solve_blocks : (size_t)1, worst);
        free(s.row); free(s.col); free(s.val); free(s.b); Arena_dispose(&arena);
    }
    return fails;
}

/* (v9t2) The trim: a's cells 0..9 x 0..9 (all source), b's 5..14 x 0..9 in the joined frame, its source only 10..14 --
 * the overlap (5..9) is b's provisional material.  Both at z 0 (the same papyrus): b's 50 overlap cells trim, none of
 * a's.  b's overlap at z 10 (another layer pressed into the layout): 50 conflicts, refused.  A b whose source covers the
 * overlap: refused (source on source).  Then the trim itself on a provisional chart and a source chart. */
static int agj_selftest_trim(void)
{
    int fails = 0;
    AgjCells src[2] = {{0}, {0}}, src2[2] = {{0}, {0}}, seam = {0};
    AgjCellPts pt[2] = {{0}, {0}}, pt_stack[2] = {{0}, {0}};
    AgjEval e; memset(&e, 0, sizeof e);
    for (long i = 0; i < 15; i++) for (long j = 0; j < 10; j++) {
        float z0[3] = {0, (float)j, (float)i}, z10[3] = {10, (float)j, (float)i};
        if (i < 10) {
            agj_cells_push(&e.ca2, agj_key(i, j)); agj_cells_push(src+0, agj_key(i, j)); agj_cells_push(src2+0, agj_key(i, j));
            agj_pts_push(pt+0, agj_key(i, j), z0); agj_pts_push(pt_stack+0, agj_key(i, j), z0);
        }
        if (i >= 5) {
            agj_cells_push(&e.cb2, agj_key(i, j)); agj_cells_push(src2+1, agj_key(i, j));
            agj_pts_push(pt+1, agj_key(i, j), z0); agj_pts_push(pt_stack+1, agj_key(i, j), i < 10 ? z10 : z0);
        }
        if (i >= 10) agj_cells_push(src+1, agj_key(i, j));
    }
    agj_cells_unique(&e.ca2); agj_cells_unique(&e.cb2);
    for (int c = 0; c < 2; c++) { agj_cells_unique(src+c); agj_cells_unique(src2+c); agj_pts_unique(pt+c); agj_pts_unique(pt_stack+c); }
    AgjTrimCtx tc = {src, pt}, tcs = {src, pt_stack}, tc2 = {src2, pt};
    int ok = agj_trim_test(&tc, 0, 1, NULL, NULL, NULL, &seam, 100, &e);
    if (ok != 1 || e.drop_b.n != 50 || e.drop_a.n != 0 || e.over_conflict != 0) fails++;
    AgjEval es; memset(&es, 0, sizeof es);
    agj_cells_moved(&e.ca2, NULL, NULL, &es.ca2); agj_cells_moved(&e.cb2, NULL, NULL, &es.cb2);
    int stacked = agj_trim_test(&tcs, 0, 1, NULL, NULL, NULL, &seam, 100, &es);
    if (stacked != 0 || es.over_conflict != 50) fails++;
    AgjEval e2; memset(&e2, 0, sizeof e2);
    agj_cells_moved(&e.ca2, NULL, NULL, &e2.ca2); agj_cells_moved(&e.cb2, NULL, NULL, &e2.cb2);
    int on_source = agj_trim_test(&tc2, 0, 1, NULL, NULL, NULL, &seam, 100, &e2);
    if (on_source != 0 || e2.over_conflict != 50) fails++;
    /* the trim at the merge: charts 0 (source) and 1 (provisional, n_source 1), one face per cell, centroids at cell centres */
    enum { NC = 10*10 };
    float *xyz = malloc(3*3*NC*sizeof *xyz); float *uv = malloc(2*3*NC*sizeof *uv); double *puv = malloc(2*3*NC*sizeof *puv);
    int32_t *fa = malloc(3*NC*sizeof *fa), *fb = malloc(3*NC*sizeof *fb);
    AsmChart ch[2]; memset(ch, 0, sizeof ch);
    if (!xyz || !uv || !puv || !fa || !fb) fails++;
    else {
        size_t v = 0;
        for (long i = 5; i < 15; i++) for (long j = 0; j < 10; j++) {
            double cu = ((double)i+0.5)*ASM_JOIN_CELL_VOX, cv = ((double)j+0.5)*ASM_JOIN_CELL_VOX;
            double off[3][2] = {{-1, -1}, {1, -1}, {0, 2}};
            for (int a = 0; a < 3; a++, v++) {
                puv[2*v] = cu+off[a][0]; puv[2*v+1] = cv+off[a][1]; uv[2*v] = (float)puv[2*v]; uv[2*v+1] = (float)puv[2*v+1];
                xyz[3*v] = 0; xyz[3*v+1] = (float)puv[2*v+1]; xyz[3*v+2] = (float)puv[2*v];
            }
            size_t t = v/3-1; for (int a = 0; a < 3; a++) fa[3*t+(size_t)a] = fb[3*t+(size_t)a] = (int32_t)(3*t+(size_t)a);
        }
        for (int c = 0; c < 2; c++) {
            ch[c].nv = 3*NC; ch[c].nf = NC; ch[c].xyz = xyz; ch[c].uv = uv; ch[c].placed_uv = puv; ch[c].faces = c ? fb : fa;
            ch[c].placed = 1; ch[c].placement_state = ASM_PLACE_ROOT;
        }
        AsmRun run = {0}; run.charts = ch; run.n_charts = 2;
        AgjStats js; memset(&js, 0, sizeof js);
        size_t members[2] = {0, 1};
        agj_trim_apply(&run, members, 2, 1, &e.drop_b, &js);
        if (ch[0].nf != NC || ch[1].nf != NC-50 || js.trim_faces != 50 || !(js.trim_area > 0)) fails++;
        fprintf(stderr, "[grow join selftest] trim: duplicate overlap %zu cells to trim (a's %zu); another layer %zu conflicts, "
                        "refused; source on source %zu conflicts, refused; %zu faces trimmed, the source chart kept %zu of %d: %s\n",
                e.drop_b.n, e.drop_a.n, es.over_conflict, e2.over_conflict, js.trim_faces, ch[0].nf, (int)NC, fails ? "FAIL" : "ok");
    }
    free(xyz); free(uv); free(puv); free(fa); free(fb);
    agj_eval_free(&e); agj_eval_free(&es); agj_eval_free(&e2);
    for (int c = 0; c < 2; c++) { free(src[c].k); free(src2[c].k); agj_pts_free(pt+c); agj_pts_free(pt_stack+c); }
    return fails;
}

/* (v9u) The join step's sorts, unions and team loops against the serial code they replace: 200,000 random cell keys (negative
 * ones and repeats too) by the radix sort as by qsort; 60,000 point rows over 3,000 keys whose means (equal keys in their input
 * order) match a sequential sum; the unions as pushing one set onto the other and sorting again; and moved cells and points
 * (a rotation, a shift and a displacement grid; 150,000 of them, past AGJ_PAR_MIN) on the team as one thread computes them. */
static uint64_t agj_test_rand(uint64_t *s) { *s = *s*6364136223846793005ull+1442695040888963407ull; return *s >> 33; }

static int agj_test_cells_eq(const AgjCells *a, const AgjCells *b)
{
    if (a->n != b->n) return 0;
    for (size_t i = 0; i < a->n; i++) if (a->k[i] != b->k[i]) return 0;
    return 1;
}

static int agj_test_pts_eq(const AgjCellPts *a, const AgjCellPts *b)
{
    if (a->n != b->n) return 0;
    for (size_t i = 0; i < a->n; i++) if (a->k[i] != b->k[i]) return 0;
    return !a->n || !memcmp(a->p, b->p, 3*a->n*sizeof *a->p);
}

static int agj_selftest_v9u(void)
{
    int f_sort = 0, f_rows = 0, f_union = 0, f_moved = 0; uint64_t s = 12345;
    const size_t n = 200000, nr = 60000, nk = 3000;
    int64_t *a = malloc(n*sizeof *a), *b = malloc(n*sizeof *b);
    double *sum = calloc(3*nk, sizeof *sum), *cnt = calloc(nk, sizeof *cnt);
    AgjCells x = {0}, y = {0}, u = {0}, ref = {0}, big = {0}, mv = {0}, mref = {0};
    AgjCellPts rows = {0}, pa = {0}, pb = {0}, pu = {0}, pref = {0}, pm = {0}, pmref = {0};
    AgjProxy px; memset(&px, 0, sizeof px);
    AgjMotion t = {cos(0.3), sin(0.3), 17.25, -9.5, 0};
    if (!a || !b || !sum || !cnt) { free(a); free(b); free(sum); free(cnt); return 1; }
    /* the sort */
    for (size_t i = 0; i < n; i++) {
        long ki = (long)(agj_test_rand(&s)%2001)-1000, kj = (long)(agj_test_rand(&s)%4001)-2000;
        a[i] = agj_key(ki, kj);
    }
    memcpy(b, a, n*sizeof *a);
    if (agj_radix_keys(a, n)) f_sort++;
    qsort(b, n, sizeof *b, agj_cmp64);
    for (size_t i = 0; i < n && !f_sort; i++) if (a[i] != b[i]) f_sort++;
    /* point rows: each key's mean summed in input order */
    for (size_t i = 0; i < nr; i++) {
        size_t id = (size_t)(agj_test_rand(&s)%nk);
        float q0 = (float)(agj_test_rand(&s)%100000)*0.37f, q2 = (float)(agj_test_rand(&s)%7)*1e-7f;
        float q[3] = {q0, (float)i*1e-3f+1e6f, q2};
        agj_pts_push(&rows, agj_key((long)(id%60)-30, (long)(id/60)-25), q);
        for (int d = 0; d < 3; d++) sum[3*id+(size_t)d] += q[d];
        cnt[id] += 1;
    }
    if (agj_pts_unique(&rows)) f_rows++;
    size_t used = 0; for (size_t id = 0; id < nk; id++) used += cnt[id] > 0;
    if (rows.n != used) f_rows++;
    for (size_t r = 0; r < rows.n && !f_rows; r++) {
        size_t id = (size_t)((agj_key_j(rows.k[r])+25)*60+(agj_key_i(rows.k[r])+30));
        for (int d = 0; d < 3; d++) if (rows.p[3*r+(size_t)d] != (float)(sum[3*id+(size_t)d]/cnt[id])) f_rows++;
    }
    /* the unions */
    for (size_t i = 0; i < 50000; i++) {
        long xi = (long)(agj_test_rand(&s)%3001)-1500, xj = (long)(agj_test_rand(&s)%301)-150;
        long yi = (long)(agj_test_rand(&s)%3001)-1500, yj = (long)(agj_test_rand(&s)%301)-150;
        agj_cells_push(&x, agj_key(xi, xj)); agj_cells_push(&y, agj_key(yi, yj));
        float r1 = (float)(agj_test_rand(&s)%1000), r2 = (float)(agj_test_rand(&s)%1000);
        float q1[3] = {r1, 1.5f, 2.5f}, q2[3] = {r2, -3.0f, 0.1f};
        agj_pts_push(&pa, x.k[x.n-1], q1); agj_pts_push(&pb, y.k[y.n-1], q2);
    }
    agj_cells_unique(&x); agj_cells_unique(&y);
    if (agj_pts_unique(&pa) || agj_pts_unique(&pb)) f_union++;
    if (agj_cells_union(&x, &y, &u)) f_union++;
    for (size_t i = 0; i < x.n; i++) agj_cells_push(&ref, x.k[i]);
    for (size_t i = 0; i < y.n; i++) agj_cells_push(&ref, y.k[i]);
    agj_cells_unique(&ref);
    if (!agj_test_cells_eq(&u, &ref)) f_union++;
    if (agj_pts_union(&pa, &pb, &pu)) f_union++;
    for (size_t i = 0; i < pa.n; i++) agj_pts_push(&pref, pa.k[i], pa.p+3*i);
    for (size_t i = 0; i < pb.n; i++) agj_pts_push(&pref, pb.k[i], pb.p+3*i);
    if (agj_pts_unique(&pref) || !agj_test_pts_eq(&pu, &pref)) f_union++;
    /* moved cells and points on the team: a 12 x 12 displacement grid over the keys' layout */
    px.W = 12; px.H = 12; px.u0 = -7000; px.v0 = -1000; px.c = 900;
    px.disp = malloc(2*px.W*px.H*sizeof *px.disp);
    if (!px.disp) f_moved++;
    else for (size_t k = 0; k < px.W*px.H; k++) { px.disp[2*k] = (float)(3*sin(0.7*(double)k)); px.disp[2*k+1] = (float)(2*cos(1.3*(double)k)); }
    AgjCellPts bigp = {0};
    for (size_t i = 0; i < 150000; i++) {
        long ki = (long)(agj_test_rand(&s)%3001)-1500, kj = (long)(agj_test_rand(&s)%601)-300;
        int64_t k = agj_key(ki, kj);
        float q[3] = {(float)i, 0.25f*(float)(i%13), -1.0f};
        agj_cells_push(&big, k); agj_pts_push(&bigp, k, q);
    }
    agj_cells_unique(&big);
    if (agj_pts_unique(&bigp)) f_moved++;
    if (!f_moved) {
        if (agj_cells_moved(&big, &t, &px, &mv)) f_moved++;
        for (size_t i = 0; i < big.n; i++) {                      /* the reference: one thread, pushed, sorted */
            double p[2] = {((double)agj_key_i(big.k[i])+0.5)*ASM_JOIN_CELL_VOX, ((double)agj_key_j(big.k[i])+0.5)*ASM_JOIN_CELL_VOX}, q[2], d[2];
            agj_apply(&t, p, q); agj_proxy_disp(&px, p, d);
            agj_cells_push(&mref, agj_key((long)floor((q[0]+d[0])/ASM_JOIN_CELL_VOX), (long)floor((q[1]+d[1])/ASM_JOIN_CELL_VOX)));
        }
        agj_cells_unique(&mref);
        if (!agj_test_cells_eq(&mv, &mref)) f_moved++;
        if (agj_pts_moved(&bigp, &t, &px, &u, &pm)) f_moved++;
        for (size_t i = 0; i < bigp.n; i++) {
            double p[2] = {((double)agj_key_i(bigp.k[i])+0.5)*ASM_JOIN_CELL_VOX, ((double)agj_key_j(bigp.k[i])+0.5)*ASM_JOIN_CELL_VOX}, q[2], d[2];
            agj_apply(&t, p, q); agj_proxy_disp(&px, p, d);
            int64_t key = agj_key((long)floor((q[0]+d[0])/ASM_JOIN_CELL_VOX), (long)floor((q[1]+d[1])/ASM_JOIN_CELL_VOX));
            if (agj_cells_has(&u, key)) agj_pts_push(&pmref, key, bigp.p+3*i);
        }
        if (agj_pts_unique(&pmref) || !agj_test_pts_eq(&pm, &pmref) || !pm.n) f_moved++;
    }
    fprintf(stderr, "[grow join selftest] v9u: %zu keys radix-sorted as qsort sorts them %s; %zu point rows -> %zu means as summed "
                    "in input order %s; unions (%zu cells, %zu points) %s; %zu moved cells and %zu kept points on the team %s\n",
            n, f_sort ? "FAIL" : "ok", nr, rows.n, f_rows ? "FAIL" : "ok", u.n, pu.n, f_union ? "FAIL" : "ok", mv.n, pm.n,
            f_moved ? "FAIL" : "ok");
    free(a); free(b); free(sum); free(cnt);
    free(x.k); free(y.k); free(u.k); free(ref.k); free(big.k); free(mv.k); free(mref.k);
    agj_pts_free(&rows); agj_pts_free(&pa); agj_pts_free(&pb); agj_pts_free(&pu); agj_pts_free(&pref); agj_pts_free(&pm);
    agj_pts_free(&pmref); agj_pts_free(&bigp); agj_proxy_free(&px);
    return f_sort+f_rows+f_union+f_moved;
}

/* (v11) The fibre term.  A flat 41 x 41 sheet laid out as it lies (u = x, v = y) over a field whose fibres run 20 deg from x
 * everywhere: the SOLID pass turns the sheet so the fibres lie along u (the term's rigid optimum is the pre-rotation and
 * the solve keeps it) -- every chart face's fibre direction within 2 deg of an axis after (20 deg before), its singular
 * values within 1% of 1 (the turn is rigid), the ledger's turn 20 deg; and with lambda 0 the layout is bitwise the one a
 * run without the field gives. */
static int agj_selftest_fibre(void)
{
    enum { K = 41 };
    int fails = 0; char dir[512], root[3][700]; const char *names[3] = {"presence", "nx", "ny"};
    if (ves_selftest_dir(dir, sizeof dir, "agj_fibre")) return 1;
    uint8_t *vol = malloc((size_t)128*128*128); if (!vol) return 1;
    uint8_t vals[3] = {255, (uint8_t)lrint(128+127*cos(20*AGJ_PI/180)), (uint8_t)lrint(128+127*sin(20*AGJ_PI/180))};
    ApgEvidence fev; memset(&fev, 0, sizeof fev); ZarrU8 zz[3]; memset(zz, 0, sizeof zz);
    for (int k = 0; k < 3; k++) {
        memset(vol, vals[k], (size_t)128*128*128);
        snprintf(root[k], sizeof root[k], "%s/%s.zarr", dir, names[k]);
        if (apg_test_zarr(root[k], vol) || ZarrU8_open(zz+k, root[k])) { free(vol); return fails+1; }
    }
    free(vol); fev.fp = zz; fev.fx = zz+1; fev.fy = zz+2;
    double saved = agj_solid_fibre_lambda, fibre_x = cos(20*AGJ_PI/180), fibre_y = sin(20*AGJ_PI/180);
    double *ref = NULL; size_t ref_n = 0;
    for (int pass = 0; pass < 3 && !fails; pass++) {   /* 0: no field; 1: the field at lambda 0; 2: the field at lambda 0.1 */
        Arena_T arena = Arena_new(); AsmChart ch[1];
        agj_test_grid(arena, ch, K, 20, 0, 0, 0, 1, 1, 0, 0);
        {
            double a = 0; const float *x = ch[0].xyz;
            for (size_t t = 0; t < ch[0].nf; t++) {
                const int32_t *f = ch[0].faces+3*t; double e[3], d[3];
                for (int q = 0; q < 3; q++) { e[q] = (double)x[3*(size_t)f[1]+(size_t)q]-x[3*(size_t)f[0]+(size_t)q]; d[q] = (double)x[3*(size_t)f[2]+(size_t)q]-x[3*(size_t)f[0]+(size_t)q]; }
                double cr[3] = {e[1]*d[2]-e[2]*d[1], e[2]*d[0]-e[0]*d[2], e[0]*d[1]-e[1]*d[0]};
                a += .5*sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
            }
            ch[0].area3d = a;
        }
        AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 1;
        ApgHash hh;
        if (apg_hash_init(&hh, 8*K*K, ASM_GROW_HASH_CELL)) { Arena_dispose(&arena); fails++; break; }
        for (size_t v = 0; v < ch[0].nv; v++) { double p[2]; AsmChart_point(ch, v, p); apg_hash_add(&hh, ch[0].xyz+3*v, p[0], p[1], 0); }
        agj_solid_fibre_lambda = pass == 2 ? 0.1 : 0;
        size_t charts[1] = {0}; AgjSolidStats ss; memset(&ss, 0, sizeof ss); AlfOut mem; memset(&mem, 0, sizeof mem);
        if (agj_solid_group(arena, &run, charts, 1, 1, 0, &hh, NULL, 0, NULL, NULL, pass ? &fev : NULL, NULL, NULL, &ss, &mem, 0, NULL)) fails++;
        /* each chart face's map from the world (x, y) to (u, v): the fibre's image and the singular values */
        double worst_ang = 0, worst_sig = 0;
        for (size_t t = 0; t < ch[0].nf; t++) {
            const int32_t *f = ch[0].faces+3*t; const float *x = ch[0].xyz; const double *p = ch[0].placed_uv;
            double ex = x[3*(size_t)f[1]+2]-x[3*(size_t)f[0]+2], ey = x[3*(size_t)f[1]+1]-x[3*(size_t)f[0]+1];
            double dx = x[3*(size_t)f[2]+2]-x[3*(size_t)f[0]+2], dy = x[3*(size_t)f[2]+1]-x[3*(size_t)f[0]+1];
            double Eu = p[2*(size_t)f[1]]-p[2*(size_t)f[0]], Ev = p[2*(size_t)f[1]+1]-p[2*(size_t)f[0]+1];
            double Du = p[2*(size_t)f[2]]-p[2*(size_t)f[0]], Dv = p[2*(size_t)f[2]+1]-p[2*(size_t)f[0]+1];
            double det = ex*dy-dx*ey; if (!(fabs(det) > 1e-12)) { fails++; continue; }
            /* J = [E D] [e d]^-1 */
            double J00 = (Eu*dy-Du*ey)/det, J01 = (Du*ex-Eu*dx)/det, J10 = (Ev*dy-Dv*ey)/det, J11 = (Dv*ex-Ev*dx)/det;
            double mu = J00*fibre_x+J01*fibre_y, mv = J10*fibre_x+J11*fibre_y, ang = atan2(mv, mu);
            double dd = fabs(ang-ALA_HALF_PI*floor(ang/ALA_HALF_PI+0.5))*57.29577951308232;
            double E = J00*J00+J10*J10, F = J00*J01+J10*J11, G = J01*J01+J11*J11, disc = sqrt(fmax(0, (E-G)*(E-G)+4*F*F));
            double s1 = sqrt(fmax(0, .5*(E+G+disc))), s2 = sqrt(fmax(0, .5*(E+G-disc)));
            worst_ang = fmax(worst_ang, dd); worst_sig = fmax(worst_sig, fmax(fabs(s1-1), fabs(s2-1)));
        }
        double turn_deg = ss.fib_w > 0 ? 57.29577951308232*ss.fib_turn/ss.fib_w : 0;
        if (pass == 0) {
            ref_n = 2*ch[0].nv; ref = malloc(ref_n*sizeof *ref); if (!ref) fails++; else memcpy(ref, ch[0].placed_uv, ref_n*sizeof *ref);
            if (ss.fib_groups) fails++;
        } else if (pass == 1) {
            if (ss.fib_groups || !ref || memcmp(ref, ch[0].placed_uv, ref_n*sizeof *ref)) fails++;
        } else {
            if (ss.solved != 1 || ss.fib_groups != 1 || !(worst_ang <= 2.0) || !(worst_sig <= 0.01) || fabs(turn_deg-20) > 1.0) fails++;
        }
        fprintf(stderr, "[grow join selftest] fibre term (%s): verdicts solved %zu, %zu group(s) with the term, turn %.2f deg, fibre within "
                        "%.2f deg of an axis, singular values within %.4f of 1%s\n", pass == 0 ? "no field" : pass == 1 ? "lambda 0" : "lambda 0.1",
                ss.solved, ss.fib_groups, turn_deg, worst_ang, worst_sig, pass == 1 ? (fails ? ": NOT the no-field layout" : ": the no-field layout, bitwise") : "");
        free(mem.xyz); free(mem.uv); free(mem.faces); free(mem.chart);
        apg_hash_free(&hh); Arena_dispose(&arena);
    }
    agj_solid_fibre_lambda = saved; free(ref);
    for (int k = 0; k < 3; k++) ZarrU8_close(zz+k);
    if (!fails) ves_selftest_clean(dir);
    return fails;
}

/* A 61 x 61 growth chart on a cone. The old proxy-cut transfer improved its
 * average by tearing 43 fine faces beyond the native metric envelope, then
 * deleting faces across the slit. The complete fine transaction must refuse
 * that proposal and retain every original face, with an uncut fallback where
 * feasible. A true non-destructive fine cut needs duplicated fine vertices. */
static int agj_selftest_cone(void)
{
    enum { K = 61 };
    int fails = 0, saved = agj_solid_cuts, saved_iters = agj_solid_slim_iters; double bad_share[5] = {0, 0, 0, 0, 0}, saved_tol = agj_slim_tolerance;
    for (int pass = 0; pass < 5; pass++) {    /* cuts off / on at the SOLID's settings, on with tighter stops, on from the exact sector */
        int cuts = pass > 0; agj_solid_slim_iters = pass < 2 || pass == 4 ? ASM_SOLID_SLIM_ITERS : pass == 2 ? 4*ASM_SOLID_SLIM_ITERS : 16*ASM_SOLID_SLIM_ITERS;
        agj_slim_tolerance = pass < 2 || pass == 4 ? saved_tol : pass == 2 ? 1e-5 : 1e-7;
        Arena_T arena = Arena_new(); AsmChart ch[1];
        agj_test_grid(arena, ch, K, 20, 0, 0, 0, 1, 1, 0, 0);
        for (int j = 0; j < K; j++) for (int i = 0; i < K; i++) ch[0].xyz[3*(size_t)(j*K+i)] = 20+(float)(0.6*hypot(i-30.0, j-30.0));
        if (pass == 4) {   /* the cone unrolled exactly: slant radius, the angles scaled to the sector, its slit along -x */
            double scale = 1-2*AGJ_PI*(1-1/sqrt(1.36))/(2*AGJ_PI);
            for (int j = 0; j < K; j++) for (int i = 0; i < K; i++) {
                size_t v = (size_t)(j*K+i); double r = hypot(i-30.0, j-30.0)*sqrt(1.36), phi = atan2(j-30.0, i-30.0)*scale;
                ch[0].placed_uv[2*v] = 30+r*cos(phi); ch[0].placed_uv[2*v+1] = 30+r*sin(phi);
                ch[0].uv[2*v] = (float)ch[0].placed_uv[2*v]; ch[0].uv[2*v+1] = (float)ch[0].placed_uv[2*v+1];
            }
        }
        {
            double a = 0; const float *x = ch[0].xyz;
            for (size_t t = 0; t < ch[0].nf; t++) {
                const int32_t *f = ch[0].faces+3*t; double e[3], d[3];
                for (int q = 0; q < 3; q++) { e[q] = (double)x[3*(size_t)f[1]+(size_t)q]-x[3*(size_t)f[0]+(size_t)q]; d[q] = (double)x[3*(size_t)f[2]+(size_t)q]-x[3*(size_t)f[0]+(size_t)q]; }
                double cr[3] = {e[1]*d[2]-e[2]*d[1], e[2]*d[0]-e[0]*d[2], e[0]*d[1]-e[1]*d[0]};
                a += .5*sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
            }
            ch[0].area3d = a;
        }
        AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = 1;
        ApgHash hh;
        if (apg_hash_init(&hh, 8*K*K, ASM_GROW_HASH_CELL)) { Arena_dispose(&arena); fails++; break; }
        for (size_t v = 0; v < ch[0].nv; v++) { double p[2]; AsmChart_point(ch, v, p); apg_hash_add(&hh, ch[0].xyz+3*v, p[0], p[1], 0); }
        agj_solid_cuts = cuts; agj_lscm_debug = getenv("ASM_SELFTEST_TRACE") != NULL;
        size_t charts[1] = {0}, nf0 = ch[0].nf; AgjSolidStats ss; memset(&ss, 0, sizeof ss); AlfOut mem; memset(&mem, 0, sizeof mem);
        int32_t *faces0 = ARENA_ALLOC(arena, 3*nf0*sizeof *faces0); memcpy(faces0, ch[0].faces, 3*nf0*sizeof *faces0);
        double *sigma0=ARENA_ALLOC(arena,2*nf0*sizeof *sigma0);
        float *xyz0=ARENA_ALLOC(arena,3*ch[0].nv*sizeof *xyz0);memcpy(xyz0,ch[0].xyz,3*ch[0].nv*sizeof *xyz0);
        for(size_t t=0;t<nf0;t++){double area0;agj_face_sigma(ch[0].xyz,faces0+3*t,ch[0].placed_uv,sigma0+2*t,sigma0+2*t+1,&area0);}
        if (agj_solid_group(arena, &run, charts, 1, 0, 0, &hh, NULL, 0, NULL, NULL, NULL, NULL, NULL, &ss, &mem, cuts, NULL)) fails++;
        agj_lscm_debug = 0;
        /* the slit's opening: the longest layout edge of the faces the pass dropped (their corners straddle the slit) */
        double opening = 0;
        {
            size_t kept = 0; const double *p = ch[0].placed_uv;
            for (size_t t = 0; t < nf0; t++) {
                const int32_t *f = faces0+3*t; int dropped = 1;
                if (kept < ch[0].nf && !memcmp(f, ch[0].faces+3*kept, 3*sizeof *f)) { kept++; dropped = 0; }
                if (!dropped) continue;
                for (int e = 0; e < 3; e++) {
                    size_t a = (size_t)f[e], b = (size_t)f[(e+1)%3];
                    opening = fmax(opening, hypot(p[2*a]-p[2*b], p[2*a+1]-p[2*b+1]));
                }
            }
        }
        size_t flipped = 0,metric_regressed=0; double bad = 0, total = 0;
        for (size_t t = 0; t < ch[0].nf; t++) {
            const int32_t *f = ch[0].faces+3*t; const double *p = ch[0].placed_uv; double s1, s2, a;
            double s = (p[2*(size_t)f[1]]-p[2*(size_t)f[0]])*(p[2*(size_t)f[2]+1]-p[2*(size_t)f[0]+1])-(p[2*(size_t)f[2]]-p[2*(size_t)f[0]])*(p[2*(size_t)f[1]+1]-p[2*(size_t)f[0]+1]);
            if (!(s > 0)) flipped++;
            agj_face_sigma(ch[0].xyz, f, p, &s1, &s2, &a);
            if(t<nf0 && (s1>fmax(2,sigma0[2*t])+1e-10 || s2<fmin(.5,sigma0[2*t+1])-1e-10))metric_regressed++;
            total += a; if (!(fabs(s1-1) <= 0.05 && fabs(s2-1) <= 0.05)) bad += a;
        }
        bad_share[pass] = total > 0 ? bad/total : 1;
        if(ch[0].nf!=nf0 || memcmp(ch[0].faces,faces0,3*nf0*sizeof *faces0) ||
           memcmp(ch[0].xyz,xyz0,3*ch[0].nv*sizeof *xyz0) || flipped || metric_regressed)fails++;
        if(cuts && pass<4 && (ss.solved!=1 || !ss.cut_retries || ss.cut_dropped))fails++;
        if(pass==4 && !(bad_share[4]<=0.05))fails++;
        if (!cuts && !(bad_share[0] >= 0.20)) fails++;
        fprintf(stderr, "[grow join selftest] cone cuts (%s, %d iterations, tolerance %.0e%s): solved %zu (%zu partial, moved at most %.1f vox), %zu cone(s) "
                        "(the first: deficit %.3f, score %.3f), %zu cut with %zu branches over %zu links (%zu copies, %zu corners rewritten), %zu of %zu chart faces dropped "
                        "(slit opened %.2f vox), %zu flipped, %.1f%% of the area past 5%% of an isometry; proxy energy %.4g -> %.4g (4 x area %.4g), "
                        "area outside the 25%% band %.0f -> %.0f\n", cuts ? "cuts on" : "cuts off", agj_solid_slim_iters, agj_slim_tolerance,
                pass == 4 ? ", from the exact sector" : "", ss.solved, ss.partial, ss.max_move, ss.cones, ss.cone_def, ss.cone_score, ss.cuts, ss.cut_branches, ss.cut_links,
                ss.cut_copies, ss.cut_rewrites, nf0-ch[0].nf, nf0, opening, flipped, 100*bad_share[pass], ss.energy_before, ss.energy_after,
                4*ch[0].area3d, ss.bad_before, ss.bad_after);
        free(mem.xyz); free(mem.uv); free(mem.faces); free(mem.chart);
        apg_hash_free(&hh); Arena_dispose(&arena);
    }
    agj_solid_cuts = saved; agj_solid_slim_iters = saved_iters; agj_slim_tolerance = saved_tol;
    return fails;
}

/* (v11i) the parallel-layer test: two planes 10 vox apart with records along a contact line are a layer; a neighbour
 * continuing the same plane past the seam is not; a mirrored fit never asks. */
static int agj_selftest_parallel(void)
{
    int fails = 0; ApgHash h; AgjCellPts pa; memset(&pa, 0, sizeof pa);
    const double hc = ASM_JOIN_CELL_VOX; enum { N = 40 };
    if (apg_hash_init(&h, 4*N*N, ASM_GROW_HASH_CELL)) return 1;
    /* group 0: the plane z = 100 over u, v in [0, 160) (cells 0..39); group 1 beside it at z = 110 over the same box */
    for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) {
        float p0[3] = {100.0f, (float)(j*hc+2), (float)(i*hc+2)}, p1[3] = {110.0f, (float)(j*hc+2), (float)(i*hc+2)};
        if (apg_hash_add(&h, p0, i*hc+2, j*hc+2, 0) || apg_hash_add(&h, p1, i*hc+2, j*hc+2, 1)) { fails++; break; }
    }
    /* group 2: the same plane z = 100 continuing past u = 160 (a neighbour piece of the sheet) */
    for (int j = 0; j < N; j++) for (int i = N; i < 2*N; i++) {
        float p2[3] = {100.0f, (float)(j*hc+2), (float)(i*hc+2)};
        if (apg_hash_add(&h, p2, i*hc+2, j*hc+2, 2)) { fails++; break; }
    }
    /* group 0's cell points */
    pa.n = pa.cap = (size_t)N*N; pa.k = malloc(pa.n*sizeof *pa.k); pa.p = malloc(3*pa.n*sizeof *pa.p);
    if (!pa.k || !pa.p) { free(pa.k); free(pa.p); apg_hash_free(&h); return fails+1; }
    for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) {
        size_t at = (size_t)(j*N+i); pa.k[at] = agj_key(i, j); pa.p[3*at] = 100; pa.p[3*at+1] = (float)(j*hc+2); pa.p[3*at+2] = (float)(i*hc+2);
    }
    if (agj_pts_unique(&pa)) fails++;
    /* records along the seam u ~ 158 (every row): the a-side UV in group 0's frame */
    double qa[2*N]; for (int j = 0; j < N; j++) { qa[2*j] = 158; qa[2*j+1] = j*hc+2; }
    double share = 0, off = 0;
    int layer = agj_parallel_layer(&h, &pa, qa, N, 0, 1, &share, &off);
    if (!layer || share < 0.9 || fabs(off-10) > 1.5) { fprintf(stderr, "  parallel layer selftest FAIL: a plane 10 vox beside (layer %d, share %.2f, off %.1f)\n", layer, share, off); fails++; }
    int neigh = agj_parallel_layer(&h, &pa, qa, N, 0, 2, &share, &off);
    if (neigh || share > 0.1) { fprintf(stderr, "  parallel layer selftest FAIL: a same-sheet neighbour judged a layer (share %.2f, off %.1f)\n", share, off); fails++; }
    fprintf(stderr, "  [grow join selftest] parallel layer before the join solves (reach %.0f vox, off >= %.0f, share %.2f): %s\n",
            (double)ASM_JOIN_PARALLEL_REACH_VOX, (double)ASM_JOIN_PARALLEL_OFF_VOX, (double)ASM_JOIN_PARALLEL_SHARE, fails ? "FAIL" : "ok");
    free(pa.k); free(pa.p); apg_hash_free(&h);
    return fails;
}

#include "asm_join_tri_windows_test.inc"
#include "asm_join_multigrid_bench.inc"
#include "asm_join_hash_test.inc"
#include "asm_join_transfer_test.inc"
#include "asm_grow_target_test.inc"   /* (fill mode) the candidate fill mode's selftests */
#include "asm_generated_birth_test.inc"
#include "asm_grow_checkpoint_test.inc"
#include "asm_join_memory_test.inc"
#include "asm_join_fast_test.inc"   /* (2026-10-27) join_fast_v1 */
#include "asm_relax_pilot_test.inc"   /* (2026-10-28) relax pilot */

static int agj_selftest(void)
{
    int flex_was = agj_gj_flex; agj_gj_flex = 1;                 /* (join_fast_v1) the tests below measure the non-rigid tries */
    int fails = agj_selftest_flex()+agj_selftest_whole(), f2 = agj_selftest_springs(), f3 = agj_selftest_grown_flag(), f4 = agj_selftest_trail();
    int f5 = agj_selftest_solid()+agj_selftest_dedup()+agj_selftest_surface()+agj_selftest_reach()+agj_selftest_ctnodes()+agj_selftest_snap()+agj_selftest_blocks()+agj_selftest_trim()+agj_selftest_v9u()+agj_selftest_fibre()+agj_selftest_cone()+agj_selftest_parallel(), f6 = agj_selftest_zones()+agj_selftest_memo()+agj_selftest_evidence()+agj_selftest_whole_budget()+agj_selftest_flex_switch()+agj_selftest_min_corr();
    int f7 = agj_selftest_mirror()+agj_selftest_extend()+agj_selftest_membrane_sor()+agj_selftest_tri_windows()+apg_sparse_hash_selftest()+agt_selftest();
    f7 += agj_selftest_transfer();
    f7 += agj_selftest_fine_transfer();
    f7 += agj_selftest_fine_polish();                             /* (2026-11-01, flex2) */
    f7 += agj_selftest_gen_polish();                              /* (2026-11-02, flex4) */
    f7 += agj_selftest_contact_transfer();
    f7 += agj_selftest_material_transfer();
    f7 += agj_birth_selftest();
    f7 += agj_birth_groups_selftest();
    f7 += agc_selftest();
    f7 += agc_finish_selftest();
    f7 += agj_selftest_memory();
    fails += agj_selftest_render();
    fails += agj_selftest_exports();
    fails += agj_selftest_batch();
    fails += agj_selftest_membrane_batch();
    agj_gj_flex = flex_was;                                       /* (join_fast_v1) its own tests: production's setting */
    f7 += agj_selftest_join_fast();
    f7 += agj_selftest_relax_pilot();
    f7 += agj_selftest_crumbs()+agj_selftest_crumb_island();     /* (2026-11-24, pherc1545 fragmentation) */
    fails += f2+f3+f4+f5+f6+f7;
    fprintf(stderr, "[grow join selftest] %d failure(s) (flex %d, springs %d, grown flag %d, trail %d, solid %d, zones %d, fold %d)\n",
            fails, fails-f2-f3-f4-f5-f6-f7, f2, f3, f4, f5, f6, f7);
    return fails;
}
