/* closeup_ridgegrow.c -- grow a close-up surface into a bay along sheet centres.  See closeup_ridgegrow.h. */
#include "../common/ves_platform.h"

#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/arena.h"
#include "../common/eig3.h"
#include "../common/pipeline_constants.h"
#include "closeup_ridgegrow.h"
#include "tifxyz_bridge.h"

#define CR_MARGIN 16                  /* empty cells around the surface's canvas extent (fit windows never leave the grid) */

void CloseupRidgegrowOpts_default(CloseupRidgegrowOpts *o)
{
    o->cell = CLOSEUP_RIDGEGROW_CELL;
    o->sphere = CLOSEUP_RIDGEGROW_SPHERE;
    o->resnap = CLOSEUP_RIDGEGROW_RESNAP;
    o->lo = CLOSEUP_RIDGEGROW_LO;
    o->hi = CLOSEUP_RIDGEGROW_HI;
    o->rho = CLOSEUP_RIDGEGROW_RHO;
    o->relax_rings = CLOSEUP_RIDGEGROW_RELAX_RINGS;
    o->max_rings = CLOSEUP_RIDGEGROW_MAX_RINGS;
    o->min_known = CLOSEUP_RIDGEGROW_MIN_KNOWN;
    o->tilt_deg = CLOSEUP_RIDGEGROW_TILT_DEG;
    o->snap_normal = CLOSEUP_RIDGEGROW_SNAP_NORMAL;
    o->lateral = CLOSEUP_RIDGEGROW_LATERAL_LAYER;
    o->ambig_vox = CLOSEUP_RIDGEGROW_AMBIG_VOX;
    o->fused_vox = CLOSEUP_RIDGEGROW_FUSED_VOX;
    o->method = CLOSEUP_RIDGEGROW_METHOD;
    o->ord_scan = CLOSEUP_RIDGEGROW_ORD_SCAN;
    o->ord_disc = CLOSEUP_RIDGEGROW_ORD_DISC;
    o->ord_occ = CLOSEUP_RIDGEGROW_ORD_OCC;
    o->ord_valley = CLOSEUP_RIDGEGROW_ORD_VALLEY;
    o->ord_snap = CLOSEUP_RIDGEGROW_ORD_SNAP;
    o->ord_margin = CLOSEUP_RIDGEGROW_ORD_MARGIN;
    o->ord_margin_in = CLOSEUP_RIDGEGROW_ORD_MARGIN_IN;
    o->ord_wide = CLOSEUP_RIDGEGROW_ORD_WIDE;
    o->ord_appear = CLOSEUP_RIDGEGROW_ORD_APPEAR;
    o->ord_appear_near = CLOSEUP_RIDGEGROW_ORD_APPEAR_NEAR;
    o->ord_band = CLOSEUP_RIDGEGROW_ORD_BAND;
    o->ord_ramp = CLOSEUP_RIDGEGROW_ORD_RAMP;
    o->ord_ramp_keep = CLOSEUP_RIDGEGROW_ORD_RAMP_KEEP;
}

void CloseupRidgegrowGrid_free(CloseupRidgegrowGrid *g)
{
    free(g->state); free(g->target); free(g->pos); free(g->ring); free(g->why);
    memset(g, 0, sizeof *g);
}

int CloseupRidgegrow_raster(const float *verts, const double *uv, size_t nv, const int32_t *faces, size_t nf,
                            const uint8_t *data, double cell, double margin, CloseupRidgegrowGrid *g)
{
    return CloseupRidgegrow_raster_guarded(verts, uv, nv, faces, nf, data, cell, margin, 0.0, g);
}

int CloseupRidgegrow_raster_guarded(const float *verts, const double *uv, size_t nv, const int32_t *faces, size_t nf,
                                    const uint8_t *data, double cell, double margin, double max_stretch, CloseupRidgegrowGrid *g)
{
    double umin = 1e300, vmin = 1e300, umax = -1e300, vmax = -1e300;
    size_t v = 0, k = 0, n = 0, f = 0, pad = 0;
    memset(g, 0, sizeof *g);
    if (nv == 0 || !(cell > 0.0) || !(margin >= 0.0)) return -1;
    pad = CR_MARGIN + (size_t)ceil(margin / cell);
    for (v = 0; v < nv; v++) {
        umin = fmin(umin, uv[2 * v]); umax = fmax(umax, uv[2 * v]);
        vmin = fmin(vmin, uv[2 * v + 1]); vmax = fmax(vmax, uv[2 * v + 1]);
    }
    g->cell = cell;
    /* (measured 11-06 evening: centres moved onto the surface's own lattice squeezed a column at the selftest's band end;
     * the lattice is matched where it is needed instead, in --cgrid's rasterisation) */
    g->u0 = umin - (double)pad * cell; g->v0 = vmin - (double)pad * cell;
    g->W = (size_t)ceil((umax - g->u0) / cell) + pad + 1;
    g->H = (size_t)ceil((vmax - g->v0) / cell) + pad + 1;
    n = g->W * g->H;
    g->state = (uint8_t *)calloc(n, 1); g->target = (uint8_t *)calloc(n, 1);
    g->pos = (float *)calloc(n * 3, sizeof *g->pos); g->ring = (int32_t *)malloc(n * sizeof *g->ring);
    if (!g->state || !g->target || !g->pos || !g->ring) { CloseupRidgegrowGrid_free(g); return -1; }
    for (k = 0; k < n; k++) g->ring[k] = -1;
    for (v = 0; v < nv; v++) {                                  /* covered (any vertex): CloseupRidgegrow_target_bay */
        size_t i = (size_t)floor((uv[2 * v] - g->u0) / cell), j = (size_t)floor((uv[2 * v + 1] - g->v0) / cell);
        if (i < g->W && j < g->H) g->target[j * g->W + i] = 1;
    }
    /* known cells: a cell centre inside a data face takes the face's barycentric position there (exact at the centre:
     * a per-cell vertex mean put a partial rim cell's position off its centre and bent every fit at the rim) */
    for (f = 0; f < nf; f++) {
        const int32_t a = faces[3 * f], b = faces[3 * f + 1], c = faces[3 * f + 2];
        double ua = 0, va = 0, ub = 0, vb = 0, uc = 0, vc = 0, det = 0;
        long i0 = 0, i1 = 0, j0 = 0, j1 = 0, i = 0, j = 0;
        if (a < 0 || b < 0 || c < 0 || (size_t)a >= nv || (size_t)b >= nv || (size_t)c >= nv) continue;
        if (!data[a] || !data[b] || !data[c]) continue;
        ua = uv[2 * a]; va = uv[2 * a + 1]; ub = uv[2 * b]; vb = uv[2 * b + 1]; uc = uv[2 * c]; vc = uv[2 * c + 1];
        det = (ub - ua) * (vc - va) - (uc - ua) * (vb - va);
        if (fabs(det) < 1e-12) continue;
        if (max_stretch > 0.0) {      /* a membrane over a seam (canvas and 3-D areas far apart) is not surface */
            const float *A = &verts[3 * a], *B = &verts[3 * b], *C = &verts[3 * c];
            const double e1[3] = { (double)B[0] - A[0], (double)B[1] - A[1], (double)B[2] - A[2] };
            const double e2[3] = { (double)C[0] - A[0], (double)C[1] - A[1], (double)C[2] - A[2] };
            const double cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz = e1[0] * e2[1] - e1[1] * e2[0];
            const double a3 = 0.5 * sqrt(cx * cx + cy * cy + cz * cz), a2 = 0.5 * fabs(det);
            if (a2 > max_stretch * a3 || a3 > max_stretch * a2) continue;
        }
        i0 = (long)ceil((fmin(ua, fmin(ub, uc)) - g->u0) / cell - 0.5); i1 = (long)floor((fmax(ua, fmax(ub, uc)) - g->u0) / cell - 0.5);
        j0 = (long)ceil((fmin(va, fmin(vb, vc)) - g->v0) / cell - 0.5); j1 = (long)floor((fmax(va, fmax(vb, vc)) - g->v0) / cell - 0.5);
        for (j = j0; j <= j1; j++)
            for (i = i0; i <= i1; i++) {
                const double pu = g->u0 + ((double)i + 0.5) * cell, pv = g->v0 + ((double)j + 0.5) * cell;
                const double l1 = ((pu - ua) * (vc - va) - (uc - ua) * (pv - va)) / det, l2 = ((ub - ua) * (pv - va) - (pu - ua) * (vb - va)) / det;
                const double l0 = 1.0 - l1 - l2;
                size_t kk = 0;
                if (l0 < -1e-9 || l1 < -1e-9 || l2 < -1e-9 || i < 0 || j < 0 || (size_t)i >= g->W || (size_t)j >= g->H) continue;
                kk = (size_t)j * g->W + (size_t)i;
                g->state[kk] = 1;
                g->pos[3 * kk] = (float)(l0 * verts[3 * a] + l1 * verts[3 * b] + l2 * verts[3 * c]);
                g->pos[3 * kk + 1] = (float)(l0 * verts[3 * a + 1] + l1 * verts[3 * b + 1] + l2 * verts[3 * c + 1]);
                g->pos[3 * kk + 2] = (float)(l0 * verts[3 * a + 2] + l1 * verts[3 * b + 2] + l2 * verts[3 * c + 2]);
                g->target[kk] = 1;
            }
    }
    return 0;
}

/* 4-neighbour dilation (on = 1) or erosion (on = 0) of a mask, in place via a copy */
static void cr_morph(uint8_t *m, size_t W, size_t H, int on, uint8_t *tmp)
{
    size_t i = 0, j = 0;
    memcpy(tmp, m, W * H);
    for (j = 0; j < H; j++)
        for (i = 0; i < W; i++) {
            size_t k = j * W + i;
            int a = tmp[k], b = i > 0 ? tmp[k - 1] : 0, c = i + 1 < W ? tmp[k + 1] : 0, d = j > 0 ? tmp[k - W] : 0,
                e = j + 1 < H ? tmp[k + W] : 0;
            m[k] = (uint8_t)(on ? (a | b | c | d | e) : (a & b & c & d & e));
        }
}

size_t CloseupRidgegrow_target_bay(CloseupRidgegrowGrid *g, const double box[4], const double seed[2], int close_cells)
{
    const size_t W = g->W, H = g->H, n = W * H;
    uint8_t *cov = (uint8_t *)malloc(n), *tmp = (uint8_t *)malloc(n);
    size_t *stack = NULL, sp = 0, count = 0, i0 = 0, j0 = 0, i1 = 0, j1 = 0, si = 0, sj = 0, k = 0;
    int t = 0;
    if (!cov || !tmp) { free(cov); free(tmp); return 0; }
    memcpy(cov, g->target, n);
    for (t = 0; t < close_cells; t++) cr_morph(cov, W, H, 1, tmp);
    for (t = 0; t < close_cells; t++) cr_morph(cov, W, H, 0, tmp);
    memset(g->target, 0, n);
    {
        double a = floor((box[0] - g->u0) / g->cell), b = floor((box[1] - g->v0) / g->cell);
        double c = floor((box[2] - g->u0) / g->cell), d = floor((box[3] - g->v0) / g->cell);
        double e = floor((seed[0] - g->u0) / g->cell), f = floor((seed[1] - g->v0) / g->cell);
        i0 = a < 0 ? 0 : (size_t)a; j0 = b < 0 ? 0 : (size_t)b;
        i1 = c < 0 ? 0 : (size_t)c > W ? W : (size_t)c; j1 = d < 0 ? 0 : (size_t)d > H ? H : (size_t)d;
        if (e < (double)i0 || e >= (double)i1 || f < (double)j0 || f >= (double)j1) { free(cov); free(tmp); return 0; }
        si = (size_t)e; sj = (size_t)f;
    }
    if (cov[sj * W + si]) { free(cov); free(tmp); return 0; }
    stack = (size_t *)malloc(n * sizeof *stack);
    if (!stack) { free(cov); free(tmp); return 0; }
    stack[sp++] = sj * W + si; g->target[sj * W + si] = 1;
    while (sp) {
        size_t q = stack[--sp], i = q % W, j = q / W, nb[4];
        int m = 0, c = 0;
        count++;
        if (i > i0) nb[m++] = q - 1;
        if (i + 1 < i1) nb[m++] = q + 1;
        if (j > j0) nb[m++] = q - W;
        if (j + 1 < j1) nb[m++] = q + W;
        for (c = 0; c < m; c++) {
            k = nb[c];
            if (!cov[k] && !g->target[k]) { g->target[k] = 1; stack[sp++] = k; }
        }
    }
    /* the bay is bounded by coverage (any vertex) but growth starts from KNOWN cells (whole data faces): the covered but
     * unknown cells between them (partial rim cells, fill) join the target, close_cells + 2 cells deep */
    for (t = 0; t < close_cells + 2; t++) {
        memcpy(tmp, g->target, n);
        for (k = 0; k < n; k++) {
            const size_t i = k % W, j = k / W;
            if (tmp[k] || g->state[k]) continue;
            if ((i > 0 && tmp[k - 1]) || (i + 1 < W && tmp[k + 1]) || (j > 0 && tmp[k - W]) || (j + 1 < H && tmp[k + W])) g->target[k] = 1;
        }
    }
    free(stack); free(cov); free(tmp);
    return count;
}

/* every hole of the box: the empty cells (after closing the covered cells by close_cells) inside the box, connected or
 * not, plus the covered-but-unknown cells beside them close_cells + 2 deep (a second pass on a reflattened surface: its
 * cracks are many separate holes, 11-06 evening); returns the cell count */
size_t CloseupRidgegrow_target_holes(CloseupRidgegrowGrid *g, const double box[4], int close_cells)
{
    const size_t W = g->W, H = g->H, n = W * H;
    uint8_t *cov = (uint8_t *)malloc(n), *tmp = (uint8_t *)malloc(n);
    size_t count = 0, i0 = 0, j0 = 0, i1 = 0, j1 = 0, k = 0;
    int t = 0;
    if (!cov || !tmp) { free(cov); free(tmp); return 0; }
    memcpy(cov, g->target, n);
    for (t = 0; t < close_cells; t++) cr_morph(cov, W, H, 1, tmp);
    for (t = 0; t < close_cells; t++) cr_morph(cov, W, H, 0, tmp);
    memset(g->target, 0, n);
    {
        double a = floor((box[0] - g->u0) / g->cell), b = floor((box[1] - g->v0) / g->cell);
        double c = floor((box[2] - g->u0) / g->cell), d = floor((box[3] - g->v0) / g->cell);
        i0 = a < 0 ? 0 : (size_t)a; j0 = b < 0 ? 0 : (size_t)b;
        i1 = c < 0 ? 0 : (size_t)c > W ? W : (size_t)c; j1 = d < 0 ? 0 : (size_t)d > H ? H : (size_t)d;
    }
    for (k = 0; k < n; k++) {
        const size_t i = k % W, j = k / W;
        if (i < i0 || i >= i1 || j < j0 || j >= j1 || cov[k] || g->state[k]) continue;
        g->target[k] = 1; count++;
    }
    for (t = 0; t < close_cells + 2; t++) {
        memcpy(tmp, g->target, n);
        for (k = 0; k < n; k++) {
            const size_t i = k % W, j = k / W;
            if (tmp[k] || g->state[k] || i < i0 || i >= i1 || j < j0 || j >= j1) continue;
            if ((i > 0 && tmp[k - 1]) || (i + 1 < W && tmp[k + 1]) || (j > 0 && tmp[k - W]) || (j + 1 < H && tmp[k + W])) g->target[k] = 1;
        }
    }
    free(cov); free(tmp);
    return count;
}

size_t CloseupRidgegrow_target_exterior(CloseupRidgegrowGrid *g, int close_cells, double box[4], double seed[2])
{
    if (g->W <= 2 * CR_MARGIN + 2 || g->H <= 2 * CR_MARGIN + 2) return 0;
    box[0] = g->u0 + (double)CR_MARGIN * g->cell; box[1] = g->v0 + (double)CR_MARGIN * g->cell;
    box[2] = g->u0 + (double)(g->W - CR_MARGIN) * g->cell; box[3] = g->v0 + (double)(g->H - CR_MARGIN) * g->cell;
    seed[0] = box[0] + 0.5 * g->cell; seed[1] = box[1] + 0.5 * g->cell;
    return CloseupRidgegrow_target_bay(g, box, seed, close_cells);
}

/* the exterior less a bay kept empty (the user's decision A, 11-06 late: the line-135 bay stays a clean empty hole while
 * the rest grows outward): the exterior target without every cell CloseupRidgegrow_target_bay(xbox, xseed) would take (its
 * rim cells too).  The raster's coverage in g->target is the input of both.  Returns the target cells off the coverage (0:
 * none, no memory, or the exclusion's seed on the surface / outside its box); *excluded = the exterior cells removed */
size_t CloseupRidgegrow_target_exterior_except(CloseupRidgegrowGrid *g, int close_cells, double box[4], double seed[2],
                                               const double xbox[4], const double xseed[2], size_t *excluded)
{
    const size_t n = g->W * g->H;
    uint8_t *cov = (uint8_t *)malloc(n > 0 ? n : 1), *bay = (uint8_t *)malloc(n > 0 ? n : 1);
    size_t k = 0, count = 0, nx = 0;
    if (excluded) *excluded = 0;
    if (!cov || !bay || n == 0) { free(cov); free(bay); return 0; }
    memcpy(cov, g->target, n);
    if (CloseupRidgegrow_target_bay(g, xbox, xseed, close_cells) == 0) { memcpy(g->target, cov, n); free(cov); free(bay); return 0; }
    memcpy(bay, g->target, n);
    memcpy(g->target, cov, n);
    if (CloseupRidgegrow_target_exterior(g, close_cells, box, seed) == 0) { free(cov); free(bay); return 0; }
    for (k = 0; k < n; k++) {
        if (g->target[k] && bay[k]) { g->target[k] = 0; nx++; }
        count += g->target[k] && !cov[k];
    }
    free(cov); free(bay);
    if (excluded) *excluded = nx;
    return count;
}

/* bounded outward growth (the user, 11-06 late: "we should try to get a candidate"): keep only the target cells at most
 * max_px (canvas) from the surface's coverage cov (the raster's coverage, copied before the target replaced it), by a
 * two-pass chamfer distance (steps 1 and sqrt 2, in cells; within 8% of Euclidean).  Returns the target cells kept off the
 * coverage; -1 cast to size_t on no memory */
size_t CloseupRidgegrow_target_within(CloseupRidgegrowGrid *g, const uint8_t *cov, double max_px)
{
    const size_t W = g->W, H = g->H, n = W * H;
    const float D1 = 1.0f, D2 = 1.41421356f, BIG = 1e30f;
    float *d = (float *)malloc((n > 0 ? n : 1) * sizeof *d);
    const float lim = (float)(max_px / g->cell);
    size_t i = 0, j = 0, k = 0, count = 0;
    if (!d) return (size_t)-1;
    for (k = 0; k < n; k++) d[k] = cov[k] ? 0.0f : BIG;
    for (j = 0; j < H; j++)
        for (i = 0; i < W; i++) {
            float v = d[j * W + i];
            if (i > 0 && d[j * W + i - 1] + D1 < v) v = d[j * W + i - 1] + D1;
            if (j > 0) {
                if (d[(j - 1) * W + i] + D1 < v) v = d[(j - 1) * W + i] + D1;
                if (i > 0 && d[(j - 1) * W + i - 1] + D2 < v) v = d[(j - 1) * W + i - 1] + D2;
                if (i + 1 < W && d[(j - 1) * W + i + 1] + D2 < v) v = d[(j - 1) * W + i + 1] + D2;
            }
            d[j * W + i] = v;
        }
    for (j = H; j-- > 0;)
        for (i = W; i-- > 0;) {
            float v = d[j * W + i];
            if (i + 1 < W && d[j * W + i + 1] + D1 < v) v = d[j * W + i + 1] + D1;
            if (j + 1 < H) {
                if (d[(j + 1) * W + i] + D1 < v) v = d[(j + 1) * W + i] + D1;
                if (i + 1 < W && d[(j + 1) * W + i + 1] + D2 < v) v = d[(j + 1) * W + i + 1] + D2;
                if (i > 0 && d[(j + 1) * W + i - 1] + D2 < v) v = d[(j + 1) * W + i - 1] + D2;
            }
            d[j * W + i] = v;
        }
    for (k = 0; k < n; k++) {
        if (g->target[k] && d[k] > lim) g->target[k] = 0;
        count += g->target[k] && !cov[k];
    }
    free(d);
    return count;
}

/* The squared Euclidean distance, in cells, from every cell of a W x H raster to the nearest cell with m[k] != 0, exact and in
 * integers (Meijster, Roerdink & Hesselink 2000: each column's distance along itself, then each row's lower envelope of
 * parabolas).  d2 [W*H]; a raster with no marked cell gets CR_EDT_FAR everywhere.  0, or -1 (memory, or a raster too large
 * for 32-bit squares) */
#define CR_EDT_FAR INT32_MAX
static inline int64_t cr_edt_f(int64_t x, int64_t i, int64_t gi) { return (x - i) * (x - i) + gi * gi; }
static int cr_edt2(const uint8_t *m, size_t W, size_t H, int32_t *d2)
{
    const int64_t inf = (int64_t)W + (int64_t)H;          /* farther along a column than any cell of the raster */
    int32_t *col = NULL;                                  /* [W*H] the distance along the cell's own column; inf: none */
    int64_t *s = NULL, *t = NULL;                         /* [W] the envelope's parabolas and where each begins */
    size_t x = 0, y = 0;
    if (W == 0 || H == 0) return 0;
    if (inf > 32767) return -1;                           /* (W + H)^2 + W^2 stays under 2^31 */
    col = (int32_t *)malloc(W * H * sizeof *col); s = (int64_t *)malloc(W * sizeof *s); t = (int64_t *)malloc(W * sizeof *t);
    if (!col || !s || !t) { free(col); free(s); free(t); return -1; }
    for (x = 0; x < W; x++) {
        col[x] = m[x] ? 0 : (int32_t)inf;
        for (y = 1; y < H; y++) {
            const int32_t above = col[(y - 1) * W + x];
            col[y * W + x] = m[y * W + x] ? 0 : above < (int32_t)inf ? above + 1 : (int32_t)inf;
        }
        for (y = H - 1; y-- > 0;)
            if (col[(y + 1) * W + x] + 1 < col[y * W + x]) col[y * W + x] = col[(y + 1) * W + x] + 1;
    }
    for (y = 0; y < H; y++) {
        const int32_t *gr = &col[y * W];
        long q = 0;
        long u = 0;
        s[0] = 0; t[0] = 0;
        for (u = 1; u < (long)W; u++) {
            while (q >= 0 && cr_edt_f(t[q], s[q], gr[s[q]]) > cr_edt_f(t[q], u, gr[u])) q--;
            if (q < 0) { q = 0; s[0] = u; }
            else {
                /* where parabola u takes over from parabola s[q]: 1 + floor((u^2 - i^2 + g(u)^2 - g(i)^2) / (2 (u - i))) */
                const int64_t i = s[q], num = (int64_t)u * u - i * i + (int64_t)gr[u] * gr[u] - (int64_t)gr[i] * gr[i], den = 2 * ((int64_t)u - i);
                const int64_t fl = num >= 0 ? num / den : -((-num + den - 1) / den);
                const int64_t wq = 1 + fl;
                if (wq < (int64_t)W) { q++; s[q] = u; t[q] = wq; }
            }
        }
        for (u = (long)W - 1; u >= 0; u--) {
            const int64_t v = cr_edt_f(u, s[q], gr[s[q]]);
            d2[y * W + (size_t)u] = gr[s[q]] >= (int32_t)inf ? CR_EDT_FAR : (int32_t)v;
            if ((int64_t)u == t[q]) q--;
        }
    }
    free(col); free(s); free(t);
    return 0;
}

/* The surface's cells closed by a disc of radius seal_cells (dilated, then eroded; Euclidean), exactly: the raster is padded
 * by the seal for the dilation's room.  (Until 2026-11-11 the closing ran in the raster itself, seal_cells 4-neighbour steps
 * out and back: a diamond, and the erosion ate seal_cells cells in from the raster's border, whose own margin is 16 cells.  At
 * a seal of 8, the holes and cracks, that cost nothing; at 700, to take in a bay, the target was the canvas's middle only:
 * PHerc0358 line 135, the octagons of runs baytest_K350 and K700.) */
/* Marks (f[k] = 1) every cell of a W x H raster that lies on a straight run of cells off the surface between two cells of
 * the surface (hull[k] != 0) no more than `facing` cells apart: what the surface faces itself across.  A bay whose shores
 * stand that near is marked up to the straight line between them -- the line SheetLay_run closes an opening along -- and a
 * wider one where it narrows to that.  Digital lines in 2 x CR_FACING_DIRS directions a degree apart; within a direction
 * every cell lies on exactly one line, so the lines are walked in parallel.  0, or -1 (memory) */
#define CR_FACING_DIRS 90
static int cr_facing(const uint8_t *hull, size_t W, size_t H, double facing, uint8_t *f)
{
    const size_t longest = W > H ? W : H;
    long *off = (long *)malloc((longest ? longest : 1) * sizeof *off);
    int d = 0;
    if (!off) return -1;
    for (d = 0; d < 2 * CR_FACING_DIRS; d++) {
        const int steep = d >= CR_FACING_DIRS;              /* steep: a line is a column index per row; else a row per column */
        const double ang = (-0.25 + ((double)(d % CR_FACING_DIRS) + 0.5) * 0.5 / (double)CR_FACING_DIRS) * 3.14159265358979323846;
        const double m = tan(ang), len = sqrt(1.0 + m * m);
        const long major = (long)(steep ? H : W), minor = (long)(steep ? W : H);
        long a = 0, lo = 0, hi = 0, c = 0;
        for (a = 0; a < major; a++) {
            off[a] = lround(m * (double)a);
            if (off[a] < lo) lo = off[a];
            if (off[a] > hi) hi = off[a];
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
        for (c = -hi; c < minor - lo; c++) {
            long prev = -1, at = 0;
            for (at = 0; at < major; at++) {
                const long b = c + off[at];
                long fill = 0;
                if (b < 0 || b >= minor) { prev = -1; continue; }
                if (!hull[steep ? (size_t)at * W + (size_t)b : (size_t)b * W + (size_t)at]) continue;
                if (prev >= 0 && at - prev > 1 && (double)(at - prev) * len <= facing)
                    for (fill = prev + 1; fill < at; fill++) {
                        const long fb = c + off[fill];
                        f[steep ? (size_t)fill * W + (size_t)fb : (size_t)fb * W + (size_t)fill] = 1;
                    }
                prev = at;
            }
        }
    }
    free(off);
    return 0;
}

size_t CloseupRidgegrow_target_interior(CloseupRidgegrowGrid *g, const uint8_t *footprint, int seal_cells)
{
    return CloseupRidgegrow_target_interior_facing(g, footprint, seal_cells, 0);
}

size_t CloseupRidgegrow_target_interior_facing(CloseupRidgegrowGrid *g, const uint8_t *footprint, int seal_cells, int facing_cells)
{
    const size_t W = g->W, H = g->H;
    const size_t pad = seal_cells > 0 ? (size_t)seal_cells + 1 : 1;
    const size_t PW = W + 2 * pad, PH = H + 2 * pad, pn = PW * PH;
    const int64_t r2 = (int64_t)seal_cells * (int64_t)seal_cells;
    uint8_t *hull = NULL, *out = NULL, *face = NULL;
    int32_t *d2 = NULL;
    size_t *stack = NULL, sp = 0, k = 0, i = 0, j = 0, count = 0;
    if (seal_cells < 0 || seal_cells > 16000 || facing_cells < 0) return (size_t)-1;
    hull = (uint8_t *)calloc(pn, 1); out = (uint8_t *)calloc(pn, 1);
    stack = (size_t *)malloc(pn * sizeof *stack);
    if (!hull || !out || !stack) { free(hull); free(out); free(stack); return (size_t)-1; }
    for (j = 0; j < H; j++)
        for (i = 0; i < W; i++) {
            k = j * W + i;
            hull[(j + pad) * PW + i + pad] = (uint8_t)(g->state[k] != 0 || (footprint && footprint[k]));
        }
    if (facing_cells > 0 && W * H > 0) {   /* what the surface faces itself across, from the surface as it is (before the seal) */
        uint8_t *own = (uint8_t *)malloc(W * H);
        face = (uint8_t *)calloc(W * H, 1);
        if (!own || !face) { free(own); free(face); free(hull); free(out); free(stack); return (size_t)-1; }
        for (k = 0; k < W * H; k++) own[k] = (uint8_t)(g->state[k] != 0 || (footprint && footprint[k]));
        if (cr_facing(own, W, H, (double)facing_cells, face) != 0) { free(own); free(face); free(hull); free(out); free(stack); return (size_t)-1; }
        free(own);
    }
    if (seal_cells > 0) {
        d2 = (int32_t *)malloc(pn * sizeof *d2);
        if (!d2 || cr_edt2(hull, PW, PH, d2) != 0) { free(hull); free(out); free(stack); free(d2); free(face); return (size_t)-1; }
        for (k = 0; k < pn; k++) out[k] = (uint8_t)((int64_t)d2[k] > r2);          /* off the dilated surface */
        if (cr_edt2(out, PW, PH, d2) != 0) { free(hull); free(out); free(stack); free(d2); free(face); return (size_t)-1; }
        for (k = 0; k < pn; k++) hull[k] = (uint8_t)((int64_t)d2[k] > r2);         /* farther than the seal from all of that: the closed surface */
        free(d2); d2 = NULL;
    }
    if (face) {                        /* ... and what it faces itself across is inside it too (and so is what that encloses) */
        for (j = 0; j < H; j++)
            for (i = 0; i < W; i++)
                if (face[j * W + i]) hull[(j + pad) * PW + i + pad] = 1;
        free(face); face = NULL;
    }
    memset(out, 0, pn);                /* the outside: off the hull, joined to the raster's border through cells off the hull */
    for (k = 0; k < pn; k++) {
        i = k % PW; j = k / PW;
        if ((i == 0 || j == 0 || i + 1 == PW || j + 1 == PH) && !hull[k]) { out[k] = 1; stack[sp++] = k; }
    }
    while (sp) {
        const size_t q = stack[--sp];
        i = q % PW; j = q / PW;
        if (i > 0 && !hull[q - 1] && !out[q - 1]) { out[q - 1] = 1; stack[sp++] = q - 1; }
        if (i + 1 < PW && !hull[q + 1] && !out[q + 1]) { out[q + 1] = 1; stack[sp++] = q + 1; }
        if (j > 0 && !hull[q - PW] && !out[q - PW]) { out[q - PW] = 1; stack[sp++] = q - PW; }
        if (j + 1 < PH && !hull[q + PW] && !out[q + PW]) { out[q + PW] = 1; stack[sp++] = q + PW; }
    }
    for (j = 0; j < H; j++)
        for (i = 0; i < W; i++) {
            k = j * W + i;
            g->target[k] = (uint8_t)(!g->state[k] && !out[(j + pad) * PW + i + pad]);
            count += g->target[k];
        }
    free(hull); free(out); free(stack);
    return count;
}

size_t CloseupRidgegrow_target_add_interior(CloseupRidgegrowGrid *g, const uint8_t *footprint, int seal_cells)
{
    CloseupRidgegrowGrid extra = {0};
    size_t n = 0, count = 0;
    if (!g || seal_cells < 0 || (g->H && g->W > SIZE_MAX / g->H)) return SIZE_MAX;
    n = g->W * g->H;
    if (!n) return 0;
    if (!g->target || !g->state) return SIZE_MAX;
    extra = *g;
    extra.target = (uint8_t *)calloc(n, 1);
    if (!extra.target) return SIZE_MAX;
    if (CloseupRidgegrow_target_interior(&extra, footprint, seal_cells) == SIZE_MAX) {
        free(extra.target); return SIZE_MAX;
    }
    for (size_t k = 0; k < n; k++) {
        g->target[k] = (uint8_t)(g->target[k] || extra.target[k]);
        count += g->target[k] != 0;
    }
    free(extra.target);
    return count;
}

size_t CloseupRidgegrow_target_near(CloseupRidgegrowGrid *g, const uint8_t *cov, int close_cells, double max_px)
{
    const double box[4] = { g->u0, g->v0, g->u0 + (double)g->W * g->cell, g->v0 + (double)g->H * g->cell };
    memcpy(g->target, cov, g->W * g->H);
    (void)CloseupRidgegrow_target_holes(g, box, close_cells);       /* every empty cell of the raster */
    return CloseupRidgegrow_target_within(g, cov, max_px);          /* ..no further than max_px from the coverage */
}

/* the weighted quadratic fit around cell (i, j): P(di, dj) = c0 + c1 di + c2 dj + c3 di^2 + c4 di dj + c5 dj^2 (cell
 * units), coef[6][3], and the unit normal c1 x c2; 0, or -1 (too few known cells or a singular system) */
static int cr_fit(const CloseupRidgegrowGrid *g, size_t i, size_t j, int rho, int min_known, double coef[6][3], double n[3])
{
    double A[36], R[18], w = 0.0, bvec[6], tr = 0.0, nn = 0.0;
    int a = 0, b = 0, c = 0, cntk = 0, di = 0, dj = 0;
    memset(A, 0, sizeof A); memset(R, 0, sizeof R);
    for (dj = -rho; dj <= rho; dj++)
        for (di = -rho; di <= rho; di++) {
            size_t ii = (size_t)((long)i + di), jj = (size_t)((long)j + dj), k = jj * g->W + ii;
            if (!g->state[k]) continue;
            w = 1.0 / (1.0 + di * di + dj * dj);
            bvec[0] = 1.0; bvec[1] = di; bvec[2] = dj; bvec[3] = (double)di * di; bvec[4] = (double)di * dj; bvec[5] = (double)dj * dj;
            for (a = 0; a < 6; a++) {
                for (b = 0; b < 6; b++) A[a * 6 + b] += w * bvec[a] * bvec[b];
                for (c = 0; c < 3; c++) R[a * 3 + c] += w * bvec[a] * (double)g->pos[3 * k + (size_t)c];
            }
            cntk++;
        }
    if (cntk < min_known) return -1;
    for (a = 0; a < 6; a++) tr += A[a * 7];
    for (a = 0; a < 6; a++) A[a * 7] += 1e-9 * tr;
    /* Cholesky A = L L^T, in place (lower) */
    for (a = 0; a < 6; a++) {
        double s = A[a * 7];
        for (c = 0; c < a; c++) s -= A[a * 6 + c] * A[a * 6 + c];
        if (!(s > 1e-12 * tr)) return -1;
        A[a * 7] = sqrt(s);
        for (b = a + 1; b < 6; b++) {
            double t = A[b * 6 + a];
            for (c = 0; c < a; c++) t -= A[b * 6 + c] * A[a * 6 + c];
            A[b * 6 + a] = t / A[a * 7];
        }
    }
    for (c = 0; c < 3; c++) {                                   /* forward then back substitution, per coordinate */
        double y[6], x[6];
        for (a = 0; a < 6; a++) { double s = R[a * 3 + c]; for (b = 0; b < a; b++) s -= A[a * 6 + b] * y[b]; y[a] = s / A[a * 7]; }
        for (a = 5; a >= 0; a--) { double s = y[a]; for (b = a + 1; b < 6; b++) s -= A[b * 6 + a] * x[b]; x[a] = s / A[a * 7]; }
        for (a = 0; a < 6; a++) coef[a][c] = x[a];
    }
    n[0] = coef[1][1] * coef[2][2] - coef[1][2] * coef[2][1]; n[1] = coef[1][2] * coef[2][0] - coef[1][0] * coef[2][2];
    n[2] = coef[1][0] * coef[2][1] - coef[1][1] * coef[2][0];
    nn = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (!(nn > 1e-12)) return -1;
    n[0] /= nn; n[1] /= nn; n[2] /= nn;
    return 0;
}

/* |(q - P_k) - step|^2 / |step|^2 summed over the known neighbours; *worst its largest term, *advance the smallest
 * (q - P_k) . step / |step|^2 (how far q moved along each expected step, in steps) */
static double cr_step_err2(const CloseupRidgegrowGrid *g, const double q[3], const size_t *nb, double step[][3], int m, double *worst,
                           double *advance)
{
    double s = 0.0, w = 0.0, a = 1e300;
    int c = 0;
    for (c = 0; c < m; c++) {
        const float *P = &g->pos[3 * nb[c]];
        const double d0 = q[0] - P[0], d1 = q[1] - P[1], d2 = q[2] - P[2];
        const double r0 = d0 - step[c][0], r1 = d1 - step[c][1], r2 = d2 - step[c][2];
        const double e2 = step[c][0] * step[c][0] + step[c][1] * step[c][1] + step[c][2] * step[c][2];
        /* the advance in units of the larger of the fitted step and the cell: the canvas is near-isometric, so a fit that has
         * absorbed a squeeze (cells piling onto a band's last voxels shorten their own fitted steps) keeps an absolute floor */
        const double el = sqrt(e2), unit = el > g->cell ? el : g->cell;
        const double v = (r0 * r0 + r1 * r1 + r2 * r2) / e2, adv = (d0 * step[c][0] + d1 * step[c][1] + d2 * step[c][2]) / (el * unit);
        s += v; if (v > w) w = v; if (adv < a) a = adv;
    }
    if (worst) *worst = w;
    if (advance) *advance = m ? a : 1.0;
    return s;
}

static double cr_step_err(const CloseupRidgegrowGrid *g, const double q[3], const size_t *nb, double step[][3], int m, double *worst)
{
    return cr_step_err2(g, q, nb, step, m, worst, NULL);
}

/* the step test: every step within STEP_TOL of its expected vector and (new cells only: min_advance) advancing that far
 * along it.  The relaxation passes no advance floor: it moves cells already placed, and the floor (with a spacing check)
 * there vetoed the very moves that pull a stretched ring back together, so the selftest's U-bend stretched until stalled */
static int cr_steps_check(const CloseupRidgegrowGrid *g, const double q[3], const size_t *nb, double step[][3], int m,
                          double min_advance)
{
    double worst = 0.0, adv = 0.0;
    (void)cr_step_err2(g, q, nb, step, m, &worst, &adv);
    if (worst > CLOSEUP_RIDGEGROW_STEP_TOL * CLOSEUP_RIDGEGROW_STEP_TOL) return 1;
    return adv >= min_advance ? 0 : 2;
}

/* 1 ok, 0 not (cr_steps_check: 0 ok, 1 a step off its expected vector, 2 short of the advance floor) */
static int cr_steps_ok(const CloseupRidgegrowGrid *g, const double q[3], const size_t *nb, double step[][3], int m, double min_advance)
{
    return cr_steps_check(g, q, nb, step, m, min_advance) == 0;
}

/* the snap: of the band voxels within radius S of p, the one whose steps from the known neighbours best match the fit
 * (and stays near p), refined to the middle of its band run along n -- a layer that turned behind the prediction at a
 * fold is found, a straight extrapolation into air is not.  0 (q), or -1 (no band voxel) */
static int cr_snap(const CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, const CloseupRidgegrowOpts *o,
                   const double p[3], const double n[3], double S, const size_t *nb, double step[][3], int m, double q[3])
{
    long z0 = (long)floor(p[0] - S), z1 = (long)ceil(p[0] + S), y0 = (long)floor(p[1] - S), y1 = (long)ceil(p[1] + S);
    long x0 = (long)floor(p[2] - S), x1 = (long)ceil(p[2] + S), z = 0, y = 0, x = 0;
    double best = 1e300, bz = 0, by = 0, bx = 0, t = 0.0, ta = 0.0, tb = 0.0;
    int found = 0;
    for (z = z0; z <= z1; z++)
        for (y = y0; y <= y1; y++)
            for (x = x0; x <= x1; x++) {
                double b[3] = { (double)z, (double)y, (double)x }, d2 = 0.0, sc = 0.0;
                d2 = (b[0] - p[0]) * (b[0] - p[0]) + (b[1] - p[1]) * (b[1] - p[1]) + (b[2] - p[2]) * (b[2] - p[2]);
                if (d2 > S * S || !band(ctx, z, y, x)) continue;
                {   /* no further across the sheet from the prediction than SNAP_NORMAL: the prediction comes from a fit over
                     * the neighbouring rows too, so a row cannot slide toward the next layer ring by ring (11-06 evening: 57% of
                     * the bay's worms lay between fronts 8 vox apart across the sheet, along the growth direction) */
                    const double dn = (b[0] - p[0]) * n[0] + (b[1] - p[1]) * n[1] + (b[2] - p[2]) * n[2];
                    if (fabs(dn) > o->snap_normal) continue;
                }
                sc = d2 / (S * S) + cr_step_err(g, b, nb, step, m, NULL);
                if (sc < best) { best = sc; bz = b[0]; by = b[1]; bx = b[2]; found = 1; }
            }
    if (!found) return -1;
    if (o->ambig_vox > 0.0) {   /* two layers along the normal within AMBIG_VOX of the prediction: where packed
                                             * layers touch or split, a front can follow either branch, and its rows parted
                                             * onto different layers (the bay's long worms, 11-06 evening); refused: a clean
                                             * edge instead of a guess */
        int runs = 0, in = 0;
        for (t = -o->ambig_vox; t <= o->ambig_vox + 1e-9; t += 0.25) {
            const int bnd = band(ctx, lround(p[0] + t * n[0]), lround(p[1] + t * n[1]), lround(p[2] + t * n[2]));
            if (bnd && !in) runs++;
            in = bnd;
        }
        if (runs >= 2) return -2;
    }
    /* the band run through (bz, by, bx) along n, in quarter voxels up to +-3 */
    ta = 0.0; tb = 0.0;
    for (t = 0.25; t <= 3.0; t += 0.25)
        if (band(ctx, lround(bz + t * n[0]), lround(by + t * n[1]), lround(bx + t * n[2]))) tb = t; else break;
    for (t = 0.25; t <= 3.0; t += 0.25)
        if (band(ctx, lround(bz - t * n[0]), lround(by - t * n[1]), lround(bx - t * n[2]))) ta = t; else break;
    if (o->fused_vox > 0.0 && tb + ta > o->fused_vox) return -3;   /* the band run along the normal
                                             * longer than one sheet: layers fused in F0 (a blob several vox across); a front
                                             * inside it left on either layer and its rows parted (the bay's worms, 11-06) */
    t = 0.5 * (tb - ta);
    q[0] = bz + t * n[0]; q[1] = by + t * n[1]; q[2] = bx + t * n[2];
    {   /* sideways, the band voxel is only good to a voxel: move q within the tangent plane toward the step-consistent spot
         * (the mean of neighbour + fitted step; the prediction without neighbours), at most SUBVOX.  Without it the cells
         * sat on integer voxels and 2-vox cells took steps of 1, 2 and 3 (the selftest's U-bend: 40% of the patch's
         * u-steps outside [0.8, 1.25] of the cell); a fold's band voxel far from the prediction still keeps its place.
         * The moved point stays on band (the whole move, else half, else none): at a band's end the whole move stepped
         * 0.75 vox past its last voxel (the selftest's U-bend end) */
        double tgt[3] = { p[0], p[1], p[2] }, dl[3], dn = 0.0, len = 0.0, f = 1.0;
        int c = 0, a = 0;
        if (m > 0) {
            tgt[0] = tgt[1] = tgt[2] = 0.0;
            for (c = 0; c < m; c++)
                for (a = 0; a < 3; a++) tgt[a] += ((double)g->pos[3 * nb[c] + (size_t)a] + step[c][a]) / (double)m;
        }
        for (a = 0; a < 3; a++) dl[a] = tgt[a] - q[a];
        dn = dl[0] * n[0] + dl[1] * n[1] + dl[2] * n[2];
        for (a = 0; a < 3; a++) dl[a] -= dn * n[a];
        len = sqrt(dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2]);
        if (len > CLOSEUP_RIDGEGROW_SUBVOX) for (a = 0; a < 3; a++) dl[a] *= CLOSEUP_RIDGEGROW_SUBVOX / len;
        for (f = 1.0; f > 0.25; f *= 0.5)
            if (band(ctx, lround(q[0] + f * dl[0]), lround(q[1] + f * dl[1]), lround(q[2] + f * dl[2]))) {
                for (a = 0; a < 3; a++) q[a] += f * dl[a];
                break;
            }
    }
    return 0;
}

typedef struct CrResult { double q[3], n[3]; int code; } CrResult;  /* code: 0 accepted, 1 no fit, 2 no band, 3 metric, 4 short
                                                               * steps, 5 long steps, 6 short of the advance floor, 7
                                                               * accepted as a seam between two fronts */

/* the stacking guard: a 3-D hash of every known and grown cell (buckets of CR_HB vox).  A cell may not land within
 * CLOSEUP_RIDGEGROW_STACK_VOX of a cell more than CLOSEUP_RIDGEGROW_STACK_CELLS away on the canvas: the first C run
 * filled 42% of the bay with fingers that met on the same papyrus from different sides (86.5% of its cells had such a
 * twin), i.e. the same sheet laid down several times */
#define CR_HB 4.0
typedef struct CrHash { int64_t *key, *head, *next; size_t cap; } CrHash;

static uint64_t cr_hkey(long a, long b, long c)
{
    return ((uint64_t)(a & 0x1fffff) << 42) | ((uint64_t)(b & 0x1fffff) << 21) | (uint64_t)(c & 0x1fffff);
}

static size_t cr_hslot(const CrHash *h, uint64_t key)
{
    size_t s = (size_t)((key * 0x9E3779B97F4A7C15ull) >> 20) & (h->cap - 1);
    while (h->key[s] != -1 && (uint64_t)h->key[s] != key) s = (s + 1) & (h->cap - 1);
    return s;
}

static void cr_hput(CrHash *h, const float *pos, size_t cell)
{
    const uint64_t key = cr_hkey((long)floor(pos[0] / CR_HB), (long)floor(pos[1] / CR_HB), (long)floor(pos[2] / CR_HB));
    const size_t s = cr_hslot(h, key);
    if (h->key[s] == -1) { h->key[s] = (int64_t)key; h->head[s] = -1; }
    h->next[cell] = h->head[s];
    h->head[s] = (int64_t)cell;
}

/* a cell moved (the relaxation): out of its old bucket's chain, into its new bucket's, so the guard finds it where it
 * is (looked up by its commit bucket, a cell moved ~2 vox could lie two buckets from a query and its twin be missed) */
static void cr_hmove(CrHash *h, const float *from, const float *to, size_t cell)
{
    const uint64_t k0 = cr_hkey((long)floor(from[0] / CR_HB), (long)floor(from[1] / CR_HB), (long)floor(from[2] / CR_HB));
    const uint64_t k1 = cr_hkey((long)floor(to[0] / CR_HB), (long)floor(to[1] / CR_HB), (long)floor(to[2] / CR_HB));
    size_t s = 0;
    int64_t *p = NULL;
    if (k0 == k1) return;
    s = cr_hslot(h, k0);
    if (h->key[s] == -1) return;
    for (p = &h->head[s]; *p >= 0; p = &h->next[*p])
        if (*p == (int64_t)cell) { *p = h->next[cell]; break; }
    cr_hput(h, to, cell);
}

/* 1 when q has a twin: a cell within STACK_VOX in 3-D but more than STACK_CELLS from (i, j) on the canvas */
static int cr_stacked(const CloseupRidgegrowGrid *g, const CrHash *h, const double q[3], size_t i, size_t j)
{
    const long bz = (long)floor(q[0] / CR_HB), by = (long)floor(q[1] / CR_HB), bx = (long)floor(q[2] / CR_HB);
    const double r2 = CLOSEUP_RIDGEGROW_STACK_VOX * CLOSEUP_RIDGEGROW_STACK_VOX;
    const double c2 = (double)CLOSEUP_RIDGEGROW_STACK_CELLS * CLOSEUP_RIDGEGROW_STACK_CELLS;
    long a = 0, b = 0, c = 0;
    for (a = -1; a <= 1; a++)
        for (b = -1; b <= 1; b++)
            for (c = -1; c <= 1; c++) {
                const size_t s = cr_hslot(h, cr_hkey(bz + a, by + b, bx + c));
                int64_t e = 0;
                if (h->key[s] == -1) continue;
                for (e = h->head[s]; e >= 0; e = h->next[e]) {
                    const float *P = &g->pos[3 * (size_t)e];
                    const double dz = q[0] - P[0], dy = q[1] - P[1], dx = q[2] - P[2];
                    const double di = (double)((long)((size_t)e % g->W) - (long)i), dj = (double)((long)((size_t)e / g->W) - (long)j);
                    if (dz * dz + dy * dy + dx * dx < r2 && di * di + dj * dj > c2) return 1;
                }
            }
    return 0;
}

/* the known 4-neighbours of cell (i, j) and the step each should see to the cell: the fit's own difference
 * P(0, 0) - P(neighbour) -- from the left c1 - c3, the right -c1 - c3, below c2 - c5, above -c2 - c5 (an interpolation
 * across one cell, not the derivative at the frontier, which a radius-10 fold inflated by half: the selftest's
 * cylinder).  Measured alternatives that failed the selftest's U-bend: a +-3-cell window; finite-difference steps along
 * rows and columns (second order amplified the snap's sideways noise until the steps shrank to ~0.7 vox); a snap along
 * the normal line first.  Returns m */
static int cr_chords(const CloseupRidgegrowGrid *g, size_t i, size_t j, double coef[6][3], size_t nb[4], double step[4][3],
                     double rawlen[4])
{
    /* the steps' LENGTH is the cell: the canvas is isometric (bc1467 at its bay rim: 3-D / canvas edge ratio p50 1.00,
     * p90 1.05).  Measured 11-06 evening: lengths from the fit itself extrapolated (+10% a ring on the selftest's
     * U-bend), and the window's mean measured spacing ratcheted on real band (each step may run 1.5x long, and the
     * mean fed it back: the smoke box's fill reached p50 1.15, p90 1.86, p99 4.06, then stopped on long steps).  The
     * directions stay the fit's; rawlen keeps the fit's own lengths for the sanity test */
    int m = 0, c = 0, q = 0, ortho = 0;
    const size_t ks[4] = { j * g->W + i - 1, j * g->W + i + 1, (j - 1) * g->W + i, (j + 1) * g->W + i };
    double t[2][3], ell = 0.0;
    /* the steps' DIRECTIONS from the fit's tangents made orthonormal (the nearest orthonormal pair: [c1 c2] (G)^-1/2, G =
     * [c1 c2]^T [c1 c2]), keeping the fit's turn in the tangent plane and its bend (c3, c5) but not its shear: the fit
     * followed sheared cells and passed the shear on ring after ring (v4d's bay fill: edges p50 2.06 vox, yet its faces'
     * anisotropy p50 1.56, p90 3.18 against the close-up's 1.01, 1.18; SLIM took it only to 1.24, 1.91) */
    {
        const double a = coef[1][0] * coef[1][0] + coef[1][1] * coef[1][1] + coef[1][2] * coef[1][2];
        const double b = coef[1][0] * coef[2][0] + coef[1][1] * coef[2][1] + coef[1][2] * coef[2][2];
        const double d = coef[2][0] * coef[2][0] + coef[2][1] * coef[2][1] + coef[2][2] * coef[2][2];
        const double det = a * d - b * b;
        if (det > 1e-12 * (a + d) * (a + d)) {
            const double sd = sqrt(det), den = sqrt(a + d + 2.0 * sd);
            const double s00 = (a + sd) / den, s01 = b / den, s11 = (d + sd) / den;   /* S = G^1/2 */
            const double sdet = s00 * s11 - s01 * s01;
            const double i00 = s11 / sdet, i01 = -s01 / sdet, i11 = s00 / sdet;        /* S^-1 */
            for (q = 0; q < 3; q++) {
                t[0][q] = coef[1][q] * i00 + coef[2][q] * i01;
                t[1][q] = coef[1][q] * i01 + coef[2][q] * i11;
            }
            ell = sqrt(0.5 * (a + d));
            ortho = 1;
        }
    }
    for (c = 0; c < 4; c++) {
        double len = 0.0;
        if (!g->state[ks[c]]) continue;
        nb[m] = ks[c];
        for (q = 0; q < 3; q++)
            step[m][q] = c == 0 ? coef[1][q] - coef[3][q] : c == 1 ? -coef[1][q] - coef[3][q]
                       : c == 2 ? coef[2][q] - coef[5][q] : -coef[2][q] - coef[5][q];
        rawlen[m] = sqrt(step[m][0] * step[m][0] + step[m][1] * step[m][1] + step[m][2] * step[m][2]);
        if (ortho)
            for (q = 0; q < 3; q++)
                step[m][q] = c == 0 ? ell * t[0][q] - coef[3][q] : c == 1 ? -ell * t[0][q] - coef[3][q]
                           : c == 2 ? ell * t[1][q] - coef[5][q] : -ell * t[1][q] - coef[5][q];
        len = sqrt(step[m][0] * step[m][0] + step[m][1] * step[m][1] + step[m][2] * step[m][2]);
        if (len > 0.0) for (q = 0; q < 3; q++) step[m][q] *= g->cell / len;
        m++;
    }
    return m;
}

/* the canvas is near-isometric (px = vox): a fit whose own one-cell steps lie outside [lo, hi] x the cell (wild
 * surroundings) is no basis for a placement; 0 ok, 1 a step under lo, 2 over hi */
static int cr_steps_sane(const CloseupRidgegrowOpts *o, double cell, const double rawlen[4], int m)
{
    int c = 0;
    for (c = 0; c < m; c++) {
        if (rawlen[c] < o->lo * cell) return 1;
        if (rawlen[c] > o->hi * cell) return 2;
    }
    return 0;
}

/* the seam test, for a cell whose known 4-neighbours lie on opposite sides (two growth fronts meeting): every step's
 * residual from its expected vector stays within STEP_TOL x its length ACROSS the sheet (n: the same layer) and within
 * SEAM_TOL x the cell ALONG it, and the cell advances from every side by SEAM_ADVANCE x the step (no fold).  Fronts grown
 * into a fixed canvas hole meet a few vox apart along the sheet (the bay's papyrus never fits the hole exactly); the
 * cell between them failed the ordinary test and left the seam network (2026-11-06 evening: 95% of the bay's leftover
 * was thin seams open to the outside, which the record's crack bridge leaves as notches).  1 ok, 0 not */
static int cr_seam_ok(const CloseupRidgegrowGrid *g, const double q[3], const size_t *nb, double step[][3], int m, const double n[3])
{
    int c = 0;
    for (c = 0; c < m; c++) {
        const float *P = &g->pos[3 * nb[c]];
        const double d[3] = { q[0] - P[0], q[1] - P[1], q[2] - P[2] };
        const double r[3] = { d[0] - step[c][0], d[1] - step[c][1], d[2] - step[c][2] };
        const double e2 = step[c][0] * step[c][0] + step[c][1] * step[c][1] + step[c][2] * step[c][2];
        const double rn = r[0] * n[0] + r[1] * n[1] + r[2] * n[2];
        const double rt2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] - rn * rn;
        const double adv = (d[0] * step[c][0] + d[1] * step[c][1] + d[2] * step[c][2]) / (e2 > 0.0 ? e2 : 1.0);
        if (rn * rn > CLOSEUP_RIDGEGROW_STEP_TOL * CLOSEUP_RIDGEGROW_STEP_TOL * e2) return 0;
        if (rt2 > CLOSEUP_RIDGEGROW_SEAM_TOL * CLOSEUP_RIDGEGROW_SEAM_TOL * g->cell * g->cell) return 0;
        if (adv < CLOSEUP_RIDGEGROW_SEAM_ADVANCE) return 0;
    }
    return 1;
}

/* the LAYER's normal at q: PCA of the band voxels within TILT_RADIUS, its least-variance axis.  0 (n_out) when the
 * neighbourhood is a sheet (12+ voxels, the middle variance >= 1.5x the least), -1 when it carries no orientation */
static int cr_band_normal(CloseupRidgegrowBand band, void *ctx, const double q[3], double n_out[3])
{
    const double r = CLOSEUP_RIDGEGROW_TILT_RADIUS;
    const long z0 = (long)floor(q[0] - r), z1 = (long)ceil(q[0] + r), y0 = (long)floor(q[1] - r), y1 = (long)ceil(q[1] + r);
    const long x0 = (long)floor(q[2] - r), x1 = (long)ceil(q[2] + r);
    double s1[3] = { 0, 0, 0 }, s2[3][3] = { { 0, 0, 0 }, { 0, 0, 0 }, { 0, 0, 0 } }, cov[3][3], ev[3], evec[3][3];
    long z = 0, y = 0, x = 0, cnt = 0;
    int a = 0, b = 0;
    for (z = z0; z <= z1; z++)
        for (y = y0; y <= y1; y++)
            for (x = x0; x <= x1; x++) {
                const double p[3] = { (double)z, (double)y, (double)x };
                const double d2 = (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]);
                if (d2 > r * r || !band(ctx, z, y, x)) continue;
                for (a = 0; a < 3; a++) { s1[a] += p[a] - q[a]; for (b = 0; b < 3; b++) s2[a][b] += (p[a] - q[a]) * (p[b] - q[b]); }
                cnt++;
            }
    if (cnt < 12) return -1;
    for (a = 0; a < 3; a++) for (b = 0; b < 3; b++) cov[a][b] = s2[a][b] / (double)cnt - (s1[a] / (double)cnt) * (s1[b] / (double)cnt);
    Eig3_sym(cov, ev, evec);
    if (!(ev[1] >= 1.5 * ev[0])) return -1;
    n_out[0] = evec[0][0]; n_out[1] = evec[1][0]; n_out[2] = evec[2][0];
    return 0;
}

static void cr_eval(const CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, const CloseupRidgegrowOpts *o,
                    size_t k, CrResult *r)
{
    const size_t i = k % g->W, j = k / g->W;
    double coef[6][3], n[3], step[4][3], rawlen[4];
    size_t nb[4];
    int m = 0, meet = 0;
    int why = 0;
    r->code = 1;
    if (cr_fit(g, i, j, o->rho, o->min_known, coef, n) != 0) return;
    m = cr_chords(g, i, j, coef, nb, step, rawlen);
    if (m == 0) return;   /* diagonal support only: no step to check it by.  Placed on the prediction alone (until 11-06
                           * evening) such cells grew a checkerboard on real band, whose fits then went wild */
    meet = CLOSEUP_RIDGEGROW_SEAMS && ((g->state[k - 1] && g->state[k + 1]) || (g->state[k - g->W] && g->state[k + g->W]));
    why = cr_steps_sane(o, g->cell, rawlen, m);
    if (why && !meet) { r->code = why == 1 ? 4 : 5; return; }   /* a meeting cell's window holds both fronts */
    r->code = 2;
    {
        const int sr = cr_snap(g, band, ctx, o, coef[0], n, o->sphere, nb, step, m, r->q);
        if (sr == -2) { r->code = 9; return; }
        if (sr == -3) { r->code = 10; return; }
        if (sr != 0) return;
    }
    r->n[0] = n[0]; r->n[1] = n[1]; r->n[2] = n[2];
    {   /* the surface must lie IN its layer: the fit's normal within TILT_DEG of the layer's own (the band's PCA).  Next to
         * the bay's worms the fill tilted across the packed layers (p50 14 deg, p90 54 deg, against 6 / 14 away from them),
         * its rows landing on successive layers: an oblique cut through the stack, striped with seams (11-06 evening) */
        double nl[3];
        if (o->tilt_deg < 90.0 && cr_band_normal(band, ctx, r->q, nl) == 0 &&
            fabs(nl[0] * n[0] + nl[1] * n[1] + nl[2] * n[2]) < cos(o->tilt_deg * 3.14159265358979323846 / 180.0)) {
            r->code = 8; return;
        }
    }
    why = cr_steps_check(g, r->q, nb, step, m, CLOSEUP_RIDGEGROW_ADVANCE);
    if (why && meet && cr_seam_ok(g, r->q, nb, step, m, n)) { r->code = 7; return; }
    if (why) { r->code = why == 1 ? 3 : 6; return; }
    r->code = 0;
}

/* the relaxation of `m` grown cells: each moves halfway to its step-consistent spot (the mean of neighbour + expected
 * step) and re-snaps within resnap under the step test, or keeps its place; the stacking hash follows the moves.  0, -1
 * (memory) */
static int cr_relax(CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, const CloseupRidgegrowOpts *o,
                    const size_t *cells, size_t m, CrResult *res, float **oldp, CrHash *hash, CloseupRidgegrowStats *st,
                    uint8_t *dirty)
{
    const size_t W = g->W;
    float *old = (float *)realloc(*oldp, (m ? m : 1) * 3 * sizeof *old);
    size_t k = 0;
    long t = 0;
    if (!old) return -1;
    *oldp = old;
    for (k = 0; k < m; k++) memcpy(&old[3 * k], &g->pos[3 * cells[k]], 3 * sizeof *old);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
    for (t = 0; t < (long)m; t++) {
        const size_t q = cells[(size_t)t], i = q % W, j = q / W;
        double p[3], coef[6][3], nrm[3], step[4][3], out3[3], rawlen[4];
        size_t nb[4];
        int cn = 0, c = 0, mm = 0;
        const size_t ns[4] = { q - 1, q + 1, q - W, q + W };
        for (c = 0; c < 4; c++) cn += g->state[ns[c]] != 0;
        res[t].code = 1;
        /* the fit WITH the cell itself (measured 11-06: without it the front ran away, 1.64 arc per cell on the
         * selftest's U-bend; with it the steps stayed even, 1.12 and none outside [0.8, 1.25]) */
        if (cn < 2 || cr_fit(g, i, j, o->rho, o->min_known, coef, nrm) != 0) continue;
        mm = cr_chords(g, i, j, coef, nb, step, rawlen);
        if (mm == 0) continue;
        /* halfway to the step-consistent spot (the mean of neighbour + fitted step), not the neighbours' plain
         * mean: on an open front that mean lies a third of a cell behind, and pulling the last six rings back
         * every ring compressed the patch (the selftest's band end: 0.66 arc per cell, the canvas 9 vox ahead) */
        for (c = 0; c < 3; c++) {
            int c2 = 0;
            double sc = 0.0;
            for (c2 = 0; c2 < mm; c2++) sc += (double)g->pos[3 * nb[c2] + (size_t)c] + step[c2][c];
            p[c] = 0.5 * old[3 * (size_t)t + (size_t)c] + 0.5 * sc / mm;
        }
        if (cr_snap(g, band, ctx, o, p, nrm, o->resnap, nb, step, mm, out3) != 0) continue;
        if (!cr_steps_ok(g, out3, nb, step, mm, CLOSEUP_RIDGEGROW_ADVANCE)) continue;
        memcpy(res[t].q, out3, sizeof out3); res[t].code = 0;
    }
    for (k = 0; k < m; k++) {
        const size_t q = cells[k];
        if (res[k].code == 0) {
            const float to[3] = { (float)res[k].q[0], (float)res[k].q[1], (float)res[k].q[2] };
            cr_hmove(hash, &g->pos[3 * q], to, q);
            g->pos[3 * q] = to[0]; g->pos[3 * q + 1] = to[1]; g->pos[3 * q + 2] = to[2];
            st->relaxed++;
            if (dirty && CLOSEUP_RIDGEGROW_RETRY_GAPS) {   /* its empty target neighbours try again: a refused cell between two rows was
                                                            * never re-evaluated, the rows grew on apart and the gap ran on as a worm
                                                            * along the growth (11-06 evening) */
                const size_t nb4[4] = { q - 1, q + 1, q - g->W, q + g->W };
                int c = 0;
                for (c = 0; c < 4; c++) if (g->target[nb4[c]] && !g->state[nb4[c]]) dirty[nb4[c]] = 1;
            }
        } else st->relax_kept++;
    }
    return 0;
}

#include "closeup_ridgegrow_ordered.inc"

/* the ring tracer (method 0, the run of record) */
static int cr_run_rings(CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, const CloseupRidgegrowOpts *o,
                        CloseupRidgegrowStats *st)
{
    const size_t W = g->W, H = g->H, n = W * H;
    const long mr = (long)o->rho + 1;
    uint8_t *dirty = (uint8_t *)calloc(n, 1);
    size_t *cand = (size_t *)malloc(n * sizeof *cand), *recent = (size_t *)malloc(n * sizeof *recent);
    CrResult *res = (CrResult *)malloc(n * sizeof *res);
    float *old = NULL;
    size_t k = 0, nc = 0, nrec = 0, nput = 0;
    int ring = 0, rc = -1, heal = 0;
    CloseupRidgegrowStats s;
    CrHash hash;
    memset(&s, 0, sizeof s); memset(&hash, 0, sizeof hash);
    if (!dirty || !cand || !recent || !res) goto out;
    for (k = 0; k < n; k++) nput += g->state[k] != 0 || g->target[k] != 0;
    for (hash.cap = 1024; hash.cap < 2 * nput; hash.cap *= 2) {}
    hash.key = (int64_t *)malloc(hash.cap * sizeof *hash.key); hash.head = (int64_t *)malloc(hash.cap * sizeof *hash.head);
    hash.next = (int64_t *)malloc(n * sizeof *hash.next);
    if (!hash.key || !hash.head || !hash.next) goto out;
    for (k = 0; k < hash.cap; k++) hash.key[k] = -1;
    for (k = 0; k < n; k++) if (g->state[k]) cr_hput(&hash, &g->pos[3 * k], k);
    for (k = 0; k < n; k++) {                                   /* the first frontier; cells too near the grid edge never grow */
        size_t i = k % W, j = k / W;
        if (!g->target[k]) continue;
        s.target++;
        if ((long)i < mr || (long)j < mr || i + (size_t)mr >= W || j + (size_t)mr >= H) { g->target[k] = 0; continue; }
        if (g->state[k]) continue;
        if (g->state[k - 1] || g->state[k + 1] || g->state[k - W] || g->state[k + W]) dirty[k] = 1;
    }
    for (heal = 0; heal <= CLOSEUP_RIDGEGROW_HEAL_CYCLES; heal++) {
    if (heal > 0) {   /* the growth stalled: relax every grown cell (spreading the fronts' mismatch), reopen the frontier */
        size_t before = 0, it = 0;
        for (k = 0; k < n; k++) before += g->state[k] == 2;
        if (heal == 1) s.grown_before_heal = before;
        for (it = 0; it < CLOSEUP_RIDGEGROW_HEAL_ITERS; it++)
            if (cr_relax(g, band, ctx, o, recent, nrec, res, &old, &hash, &s, dirty) != 0) goto out;
        for (k = 0; k < n; k++)
            if (g->target[k] && !g->state[k] && (g->state[k - 1] || g->state[k + 1] || g->state[k - W] || g->state[k + W])) dirty[k] = 1;
        s.heal_cycles++;
    }
    for (; ring < o->max_rings; ring++) {
        long t = 0;
        size_t acc = 0, rstart = 0;
        nc = 0;
        for (k = 0; k < n; k++) if (dirty[k]) { dirty[k] = 0; if (g->target[k] && !g->state[k]) cand[nc++] = k; }
        if (!nc) break;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
        for (t = 0; t < (long)nc; t++) cr_eval(g, band, ctx, o, cand[t], &res[t]);
        s.evaluated += nc;
        rstart = nrec;
        for (k = 0; k < nc; k++) {                              /* commit in cell order */
            const size_t q = cand[k];
            if (g->why) g->why[q] = (uint8_t)res[k].code;
            if (res[k].code == 1) { s.nofit++; continue; }
            if (res[k].code == 2) { s.noband++; continue; }
            if (res[k].code == 3) { s.metric++; continue; }
            if (res[k].code == 4) { s.short_steps++; continue; }
            if (res[k].code == 5) { s.long_steps++; continue; }
            if (res[k].code == 6) { s.advance++; continue; }
            if (res[k].code == 8) { s.tilt++; continue; }
            if (res[k].code == 9) { s.ambiguous++; continue; }
            if (res[k].code == 10) { s.fused++; continue; }
            if (cr_stacked(g, &hash, res[k].q, q % W, q / W)) { s.stacked++; if (g->why) g->why[q] = 11; continue; }
            {   /* lateral coherence at commit (serial, in cell order): no known 4-neighbour -- this ring's earlier commits too --
                 * more than LATERAL_LAYER vox off across the sheet.  Cells of one ring were checked only against the cell behind
                 * them, so neighbouring rows could part onto different layers */
                const size_t nb4[4] = { q - 1, q + 1, q - W, q + W };
                int c = 0, bad = 0;
                for (c = 0; c < 4 && !bad; c++) {
                    double dn = 0.0;
                    int a = 0;
                    if (!g->state[nb4[c]]) continue;
                    for (a = 0; a < 3; a++) dn += ((double)g->pos[3 * nb4[c] + (size_t)a] - res[k].q[a]) * res[k].n[a];
                    if (fabs(dn) > o->lateral) bad = 1;
                }
                if (bad) { s.lateral++; if (g->why) g->why[q] = 12; continue; }
            }
            if (g->why) g->why[q] = 0;
            g->state[q] = 2; g->ring[q] = ring;
            g->pos[3 * q] = (float)res[k].q[0]; g->pos[3 * q + 1] = (float)res[k].q[1]; g->pos[3 * q + 2] = (float)res[k].q[2];
            cr_hput(&hash, &g->pos[3 * q], q);
            recent[nrec++] = q; acc++;
            if (res[k].code == 7) s.seams++;                      /* a seam closed between two fronts */
        }
        if (!acc) break;
        for (k = rstart; k < nrec; k++) {                       /* their empty target neighbours are evaluated next ring */
            const size_t q = recent[k];
            const size_t nbs[8] = { q - 1, q + 1, q - W, q + W, q - W - 1, q - W + 1, q + W - 1, q + W + 1 };
            int c = 0;
            for (c = 0; c < 8; c++) if (g->target[nbs[c]] && !g->state[nbs[c]]) dirty[nbs[c]] = 1;
        }
        /* relax the last relax_rings rings (cr_relax) */
        {
            size_t first = 0;
            while (first < nrec && g->ring[recent[first]] <= ring - o->relax_rings) first++;
            if (cr_relax(g, band, ctx, o, recent + first, nrec - first, res, &old, &hash, &s, dirty) != 0) goto out;
        }
        s.rings = (size_t)ring + 1;
    }
    }
    for (k = 0; k < n; k++) s.grown += g->state[k] == 2;
    rc = 0;
out:
    free(dirty); free(cand); free(recent); free(res); free(old); free(hash.key); free(hash.head); free(hash.next);
    if (st) *st = s;
    return rc;
}

int CloseupRidgegrow_run(CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, const CloseupRidgegrowOpts *o,
                         CloseupRidgegrowStats *st)
{
    return o->method == 1 ? cro_run(g, band, ctx, o, st) : cr_run_rings(g, band, ctx, o, st);
}

/* the nearest band run along n within +-reach of p, refined to its middle: 0 (q), -1 (no band) */
static int cr_band_along(CloseupRidgegrowBand band, void *ctx, const double p[3], const double n[3], double reach, double q[3])
{
    double t = 0.0, best = 1e300, ta = 0.0, tb = 0.0;
    int k = 0, found = 0;
    for (k = 0; k <= (int)(reach / 0.25 + 0.5); k++) {
        int sgn = 0;
        for (sgn = -1; sgn <= 1; sgn += 2) {
            t = sgn * 0.25 * k;
            if (k == 0 && sgn > 0) continue;
            if (band(ctx, lround(p[0] + t * n[0]), lround(p[1] + t * n[1]), lround(p[2] + t * n[2])) && fabs(t) < best) {
                best = fabs(t); ta = t; found = 1;
            }
        }
        if (found) break;
    }
    if (!found) return -1;
    tb = ta;                                       /* the run through ta along n, then its middle */
    for (t = ta + 0.25; t <= ta + 3.0; t += 0.25)
        if (band(ctx, lround(p[0] + t * n[0]), lround(p[1] + t * n[1]), lround(p[2] + t * n[2]))) tb = t; else break;
    for (t = ta - 0.25; t >= ta - 3.0; t -= 0.25)
        if (band(ctx, lround(p[0] + t * n[0]), lround(p[1] + t * n[1]), lround(p[2] + t * n[2]))) ta = t; else break;
    t = 0.5 * (ta + tb);
    q[0] = p[0] + t * n[0]; q[1] = p[1] + t * n[1]; q[2] = p[2] + t * n[2];
    return 0;
}

/* the unit normal at cell k from its positioned 4-neighbours (central differences, one-sided where one is missing); 0, -1 */
static int cr_cell_normal(const CloseupRidgegrowGrid *g, size_t k, double n[3])
{
    const size_t W = g->W, i = k % W, j = k / W;
    double tu[3] = { 0, 0, 0 }, tv[3] = { 0, 0, 0 }, nn = 0.0;
    int c = 0;
    const int l = i > 0 && g->state[k - 1], r = i + 1 < W && g->state[k + 1], d = j > 0 && g->state[k - W], u = j + 1 < g->H && g->state[k + W];
    const float *P = &g->pos[3 * k];
    for (c = 0; c < 3; c++) {
        tu[c] = (r ? g->pos[3 * (k + 1) + (size_t)c] : P[c]) - (l ? g->pos[3 * (k - 1) + (size_t)c] : P[c]);
        tv[c] = (u ? g->pos[3 * (k + W) + (size_t)c] : P[c]) - (d ? g->pos[3 * (k - W) + (size_t)c] : P[c]);
    }
    if (!(l || r) || !(d || u)) return -1;
    n[0] = tu[1] * tv[2] - tu[2] * tv[1]; n[1] = tu[2] * tv[0] - tu[0] * tv[2]; n[2] = tu[0] * tv[1] - tu[1] * tv[0];
    nn = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (!(nn > 1e-9)) return -1;
    n[0] /= nn; n[1] /= nn; n[2] /= nn;
    return 0;
}

/* clean holes where the fill crossed layers (the user, 11-06 evening: "a fill should follow measured material ... where
 * the papyrus truly is missing, leave a clean hole rather than worms"): in the crushed core F0's band fuses touching layers,
 * and rows following it crossed onto other layers through gently tilted cells, leaving worms where they met rows that had
 * not (2/3 of the layer worms joined through band within a few vox).  Every grown cell whose surface (its positioned
 * 4-neighbours) lies more than CLEAN_TILT_DEG off its layer (the band's PCA) is removed, then every grown cell no longer
 * joined to the surface's own cells through grown cells: what stays continues the rim's layers.  0, -1 (memory) */
int CloseupRidgegrow_clean(CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, CloseupRidgegrowCleanStats *st)
{
    const size_t W = g->W, H = g->H, n = W * H;
    uint8_t *drop = (uint8_t *)calloc(n, 1), *seen = NULL;
    size_t *stack = NULL, sp = 0, k = 0;
    long t = 0;
    const double cmax = cos(CLOSEUP_RIDGEGROW_CLEAN_TILT_DEG * 3.14159265358979323846 / 180.0);
    CloseupRidgegrowCleanStats s;
    memset(&s, 0, sizeof s);
    if (!drop) return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (t = 0; t < (long)n; t++) {
        const size_t q = (size_t)t;
        double nf[3], nl[3], p[3];
        if (g->state[q] != 2) continue;
        if (cr_cell_normal(g, q, nf) != 0) continue;
        p[0] = g->pos[3 * q]; p[1] = g->pos[3 * q + 1]; p[2] = g->pos[3 * q + 2];
        if (cr_band_normal(band, ctx, p, nl) != 0) continue;
        if (fabs(nf[0] * nl[0] + nf[1] * nl[1] + nf[2] * nl[2]) < cmax) drop[q] = 1;
    }
    for (k = 0; k < n; k++) if (drop[k]) { g->state[k] = 0; s.tilted++; }
    /* joined to the surface's own cells through grown cells */
    seen = (uint8_t *)calloc(n, 1); stack = (size_t *)malloc(n * sizeof *stack);
    if (!seen || !stack) { free(drop); free(seen); free(stack); return -1; }
    for (k = 0; k < n; k++) if (g->state[k] == 1) {
        const size_t i = k % W, j = k / W;
        const size_t nb4[4] = { k - 1, k + 1, k - W, k + W };
        int c = 0;
        if (i == 0 || j == 0 || i + 1 >= W || j + 1 >= H) continue;
        for (c = 0; c < 4; c++) if (g->state[nb4[c]] == 2 && !seen[nb4[c]]) { seen[nb4[c]] = 1; stack[sp++] = nb4[c]; }
    }
    while (sp) {
        const size_t q = stack[--sp], i = q % W, j = q / W;
        const size_t nb4[4] = { q - 1, q + 1, q - W, q + W };
        int c = 0;
        if (i == 0 || j == 0 || i + 1 >= W || j + 1 >= H) continue;
        for (c = 0; c < 4; c++) if (g->state[nb4[c]] == 2 && !seen[nb4[c]]) { seen[nb4[c]] = 1; stack[sp++] = nb4[c]; }
    }
    for (k = 0; k < n; k++) if (g->state[k] == 2) { if (seen[k]) s.kept++; else { g->state[k] = 0; s.cut_off++; } }
    free(drop); free(seen); free(stack);
    if (st) *st = s;
    return 0;
}

int CloseupRidgegrow_bridge(CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, double close_cells,
                            CloseupRidgegrowBridgeStats *st)
{
    const size_t W = g->W, H = g->H, n = W * H;
    size_t k = 0, i0 = W, i1 = 0, j0 = H, j1 = 0, pad = (size_t)ceil(close_cells) + 2, Ws = 0, Hs = 0, i = 0, j = 0, nput = 0;
    float *xg = NULL, *yg = NULL, *zg = NULL;
    uint8_t *sst = NULL;
    size_t *cells = NULL;
    size_t ncell = 0, it = 0;
    Arena_T arena = NULL;
    TifXYZBridgeStats bs;
    CrHash hash;
    int rc = -1;
    CloseupRidgegrowBridgeStats s;
    memset(&s, 0, sizeof s); memset(&bs, 0, sizeof bs); memset(&hash, 0, sizeof hash);
    for (k = 0; k < n; k++)
        if (g->target[k] && !g->state[k]) {
            i = k % W; j = k / W;
            if (i < i0) i0 = i;
            if (i > i1) i1 = i;
            if (j < j0) j0 = j;
            if (j > j1) j1 = j;
        }
    if (i0 > i1) { rc = 0; goto out; }                      /* nothing left to bridge */
    i0 = i0 > pad ? i0 - pad : 0; j0 = j0 > pad ? j0 - pad : 0;
    i1 = i1 + pad < W ? i1 + pad : W - 1; j1 = j1 + pad < H ? j1 + pad : H - 1;
    Ws = i1 - i0 + 1; Hs = j1 - j0 + 1;
    xg = (float *)malloc(Ws * Hs * sizeof *xg); yg = (float *)malloc(Ws * Hs * sizeof *yg); zg = (float *)malloc(Ws * Hs * sizeof *zg);
    sst = (uint8_t *)malloc(Ws * Hs); cells = (size_t *)malloc(Ws * Hs * sizeof *cells);
    if (!xg || !yg || !zg || !sst || !cells) goto out;
    for (j = 0; j < Hs; j++)
        for (i = 0; i < Ws; i++) {
            const size_t K = (j0 + j) * W + i0 + i, q = j * Ws + i;
            if (g->state[K]) {
                sst[q] = TIFXYZ_CELL_SHEET; xg[q] = g->pos[3 * K]; yg[q] = g->pos[3 * K + 1]; zg[q] = g->pos[3 * K + 2];
            } else { sst[q] = TIFXYZ_CELL_EMPTY; xg[q] = yg[q] = zg[q] = -1.0f; }
        }
    arena = Arena_new();
    if (TifXYZ_bridge(arena, xg, yg, zg, sst, NULL, (int)Ws, (int)Hs, close_cells, &bs) != 0) goto out;
    s.candidates_enclosed = bs.enclosed_cells; s.candidates_notch = bs.notch_cells; s.components = bs.components;
    s.components_unsolved = bs.components_unsolved;
    /* the bay's bridged cells: the harmonic continuation, then onto the band along the normal (measured) or reverted */
    for (j = 0; j < Hs; j++)
        for (i = 0; i < Ws; i++) {
            const size_t K = (j0 + j) * W + i0 + i, q = j * Ws + i;
            if (sst[q] != TIFXYZ_CELL_BRIDGED || !g->target[K] || g->state[K]) continue;
            g->pos[3 * K] = xg[q]; g->pos[3 * K + 1] = yg[q]; g->pos[3 * K + 2] = zg[q];
            g->state[K] = 3;
            cells[ncell++] = K;
        }
    s.bridged_raw = ncell;
    for (k = 0; k < ncell; k++) {
        double nr[3], p[3], q[3];
        const size_t K = cells[k];
        p[0] = g->pos[3 * K]; p[1] = g->pos[3 * K + 1]; p[2] = g->pos[3 * K + 2];
        if (cr_cell_normal(g, K, nr) != 0 || cr_band_along(band, ctx, p, nr, CLOSEUP_RIDGEGROW_BRIDGE_SNAP, q) != 0) {
            g->state[K] = 0; s.no_band++; continue;
        }
        g->pos[3 * K] = (float)q[0]; g->pos[3 * K + 1] = (float)q[1]; g->pos[3 * K + 2] = (float)q[2];
    }
    /* the layer check: a bridged cell more than LAYER vox off a positioned 4-neighbour along its normal sits on another
     * layer than it (a bridge never joins two layers); reverted, until none changes */
    for (it = 0; it < 8; it++) {
        size_t changed = 0;
        for (k = 0; k < ncell; k++) {
            const size_t K = cells[k];
            const size_t nb[4] = { K - 1, K + 1, K - W, K + W };
            double nr[3];
            int c = 0;
            if (g->state[K] != 3) continue;
            if (cr_cell_normal(g, K, nr) != 0) { g->state[K] = 0; s.layer++; changed++; continue; }
            for (c = 0; c < 4; c++) {
                double dn = 0.0, d2 = 0.0;
                int a = 0;
                if (!g->state[nb[c]]) continue;
                for (a = 0; a < 3; a++) {
                    const double e = (double)g->pos[3 * nb[c] + (size_t)a] - g->pos[3 * K + (size_t)a];
                    dn += e * nr[a]; d2 += e * e;
                }
                /* across the sheet: another layer; along it: fronts that parted by more than a bridge spans (v5, 11-06
                 * evening: without this, bridged cells beside fronts tens of vox apart made faces of 10-140x their canvas
                 * area, and SLIM bent the good fill around them) */
                if (fabs(dn) > CLOSEUP_RIDGEGROW_BRIDGE_LAYER || d2 > CLOSEUP_RIDGEGROW_BRIDGE_STEP * CLOSEUP_RIDGEGROW_BRIDGE_STEP * g->cell * g->cell) break;
            }
            if (c < 4) { g->state[K] = 0; s.layer++; changed++; }
        }
        if (!changed) break;
    }
    /* the stacking guard: a bridged cell on papyrus laid elsewhere is reverted */
    for (k = 0; k < n; k++) nput += g->state[k] != 0;
    for (hash.cap = 1024; hash.cap < 2 * nput; hash.cap *= 2) {}
    hash.key = (int64_t *)malloc(hash.cap * sizeof *hash.key); hash.head = (int64_t *)malloc(hash.cap * sizeof *hash.head);
    hash.next = (int64_t *)malloc(n * sizeof *hash.next);
    if (!hash.key || !hash.head || !hash.next) goto out;
    for (k = 0; k < hash.cap; k++) hash.key[k] = -1;
    for (k = 0; k < n; k++) if (g->state[k] == 1 || g->state[k] == 2) cr_hput(&hash, &g->pos[3 * k], k);
    for (k = 0; k < ncell; k++) {
        const size_t K = cells[k];
        double q[3];
        if (g->state[K] != 3) continue;
        q[0] = g->pos[3 * K]; q[1] = g->pos[3 * K + 1]; q[2] = g->pos[3 * K + 2];
        if (cr_stacked(g, &hash, q, K % W, K / W)) { g->state[K] = 0; s.stacked++; continue; }
        s.bridged++;
    }
    rc = 0;
out:
    for (k = 0; rc != 0 && k < ncell; k++) g->state[cells[k]] = 0;
    free(xg); free(yg); free(zg); free(sst); free(cells); free(hash.key); free(hash.head); free(hash.next);
    if (arena) Arena_dispose(&arena);
    if (st) *st = s;
    return rc;
}

#include "closeup_ridgegrow_close.inc"

/* 1 when cells a and b lie within PATCH_MAX_EDGE cells in 3-D, or one of them is membrane (the closing spans what it
 * closes: no face of it is left out) */
static int cr_edge_ok(const CloseupRidgegrowGrid *g, size_t a, size_t b)
{
    const double dz = (double)g->pos[3 * a] - g->pos[3 * b], dy = (double)g->pos[3 * a + 1] - g->pos[3 * b + 1];
    const double dx = (double)g->pos[3 * a + 2] - g->pos[3 * b + 2], lim = CLOSEUP_RIDGEGROW_PATCH_MAX_EDGE * g->cell;
    return g->state[a] == 4 || g->state[b] == 4 || dz * dz + dy * dy + dx * dx <= lim * lim;
}

int CloseupRidgegrow_patch(const CloseupRidgegrowGrid *g, float **verts, double **uv, size_t *nv, int32_t **faces, size_t *nf)
{
    const size_t W = g->W, H = g->H, n = W * H;
    int32_t *idx = (int32_t *)malloc(n * sizeof *idx);
    size_t k = 0, cnt = 0, fc = 0, i = 0, j = 0, ngrown = 0;
    *verts = NULL; *uv = NULL; *faces = NULL; *nv = 0; *nf = 0;
    if (!idx) return -1;
    for (k = 0; k < n; k++) ngrown += g->state[k] >= 2;   /* grown or bridged */
    for (k = 0; k < n; k++) {
        int in = g->state[k] >= 2;
        idx[k] = -1;
        if (!in && g->state[k] == 1) {
            size_t a = k % W, b = k / W;
            long di = 0, dj = 0;
            for (dj = -1; dj <= 1 && !in; dj++)
                for (di = -1; di <= 1 && !in; di++) {
                    long ii = (long)a + di, jj = (long)b + dj;
                    if (ii >= 0 && jj >= 0 && ii < (long)W && jj < (long)H) in = g->state[(size_t)jj * W + (size_t)ii] >= 2;
                }
        }
        if (in) idx[k] = (int32_t)cnt++;
    }
    *verts = (float *)malloc((cnt ? cnt : 1) * 3 * sizeof **verts);
    *uv = (double *)malloc((cnt ? cnt : 1) * 2 * sizeof **uv);
    *faces = (int32_t *)malloc((ngrown ? ngrown : 1) * 8 * 3 * sizeof **faces);   /* a grown cell is a corner of <= 4 blocks */
    if (!*verts || !*uv || !*faces) { free(idx); free(*verts); free(*uv); free(*faces); *verts = NULL; *uv = NULL; *faces = NULL; return -1; }
    for (k = 0; k < n; k++) if (idx[k] >= 0) {
        const size_t m = (size_t)idx[k];
        memcpy(&(*verts)[3 * m], &g->pos[3 * k], 3 * sizeof(float));
        (*uv)[2 * m] = g->u0 + ((double)(k % W) + 0.5) * g->cell;
        (*uv)[2 * m + 1] = g->v0 + ((double)(k / W) + 0.5) * g->cell;
    }
    for (j = 0; j + 1 < H; j++)
        for (i = 0; i + 1 < W; i++) {
            const size_t a = j * W + i, b = a + 1, c = a + W, d = c + 1;
            if (idx[a] < 0 || idx[b] < 0 || idx[c] < 0 || idx[d] < 0) continue;
            if (g->state[a] < 2 && g->state[b] < 2 && g->state[c] < 2 && g->state[d] < 2) continue;
            /* no face spans a tear: a triangle with an edge over PATCH_MAX_EDGE cells in 3-D is left out (a hole the record's
             * crack bridge spans) rather than stretched over the gap (11-06 evening) */
            if (cr_edge_ok(g, a, b) && cr_edge_ok(g, b, d) && cr_edge_ok(g, d, a)) {
                (*faces)[3 * fc] = idx[a]; (*faces)[3 * fc + 1] = idx[b]; (*faces)[3 * fc + 2] = idx[d]; fc++;
            }
            if (cr_edge_ok(g, a, d) && cr_edge_ok(g, d, c) && cr_edge_ok(g, c, a)) {
                (*faces)[3 * fc] = idx[a]; (*faces)[3 * fc + 1] = idx[d]; (*faces)[3 * fc + 2] = idx[c]; fc++;
            }
        }
    free(idx);
    *nv = cnt; *nf = fc;
    return 0;
}

/* ---------------------------------------------------------------- selftest */

/* a U-bend in the (z, x) plane, width along y: leg A x = 48, z from 60 + L down to 60; the bend (60 - R sin a, 60 - R cos a),
 * a in [0, pi]; leg B x = 72, z from 60 up to 60 + L.  Arc length s from leg A's top.  `off` widens it into the
 * concentric sheet off vox outside (the distractor). */
#define CRT_N 128
#define CRT_R 12.0
#define CRT_L 24.0
#define CRT_PAINT 1.2   /* the band is painted within this of the sheet (so past its ends too) */
static void crt_point(double s, double off, double *z, double *x)
{
    const double pi = 3.14159265358979323846, R = CRT_R + off;
    double sa = s, a = 0.0;
    if (sa <= CRT_L) { *z = 60.0 + (CRT_L - sa); *x = 60.0 - R; return; }
    sa -= CRT_L;
    if (sa <= CRT_R * pi) { a = sa / CRT_R; *z = 60.0 - R * sin(a); *x = 60.0 - R * cos(a); return; }
    sa -= CRT_R * pi;
    *z = 60.0 + sa; *x = 60.0 + R;
}

typedef struct CrtBand { uint8_t *v; } CrtBand;
static int crt_band(void *ctx, long z, long y, long x)
{
    const CrtBand *b = (const CrtBand *)ctx;
    if (z < 0 || y < 0 || x < 0 || z >= CRT_N || y >= CRT_N || x >= CRT_N) return 0;
    return b->v[((size_t)z * CRT_N + (size_t)y) * CRT_N + (size_t)x] != 0;
}

/* paint the sheet at offset `off` (arc s in [0, smax], y in [y0, y1]) as a band of +-1 vox */
static void crt_paint(uint8_t *v, double off, double smax, int y0, int y1)
{
    double s = 0.0;
    int y = 0;
    for (s = 0.0; s <= smax; s += 0.1) {
        double z = 0, x = 0;
        int dz = 0, dx = 0;
        crt_point(s, off, &z, &x);
        for (dz = -1; dz <= 1; dz++)
            for (dx = -1; dx <= 1; dx++) {
                long zz = lround(z) + dz, xx = lround(x) + dx;
                double d = 0.0, z2 = 0, x2 = 0;
                (void)z2; (void)x2;
                d = sqrt((zz - z) * (zz - z) + (xx - x) * (xx - x));
                if (d > CRT_PAINT || zz < 0 || xx < 0 || zz >= CRT_N || xx >= CRT_N) continue;
                for (y = y0; y <= y1; y++) v[((size_t)zz * CRT_N + (size_t)y) * CRT_N + (size_t)xx] = 255;
            }
    }
}

#include "closeup_ridgegrow_ordered_test.inc"
#include "closeup_ridgegrow_finish_test.inc"

int CloseupRidgegrow_selftest(void)
{
    const double pi = 3.14159265358979323846, smax = 2.0 * CRT_L + CRT_R * pi;
    CloseupRidgegrowOpts o;
    CloseupRidgegrowGrid g;
    CloseupRidgegrowStats st;
    CrtBand band;
    float *verts = NULL;
    double *uv = NULL;
    uint8_t *data = NULL;
    int32_t *faces = NULL;
    size_t nv = 0, v = 0, k = 0, bay = 0, on_true = 0, on_off = 0, grown_far = 0, nf = 0, met_n = 0, met_out = 0;
    double met_mean = 0.0;
    int fails = 0, pass = 0;
    double s = 0.0;
    int y = 0;
    CloseupRidgegrowOpts_default(&o);
    band.v = (uint8_t *)calloc((size_t)CRT_N * CRT_N * CRT_N, 1);
    nv = (size_t)(CRT_L / 0.5 + 1) * 41 + 1;                     /* the known leg's grid + one far vertex */
    verts = (float *)malloc(nv * 3 * sizeof *verts); uv = (double *)malloc(nv * 2 * sizeof *uv); data = (uint8_t *)malloc(nv);
    faces = (int32_t *)malloc(nv * 2 * 3 * sizeof *faces);
    if (!band.v || !verts || !uv || !data || !faces) { fprintf(stderr, "[closeup_ridgegrow] selftest: memory\n"); return 1; }
    for (pass = 0; pass < 2; pass++) {
        /* pass 0: the whole U carries band (and the distractor 4.5 vox outside); pass 1: the band stops 10 vox past the
         * known leg, nothing may grow beyond it */
        const double band_s = pass == 0 ? smax : CRT_L + 10.0;
        memset(band.v, 0, (size_t)CRT_N * CRT_N * CRT_N);
        crt_paint(band.v, 0.0, band_s, 20, 100);
        if (pass == 0) crt_paint(band.v, 4.5, smax, 20, 100);
        v = 0;
        for (s = 0.0; s <= CRT_L + 1e-9; s += 0.5)
            for (y = 40; y <= 80; y++) {
                double z = 0, x = 0;
                crt_point(s, 0.0, &z, &x);
                verts[3 * v] = (float)z; verts[3 * v + 1] = (float)y; verts[3 * v + 2] = (float)x;
                uv[2 * v] = s; uv[2 * v + 1] = y; data[v] = 1; v++;
            }
        {   /* the known leg's triangles, and one far non-data vertex that widens the canvas over the rest of the U */
            const size_t ns = (size_t)(CRT_L / 0.5 + 1), ny = 41;
            size_t a = 0, b = 0;
            nf = 0;
            for (a = 0; a + 1 < ns; a++)
                for (b = 0; b + 1 < ny; b++) {
                    const int32_t p00 = (int32_t)(a * ny + b), p10 = (int32_t)((a + 1) * ny + b), p01 = p00 + 1, p11 = p10 + 1;
                    faces[3 * nf] = p00; faces[3 * nf + 1] = p10; faces[3 * nf + 2] = p11; nf++;
                    faces[3 * nf] = p00; faces[3 * nf + 1] = p11; faces[3 * nf + 2] = p01; nf++;
                }
            verts[3 * v] = 60.0f; verts[3 * v + 1] = 60.0f; verts[3 * v + 2] = 60.0f;
            uv[2 * v] = smax + 8.0; uv[2 * v + 1] = 80.0; data[v] = 0;
            if (CloseupRidgegrow_raster(verts, uv, v + 1, faces, nf, data, o.cell, 0.0, &g) != 0) { fails++; break; }
            g.target[(size_t)floor((80.0 - g.v0) / g.cell) * g.W + (size_t)floor((smax + 8.0 - g.u0) / g.cell)] = 0;  /* not coverage */
        }
        {
            const double box[4] = { CRT_L, 40.0, smax, 81.0 }, seed[2] = { CRT_L + 0.5 * CRT_R * pi, 60.0 };
            bay = CloseupRidgegrow_target_bay(&g, box, seed, 0);
        }
        if (bay == 0 || CloseupRidgegrow_run(&g, crt_band, &band, &o, &st) != 0) { fprintf(stderr, "[closeup_ridgegrow] selftest: run (bay %zu)\n", bay); fails++; break; }
        on_true = on_off = grown_far = 0;
        for (k = 0; k < g.W * g.H; k++) if (g.state[k] == 2) {
            /* distance to the true U and to the distractor: the nearest arc sample */
            double best0 = 1e9, best1 = 1e9, su = g.u0 + ((double)(k % g.W) + 0.5) * g.cell;
            for (s = -CRT_PAINT; s <= smax + CRT_PAINT; s += 0.05) {
                double z = 0, x = 0, d = 0;
                crt_point(s, 0.0, &z, &x);
                d = sqrt((g.pos[3 * k] - z) * (g.pos[3 * k] - z) + (g.pos[3 * k + 2] - x) * (g.pos[3 * k + 2] - x));
                if (d < best0) best0 = d;
                crt_point(s, 4.5, &z, &x);
                d = sqrt((g.pos[3 * k] - z) * (g.pos[3 * k] - z) + (g.pos[3 * k + 2] - x) * (g.pos[3 * k + 2] - x));
                if (d < best1) best1 = d;
            }
            on_true += best0 <= 1.0;
            on_off += best1 <= 1.5;
            grown_far += su > CRT_L + 10.0 + 3.0 * g.cell;
        }
        {   /* the patch's metric along u: arc gained per canvas cell between u-neighbours on the sheet (1 = isometric) */
            double *arc = (double *)malloc(g.W * g.H * sizeof *arc);
            size_t nr = 0, lo_n = 0, hi_n = 0, i2 = 0;
            double sum = 0.0, lag = 0.0;
            if (arc) {
                for (k = 0; k < g.W * g.H; k++) {
                    double best = 1e9, bs = -1.0;
                    arc[k] = -1.0;
                    if (g.state[k] == 0) continue;
                    for (s = -CRT_PAINT; s <= smax + CRT_PAINT; s += 0.05) {
                        double z = 0, x = 0, d = 0;
                        crt_point(s, 0.0, &z, &x);
                        d = sqrt((g.pos[3 * k] - z) * (g.pos[3 * k] - z) + (g.pos[3 * k + 2] - x) * (g.pos[3 * k + 2] - x));
                        if (d < best) { best = d; bs = s; }
                    }
                    if (best <= 1.0) arc[k] = bs;
                    if (g.state[k] == 2 && best <= 1.0) {
                        const double su = g.u0 + ((double)(k % g.W) + 0.5) * g.cell;
                        if (su - bs > lag) lag = su - bs;
                    }
                }
                for (k = 0; k < g.W * g.H; k++) {
                    i2 = k % g.W;
                    if (i2 + 1 >= g.W || arc[k] < 0.0 || arc[k + 1] < 0.0 || (g.state[k] != 2 && g.state[k + 1] != 2)) continue;
                    {
                        const double r = (arc[k + 1] - arc[k]) / g.cell;
                        sum += r; nr++; lo_n += r < 0.8; hi_n += r > 1.25;
                    }
                }
                met_n = nr; met_out = lo_n + hi_n; met_mean = nr ? sum / (double)nr : 0.0;
                fprintf(stderr, "[closeup_ridgegrow] selftest pass %d metric: %zu u-steps touching grown cells, mean arc/cell %.3f, "
                                "%zu under 0.8, %zu over 1.25; the canvas leads the arc by up to %.2f vox\n",
                        pass, nr, nr ? sum / (double)nr : 0.0, lo_n, hi_n, lag);
                if ((double)met_out > 0.03 * (double)met_n) {   /* the first steps out of [0.8, 1.25] */
                    size_t shown = 0;
                    for (k = 0; k < g.W * g.H && shown < 8; k++) {
                        double r = 0.0;
                        i2 = k % g.W;
                        if (i2 + 1 >= g.W || arc[k] < 0.0 || arc[k + 1] < 0.0 || (g.state[k] != 2 && g.state[k + 1] != 2)) continue;
                        r = (arc[k + 1] - arc[k]) / g.cell;
                        if (r >= 0.8 && r <= 1.25) continue;
                        fprintf(stderr, "    u-step at u %.0f v %.0f: arc %.2f (ring %d) -> %.2f (ring %d), z %.2f -> %.2f, x %.2f -> %.2f\n",
                                g.u0 + ((double)i2 + 0.5) * g.cell, g.v0 + ((double)(k / g.W) + 0.5) * g.cell, arc[k],
                                g.state[k] == 2 ? (int)g.ring[k] : -1, arc[k + 1], g.state[k + 1] == 2 ? (int)g.ring[k + 1] : -1,
                                g.pos[3 * k], g.pos[3 * (k + 1)], g.pos[3 * k + 2], g.pos[3 * (k + 1) + 2]);
                        shown++;
                    }
                }
                free(arc);
            }
        }
        if (pass == 0) {
            if (st.grown < (size_t)(0.85 * (double)bay) || on_true < (size_t)(0.97 * (double)st.grown) || on_off != 0 || met_n == 0 ||
                (double)met_out > 0.03 * (double)met_n || met_mean < 0.9 || met_mean > 1.15) {
                fprintf(stderr, "[closeup_ridgegrow] selftest: U-bend: grown %zu of %zu bay cells, %zu on the sheet, %zu on the "
                                "distractor (rings %zu, no fit %zu, no band %zu, metric %zu, stacked %zu, relaxed %zu, kept %zu)\n",
                        st.grown, bay, on_true, on_off, st.rings, st.nofit, st.noband, st.metric, st.stacked, st.relaxed, st.relax_kept);
                {   /* the stuck front: a few target cells next to known ones, re-evaluated with the internals shown */
                    size_t shown = 0;
                    for (k = 0; k < g.W * g.H && shown < 4; k++) {
                        const size_t i3 = k % g.W, j3 = k / g.W;
                        double coef[6][3], nrm[3], step[4][3], rawlen[4], q3[3], worst = 0.0, adv = 0.0;
                        size_t nb[4];
                        int mm = 0, sn = 0;
                        if (!g.target[k] || g.state[k] || (j3 % 4) != 0 || !g.state[k - 1]) continue;
                        if (cr_fit(&g, i3, j3, o.rho, o.min_known, coef, nrm) != 0) { fprintf(stderr, "    stuck (%zu,%zu): no fit\n", i3, j3); shown++; continue; }
                        mm = cr_chords(&g, i3, j3, coef, nb, step, rawlen);
                        sn = cr_snap(&g, crt_band, &band, &o, coef[0], nrm, o.sphere, nb, step, mm, q3);
                        if (sn == 0) (void)cr_step_err2(&g, q3, nb, step, mm, &worst, &adv);
                        fprintf(stderr, "    stuck u %.1f v %.1f: %d nbrs, fitted lengths %.2f %.2f; left nbr (z %.2f, x %.2f); p (z %.2f, x %.2f); "
                                        "snap %s (z %.2f, x %.2f); worst step error %.2f (tol %.2f), advance %.2f\n",
                                g.u0 + ((double)i3 + 0.5) * g.cell, g.v0 + ((double)j3 + 0.5) * g.cell, mm, mm > 0 ? rawlen[0] : 0.0,
                                mm > 1 ? rawlen[1] : 0.0, g.pos[3 * (k - 1)], g.pos[3 * (k - 1) + 2], coef[0][0], coef[0][2],
                                sn == 0 ? "ok" : "none", sn == 0 ? q3[0] : 0.0, sn == 0 ? q3[2] : 0.0, sqrt(worst),
                                CLOSEUP_RIDGEGROW_STEP_TOL, adv);
                        shown++;
                    }
                }
                {   /* where the first cells off the sheet sit */
                    size_t shown = 0;
                    for (k = 0; k < g.W * g.H && shown < 6; k++) {
                        double best = 1e9, bs = 0.0;
                        if (g.state[k] != 2) continue;
                        for (s = -CRT_PAINT; s <= smax + CRT_PAINT; s += 0.05) {
                            double z = 0, x = 0, d = 0;
                            crt_point(s, 0.0, &z, &x);
                            d = sqrt((g.pos[3 * k] - z) * (g.pos[3 * k] - z) + (g.pos[3 * k + 2] - x) * (g.pos[3 * k + 2] - x));
                            if (d < best) { best = d; bs = s; }
                        }
                        if (best <= 1.0) continue;
                        fprintf(stderr, "    off the sheet: cell u %.1f v %.1f ring %d at (z %.2f, y %.2f, x %.2f), arc %.2f, %.2f vox off\n",
                                g.u0 + ((double)(k % g.W) + 0.5) * g.cell, g.v0 + ((double)(k / g.W) + 0.5) * g.cell, (int)g.ring[k],
                                g.pos[3 * k], g.pos[3 * k + 1], g.pos[3 * k + 2], bs, best);
                        shown++;
                    }
                }
                fails++;
            }
        } else if (grown_far != 0 || st.grown == 0 || met_n == 0 || (double)met_out > 0.03 * (double)met_n || met_mean < 0.9 ||
                   met_mean > 1.15) {
            size_t shown = 0;
            fprintf(stderr, "[closeup_ridgegrow] selftest: the band ends: %zu cells grew past it (%zu grown; band to arc %.1f, limit u %.1f)\n",
                    grown_far, st.grown, CRT_L + 10.0, CRT_L + 10.0 + 3.0 * g.cell);
            for (k = 0; k < g.W * g.H && shown < 6; k++) {   /* where the first offenders sit: canvas u, arc and offset of the sheet */
                const double su = g.u0 + ((double)(k % g.W) + 0.5) * g.cell;
                double best = 1e9, bs = 0.0;
                if (g.state[k] != 2 || su <= CRT_L + 10.0 + 3.0 * g.cell) continue;
                for (s = 0.0; s <= smax; s += 0.05) {
                    double z = 0, x = 0, d = 0;
                    crt_point(s, 0.0, &z, &x);
                    d = sqrt((g.pos[3 * k] - z) * (g.pos[3 * k] - z) + (g.pos[3 * k + 2] - x) * (g.pos[3 * k + 2] - x));
                    if (d < best) { best = d; bs = s; }
                }
                fprintf(stderr, "    cell u %.1f v %.1f ring %d: at (z %.2f, y %.2f, x %.2f), arc %.2f, %.2f vox off the sheet\n", su,
                        g.v0 + ((double)(k / g.W) + 0.5) * g.cell, (int)g.ring[k], g.pos[3 * k], g.pos[3 * k + 1], g.pos[3 * k + 2], bs, best);
                shown++;
            }
            fails++;
        }
        CloseupRidgegrowGrid_free(&g);
    }
    /* 3. a full cylinder (radius 10, axis along y) with a known strip of 10 vox; the bay runs 90 px past it, longer
     *    than the turn (62.8): growth must stop where it meets the strip's far edge instead of laying the strip again */
    if (!fails) {
        const double Rc = 10.0, turn = 2.0 * pi * 10.0;
        size_t twins = 0, ng = 0, k2 = 0;
        memset(band.v, 0, (size_t)CRT_N * CRT_N * CRT_N);
        for (s = 0.0; s < turn; s += 0.05) {
            const double z = 60.0 + Rc * cos(s / Rc), x = 60.0 + Rc * sin(s / Rc);
            int dz = 0, dx = 0;
            for (dz = -1; dz <= 1; dz++)
                for (dx = -1; dx <= 1; dx++) {
                    const long zz = lround(z) + dz, xx = lround(x) + dx;
                    if (sqrt((zz - z) * (zz - z) + (xx - x) * (xx - x)) > 1.2) continue;
                    for (y = 20; y <= 100; y++) band.v[((size_t)zz * CRT_N + (size_t)y) * CRT_N + (size_t)xx] = 255;
                }
        }
        v = 0;
        for (s = 0.0; s <= 10.0 + 1e-9; s += 0.5)
            for (y = 40; y <= 80; y++) {
                verts[3 * v] = (float)(60.0 + Rc * cos(s / Rc)); verts[3 * v + 1] = (float)y; verts[3 * v + 2] = (float)(60.0 + Rc * sin(s / Rc));
                uv[2 * v] = s; uv[2 * v + 1] = y; data[v] = 1; v++;
            }
        {
            const size_t ns = 21, ny = 41;
            size_t a = 0, b = 0;
            nf = 0;
            for (a = 0; a + 1 < ns; a++)
                for (b = 0; b + 1 < ny; b++) {
                    const int32_t p00 = (int32_t)(a * ny + b), p10 = (int32_t)((a + 1) * ny + b), p01 = p00 + 1, p11 = p10 + 1;
                    faces[3 * nf] = p00; faces[3 * nf + 1] = p10; faces[3 * nf + 2] = p11; nf++;
                    faces[3 * nf] = p00; faces[3 * nf + 1] = p11; faces[3 * nf + 2] = p01; nf++;
                }
        }
        verts[3 * v] = 60.0f; verts[3 * v + 1] = 60.0f; verts[3 * v + 2] = 60.0f; uv[2 * v] = 108.0; uv[2 * v + 1] = 80.0; data[v] = 0;
        if (CloseupRidgegrow_raster(verts, uv, v + 1, faces, nf, data, o.cell, 0.0, &g) != 0) fails++;
        else {
            const double box[4] = { 10.0, 40.0, 100.0, 81.0 }, seed[2] = { 40.0, 60.0 };
            g.target[(size_t)floor((80.0 - g.v0) / g.cell) * g.W + (size_t)floor((108.0 - g.u0) / g.cell)] = 0;
            bay = CloseupRidgegrow_target_bay(&g, box, seed, 0);
            if (bay == 0 || CloseupRidgegrow_run(&g, crt_band, &band, &o, &st) != 0) fails++;
            else {
                for (k = 0; k < g.W * g.H; k++) {
                    double ku = 0.0;
                    if (g.state[k] != 2) continue;
                    ng++;
                    ku = g.u0 + ((double)(k % g.W) + 0.5) * g.cell;
                    for (k2 = 0; k2 < g.W * g.H; k2++) {   /* a twin: within 2 vox in 3-D, more than 12 px away on the canvas */
                        double dz = 0, dy = 0, dx = 0, du = 0, dv = 0;
                        if (!g.state[k2] || k2 == k) continue;
                        dz = g.pos[3 * k] - g.pos[3 * k2]; dy = g.pos[3 * k + 1] - g.pos[3 * k2 + 1]; dx = g.pos[3 * k + 2] - g.pos[3 * k2 + 2];
                        du = ((double)(k % g.W) - (double)(k2 % g.W)) * g.cell; dv = ((double)(k / g.W) - (double)(k2 / g.W)) * g.cell;
                        if (dz * dz + dy * dy + dx * dx < 4.0 && du * du + dv * dv > 144.0) { twins++; break; }
                    }
                    (void)ku;
                }
                if (twins != 0 || ng < (size_t)(0.6 * (double)bay * (turn - 10.0) / 90.0)) {
                    fprintf(stderr, "[closeup_ridgegrow] selftest: cylinder: %zu grown of %zu, %zu with a twin (rings %zu, no fit %zu, no band %zu, "
                                    "metric %zu, stacked %zu)\n", ng, bay, twins, st.rings, st.nofit, st.noband, st.metric, st.stacked);
                    fails++;
                }
            }
            CloseupRidgegrowGrid_free(&g);
        }
    }
    /* 4. growing outward: a flat known square (uv [40, 72]^2 on the plane z = 60: y = u, x = v) in a band plane across the
     *    volume, a 20 px raster margin and the exterior target: a ring must grow all round it, on the plane and isometric */
    if (!fails) {
        size_t ng = 0, onp = 0, iso = 0, a = 0, b = 0;
        double ebox[4], eseed[2];
        long zz = 0, xx = 0;
        memset(band.v, 0, (size_t)CRT_N * CRT_N * CRT_N);
        for (zz = 59; zz <= 61; zz++)
            for (y = 4; y < CRT_N - 4; y++)
                for (xx = 4; xx < CRT_N - 4; xx++) band.v[((size_t)zz * CRT_N + (size_t)y) * CRT_N + (size_t)xx] = 255;
        v = 0;
        for (a = 0; a <= 32; a++)
            for (b = 0; b <= 32; b++) {
                verts[3 * v] = 60.0f; verts[3 * v + 1] = (float)(40 + a); verts[3 * v + 2] = (float)(40 + b);
                uv[2 * v] = (double)(40 + a); uv[2 * v + 1] = (double)(40 + b); data[v] = 1; v++;
            }
        nf = 0;
        for (a = 0; a < 32; a++)
            for (b = 0; b < 32; b++) {
                const int32_t p00 = (int32_t)(a * 33 + b), p10 = (int32_t)((a + 1) * 33 + b), p01 = p00 + 1, p11 = p10 + 1;
                faces[3 * nf] = p00; faces[3 * nf + 1] = p10; faces[3 * nf + 2] = p11; nf++;
                faces[3 * nf] = p00; faces[3 * nf + 1] = p11; faces[3 * nf + 2] = p01; nf++;
            }
        if (CloseupRidgegrow_raster(verts, uv, v, faces, nf, data, o.cell, 20.0, &g) != 0) fails++;
        else {
            bay = CloseupRidgegrow_target_exterior(&g, 0, ebox, eseed);
            if (bay == 0 || CloseupRidgegrow_run(&g, crt_band, &band, &o, &st) != 0) fails++;
            else {
                for (k = 0; k < g.W * g.H; k++) {
                    const double cu = g.u0 + ((double)(k % g.W) + 0.5) * g.cell, cv = g.v0 + ((double)(k / g.W) + 0.5) * g.cell;
                    if (g.state[k] != 2) continue;
                    ng++;
                    onp += fabs(g.pos[3 * k] - 60.0) <= 1.0;
                    iso += fabs(g.pos[3 * k + 1] - cu) <= 1.0 && fabs(g.pos[3 * k + 2] - cv) <= 1.0;
                }
                if (ng < (size_t)(0.85 * (double)bay) || onp != ng || iso < (size_t)(0.97 * (double)ng)) {
                    fprintf(stderr, "[closeup_ridgegrow] selftest: exterior: %zu grown of %zu, %zu on the plane, %zu where the canvas puts "
                                    "them (rings %zu, no fit %zu, no band %zu, metric %zu, stacked %zu)\n", ng, bay, onp, iso, st.rings,
                            st.nofit, st.noband, st.metric, st.stacked);
                    fails++;
                }
            }
            CloseupRidgegrowGrid_free(&g);
        }
        /* 4b. the same square growing outward but keeping out of a "bay": every cell left of u = 40 (the exclusion's box,
         *     seeded at (30, 56)) stays empty; the other three sides still grow */
        if (!fails) {
            const double xbox[4] = { 0.0, 0.0, 40.0, 200.0 }, xseed[2] = { 30.0, 56.0 };
            size_t nx = 0, inx = 0, tinx = 0;
            ng = 0; onp = 0;
            if (CloseupRidgegrow_raster(verts, uv, v, faces, nf, data, o.cell, 20.0, &g) != 0) fails++;
            else {
                bay = CloseupRidgegrow_target_exterior_except(&g, 0, ebox, eseed, xbox, xseed, &nx);
                for (k = 0; k < g.W * g.H; k++) tinx += g.target[k] && g.u0 + ((double)(k % g.W) + 0.5) * g.cell < 40.0;
                if (bay == 0 || nx == 0 || tinx != 0 || CloseupRidgegrow_run(&g, crt_band, &band, &o, &st) != 0) {
                    fprintf(stderr, "[closeup_ridgegrow] selftest: exterior except: target %zu, excluded %zu, %zu target cells left of "
                                    "u = 40\n", bay, nx, tinx);
                    fails++;
                } else {
                    for (k = 0; k < g.W * g.H; k++) {
                        if (g.state[k] != 2) continue;
                        ng++;
                        onp += fabs(g.pos[3 * k] - 60.0) <= 1.0;
                        inx += g.u0 + ((double)(k % g.W) + 0.5) * g.cell < 40.0;
                    }
                    if (inx != 0 || ng < (size_t)(0.85 * (double)bay) || onp != ng) {
                        fprintf(stderr, "[closeup_ridgegrow] selftest: exterior except: %zu grown of %zu (%zu excluded), %zu in the "
                                        "excluded bay, %zu on the plane\n", ng, bay, nx, inx, onp);
                        fails++;
                    }
                }
                CloseupRidgegrowGrid_free(&g);
            }
        }
        /* 4c. the same square growing outward at most 8 px from its coverage: no target or grown cell further out (the
         *     coverage reaches u, v 40..72 to a cell; 8 px + 2 cells of slack), and the ring within the bound still grows */
        if (!fails) {
            uint8_t *cov0 = NULL;
            size_t nfar = 0, gfar = 0;
            ng = 0;
            if (CloseupRidgegrow_raster(verts, uv, v, faces, nf, data, o.cell, 20.0, &g) != 0) fails++;
            else {
                cov0 = (uint8_t *)malloc(g.W * g.H);
                if (!cov0) fails++;
                else {
                    memcpy(cov0, g.target, g.W * g.H);
                    (void)CloseupRidgegrow_target_exterior(&g, 0, ebox, eseed);
                    bay = CloseupRidgegrow_target_within(&g, cov0, 8.0);
                    for (k = 0; k < g.W * g.H; k++) {
                        const double cu = g.u0 + ((double)(k % g.W) + 0.5) * g.cell, cv = g.v0 + ((double)(k / g.W) + 0.5) * g.cell;
                        const double du = cu < 40.0 ? 40.0 - cu : cu > 72.0 ? cu - 72.0 : 0.0, dv = cv < 40.0 ? 40.0 - cv : cv > 72.0 ? cv - 72.0 : 0.0;
                        nfar += g.target[k] && sqrt(du * du + dv * dv) > 8.0 + 2.0 * g.cell;
                    }
                    if (bay == 0 || bay == (size_t)-1 || nfar != 0 || CloseupRidgegrow_run(&g, crt_band, &band, &o, &st) != 0) {
                        fprintf(stderr, "[closeup_ridgegrow] selftest: exterior within: target %zu, %zu target cells beyond the bound\n", bay, nfar);
                        fails++;
                    } else {
                        for (k = 0; k < g.W * g.H; k++) {
                            const double cu = g.u0 + ((double)(k % g.W) + 0.5) * g.cell, cv = g.v0 + ((double)(k / g.W) + 0.5) * g.cell;
                            const double du = cu < 40.0 ? 40.0 - cu : cu > 72.0 ? cu - 72.0 : 0.0, dv = cv < 40.0 ? 40.0 - cv : cv > 72.0 ? cv - 72.0 : 0.0;
                            if (g.state[k] != 2) continue;
                            ng++;
                            gfar += sqrt(du * du + dv * dv) > 8.0 + 2.0 * g.cell;
                        }
                        if (gfar != 0 || ng < (size_t)(0.85 * (double)bay)) {
                            fprintf(stderr, "[closeup_ridgegrow] selftest: exterior within: %zu grown of %zu, %zu beyond the bound\n", ng, bay, gfar);
                            fails++;
                        }
                    }
                    free(cov0);
                }
                CloseupRidgegrowGrid_free(&g);
            }
        }
    }
#if CLOSEUP_RIDGEGROW_SEAMS
    /* 5. two fronts meeting, the rule itself: known strips at canvas u [20, 50] and [52, 80] with ONE empty column between
     *    them.  Pass 0: both on the plane z = 60, the right strip placed 4 vox further along the sheet than its canvas says
     *    (beyond STEP_TOL: the ordinary test refuses the gap); every gap cell must close as a seam, on the plane.  Pass 1:
     *    the right strip on a second plane 4 vox away (z = 64, band on both): no gap cell may be accepted at all */
    for (pass = 0; pass < 2 && !fails; pass++) {
        size_t a = 0, b = 0, half = 0, gaps = 0, seamed = 0, accepted = 0, onp = 0;
        long zz = 0, xx = 0;
        const double zb = pass == 0 ? 60.0 : 64.0, sh = pass == 0 ? 4.0 : 0.0;
        memset(band.v, 0, (size_t)CRT_N * CRT_N * CRT_N);
        for (zz = 59; zz <= 65; zz++) {
            if (zz > 61 && (pass == 0 || zz < 63)) continue;
            for (y = 4; y < CRT_N - 4; y++)
                for (xx = 4; xx < CRT_N - 4; xx++) band.v[((size_t)zz * CRT_N + (size_t)y) * CRT_N + (size_t)xx] = 255;
        }
        v = 0; nf = 0;
        for (half = 0; half < 2; half++) {
            const size_t v0 = v, nu = half ? 15 : 16;
            for (a = 0; a < nu; a++)
                for (b = 0; b <= 30; b++) {
                    const double cu = (half ? 52.0 : 20.0) + 2.0 * (double)a, cv = 30.0 + 2.0 * (double)b;
                    verts[3 * v] = (float)(half ? zb : 60.0); verts[3 * v + 1] = (float)cv; verts[3 * v + 2] = (float)(cu + (half ? sh : 0.0));
                    uv[2 * v] = cu; uv[2 * v + 1] = cv; data[v] = 1; v++;
                }
            for (a = 0; a + 1 < nu; a++)
                for (b = 0; b < 30; b++) {
                    const int32_t p00 = (int32_t)(v0 + a * 31 + b), p10 = (int32_t)(v0 + (a + 1) * 31 + b), p01 = p00 + 1, p11 = p10 + 1;
                    faces[3 * nf] = p00; faces[3 * nf + 1] = p10; faces[3 * nf + 2] = p11; nf++;
                    faces[3 * nf] = p00; faces[3 * nf + 1] = p11; faces[3 * nf + 2] = p01; nf++;
                }
        }
        if (CloseupRidgegrow_raster(verts, uv, v, faces, nf, data, o.cell, 0.0, &g) != 0) { fails++; break; }
        for (k = 0; k < g.W * g.H; k++) {   /* the gap: empty cells with known cells left and right, away from the strip ends */
            const double cv = g.v0 + ((double)(k / g.W) + 0.5) * g.cell;
            CrResult rr;
            if (g.state[k] || k < 1 || k + 1 >= g.W * g.H || !g.state[k - 1] || !g.state[k + 1] || cv < 40.0 || cv > 80.0) continue;
            gaps++;
            cr_eval(&g, crt_band, &band, &o, k, &rr);
            seamed += rr.code == 7;
            accepted += rr.code == 0 || rr.code == 7;
            onp += (rr.code == 0 || rr.code == 7) && fabs(rr.q[0] - 60.0) <= 1.0;
        }
        if (pass == 0 && (gaps < 10 || seamed != gaps || onp != gaps)) {
            fprintf(stderr, "[closeup_ridgegrow] selftest: seam: %zu gap cells between fronts 4 vox apart along the sheet, %zu closed as "
                            "seams, %zu on the plane\n", gaps, seamed, onp);
            fails++;
        }
        if (pass == 1 && (gaps < 10 || accepted != 0)) {
            fprintf(stderr, "[closeup_ridgegrow] selftest: two layers: %zu gap cells between fronts on planes 4 vox apart, %zu accepted\n",
                    gaps, accepted);
            fails++;
        }
        CloseupRidgegrowGrid_free(&g);
    }
#endif
    /* 6. the crack bridge (CloseupRidgegrow_bridge): known strips at canvas u [20, 50] and [56, 80] with a 3-cell gap.  Pass 0:
     *    both on the plane z = 60, the right one 3 vox further along the sheet than its canvas says: the bridge of record
     *    spans the gap and every bridged cell finds the band, on the plane (at least 90% of the gap kept).  Pass 1: the right
     *    strip on a second plane 4 vox away (band on both): no kept cell may sit off a plane or step to a neighbour across
     *    the layers (more than 2 vox in z) */
    for (pass = 0; pass < 2 && !fails; pass++) {
        size_t a = 0, b = 0, half = 0, gap = 0, kept = 0, offp = 0, cross = 0;
        long zz = 0, xx = 0;
        const double zb = pass == 0 ? 60.0 : 64.0, sh = pass == 0 ? 3.0 : 0.0;
        CloseupRidgegrowBridgeStats bst;
        memset(band.v, 0, (size_t)CRT_N * CRT_N * CRT_N);
        for (zz = 59; zz <= 65; zz++) {
            if (zz > 61 && (pass == 0 || zz < 63)) continue;
            for (y = 4; y < CRT_N - 4; y++)
                for (xx = 4; xx < CRT_N - 4; xx++) band.v[((size_t)zz * CRT_N + (size_t)y) * CRT_N + (size_t)xx] = 255;
        }
        v = 0; nf = 0;
        for (half = 0; half < 2; half++) {
            const size_t v0 = v, nu = half ? 13 : 16;
            for (a = 0; a < nu; a++)
                for (b = 0; b <= 30; b++) {
                    const double cu = (half ? 56.0 : 20.0) + 2.0 * (double)a, cv = 30.0 + 2.0 * (double)b;
                    verts[3 * v] = (float)(half ? zb : 60.0); verts[3 * v + 1] = (float)cv; verts[3 * v + 2] = (float)(cu + (half ? sh : 0.0));
                    uv[2 * v] = cu; uv[2 * v + 1] = cv; data[v] = 1; v++;
                }
            for (a = 0; a + 1 < nu; a++)
                for (b = 0; b < 30; b++) {
                    const int32_t p00 = (int32_t)(v0 + a * 31 + b), p10 = (int32_t)(v0 + (a + 1) * 31 + b), p01 = p00 + 1, p11 = p10 + 1;
                    faces[3 * nf] = p00; faces[3 * nf + 1] = p10; faces[3 * nf + 2] = p11; nf++;
                    faces[3 * nf] = p00; faces[3 * nf + 1] = p11; faces[3 * nf + 2] = p01; nf++;
                }
        }
        if (CloseupRidgegrow_raster(verts, uv, v, faces, nf, data, o.cell, 0.0, &g) != 0) { fails++; break; }
        {
            const double box[4] = { 50.0, 30.0, 56.0, 90.0 }, seed[2] = { 53.0, 60.0 };
            bay = CloseupRidgegrow_target_bay(&g, box, seed, 0);
        }
        for (k = 0; k < g.W * g.H; k++) {   /* the gap's interior: its two ends lie open to the canvas outside, where the closing stops */
            const double cv = g.v0 + ((double)(k / g.W) + 0.5) * g.cell;
            gap += g.target[k] && !g.state[k] && cv > 40.0 && cv < 80.0;
        }
        if (bay == 0 || CloseupRidgegrow_bridge(&g, crt_band, &band, 10.0, &bst) != 0) { fails++; CloseupRidgegrowGrid_free(&g); break; }
        for (k = 0; k < g.W * g.H; k++) {
            const size_t nbs[4] = { k - 1, k + 1, k - g.W, k + g.W };
            int c = 0;
            if (g.state[k] != 3) continue;
            kept += g.v0 + ((double)(k / g.W) + 0.5) * g.cell > 40.0 && g.v0 + ((double)(k / g.W) + 0.5) * g.cell < 80.0;
            offp += !(fabs(g.pos[3 * k] - 60.0) <= 1.0 || fabs(g.pos[3 * k] - 64.0) <= 1.0);
            for (c = 0; c < 4; c++) if (g.state[nbs[c]] && fabs(g.pos[3 * nbs[c]] - g.pos[3 * k]) > 2.0) { cross++; break; }
        }
        if (pass == 0 && (gap < 20 || kept < (size_t)(0.9 * (double)gap) || offp != 0 || cross != 0)) {
            fprintf(stderr, "[closeup_ridgegrow] selftest: bridge: %zu gap cells, %zu kept (%zu off the plane, %zu stepping off it); the bridge of "
                            "record bridged %zu, reverted %zu no band, %zu layer, %zu stacked\n", gap, kept, offp, cross, bst.bridged_raw,
                    bst.no_band, bst.layer, bst.stacked);
            fails++;
        }
        if (pass == 1 && (offp != 0 || cross != 0)) {
            fprintf(stderr, "[closeup_ridgegrow] selftest: bridge across layers: %zu kept, %zu off both planes, %zu stepping across\n", kept, offp, cross);
            fails++;
        }
        CloseupRidgegrowGrid_free(&g);
    }
    /* 7. every hole of a box (CloseupRidgegrow_target_holes): a known square (uv [40, 72]^2) with two separate holes punched
     *    in it (faces dropped over uv [46, 52)^2 and [60, 66)^2); the holes target takes both, a seeded bay only one */
    if (!fails) {
        size_t a = 0, b = 0, nh = 0, nb1 = 0, inh1 = 0, inh2 = 0;
        v = 0; nf = 0;
        for (a = 0; a <= 16; a++)
            for (b = 0; b <= 16; b++) {
                verts[3 * v] = 60.0f; verts[3 * v + 1] = (float)(40 + 2 * a); verts[3 * v + 2] = (float)(40 + 2 * b);
                uv[2 * v] = (double)(40 + 2 * a); uv[2 * v + 1] = (double)(40 + 2 * b); data[v] = 1; v++;
            }
        for (a = 0; a < 16; a++)
            for (b = 0; b < 16; b++) {
                const int32_t p00 = (int32_t)(a * 17 + b), p10 = (int32_t)((a + 1) * 17 + b), p01 = p00 + 1, p11 = p10 + 1;
                const double cu = 40.0 + 2.0 * (double)a + 1.0, cv = 40.0 + 2.0 * (double)b + 1.0;
                if ((cu > 46 && cu < 52 && cv > 46 && cv < 52) || (cu > 60 && cu < 66 && cv > 60 && cv < 66)) continue;
                faces[3 * nf] = p00; faces[3 * nf + 1] = p10; faces[3 * nf + 2] = p11; nf++;
                faces[3 * nf] = p00; faces[3 * nf + 1] = p11; faces[3 * nf + 2] = p01; nf++;
            }
        /* only the faces' vertices mark coverage: drop the holes' inner vertices too (a vertex covers its cell) */
        {
            size_t w2 = 0, vv = 0;
            int32_t *remap = (int32_t *)malloc(v * sizeof *remap);
            if (!remap) { fails++; goto t7_out; }
            for (vv = 0; vv < v; vv++) {
                const double cu = uv[2 * vv], cv = uv[2 * vv + 1];
                if ((cu > 46 && cu < 52 && cv > 46 && cv < 52) || (cu > 60 && cu < 66 && cv > 60 && cv < 66)) { remap[vv] = -1; continue; }
                remap[vv] = (int32_t)w2;
                memmove(&verts[3 * w2], &verts[3 * vv], 3 * sizeof *verts); memmove(&uv[2 * w2], &uv[2 * vv], 2 * sizeof *uv); data[w2] = data[vv];
                w2++;
            }
            for (a = 0; a < 3 * nf; a++) faces[a] = remap[faces[a]];
            v = w2;
            free(remap);
        }
        if (CloseupRidgegrow_raster(verts, uv, v, faces, nf, data, o.cell, 0.0, &g) != 0) { fails++; goto t7_out; }
        {
            const double box[4] = { 40.0, 40.0, 72.0, 72.0 }, seed[2] = { 49.0, 49.0 };
            nh = CloseupRidgegrow_target_holes(&g, box, 0);
            for (k = 0; k < g.W * g.H; k++) if (g.target[k]) {
                const double cu = g.u0 + ((double)(k % g.W) + 0.5) * g.cell, cv = g.v0 + ((double)(k / g.W) + 0.5) * g.cell;
                inh1 += cu > 46 && cu < 52 && cv > 46 && cv < 52;
                inh2 += cu > 60 && cu < 66 && cv > 60 && cv < 66;
            }
            CloseupRidgegrowGrid_free(&g);
            if (CloseupRidgegrow_raster(verts, uv, v, faces, nf, data, o.cell, 0.0, &g) != 0) { fails++; goto t7_out; }
            nb1 = CloseupRidgegrow_target_bay(&g, box, seed, 0);
        }
        if (nh == 0 || inh1 == 0 || inh2 == 0 || nb1 == 0 || nb1 >= nh) {
            fprintf(stderr, "[closeup_ridgegrow] selftest: holes: %zu targeted (%zu in hole 1, %zu in hole 2); the seeded bay %zu\n", nh, inh1, inh2, nb1);
            fails++;
        }
        CloseupRidgegrowGrid_free(&g);
    }
t7_out:
    /* 8. the surface stays in its layer: a stack of planes z = 52, 56, .., 76 (band +-1) and a known strip TILTED 31 deg
     *    across them (z = 60 + 0.6 (u - 40)): growing on, the fit's surface would slice the stack, each row landing on
     *    the next plane; the layer-normal check refuses it (at most 10% of the bay grows) */
    if (!fails) {
        size_t a = 0, b = 0, ng = 0;
        long zz = 0, xx = 0;
        memset(band.v, 0, (size_t)CRT_N * CRT_N * CRT_N);
        for (zz = 52; zz <= 76; zz += 4)
            for (y = 4; y < CRT_N - 4; y++)
                for (xx = 4; xx < CRT_N - 4; xx++) {
                    band.v[((size_t)(zz - 1) * CRT_N + (size_t)y) * CRT_N + (size_t)xx] = 255;
                    band.v[((size_t)zz * CRT_N + (size_t)y) * CRT_N + (size_t)xx] = 255;
                }
        v = 0; nf = 0;
        for (a = 0; a <= 10; a++)
            for (b = 0; b <= 30; b++) {
                const double cu = 40.0 + 2.0 * (double)a, cv = 30.0 + 2.0 * (double)b;
                verts[3 * v] = (float)(60.0 + 0.6 * (cu - 40.0) / 1.166); verts[3 * v + 1] = (float)cv; verts[3 * v + 2] = (float)(40.0 + (cu - 40.0) / 1.166);
                uv[2 * v] = cu; uv[2 * v + 1] = cv; data[v] = 1; v++;
            }
        for (a = 0; a < 10; a++)
            for (b = 0; b < 30; b++) {
                const int32_t p00 = (int32_t)(a * 31 + b), p10 = (int32_t)((a + 1) * 31 + b), p01 = p00 + 1, p11 = p10 + 1;
                faces[3 * nf] = p00; faces[3 * nf + 1] = p10; faces[3 * nf + 2] = p11; nf++;
                faces[3 * nf] = p00; faces[3 * nf + 1] = p11; faces[3 * nf + 2] = p01; nf++;
            }
        if (CloseupRidgegrow_raster(verts, uv, v, faces, nf, data, o.cell, 0.0, &g) != 0) { fails++; goto t8_out; }
        {
            const double box[4] = { 60.0, 30.0, 90.0, 90.0 }, seed[2] = { 70.0, 60.0 };
            bay = CloseupRidgegrow_target_bay(&g, box, seed, 0);
        }
        if (bay == 0 || CloseupRidgegrow_run(&g, crt_band, &band, &o, &st) != 0) { fails++; CloseupRidgegrowGrid_free(&g); goto t8_out; }
        for (k = 0; k < g.W * g.H; k++) ng += g.state[k] == 2;
        if (ng > (size_t)(0.1 * (double)bay) || st.tilt == 0) {
            fprintf(stderr, "[closeup_ridgegrow] selftest: tilted across layers: %zu of %zu grown, %zu refused for tilt\n", ng, bay, st.tilt);
            fails++;
        }
        CloseupRidgegrowGrid_free(&g);
    }
t8_out:
    free(band.v); free(verts); free(uv); free(data); free(faces);
    if (fails) { fprintf(stderr, "[closeup_ridgegrow] selftest: FAILED\n"); return 1; }
    fprintf(stderr, "[closeup_ridgegrow] selftest: ok (a U-bend's bay grown around the bend on its sheet, never onto the "
                    "concentric one 4.5 vox out; growth stops where the band ends; around a cylinder it stops at the known strip "
                    "instead of laying it twice; outward, a ring grows all round a known square, on its plane; two fronts 3 vox apart along the sheet close their seam, two on different layers do not; the crack bridge spans a gap on one layer and never steps across two; every hole of a box is a target)\n");
    return cro_selftest() + cr_finish_selftest();
}
