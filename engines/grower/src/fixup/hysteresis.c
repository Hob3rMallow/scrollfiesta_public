/* hysteresis.c -- see hysteresis.h. */
#include "hysteresis.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../common/pipeline_constants.h"

enum { HY_CONTESTED = -1, HY_LATERAL = -2, HY_NOT_RIDGE = -3 };

typedef struct HyGrid {
    int D, H, W;
    size_t HW, N;
} HyGrid;

static HyGrid hy_grid(int D, int H, int W)
{
    HyGrid g = { D, H, W, (size_t)H * (size_t)W, (size_t)D * (size_t)H * (size_t)W };
    return g;
}

/* the six face neighbours of index i, or -1 outside the grid; fixed order */
static void hy_neighbours(const HyGrid *g, int32_t i, int32_t nb[6])
{
    const int x = (int)((size_t)i % (size_t)g->W);
    const int y = (int)(((size_t)i / (size_t)g->W) % (size_t)g->H);
    const int z = (int)((size_t)i / g->HW);
    nb[0] = x > 0 ? i - 1 : -1;
    nb[1] = x + 1 < g->W ? i + 1 : -1;
    nb[2] = y > 0 ? i - g->W : -1;
    nb[3] = y + 1 < g->H ? i + g->W : -1;
    nb[4] = z > 0 ? i - (int32_t)g->HW : -1;
    nb[5] = z + 1 < g->D ? i + (int32_t)g->HW : -1;
}

void Hysteresis_default_params(HysteresisParams *hp)
{
    assert(hp);
    hp->t_low = PH_T_LOW;
    hp->leash = PH_LEASH_VOX;
    hp->sigma = PH_RIDGE_SIGMA;
    hp->concave_eps = PH_RIDGE_EPS;
    hp->concave_kappa = PH_RIDGE_KAPPA;
    hp->lateral_max = PH_LATERAL_MAX_VOX;
    hp->lateral_face = PH_LATERAL_FACE_VOX;
    hp->min_source = PH_MIN_SOURCE_VOXELS;
}

static int hy_smooth_radius(float sigma)
{
    return sigma > 0.0f ? (int)ceilf(3.0f * sigma) : 0;
}

/* A voxel's state after growth step d depends on the state after step d-1
 * within two voxels (candidacy + same-step conflicts), and on static data:
 * the ridge stencil and centre search (smoothing + centre + 1 for
 * interpolation, at least the 2-voxel Hessian stencil) and the lateral test on
 * the labels (centre + the nearest-strong ball + the face samples with their
 * tolerance and rounding).  One extra voxel of safety. */
int Hysteresis_margin(const HysteresisParams *hp)
{
    assert(hp);
    const int centre = (int)ceil(PH_RIDGE_CENTRE_MAX);
    int r = hy_smooth_radius(hp->sigma) + (centre + 1 > 2 ? centre + 1 : 2);
    if (hp->lateral_max > 0) {
        const int lateral = centre + hp->lateral_max + 1 + hp->lateral_face + 2;
        if (lateral > r) r = lateral;
    }
    return 2 * hp->leash + r + 1;
}

int Hysteresis_label6(Arena_T arena, const uint8_t *mask, int D, int H, int W,
                      int32_t *label, size_t *n_out)
{
    if (!arena || !mask || !label || !n_out || D <= 0 || H <= 0 || W <= 0) return -1;
    const HyGrid g = hy_grid(D, H, W);
    if (g.N > (size_t)INT32_MAX) return -1;
    Arena_Mark mark = Arena_save(arena);
    int32_t *queue = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *queue);
    memset(label, 0, g.N * sizeof *label);
    int32_t k = 0;
    for (size_t s = 0; s < g.N; s++) {
        if (!mask[s] || label[s]) continue;
        if (k == INT32_MAX) { Arena_restore(arena, mark); return -1; }
        label[s] = ++k;
        size_t head = 0, tail = 0;
        queue[tail++] = (int32_t)s;
        while (head < tail) {
            int32_t nb[6] = { 0 };
            hy_neighbours(&g, queue[head++], nb);
            for (int j = 0; j < 6; j++) {
                const int32_t u = nb[j];
                if (u >= 0 && mask[u] && !label[u]) { label[u] = k; queue[tail++] = u; }
            }
        }
    }
    Arena_restore(arena, mark);
    *n_out = (size_t)k;
    return 0;
}

/* ---- ridge measure ---------------------------------------------------------- */

/* Separable Gaussian, zero outside the grid.  Result in a; b is scratch. */
static void hy_smooth(const float *src, float *a, float *b, const HyGrid *g, float sigma)
{
    const int r = hy_smooth_radius(sigma);
    if (r == 0) { memcpy(a, src, g->N * sizeof *a); return; }
    float k[33] = { 0 };
    assert(r <= 16);
    double norm = 0.0;
    for (int j = -r; j <= r; j++) norm += exp(-(double)(j * j) / (2.0 * (double)sigma * (double)sigma));
    for (int j = -r; j <= r; j++)
        k[j + r] = (float)(exp(-(double)(j * j) / (2.0 * (double)sigma * (double)sigma)) / norm);
    const size_t step[3] = { 1, (size_t)g->W, g->HW };
    const int extent[3] = { g->W, g->H, g->D };
    const float *in = src;
    float *out = a;
    for (int axis = 0; axis < 3; axis++) {
        const size_t st = step[axis];
        const int n = extent[axis];
        for (size_t i = 0; i < g->N; i++) {
            const int c = (int)((i / st) % (size_t)n);
            double acc = 0.0;
            for (int j = -r; j <= r; j++) {
                const int q = c + j;
                if (q < 0 || q >= n) continue;
                acc += (double)k[j + r] * (double)in[j >= 0 ? i + (size_t)j * st : i - (size_t)(-j) * st];
            }
            out[i] = (float)acc;
        }
        /* x: src -> a, y: a -> b, z: b -> a */
        in = out;
        out = axis == 0 ? b : a;
    }
}

static void hy_cross(const double a[3], const double b[3], double c[3])
{
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

/* Unit eigenvector of the symmetric (a00 a11 a22 a01 a02 a12) for eigenvalue
 * lambda: the longest cross product of two rows of (A - lambda I).  Returns 0
 * when the eigenspace is not one-dimensional (all products vanish). */
static int hy_eigvec(const double a[6], double lambda, double v[3])
{
    const double r0[3] = { a[0] - lambda, a[3], a[4] }, r1[3] = { a[3], a[1] - lambda, a[5] },
                 r2[3] = { a[4], a[5], a[2] - lambda };
    double c[3][3];
    hy_cross(r0, r1, c[0]);
    hy_cross(r0, r2, c[1]);
    hy_cross(r1, r2, c[2]);
    int best = 0;
    double bn = 0.0;
    for (int i = 0; i < 3; i++) {
        const double n2 = c[i][0] * c[i][0] + c[i][1] * c[i][1] + c[i][2] * c[i][2];
        if (n2 > bn) { bn = n2; best = i; }
    }
    const double scale = fabs(a[0]) + fabs(a[1]) + fabs(a[2]) + fabs(a[3]) + fabs(a[4]) + fabs(a[5]);
    if (!(bn > 1e-20 * scale * scale * scale * scale) || bn < 1e-60) return 0;
    const double s = 1.0 / sqrt(bn);
    v[0] = c[best][0] * s; v[1] = c[best][1] * s; v[2] = c[best][2] * s;
    return 1;
}

/* A unit vector orthogonal to unit v1, as close to v as possible (v may be 0). */
static void hy_orthogonal(const double v1[3], double v[3])
{
    double d = v[0] * v1[0] + v[1] * v1[1] + v[2] * v1[2];
    double u[3] = { v[0] - d * v1[0], v[1] - d * v1[1], v[2] - d * v1[2] };
    double n = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (n < 1e-6) {
        int ax = 0;   /* the axis least aligned with v1 */
        for (int i = 1; i < 3; i++) if (fabs(v1[i]) < fabs(v1[ax])) ax = i;
        double e[3] = { 0.0, 0.0, 0.0 };
        e[ax] = 1.0;
        d = v1[ax];
        u[0] = e[0] - d * v1[0]; u[1] = e[1] - d * v1[1]; u[2] = e[2] - d * v1[2];
        n = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    }
    v[0] = u[0] / n; v[1] = u[1] / n; v[2] = u[2] / n;
}

/* Symmetric 3x3 (m = zz yy xx zy zx yx): eigenvalues ascending in w, unit
 * eigenvectors of the smallest (v1) and the middle one (v2, orthogonal to v1),
 * components (z, y, x).  Closed form (trigonometric). */
static void hy_sym3_eig(const double m[6], double w[3], double v1[3], double v2[3])
{
    const double a00 = m[0], a11 = m[1], a22 = m[2], a01 = m[3], a02 = m[4], a12 = m[5];
    const double p1 = a01 * a01 + a02 * a02 + a12 * a12;
    const double scale = fabs(a00) + fabs(a11) + fabs(a22) + sqrt(p1);
    v1[0] = 1.0; v1[1] = 0.0; v1[2] = 0.0;
    v2[0] = 0.0; v2[1] = 1.0; v2[2] = 0.0;
    if (scale < 1e-30) { w[0] = w[1] = w[2] = 0.0; return; }
    if (p1 <= 1e-24 * scale * scale) {
        double d[3] = { a00, a11, a22 };
        int idx[3] = { 0, 1, 2 };
        for (int i = 0; i < 3; i++)
            for (int j = i + 1; j < 3; j++)
                if (d[idx[j]] < d[idx[i]]) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
        w[0] = d[idx[0]]; w[1] = d[idx[1]]; w[2] = d[idx[2]];
        v1[0] = v1[1] = v1[2] = 0.0; v1[idx[0]] = 1.0;
        v2[0] = v2[1] = v2[2] = 0.0; v2[idx[1]] = 1.0;
        return;
    }
    const double q = (a00 + a11 + a22) / 3.0;
    const double p2 = (a00 - q) * (a00 - q) + (a11 - q) * (a11 - q) + (a22 - q) * (a22 - q) + 2.0 * p1;
    const double p = sqrt(p2 / 6.0);
    const double b00 = (a00 - q) / p, b11 = (a11 - q) / p, b22 = (a22 - q) / p;
    const double b01 = a01 / p, b02 = a02 / p, b12 = a12 / p;
    double r = 0.5 * (b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02));
    if (r < -1.0) r = -1.0;
    if (r > 1.0) r = 1.0;
    const double phi = acos(r) / 3.0;
    const double hi = q + 2.0 * p * cos(phi);
    const double lo = q + 2.0 * p * cos(phi + 2.0943951023931953);
    w[0] = lo; w[1] = 3.0 * q - hi - lo; w[2] = hi;
    if (!hy_eigvec(m, lo, v1)) {
        /* smallest eigenvalue doubled: v1 is any vector orthogonal to the top one */
        double top[3] = { 1.0, 0.0, 0.0 }, z[3] = { 1.0, 0.0, 0.0 };
        if (hy_eigvec(m, hi, top)) hy_orthogonal(top, z);
        v1[0] = z[0]; v1[1] = z[1]; v1[2] = z[2];
    }
    double mid[3] = { 0.0, 0.0, 0.0 };
    if (!hy_eigvec(m, w[1], mid)) { mid[0] = mid[1] = mid[2] = 0.0; }
    hy_orthogonal(v1, mid);
    v2[0] = mid[0]; v2[1] = mid[1]; v2[2] = mid[2];
}

/* The smoothed field is zero outside the grid, exactly as the smoothing pads
 * it: a window reading zeros beyond absent data and a volume reading past its
 * own edge see the same numbers, so neither needs an edge rule. */
static double hy_at(const float *s, const HyGrid *g, int z, int y, int x)
{
    if (z < 0 || y < 0 || x < 0 || z >= g->D || y >= g->H || x >= g->W) return 0.0;
    return (double)s[(size_t)z * g->HW + (size_t)y * (size_t)g->W + (size_t)x];
}

static double hy_trilinear(const float *s, const HyGrid *g, double z, double y, double x)
{
    const int z0 = (int)floor(z), y0 = (int)floor(y), x0 = (int)floor(x);
    const double fz = z - z0, fy = y - y0, fx = x - x0;
    double v = 0.0;
    for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) for (int c = 0; c < 2; c++)
        v += (a ? fz : 1.0 - fz) * (b ? fy : 1.0 - fy) * (c ? fx : 1.0 - fx) * hy_at(s, g, z0 + a, y0 + b, x0 + c);
    return v;
}

/* Hessian of the field at (z,y,x): central differences of central differences
 * (numpy.gradient twice), the stencil the ridge rule was chosen on. */
static void hy_hessian(const float *s, const HyGrid *g, int z, int y, int x, double m[6])
{
    const double c = hy_at(s, g, z, y, x);
    m[0] = (hy_at(s, g, z + 2, y, x) - 2.0 * c + hy_at(s, g, z - 2, y, x)) * 0.25;
    m[1] = (hy_at(s, g, z, y + 2, x) - 2.0 * c + hy_at(s, g, z, y - 2, x)) * 0.25;
    m[2] = (hy_at(s, g, z, y, x + 2) - 2.0 * c + hy_at(s, g, z, y, x - 2)) * 0.25;
    m[3] = (hy_at(s, g, z + 1, y + 1, x) - hy_at(s, g, z - 1, y + 1, x) - hy_at(s, g, z + 1, y - 1, x) + hy_at(s, g, z - 1, y - 1, x)) * 0.25;
    m[4] = (hy_at(s, g, z + 1, y, x + 1) - hy_at(s, g, z - 1, y, x + 1) - hy_at(s, g, z + 1, y, x - 1) + hy_at(s, g, z - 1, y, x - 1)) * 0.25;
    m[5] = (hy_at(s, g, z, y + 1, x + 1) - hy_at(s, g, z, y - 1, x + 1) - hy_at(s, g, z, y + 1, x - 1) + hy_at(s, g, z, y - 1, x - 1)) * 0.25;
}

/* Ridge test at (z,y,x) on the sigma-smoothed field: the smallest Hessian
 * eigenvalue is a real concavity that dominates any convexity.  On success c
 * is the layer centre the voxel belongs to: the field's maximum uphill along
 * its gradient, searched up to PH_RIDGE_CENTRE_MAX in half-voxel steps (along
 * the ridge normal a cross-section's corner is its own maximum). */
static int hy_ridge(const float *s, const HyGrid *g, int z, int y, int x, const HysteresisParams *hp,
                    double c[3])
{
    double m[6], w[3], v1[3], v2[3];
    hy_hessian(s, g, z, y, x, m);
    hy_sym3_eig(m, w, v1, v2);
    const double convex = w[2] > 0.0 ? w[2] : 0.0;
    if (!(w[0] <= -(double)hp->concave_eps && w[0] <= -(double)hp->concave_kappa * convex)) return 0;
    c[0] = (double)z; c[1] = (double)y; c[2] = (double)x;
    const double gz = (hy_at(s, g, z + 1, y, x) - hy_at(s, g, z - 1, y, x)) * 0.5;
    const double gy = (hy_at(s, g, z, y + 1, x) - hy_at(s, g, z, y - 1, x)) * 0.5;
    const double gx = (hy_at(s, g, z, y, x + 1) - hy_at(s, g, z, y, x - 1)) * 0.5;
    const double gn = sqrt(gz * gz + gy * gy + gx * gx);
    if (gn < 1e-9) return 1;
    const double e[3] = { gz / gn, gy / gn, gx / gn };
    double best_t = 0.0, best = hy_at(s, g, z, y, x);
    const int steps = (int)(2.0 * PH_RIDGE_CENTRE_MAX + 0.5);
    for (int k = 1; k <= steps; k++) {
        const double t = 0.5 * (double)k;
        const double v = hy_trilinear(s, g, (double)z + t * e[0], (double)y + t * e[1], (double)x + t * e[2]);
        if (v > best + 1e-12) { best = v; best_t = t; }
    }
    c[0] += best_t * e[0]; c[1] += best_t * e[1]; c[2] += best_t * e[2];
    return 1;
}

static int hy_is(const int32_t *label, const HyGrid *g, double z, double y, double x, int32_t L)
{
    const long qz = lround(z), qy = lround(y), qx = lround(x);
    if (qz < 0 || qy < 0 || qx < 0 || qz >= g->D || qy >= g->H || qx >= g->W) return 0;
    return label[(size_t)qz * g->HW + (size_t)qy * (size_t)g->W + (size_t)qx] == L;
}

/* A faint layer lying against its own source sheet, judged on the confident
 * mask alone -- a faint voxel's Hessian cannot judge it: at a faint layer's
 * rim the in-plane falloff captures the normal, and a coarser scale blurs the
 * source sheet into the layer (selftest hairpin).  s* is the nearest strong
 * voxel of the growing component within lateral_max of point c.  c lies over
 * a FACE of the source when the source surrounds s* in at least 3 of the 4
 * in-plane directions (lateral_face voxels out, perpendicular to c - s*, each
 * with one voxel of tolerance along it); beyond a RIM it reaches at most 2
 * (the rim line), which is a continuation, not a lateral layer. */
static int hy_lateral_at(const int32_t *label, const HyGrid *g, const double c[3], int32_t L,
                         const HysteresisParams *hp, int *on_strong)
{
    *on_strong = 0;
    const int R = hp->lateral_max;
    const int cz = (int)lround(c[0]), cy = (int)lround(c[1]), cx = (int)lround(c[2]);
    double best = (double)R * (double)R + 1e-9;
    int s[3] = { 0, 0, 0 }, found = 0;
    for (int z = cz - R - 1; z <= cz + R + 1; z++) {
        if (z < 0 || z >= g->D) continue;
        for (int y = cy - R - 1; y <= cy + R + 1; y++) {
            if (y < 0 || y >= g->H) continue;
            const size_t row = (size_t)z * g->HW + (size_t)y * (size_t)g->W;
            for (int x = cx - R - 1; x <= cx + R + 1; x++) {
                if (x < 0 || x >= g->W || label[row + (size_t)x] != L) continue;
                const double dz = (double)z - c[0], dy = (double)y - c[1], dx = (double)x - c[2];
                const double d2 = dz * dz + dy * dy + dx * dx;
                if (d2 < best) { best = d2; s[0] = z; s[1] = y; s[2] = x; found = 1; }
            }
        }
    }
    if (!found) return 0;
    const double dist = sqrt(best);
    if (dist < 0.5) { *on_strong = 1; return 0; }
    const double d[3] = { (c[0] - s[0]) / dist, (c[1] - s[1]) / dist, (c[2] - s[2]) / dist };
    double t1[3] = { 0.0, 0.0, 0.0 }, t2[3];
    hy_orthogonal(d, t1);
    hy_cross(d, t1, t2);
    const double a = (double)hp->lateral_face;
    int hits = 0;
    for (int e = 0; e < 4; e++) {
        const double *t = e < 2 ? t1 : t2;
        const double sg = (e % 2) ? -1.0 : 1.0;
        const double p[3] = { s[0] + sg * a * t[0], s[1] + sg * a * t[1], s[2] + sg * a * t[2] };
        for (int k = -1; k <= 1; k++)
            if (hy_is(label, g, p[0] + k * d[0], p[1] + k * d[1], p[2] + k * d[2], L)) { hits++; break; }
    }
    return hits >= 3;
}

/* Tested at the voxel and at its layer centre, so a faint layer's whole
 * cross-section is judged alike (its far flank or corner alone would leave a
 * sliver).  A centre that climbed onto strong material (an extension's first
 * voxels climb back to the rim they leave) judges nothing. */
static int hy_lateral(const int32_t *label, const HyGrid *g, int z, int y, int x, const double c[3],
                      int32_t L, const HysteresisParams *hp)
{
    if (hp->lateral_max <= 0) return 0;
    const double u[3] = { (double)z, (double)y, (double)x };
    int on = 0;
    if (hy_lateral_at(label, g, u, L, hp, &on)) return 1;
    const double moved = (c[0] - u[0]) * (c[0] - u[0]) + (c[1] - u[1]) * (c[1] - u[1]) + (c[2] - u[2]) * (c[2] - u[2]);
    return moved > 0.0625 && hy_lateral_at(label, g, c, L, hp, &on);
}

/* ---- growth ----------------------------------------------------------------- */

int Hysteresis_grow(Arena_T arena, const int32_t *label, const int64_t *label_size,
                    const float *prob, const uint8_t *valid,
                    int D, int H, int W, const HysteresisParams *hp,
                    uint8_t *out, HysteresisStats *st)
{
    if (!arena || !label || !prob || !hp || !out || !st || D <= 0 || H <= 0 || W <= 0) return -1;
    if (hp->leash < 0 || hp->leash > 250 || !(hp->sigma >= 0.0f) || hp->sigma > 5.0f || hp->min_source < 0 ||
        hp->lateral_max < 0 || hp->lateral_max > 16 || (hp->lateral_max > 0 && (hp->lateral_face < 1 || hp->lateral_face > 16)))
        return -1;
    memset(st, 0, sizeof *st);
    const HyGrid g = hy_grid(D, H, W);
    if (g.N > (size_t)INT32_MAX) return -1;
    int32_t max_label = 0;
    for (size_t i = 0; i < g.N; i++) {
        if (label[i] < 0) return -1;
        if (label[i] > max_label) max_label = label[i];
    }

    Arena_Mark mark = Arena_save(arena);
    /* which components may grow: whole-grid size from the caller, else counted here */
    uint8_t *grows = (uint8_t *)ARENA_CALLOC(arena, (size_t)max_label + 1, 1);
    {
        int64_t *count = NULL;
        if (!label_size) {
            count = (int64_t *)ARENA_CALLOC(arena, (size_t)max_label + 1, sizeof *count);
            for (size_t i = 0; i < g.N; i++) count[label[i]]++;
        }
        const int64_t *sz = label_size ? label_size : count;
        for (int32_t l = 1; l <= max_label; l++) grows[l] = sz[l] >= hp->min_source;
    }
    int32_t *owner = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *owner);
    int32_t *tent = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *tent);
    int32_t *front = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *front);
    int32_t *next = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *next);
    int32_t *cand = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *cand);
    uint8_t *cmark = (uint8_t *)ARENA_CALLOC(arena, g.N, 1);
    float *sm = (float *)ARENA_ALLOC(arena, g.N * sizeof *sm);
    float *scratch = (float *)ARENA_ALLOC(arena, g.N * sizeof *scratch);
    memcpy(owner, label, g.N * sizeof *owner);
    hy_smooth(prob, sm, scratch, &g, hp->sigma);
    if (valid) for (size_t i = 0; i < g.N; i++) if (!valid[i]) sm[i] = 0.0f;

    size_t nfront = 0;
    for (size_t i = 0; i < g.N; i++) {
        if (owner[i] <= 0) continue;
        st->strong++;
        if (!grows[owner[i]]) continue;
        int32_t nb[6] = { 0 };
        hy_neighbours(&g, (int32_t)i, nb);
        for (int j = 0; j < 6; j++)
            if (nb[j] >= 0 && owner[nb[j]] == 0 && prob[nb[j]] >= hp->t_low) { front[nfront++] = (int32_t)i; break; }
    }
    for (int d = 1; d <= hp->leash && nfront > 0; d++) {
        /* candidates: unclaimed weak voxels touching the previous step's material */
        size_t ncand = 0;
        for (size_t f = 0; f < nfront; f++) {
            int32_t nb[6] = { 0 };
            hy_neighbours(&g, front[f], nb);
            for (int j = 0; j < 6; j++) {
                const int32_t u = nb[j];
                if (u < 0 || owner[u] != 0 || cmark[u] || !(prob[u] >= hp->t_low)) continue;
                cmark[u] = 1;
                cand[ncand++] = u;
            }
        }
        /* phase 1: tentative owner from the previous state only */
        for (size_t c = 0; c < ncand; c++) {
            const int32_t u = cand[c];
            int32_t nb[6] = { 0 }, L = 0;
            hy_neighbours(&g, u, nb);
            for (int j = 0; j < 6; j++) {
                const int32_t o = nb[j] >= 0 ? owner[nb[j]] : 0;
                if (o <= 0) continue;
                if (L == 0) L = o;
                else if (o != L) L = HY_CONTESTED;
            }
            assert(L != 0);
            if (L < 0) { tent[u] = HY_CONTESTED; continue; }
            const int x = (int)((size_t)u % (size_t)g.W);
            const int y = (int)(((size_t)u / (size_t)g.W) % (size_t)g.H);
            const int z = (int)((size_t)u / g.HW);
            double c3[3] = { 0.0, 0.0, 0.0 };
            if (!hy_ridge(sm, &g, z, y, x, hp, c3)) tent[u] = HY_NOT_RIDGE;
            else if (hy_lateral(label, &g, z, y, x, c3, L, hp)) tent[u] = HY_LATERAL;
            else tent[u] = L;
        }
        /* phase 2: two components claiming face-adjacent voxels in the same step */
        for (size_t c = 0; c < ncand; c++) {
            const int32_t u = cand[c];
            if (tent[u] <= 0) continue;
            int32_t nb[6] = { 0 };
            hy_neighbours(&g, u, nb);
            for (int j = 0; j < 6; j++) {
                const int32_t w = nb[j];
                if (w >= 0 && cmark[w] && tent[w] > 0 && tent[w] != tent[u]) { cmark[u] = 2; break; }
            }
        }
        /* commit */
        size_t nnext = 0;
        for (size_t c = 0; c < ncand; c++) {
            const int32_t u = cand[c];
            const int32_t r = (tent[u] > 0 && cmark[u] == 2) ? HY_CONTESTED : tent[u];
            owner[u] = r;
            cmark[u] = 0;
            if (r > 0) { next[nnext++] = u; st->added++; st->max_step = d; }
            else if (r == HY_CONTESTED) st->contested++;
            else if (r == HY_LATERAL) st->lateral++;
            else st->not_ridge++;
        }
        int32_t *t = front; front = next; next = t;
        nfront = nnext;
    }
    for (size_t i = 0; i < g.N; i++)
        out[i] = label[i] > 0 ? 255 : owner[i] > 0 ? (uint8_t)PRED_GROWN_VALUE : 0;
    Arena_restore(arena, mark);
    return 0;
}

/* ---- selftest --------------------------------------------------------------- */

/* A sheet normal to `across` at coordinate c0, spanning [a0, a1) along `along`
 * (axes 0=z 1=y 2=x) and all of the third axis.  Gaussian profile of width w
 * across and beyond the ends; the peak ramps linearly from pa to pb along the
 * span.  prob = max(prob, sheet). */
static void hy_paint(float *prob, const HyGrid *g, int across, float c0, int along, int a0, int a1,
                     float pa, float pb, float w)
{
    for (size_t i = 0; i < g->N; i++) {
        const int c[3] = { (int)(i / g->HW), (int)((i / (size_t)g->W) % (size_t)g->H), (int)(i % (size_t)g->W) };
        const float dc = (float)c[across] - c0;
        const int a = c[along];
        const float out = a < a0 ? (float)(a0 - a) : a >= a1 ? (float)(a - a1 + 1) : 0.0f;
        const int ac = a < a0 ? a0 : a >= a1 ? a1 - 1 : a;
        const float t = a1 - 1 > a0 ? (float)(ac - a0) / (float)(a1 - 1 - a0) : 0.0f;
        const float peak = pa + (pb - pa) * t;
        const float p = peak * expf(-(dc * dc + out * out) / (2.0f * w * w));
        if (p > prob[i]) prob[i] = p;
    }
}

static void hy_strong(Arena_T arena, const float *prob, const HyGrid *g, int32_t *label, size_t *n)
{
    Arena_Mark m = Arena_save(arena);
    uint8_t *mask = (uint8_t *)ARENA_ALLOC(arena, g->N);
    for (size_t i = 0; i < g->N; i++) mask[i] = prob[i] >= 0.35f;
    Hysteresis_label6(arena, mask, g->D, g->H, g->W, label, n);
    Arena_restore(arena, m);
}

static size_t hy_count_components(Arena_T arena, const uint8_t *out, const HyGrid *g)
{
    Arena_Mark m = Arena_save(arena);
    int32_t *lab = (int32_t *)ARENA_ALLOC(arena, g->N * sizeof *lab);
    size_t n = 0;
    Hysteresis_label6(arena, out, g->D, g->H, g->W, lab, &n);
    Arena_restore(arena, m);
    return n;
}

static int hy_superset(const int32_t *label, const uint8_t *out, size_t N)
{
    for (size_t i = 0; i < N; i++) if (label[i] > 0 && out[i] != 255) return 0;
    return 1;
}

static void hy_check(const char *name, int cond, int *fails)
{
    if (!cond) { fprintf(stderr, "  hysteresis selftest FAIL: %s\n", name); (*fails)++; }
}

#define HY_AT(g, z, y, x) ((size_t)(z) * (g).HW + (size_t)(y) * (size_t)(g).W + (size_t)(x))

int Hysteresis_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new_sized((size_t)64 << 20);
    HysteresisParams hp;
    Hysteresis_default_params(&hp);
    hp.leash = 16;
    hp.min_source = 0;          /* the fixtures' sheets are small; scene 7 tests the floor */
    HysteresisStats st, st2;
    size_t ncomp = 0;

    {   /* 7. only components of >= min_source strong voxels grow; the size is
         *    the caller's whole-grid size when given */
        const HyGrid g = hy_grid(24, 12, 64);
        float *prob = (float *)ARENA_CALLOC(arena, g.N, sizeof *prob);
        int32_t *lab = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *lab);
        uint8_t *out = (uint8_t *)ARENA_ALLOC(arena, g.N);
        /* a sheet (z 7) and a speck (z 17), each fading into a faint continuation */
        hy_paint(prob, &g, 0, 7.0f, 2, 0, 16, 0.95f, 0.95f, 1.5f);
        hy_paint(prob, &g, 0, 7.0f, 2, 16, 24, 0.95f, 0.28f, 1.5f);
        hy_paint(prob, &g, 0, 7.0f, 2, 24, 50, 0.28f, 0.28f, 1.5f);
        hy_paint(prob, &g, 0, 17.0f, 2, 40, 43, 0.95f, 0.95f, 1.2f);
        hy_paint(prob, &g, 0, 17.0f, 2, 43, 58, 0.28f, 0.28f, 1.5f);
        hy_strong(arena, prob, &g, lab, &ncomp);
        const int32_t Ls = lab[HY_AT(g, 7, 6, 5)], Lp = lab[HY_AT(g, 17, 6, 41)];
        size_t ns = 0, np = 0;
        for (size_t i = 0; i < g.N; i++) { ns += lab[i] == Ls; np += lab[i] == Lp; }
        HysteresisParams fl = hp;
        fl.min_source = (int64_t)(ns + np) / 2;
        Hysteresis_grow(arena, lab, NULL, prob, NULL, 24, 12, 64, &fl, out, &st);
        const int sheet_grew = out[HY_AT(g, 7, 6, 30)] == PRED_GROWN_VALUE;
        const int speck_grew = out[HY_AT(g, 17, 6, 48)] == PRED_GROWN_VALUE;
        hy_check("floor: sheet grows, speck does not", ncomp == 2 && ns > np && sheet_grew && !speck_grew, &fails);
        int64_t *size = (int64_t *)ARENA_CALLOC(arena, ncomp + 1, sizeof *size);
        size[Ls] = (int64_t)ns;
        size[Lp] = fl.min_source;      /* the speck is part of a large component elsewhere */
        Hysteresis_grow(arena, lab, size, prob, NULL, 24, 12, 64, &fl, out, &st);
        hy_check("floor: the whole-grid size decides", out[HY_AT(g, 17, 6, 48)] == PRED_GROWN_VALUE, &fails);
    }
    {   /* 0. labelling: components numbered in index order */
        const HyGrid g = hy_grid(4, 4, 8);
        uint8_t *mask = (uint8_t *)ARENA_CALLOC(arena, g.N, 1);
        int32_t *lab = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *lab);
        mask[HY_AT(g, 0, 0, 1)] = mask[HY_AT(g, 0, 0, 2)] = 1;
        mask[HY_AT(g, 0, 1, 6)] = 1;
        mask[HY_AT(g, 3, 3, 0)] = mask[HY_AT(g, 2, 3, 0)] = 1;
        hy_check("label6", Hysteresis_label6(arena, mask, 4, 4, 8, lab, &ncomp) == 0 && ncomp == 3 &&
                 lab[HY_AT(g, 0, 0, 2)] == 1 && lab[HY_AT(g, 0, 1, 6)] == 2 && lab[HY_AT(g, 3, 3, 0)] == 3, &fails);
    }
    {   /* 1. a confident sheet fades into a faint continuation: grown to the leash */
        const HyGrid g = hy_grid(24, 12, 64);
        float *prob = (float *)ARENA_CALLOC(arena, g.N, sizeof *prob);
        int32_t *lab = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *lab);
        uint8_t *out = (uint8_t *)ARENA_ALLOC(arena, g.N);
        hy_paint(prob, &g, 0, 12.0f, 2, 0, 16, 0.95f, 0.95f, 1.5f);
        hy_paint(prob, &g, 0, 12.0f, 2, 16, 24, 0.95f, 0.28f, 1.5f);
        hy_paint(prob, &g, 0, 12.0f, 2, 24, 50, 0.28f, 0.28f, 1.5f);
        hy_strong(arena, prob, &g, lab, &ncomp);
        int last_strong = -1;
        for (int x = 0; x < g.W; x++) if (lab[HY_AT(g, 12, 6, x)] > 0) last_strong = x;
        hy_check("grow ok", Hysteresis_grow(arena, lab, NULL, prob, NULL, 24, 12, 64, &hp, out, &st) == 0, &fails);
        int inside = 1, beyond = 0;
        for (int y = 2; y < g.H - 2; y++) {
            for (int x = last_strong + 1; x <= last_strong + 16; x++) if (out[HY_AT(g, 12, y, x)] != PRED_GROWN_VALUE) inside = 0;
            for (int x = last_strong + 17; x < g.W; x++) if (out[HY_AT(g, 12, y, x)]) beyond++;
        }
        hy_check("continuation grown to the leash", last_strong > 16 && inside && st.max_step == 16, &fails);
        hy_check("nothing beyond the leash", beyond == 0, &fails);
        hy_check("additive", hy_superset(lab, out, g.N), &fails);
        hy_check("one component", hy_count_components(arena, out, &g) == 1, &fails);
        hp.leash = 4;
        Hysteresis_grow(arena, lab, NULL, prob, NULL, 24, 12, 64, &hp, out, &st);
        hy_check("short leash", out[HY_AT(g, 12, 6, last_strong + 4)] == PRED_GROWN_VALUE &&
                 out[HY_AT(g, 12, 6, last_strong + 5)] == 0 && st.max_step == 4, &fails);
        hp.leash = 16;
        /* threshold boundary: p == t_low is weak, just below is not */
        const size_t probe = HY_AT(g, 12, 6, last_strong + 8);
        prob[probe] = hp.t_low;
        Hysteresis_grow(arena, lab, NULL, prob, NULL, 24, 12, 64, &hp, out, &st);
        hy_check("p == t_low grows", out[probe] == PRED_GROWN_VALUE, &fails);
        prob[probe] = hp.t_low - 1e-4f;
        Hysteresis_grow(arena, lab, NULL, prob, NULL, 24, 12, 64, &hp, out, &st);
        hy_check("p < t_low does not", out[probe] == 0, &fails);
    }
    {   /* 2. the convex flank shell of a lone confident sheet is not a ridge.
         *    (The grid edge reads as the sheet ending -- zero beyond -- so only
         *    voxels at least 3 from the edges are judged.) */
        const HyGrid g = hy_grid(24, 12, 32);
        float *prob = (float *)ARENA_CALLOC(arena, g.N, sizeof *prob);
        int32_t *lab = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *lab);
        uint8_t *out = (uint8_t *)ARENA_ALLOC(arena, g.N);
        hy_paint(prob, &g, 0, 12.0f, 2, 0, 32, 0.95f, 0.95f, 2.5f);
        hy_strong(arena, prob, &g, lab, &ncomp);
        size_t weak = 0, inner = 0;
        Hysteresis_grow(arena, lab, NULL, prob, NULL, 24, 12, 32, &hp, out, &st);
        for (int z = 0; z < g.D; z++) for (int y = 3; y < g.H - 3; y++) for (int x = 3; x < g.W - 3; x++) {
            const size_t i = HY_AT(g, z, y, x);
            weak += lab[i] == 0 && prob[i] >= hp.t_low;
            inner += lab[i] == 0 && out[i];
        }
        hy_check("flank shell refused", weak > 0 && inner == 0 && st.not_ridge > 0, &fails);
    }
    {   /* 3. a faint layer lying against its own source sheet is lateral.  A
         *    faint hairpin: the sheet's continuation (z 10), a wall (x 45) and a
         *    return arm (z 16) back over the confident sheet.  The wall grows;
         *    the arm over the sheet is refused across its whole thickness. */
        const HyGrid g = hy_grid(28, 24, 56);
        float *prob = (float *)ARENA_CALLOC(arena, g.N, sizeof *prob);
        int32_t *lab = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *lab);
        uint8_t *out = (uint8_t *)ARENA_ALLOC(arena, g.N);
        hy_paint(prob, &g, 0, 10.0f, 2, 0, 30, 0.95f, 0.95f, 1.5f);
        hy_paint(prob, &g, 0, 10.0f, 2, 30, 36, 0.95f, 0.28f, 1.5f);
        hy_paint(prob, &g, 0, 10.0f, 2, 36, 46, 0.28f, 0.28f, 1.5f);
        hy_paint(prob, &g, 2, 45.0f, 0, 10, 17, 0.28f, 0.28f, 1.5f);
        hy_paint(prob, &g, 0, 16.0f, 2, 12, 46, 0.28f, 0.28f, 1.5f);
        for (size_t i = 0; i < g.N; i++) {   /* finite in y: soft rims at 6 and 17, inside the grid */
            const int y = (int)((i / (size_t)g.W) % (size_t)g.H);
            const float out_y = y < 6 ? (float)(6 - y) : y > 17 ? (float)(y - 17) : 0.0f;
            prob[i] *= expf(-out_y * out_y / (2.0f * 1.5f * 1.5f));
        }
        hy_strong(arena, prob, &g, lab, &ncomp);
        HysteresisParams far = hp;
        far.leash = 80;
        Hysteresis_grow(arena, lab, NULL, prob, NULL, 28, 24, 56, &far, out, &st);
        int over = 0;
        for (int z = 14; z <= 18; z++) for (int y = 0; y < g.H; y++) for (int x = 0; x < 28; x++)
            over += out[HY_AT(g, z, y, x)] != 0;
        hy_check("hairpin wall grown", out[HY_AT(g, 13, 12, 45)] == PRED_GROWN_VALUE, &fails);
        hy_check("return arm over the sheet refused, rims included", over == 0 && st.lateral > 0, &fails);
        if (over || !st.lateral) {
            fprintf(stderr, "    over %d, lateral %zu, added %zu; arm voxels kept:", over, st.lateral, st.added);
            int shown = 0;
            for (int z = 14; z <= 18; z++) for (int y = 0; y < g.H; y++) for (int x = 0; x < 28; x++)
                if (out[HY_AT(g, z, y, x)] && shown++ < 24) fprintf(stderr, " (%d,%d,%d)", z, y, x);
            fprintf(stderr, "\n");
        }
        far.lateral_max = 0;
        Hysteresis_grow(arena, lab, NULL, prob, NULL, 28, 24, 56, &far, out, &st);
        hy_check("fixture is a ridge (test off grows the arm)", out[HY_AT(g, 16, 12, 20)] == PRED_GROWN_VALUE, &fails);
    }
    {   /* 4. two sheets with a faint gap: separate components are never fused,
         *    one component (joined elsewhere) is closed across the gap */
        const HyGrid g = hy_grid(24, 12, 64);
        float *prob = (float *)ARENA_CALLOC(arena, g.N, sizeof *prob);
        int32_t *lab = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *lab);
        uint8_t *out = (uint8_t *)ARENA_ALLOC(arena, g.N);
        uint8_t *out2 = (uint8_t *)ARENA_ALLOC(arena, g.N);
        hy_paint(prob, &g, 0, 12.0f, 2, 0, 16, 0.95f, 0.95f, 1.5f);
        hy_paint(prob, &g, 0, 12.0f, 2, 16, 24, 0.95f, 0.28f, 1.5f);
        hy_paint(prob, &g, 0, 12.0f, 2, 24, 40, 0.28f, 0.28f, 1.5f);
        hy_paint(prob, &g, 0, 12.0f, 2, 40, 48, 0.28f, 0.95f, 1.5f);
        hy_paint(prob, &g, 0, 12.0f, 2, 48, 64, 0.95f, 0.95f, 1.5f);
        hy_strong(arena, prob, &g, lab, &ncomp);
        const size_t mid = HY_AT(g, 12, 6, 32);
        Hysteresis_grow(arena, lab, NULL, prob, NULL, 24, 12, 64, &hp, out, &st);
        hy_check("two components stay two", ncomp == 2 && hy_count_components(arena, out, &g) == 2 &&
                 st.contested > 0 && out[mid] == 0 && out[HY_AT(g, 12, 6, 27)] == PRED_GROWN_VALUE &&
                 out[HY_AT(g, 12, 6, 37)] == PRED_GROWN_VALUE, &fails);
        Hysteresis_grow(arena, lab, NULL, prob, NULL, 24, 12, 64, &hp, out2, &st2);
        hy_check("deterministic", memcmp(out, out2, g.N) == 0 && st.added == st2.added &&
                 st.contested == st2.contested, &fails);
        /* the same sheets joined by a confident strip along the y edge */
        for (int z = 11; z <= 13; z++) for (int y = 10; y < 12; y++) for (int x = 16; x < 48; x++)
            prob[HY_AT(g, z, y, x)] = 0.95f;
        hy_strong(arena, prob, &g, lab, &ncomp);
        Hysteresis_grow(arena, lab, NULL, prob, NULL, 24, 12, 64, &hp, out, &st);
        hy_check("one component is closed across the gap", ncomp == 1 && out[mid] == PRED_GROWN_VALUE &&
                 hy_count_components(arena, out, &g) == 1, &fails);
    }
    {   /* 5. a window with Hysteresis_margin() reproduces the whole volume */
        const HyGrid g = hy_grid(28, 12, 160);
        float *prob = (float *)ARENA_CALLOC(arena, g.N, sizeof *prob);
        int32_t *lab = (int32_t *)ARENA_ALLOC(arena, g.N * sizeof *lab);
        uint8_t *out = (uint8_t *)ARENA_ALLOC(arena, g.N);
        for (int s = 0; s < 4; s++) {
            const int x0 = 40 * s;
            hy_paint(prob, &g, 0, 10.0f, 2, x0, x0 + 12, 0.95f, 0.95f, 1.5f);
            hy_paint(prob, &g, 0, 10.0f, 2, x0 + 12, x0 + 18, 0.95f, 0.27f, 1.5f);
            hy_paint(prob, &g, 0, 10.0f, 2, x0 + 18, x0 + 40, 0.27f, 0.27f, 1.5f);
            hy_paint(prob, &g, 0, 17.0f, 2, x0 + 20, x0 + 30, 0.9f, 0.9f, 1.5f);
            hy_paint(prob, &g, 0, 17.0f, 2, x0 + 30, x0 + 46, 0.9f, 0.3f, 1.5f);
        }
        hy_strong(arena, prob, &g, lab, &ncomp);
        Hysteresis_grow(arena, lab, NULL, prob, NULL, 28, 12, 160, &hp, out, &st);
        const int m = Hysteresis_margin(&hp), r0 = 76, r1 = 84;
        const int w0 = r0 - m > 0 ? r0 - m : 0, w1 = r1 + m < g.W ? r1 + m : g.W, ww = w1 - w0;
        const HyGrid gw = hy_grid(g.D, g.H, ww);
        float *pw = (float *)ARENA_ALLOC(arena, gw.N * sizeof *pw);
        int32_t *lw = (int32_t *)ARENA_ALLOC(arena, gw.N * sizeof *lw);
        uint8_t *ow = (uint8_t *)ARENA_ALLOC(arena, gw.N);
        for (int z = 0; z < g.D; z++) for (int y = 0; y < g.H; y++) for (int x = 0; x < ww; x++) {
            pw[HY_AT(gw, z, y, x)] = prob[HY_AT(g, z, y, x + w0)];
            lw[HY_AT(gw, z, y, x)] = lab[HY_AT(g, z, y, x + w0)];
        }
        Hysteresis_grow(arena, lw, NULL, pw, NULL, g.D, g.H, ww, &hp, ow, &st2);
        int same = 1;
        for (int z = 0; z < g.D; z++) for (int y = 0; y < g.H; y++) for (int x = r0; x < r1; x++)
            if (ow[HY_AT(gw, z, y, x - w0)] != out[HY_AT(g, z, y, x)]) same = 0;
        hy_check("window reproduces the volume", w0 > 0 && w1 < g.W && st.added > 0 && same, &fails);
    }
    {   /* 6. degenerate input */
        const HyGrid g = hy_grid(8, 8, 8);
        float *prob = (float *)ARENA_CALLOC(arena, g.N, sizeof *prob);
        int32_t *lab = (int32_t *)ARENA_CALLOC(arena, g.N, sizeof *lab);
        uint8_t *out = (uint8_t *)ARENA_ALLOC(arena, g.N);
        for (size_t i = 0; i < g.N; i++) prob[i] = 0.3f;
        hy_check("no strong", Hysteresis_grow(arena, lab, NULL, prob, NULL, 8, 8, 8, &hp, out, &st) == 0 && st.added == 0, &fails);
        hy_check("bad dims refused", Hysteresis_grow(arena, lab, NULL, prob, NULL, 0, 8, 8, &hp, out, &st) != 0, &fails);
        lab[3] = -4;
        hy_check("negative label refused", Hysteresis_grow(arena, lab, NULL, prob, NULL, 8, 8, 8, &hp, out, &st) != 0, &fails);
    }
    Arena_dispose(&arena);
    fprintf(stderr, "  hysteresis selftest: %s (%d failures)\n", fails ? "FAIL" : "all passed", fails);
    return fails;
}
