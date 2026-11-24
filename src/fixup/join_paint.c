/* join_paint.c — cubic-Bezier join geometry, safety checks, painting.
 * See join_paint.h. Ported from the recovered 2026-05 prototype. */

#include "join_paint.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/pipeline_constants.h"

static inline size_t jp_idx(int y, int x, int W)
{
    return (size_t)y * (size_t)W + (size_t)x;
}

/* Control points of the join Bezier. Returns chord length. */
static float jp_controls(const SliceTraceEndpoint *a,
                         const SliceTraceEndpoint *b,
                         float p[8] /* p0y,p0x,p1y,p1x,p2y,p2x,p3y,p3x */)
{
    float ddy = (float)(b->y - a->y);
    float ddx = (float)(b->x - a->x);
    float dist = sqrtf(ddy * ddy + ddx * ddx);
    p[0] = (float)a->y;
    p[1] = (float)a->x;
    p[2] = p[0] + (dist / 3.0f) * a->tan_dy;
    p[3] = p[1] + (dist / 3.0f) * a->tan_dx;
    p[6] = (float)b->y;
    p[7] = (float)b->x;
    p[4] = p[6] + (dist / 3.0f) * b->tan_dy;
    p[5] = p[7] + (dist / 3.0f) * b->tan_dx;
    return dist;
}

static inline void jp_eval(const float p[8], float t, float *py, float *px)
{
    float u = 1.0f - t;
    float uu = u * u, tt = t * t;
    *py = u * uu * p[0] + 3.0f * uu * t * p[2] + 3.0f * u * tt * p[4] + t * tt * p[6];
    *px = u * uu * p[1] + 3.0f * uu * t * p[3] + 3.0f * u * tt * p[5] + t * tt * p[7];
}

void JoinPaint_curve_default(const SliceTraceEndpoint *a,
                             const SliceTraceEndpoint *b, JoinPaintCurve *curve)
{
    jp_controls(a, b, curve->p);
}

void JoinPaint_curve_eval(const JoinPaintCurve *curve, float t, float *y, float *x)
{
    jp_eval(curve->p, t, y, x);
}

static float jp_chord(const float p[8])
{
    float y = p[6] - p[0], x = p[7] - p[1];
    return sqrtf(y*y + x*x);
}

/* A cubic's derivative is in the convex hull of its three control edges.
 * This gives a sampling step with <= 0.5 voxel travel even on curved joins. */
static int jp_steps(const float p[8])
{
    float longest = 0.0f;
    for (int k = 0; k < 6; k += 2) {
        float y = p[k+2] - p[k], x = p[k+3] - p[k+1];
        float d = sqrtf(y*y + x*x);
        if (d > longest) longest = d;
    }
    return (int)ceilf(6.0f * longest) + 1;
}

int JoinPaint_sample(const SliceTraceEndpoint *a, const SliceTraceEndpoint *b,
                     float *out_y, float *out_x)
{
    assert(a && b && out_y && out_x);
    JoinPaintCurve curve;
    JoinPaint_curve_default(a, b, &curve);
    return JoinPaint_curve_sample(&curve, out_y, out_x);
}

int JoinPaint_curve_sample(const JoinPaintCurve *curve, float *out_y, float *out_x)
{
    int n = JOINPAINT_CROSS_SAMPLES + 1;
    for (int s = 0; s < n; s++) {
        float t = (float)s / (float)JOINPAINT_CROSS_SAMPLES;
        jp_eval(curve->p, t, &out_y[s], &out_x[s]);
    }
    return n;
}

/* Proper segment crossing (parametric, shared endpoints excluded). */
static int jp_segments_cross(float ax, float ay, float bx, float by,
                             float cx, float cy, float dx, float dy)
{
    float d1x = bx - ax, d1y = by - ay;
    float d2x = dx - cx, d2y = dy - cy;
    float denom = d1x * d2y - d1y * d2x;
    if (fabsf(denom) < 1e-10f) return 0;    /* parallel */
    float t = ((cx - ax) * d2y - (cy - ay) * d2x) / denom;
    float u = ((cx - ax) * d1y - (cy - ay) * d1x) / denom;
    return (t > 0.001f && t < 0.999f && u > 0.001f && u < 0.999f);
}

int JoinPaint_beziers_cross(const SliceTraceEndpoint *a1,
                            const SliceTraceEndpoint *b1,
                            const SliceTraceEndpoint *a2,
                            const SliceTraceEndpoint *b2)
{
    float y1[JOINPAINT_CROSS_SAMPLES + 1], x1[JOINPAINT_CROSS_SAMPLES + 1];
    float y2[JOINPAINT_CROSS_SAMPLES + 1], x2[JOINPAINT_CROSS_SAMPLES + 1];
    int n1 = JoinPaint_sample(a1, b1, y1, x1);
    int n2 = JoinPaint_sample(a2, b2, y2, x2);

    for (int i = 0; i < n1 - 1; i++)
        for (int j = 0; j < n2 - 1; j++)
            if (jp_segments_cross(x1[i], y1[i], x1[i + 1], y1[i + 1],
                                  x2[j], y2[j], x2[j + 1], y2[j + 1]))
                return 1;
    return 0;
}

int JoinPaint_merger_safe(const int32_t *mask_labels, int H, int W,
                          const SliceTraceEndpoint *a,
                          const SliceTraceEndpoint *b, int margin)
{
    assert(mask_labels && a && b);
    JoinPaintCurve curve;
    JoinPaint_curve_default(a, b, &curve);
    return JoinPaint_curve_merger_safe(mask_labels, H, W, &curve, margin);
}

int JoinPaint_curve_merger_safe(const int32_t *mask_labels, int H, int W,
                                const JoinPaintCurve *curve, int margin)
{
    const float *p = curve->p;
    float dist = jp_chord(p);
    if (dist < 0.001f) return 1;

    int32_t cc_a = mask_labels[jp_idx((int)p[0], (int)p[1], W)];
    int32_t cc_b = mask_labels[jp_idx((int)p[6], (int)p[7], W)];

    int steps = jp_steps(p);
    for (int s = 0; s <= steps; s++) {
        float t = (float)s / (float)steps;
        float py = 0.0f, px = 0.0f;
        jp_eval(p, t, &py, &px);
        int iy = (int)(py + 0.5f), ix = (int)(px + 0.5f);
        for (int my = -margin; my <= margin; my++) {
            for (int mx = -margin; mx <= margin; mx++) {
                int ny = iy + my, nx = ix + mx;
                if (ny < 0 || ny >= H || nx < 0 || nx >= W) return 0;
                int32_t lbl = mask_labels[jp_idx(ny, nx, W)];
                if (lbl > 0 && lbl != cc_a && lbl != cc_b) return 0;
            }
        }
    }
    return 1;
}

int JoinPaint_arc_ratio_ok(const SliceTraceEndpoint *a,
                           const SliceTraceEndpoint *b, float max_ratio)
{
    JoinPaintCurve curve;
    JoinPaint_curve_default(a, b, &curve);
    return JoinPaint_curve_arc_ok(&curve, max_ratio);
}

int JoinPaint_curve_arc_ok(const JoinPaintCurve *curve, float max_ratio)
{
    const float *p = curve->p;
    float chord = jp_chord(p);
    if (chord < 0.001f) return 1;

    int arc_samples = jp_steps(p);
    float arc = 0.0f;
    float prev_y = p[0], prev_x = p[1];
    for (int s = 1; s <= arc_samples; s++) {
        float t = (float)s / (float)arc_samples;
        float py = 0.0f, px = 0.0f;
        jp_eval(p, t, &py, &px);
        float sy = py - prev_y, sx = px - prev_x;
        arc += sqrtf(sy * sy + sx * sx);
        prev_y = py;
        prev_x = px;
    }
    return arc / chord < max_ratio;
}

int JoinPaint_crosses_adjacent_sheet(const SliceTraceEndpoint *a,
                                     const SliceTraceEndpoint *b,
                                     const int32_t *all_labels,
                                     int D, int H, int W, int z, int range)
{
    assert(all_labels);
    JoinPaintCurve curve;
    JoinPaint_curve_default(a, b, &curve);
    return JoinPaint_curve_crosses_sheet(&curve, all_labels, D, H, W, z, range);
}

int JoinPaint_curve_crosses_sheet(const JoinPaintCurve *curve,
                                  const int32_t *all_labels,
                                  int D, int H, int W, int z, int range)
{
    const float *p = curve->p;
    float dist = jp_chord(p);
    if (dist < 0.001f) return 0;

    size_t plane_sz = (size_t)H * (size_t)W;

    for (int zz = z - range; zz <= z + range; zz++) {
        if (zz < 0 || zz >= D || zz == z) continue;
        const int32_t *labels_zz = all_labels + (size_t)zz * plane_sz;

        int32_t label_a = labels_zz[jp_idx((int)p[0], (int)p[1], W)];
        int32_t label_b = labels_zz[jp_idx((int)p[6], (int)p[7], W)];

        /* Sample the middle 80% of the path (skip near the endpoints). */
        int ns = jp_steps(p);
        for (int s = 1; s < ns; s++) {
            float t = (float)s / (float)ns;
            if (t < 0.1f || t > 0.9f) continue;
            float py = 0.0f, px = 0.0f;
            jp_eval(p, t, &py, &px);
            int iy = (int)(py + 0.5f), ix = (int)(px + 0.5f);
            if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
            int32_t label_s = labels_zz[jp_idx(iy, ix, W)];
            if (label_s > 0 && label_s != label_a && label_s != label_b)
                return 1;
        }
    }
    return 0;
}

int32_t JoinPaint_draw(uint8_t *plane, uint8_t *painted, int H, int W,
                       const SliceTraceEndpoint *a,
                       const SliceTraceEndpoint *b, int radius)
{
    assert(plane && a && b);
    JoinPaintCurve curve;
    JoinPaint_curve_default(a, b, &curve);
    return JoinPaint_curve_draw(plane, painted, H, W, &curve, radius);
}

int32_t JoinPaint_curve_draw(uint8_t *plane, uint8_t *painted, int H, int W,
                             const JoinPaintCurve *curve, int radius)
{
    const float *p = curve->p;
    float dist = jp_chord(p);
    if (dist < 0.001f) return 0;

    int steps = jp_steps(p);
    int32_t added = 0;
    int r2 = radius * radius;

    for (int s = 0; s <= steps; s++) {
        float t = (float)s / (float)steps;
        float py = 0.0f, px = 0.0f;
        jp_eval(p, t, &py, &px);
        int iy = (int)(py + 0.5f), ix = (int)(px + 0.5f);
        for (int ry = -radius; ry <= radius; ry++) {
            for (int rx = -radius; rx <= radius; rx++) {
                if (ry * ry + rx * rx > r2) continue;
                int ny = iy + ry, nx = ix + rx;
                if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
                size_t pos = jp_idx(ny, nx, W);
                if (!plane[pos]) {
                    plane[pos] = 1;
                    if (painted) painted[pos] = 1;
                    added++;
                }
            }
        }
    }
    return added;
}

static float jp_point_segment_d2(float y, float x, float ay, float ax,
                                  float by, float bx)
{
    float dy = by-ay, dx = bx-ax, den = dy*dy+dx*dx;
    float t = den > 1e-12f ? ((y-ay)*dy+(x-ax)*dx)/den : 0.0f;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    dy = y-(ay+t*dy); dx = x-(ax+t*dx);
    return dy*dy+dx*dx;
}

int JoinPaint_curve_hits_mask(const uint8_t *mask, int H, int W,
                              const JoinPaintCurve *curve, int radius)
{
    if (!mask) return 0;
    int steps=jp_steps(curve->p);
    for (int s=0;s<=steps;s++) {
        float y,x;
        jp_eval(curve->p,(float)s/(float)steps,&y,&x);
        int iy=(int)(y+0.5f),ix=(int)(x+0.5f);
        for (int dy=-radius;dy<=radius;dy++) for (int dx=-radius;dx<=radius;dx++) {
            if (dy*dy+dx*dx>radius*radius) continue;
            int py=iy+dy,px=ix+dx;
            if (py<0 || py>=H || px<0 || px>=W || mask[jp_idx(py,px,W)]) return 1;
        }
    }
    return 0;
}

static float jp_segment_d2(const float a[4], const float b[4])
{
    float ux = a[3]-a[1], uy = a[2]-a[0];
    float vx = b[3]-b[1], vy = b[2]-b[0];
    float wx = b[1]-a[1], wy = b[0]-a[0];
    float den = ux*vy-uy*vx;
    if (fabsf(den) > 1e-12f) {
        float t = (wx*vy-wy*vx)/den, s = (wx*uy-wy*ux)/den;
        if (t >= 0.0f && t <= 1.0f && s >= 0.0f && s <= 1.0f) return 0.0f;
    }
    float d = jp_point_segment_d2(a[0],a[1],b[0],b[1],b[2],b[3]);
    float v = jp_point_segment_d2(a[2],a[3],b[0],b[1],b[2],b[3]);
    if (v < d) d = v;
    v = jp_point_segment_d2(b[0],b[1],a[0],a[1],a[2],a[3]);
    if (v < d) d = v;
    v = jp_point_segment_d2(b[2],b[3],a[0],a[1],a[2],a[3]);
    return v < d ? v : d;
}

/* Linear-interpolation error <= max|B''|/(8*n*n). Each second derivative
 * lies in the convex hull of 6*(P2-2P1+P0), 6*(P3-2P2+P1). */
static int jp_flat_steps(const float p[8])
{
    float m = 0.0f;
    for (int k = 0; k < 4; k += 2) {
        float y = p[k+4]-2.0f*p[k+2]+p[k];
        float x = p[k+5]-2.0f*p[k+3]+p[k+1];
        float v = 6.0f*sqrtf(y*y+x*x);
        if (v > m) m = v;
    }
    return (int)ceilf(sqrtf(m/(8.0f*0.02f))) + 1;
}

int JoinPaint_curves_conflict(const JoinPaintCurve *a, const JoinPaintCurve *b,
                              int radius)
{
    for (int i = 0; i < 8; i++)
        if (!isfinite(a->p[i]) || !isfinite(b->p[i])) return 1;
    int na = jp_flat_steps(a->p), nb = jp_flat_steps(b->p);
    if (na > 1024 || nb > 1024 || radius < 0 || radius > 32) return 1;
    for (int i = 0; i < na; i++) {
        float sa[4];
        jp_eval(a->p, (float)i/(float)na, &sa[0], &sa[1]);
        jp_eval(a->p, (float)(i+1)/(float)na, &sa[2], &sa[3]);
        for (int j = 0; j < nb; j++) {
            float sb[4];
            jp_eval(b->p, (float)j/(float)nb, &sb[0], &sb[1]);
            jp_eval(b->p, (float)(j+1)/(float)nb, &sb[2], &sb[3]);
            if (jp_segment_d2(sa, sb) <= 0.0401f*0.0401f) return 1;
        }
    }
    /* Check EXACT disk strokes, including diagonal (8-connected) touching.
     * Same samples and rounding as painting: no gap between safety and output. */
    na = jp_steps(a->p); nb = jp_steps(b->p);
    if (na > 8192 || nb > 8192) return 1;
    for (int i = 0; i <= na; i++) {
        float y, x;
        jp_eval(a->p, (float)i/(float)na, &y, &x);
        int ay = (int)(y+0.5f), ax = (int)(x+0.5f);
        for (int j = 0; j <= nb; j++) {
            jp_eval(b->p, (float)j/(float)nb, &y, &x);
            int by = (int)(y+0.5f), bx = (int)(x+0.5f);
            if (abs(ay-by) > 2*radius+1 || abs(ax-bx) > 2*radius+1) continue;
            for (int ry = -radius; ry <= radius; ry++)
                for (int rx = -radius; rx <= radius; rx++) {
                    if (ry*ry+rx*rx > radius*radius) continue;
                    int dy = abs(ay+ry-by)-1, dx = abs(ax+rx-bx)-1;
                    if (dy < 0) dy = 0;
                    if (dx < 0) dx = 0;
                    if (dy*dy+dx*dx <= radius*radius) return 1;
                }
        }
    }
    return 0;
}

/* ---------------------------------------------------------------- */
/* Selftest                                                         */
/* ---------------------------------------------------------------- */

static SliceTraceEndpoint jp_test_ep(int y, int x, float tdy, float tdx)
{
    SliceTraceEndpoint ep;
    memset(&ep, 0, sizeof(ep));
    ep.y = y;
    ep.x = x;
    float len = sqrtf(tdy * tdy + tdx * tdx);
    ep.tan_dy = (len > 0.0f) ? tdy / len : 0.0f;
    ep.tan_dx = (len > 0.0f) ? tdx / len : 1.0f;
    return ep;
}

int JoinPaint_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    enum { H = 64, W = 64 };
    size_t sz = (size_t)H * (size_t)W;

    /* Case 1: crossing X vs parallel joins. (The X is deliberately
     * asymmetric so the intersection falls inside a sample segment, not
     * exactly on a shared sample point — the parametric test excludes
     * segment-endpoint contact, and the matcher layers the too-close
     * check on top for touching curves.) */
    {
        SliceTraceEndpoint a1 = jp_test_ep(20, 20, 1.0f, 1.0f);
        SliceTraceEndpoint b1 = jp_test_ep(40, 40, -1.0f, -1.0f);
        SliceTraceEndpoint a2 = jp_test_ep(44, 15, -1.0f, 1.0f);
        SliceTraceEndpoint b2 = jp_test_ep(17, 42, 1.0f, -1.0f);
        int cross = JoinPaint_beziers_cross(&a1, &b1, &a2, &b2);

        SliceTraceEndpoint a3 = jp_test_ep(20, 20, 0.0f, 1.0f);
        SliceTraceEndpoint b3 = jp_test_ep(20, 40, 0.0f, -1.0f);
        SliceTraceEndpoint a4 = jp_test_ep(40, 20, 0.0f, 1.0f);
        SliceTraceEndpoint b4 = jp_test_ep(40, 40, 0.0f, -1.0f);
        int par = JoinPaint_beziers_cross(&a3, &b3, &a4, &b4);

        int ok = (cross == 1 && par == 0);
        fprintf(stderr, "[selftest] join_paint beziers-cross (X=%d par=%d) -> %s\n",
                cross, par, ok ? "ok" : "FAIL");
        if (!ok) fails++;
    }

    /* Case 2: merger check — a third component between the endpoints. */
    {
        Arena_Mark mark = Arena_save(arena);
        int32_t *labels = ARENA_CALLOC(arena, sz, sizeof(int32_t));
        /* endpoint CCs at the two ends, an intruder CC in the middle */
        labels[jp_idx(32, 10, W)] = 1;
        labels[jp_idx(32, 50, W)] = 2;
        for (int y = 28; y <= 36; y++) labels[jp_idx(y, 30, W)] = 3;

        SliceTraceEndpoint a = jp_test_ep(32, 10, 0.0f, 1.0f);
        SliceTraceEndpoint b = jp_test_ep(32, 50, 0.0f, -1.0f);
        int unsafe = !JoinPaint_merger_safe(labels, H, W, &a, &b,
                                            FIXUP_MERGER_MARGIN);

        /* remove the intruder -> safe */
        for (int y = 28; y <= 36; y++) labels[jp_idx(y, 30, W)] = 0;
        int safe = JoinPaint_merger_safe(labels, H, W, &a, &b,
                                         FIXUP_MERGER_MARGIN);
        int ok = (unsafe && safe);
        fprintf(stderr, "[selftest] join_paint merger-check -> %s\n",
                ok ? "ok" : "FAIL");
        if (!ok) fails++;
        Arena_restore(arena, mark);
    }

    /* Case 3: arc ratio — facing tangents straight, hooked tangents bow. */
    {
        SliceTraceEndpoint a = jp_test_ep(32, 10, 0.0f, 1.0f);
        SliceTraceEndpoint b = jp_test_ep(32, 22, 0.0f, -1.0f);
        int straight = JoinPaint_arc_ratio_ok(&a, &b, FIXUP_MAX_ARC_RATIO);
        SliceTraceEndpoint c = jp_test_ep(32, 10, 1.0f, 0.3f);
        SliceTraceEndpoint d = jp_test_ep(32, 22, 1.0f, -0.3f);
        int hooked = JoinPaint_arc_ratio_ok(&c, &d, FIXUP_MAX_ARC_RATIO);
        int ok = (straight == 1 && hooked == 0);
        fprintf(stderr, "[selftest] join_paint arc-ratio (s=%d h=%d) -> %s\n",
                straight, hooked, ok ? "ok" : "FAIL");
        if (!ok) fails++;
    }

    /* Case 4: painting connects the two CCs and is additive-only. */
    {
        Arena_Mark mark = Arena_save(arena);
        uint8_t *plane = ARENA_CALLOC(arena, sz, 1);
        uint8_t *painted = ARENA_CALLOC(arena, sz, 1);
        for (int x = 4; x <= 20; x++) plane[jp_idx(32, x, W)] = 1;
        for (int x = 30; x <= 46; x++) plane[jp_idx(32, x, W)] = 1;
        size_t fg_before = 0;
        for (size_t i = 0; i < sz; i++) fg_before += plane[i];

        SliceTraceEndpoint a = jp_test_ep(32, 20, 0.0f, 1.0f);
        SliceTraceEndpoint b = jp_test_ep(32, 30, 0.0f, -1.0f);
        int32_t added = JoinPaint_draw(plane, painted, H, W, &a, &b,
                                       FIXUP_PAINT_RADIUS);

        size_t fg_after = 0, n_painted = 0;
        for (size_t i = 0; i < sz; i++) { fg_after += plane[i]; n_painted += painted[i]; }
        int ok = (added > 0 && fg_after == fg_before + (size_t)added &&
                  n_painted == (size_t)added);
        if (ok) {
            /* the two fragments must now be one 8-connected component */
            int32_t *labels = ARENA_ALLOC(arena, sz * sizeof(int32_t));
            int32_t ncc = SliceTrace_label_cc(arena, plane, H, W, labels);
            if (ncc != 1) ok = 0;
        }
        fprintf(stderr, "[selftest] join_paint draw-connects (added=%d) -> %s\n",
                (int)added, ok ? "ok" : "FAIL");
        if (!ok) fails++;
        Arena_restore(arena, mark);
    }

    /* Case 5: cross-sheet check — intruder in the adjacent plane corridor. */
    {
        Arena_Mark mark = Arena_save(arena);
        enum { D = 3 };
        int32_t *all = ARENA_CALLOC(arena, (size_t)D * sz, sizeof(int32_t));
        SliceTraceEndpoint a = jp_test_ep(32, 10, 0.0f, 1.0f);
        SliceTraceEndpoint b = jp_test_ep(32, 50, 0.0f, -1.0f);
        /* plane 0 (z-1 of z=1): third component in the middle of the path */
        for (int y = 30; y <= 34; y++)
            all[0 * (int)sz + (int)jp_idx(y, 30, W)] = 7;
        int hit = JoinPaint_crosses_adjacent_sheet(&a, &b, all, D, H, W, 1,
                                                   FIXUP_CROSS_CHECK_RANGE);
        /* clear -> no hit */
        for (int y = 30; y <= 34; y++)
            all[0 * (int)sz + (int)jp_idx(y, 30, W)] = 0;
        int clean = JoinPaint_crosses_adjacent_sheet(&a, &b, all, D, H, W, 1,
                                                     FIXUP_CROSS_CHECK_RANGE);
        int ok = (hit == 1 && clean == 0);
        fprintf(stderr, "[selftest] join_paint cross-sheet (hit=%d clean=%d) -> %s\n",
                hit, clean, ok ? "ok" : "FAIL");
        if (!ok) fails++;
        Arena_restore(arena, mark);
    }

    /* Continuous and raster cases missed by sample-point/proper-cross tests. */
    {
        JoinPaintCurve a={{32,8,32,24,32,40,32,56}};
        JoinPaintCurve b={{33,8,33,24,33,40,33,56}};
        int ok=JoinPaint_curves_conflict(&a,&b,0); /* adjacent raster rows */
        for(int k=0;k<8;k+=2) b.p[k]=36.0f;
        ok=ok && !JoinPaint_curves_conflict(&a,&b,1);
        ok=ok && JoinPaint_curves_conflict(&a,&b,2); /* ACTUAL radius matters */
        for(int k=0;k<8;k+=2) b.p[k]=32.0f;
        ok=ok && JoinPaint_curves_conflict(&a,&b,0); /* collinear overlap */
        JoinPaintCurve tangent={{35,8,31,24,31,40,35,56}};
        ok=ok && JoinPaint_curves_conflict(&a,&tangent,0); /* t=.5 tangent */
        JoinPaintCurve cross={{8,31.37f,24,31.37f,40,31.37f,56,31.37f}};
        ok=ok && JoinPaint_curves_conflict(&a,&cross,0); /* between sample points */
        uint8_t absent[H*W]; memset(absent,0,sizeof(absent));
        ok=ok && !JoinPaint_curve_hits_mask(absent,H,W,&a,1);
        absent[32*W+31]=1;
        ok=ok && JoinPaint_curve_hits_mask(absent,H,W,&a,1);
        fprintf(stderr,"[selftest] join_paint continuous/raster/radius conflicts -> %s\n",ok?"ok":"FAIL");
        if(!ok) fails++;
    }

    Arena_dispose(&arena);
    fprintf(stderr, "=== join_paint selftest %s (%d failure%s) ===\n",
            fails ? "FAILED" : "passed", fails, fails == 1 ? "" : "s");
    return fails ? 3 : 0;
}
