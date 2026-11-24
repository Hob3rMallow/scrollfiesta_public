#include "ribbon_infill.h"
#include "quad_strip.h"
#include "../common/pipeline_constants.h"
#include <math.h>
#include <float.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct RiGrid {
    int w, h, heap_n;
    double z, y0, x0;
    RidgeTrackSampler sample;
    void *context;
    float *ct, *distance, *guide;
    int32_t *parent, *heap, *slot;
    int phase_guard;
    double axis_y, axis_x, phase_mid, phase_min, phase_max;
} RiGrid;

#define RI_TWO_PI 6.283185307179586476925286766559

static double ri_ct(RiGrid *g, int x, int y)
{
    if (x < 0)
        x = 0;
    if (x >= g->w)
        x = g->w - 1;
    if (y < 0)
        y = 0;
    if (y >= g->h)
        y = g->h - 1;
    size_t k = (size_t)y * g->w + x;
    if (g->ct[k] == -2.f)
        return -2.;
    if (g->ct[k] < 0.f) {
        if (g->phase_guard) {
            double phase = atan2(g->x0 + x - g->axis_x, g->y0 + y - g->axis_y);
            phase += RI_TWO_PI * round((g->phase_mid - phase) / RI_TWO_PI);
            if (phase < g->phase_min || phase > g->phase_max) {
                g->ct[k] = -2.f;
                return -2.;
            }
        }
        double value = 0.;
        for (int dz = -1; dz <= 1; dz++) {
            double v = g->sample(g->context, g->z + dz, g->y0 + y, g->x0 + x);
            if (!isfinite(v))
                v = 0.;
            value += (dz == 0 ? 2. : 1.) * v;
        }
        g->ct[k] = (float)(value * .25);
    }
    return g->ct[k];
}

static void ri_up(RiGrid *g, int node)
{
    int at = g->slot[node];
    if (at < 0)
        at = g->heap_n++;
    while (at > 0) {
        int p = (at - 1) / 2, other = g->heap[p];
        if (g->distance[other] <= g->distance[node])
            break;
        g->heap[at] = other;
        g->slot[other] = at;
        at = p;
    }
    g->heap[at] = node;
    g->slot[node] = at;
}

static int ri_pop(RiGrid *g)
{
    int result = g->heap[0], node = g->heap[--g->heap_n], at = 0;
    while (g->heap_n >= 2 && at <= (g->heap_n - 2) / 2) {
        int c = at * 2 + 1;
        if (c + 1 < g->heap_n && g->distance[g->heap[c + 1]] < g->distance[g->heap[c]])
            c++;
        if (g->distance[node] <= g->distance[g->heap[c]])
            break;
        g->heap[at] = g->heap[c];
        g->slot[g->heap[at]] = at;
        at = c;
    }
    if (g->heap_n) {
        g->heap[at] = node;
        g->slot[node] = at;
    }
    g->slot[result] = -2;
    return result;
}

static double ri_cost(double value)
{
    double dark = fmax(0., (QS_INFILL_CT_TARGET - value) / QS_INFILL_CT_TARGET);
    return 1. + QS_INFILL_DARK_COST * dark * dark;
}

/* Fit monotone arc addresses to neighboring measured/CT-supported sites.
 * Re-sampling each row uniformly discards these correspondences and connects
 * different parts of a fold across V, even when every row itself follows CT.
 * Pool-adjacent-violators gives the weighted least-squares monotone fit; a
 * small positive separation prevents coincident synthetic vertices. */
static double *ri_parameters(Arena_T arena, const float *path, const double *arc, size_t count,
                             int steps, const float *reference, const uint8_t *valid)
{
    double length = arc[count - 1], minimum = QS_INFILL_PARAMETER_MIN * length / steps;
    double *result = (double *)ARENA_ALLOC(arena, ((size_t)steps + 1) * sizeof *result);
    double *mean = (double *)ARENA_ALLOC(arena, ((size_t)steps + 1) * sizeof *mean);
    double *weight = (double *)ARENA_ALLOC(arena, ((size_t)steps + 1) * sizeof *weight);
    int *first = (int *)ARENA_ALLOC(arena, ((size_t)steps + 1) * sizeof *first);
    int *last = (int *)ARENA_ALLOC(arena, ((size_t)steps + 1) * sizeof *last);
    int pools = 0;
    result[0] = 0.;
    result[steps] = length;
    if (!QS_INFILL_PARAMETER_NEIGHBOR) {
        for (int i = 1; i < steps; i++)
            result[i] = length * i / steps;
        return result;
    }
    for (int i = 1; i < steps; i++) {
        double wanted = length * i / steps, w = QS_INFILL_PARAMETER_PRIOR;
        if (reference && valid && valid[i]) {
            double best = DBL_MAX;
            for (size_t k = 1; k < count; k++) {
                double dy = (double)path[k * 2] - path[(k - 1) * 2],
                       dx = (double)path[k * 2 + 1] - path[(k - 1) * 2 + 1];
                double ry = (double)reference[(size_t)i * 3 + 1] - path[(k - 1) * 2];
                double rx = (double)reference[(size_t)i * 3 + 2] - path[(k - 1) * 2 + 1];
                double t = fmax(0., fmin(1., (ry * dy + rx * dx) / fmax(1e-12, dy * dy + dx * dx)));
                double d = (ry - t * dy) * (ry - t * dy) + (rx - t * dx) * (rx - t * dx);
                if (d < best) {
                    best = d;
                    wanted = arc[k - 1] + t * (arc[k] - arc[k - 1]);
                }
            }
            if (best <= QS_INFILL_GUIDE_REACH * QS_INFILL_GUIDE_REACH)
                w = 1.;
            else
                wanted = length * i / steps;
        }
        mean[pools] = fmax(0., fmin(length - minimum * steps, wanted - minimum * i));
        weight[pools] = w;
        first[pools] = last[pools] = i;
        pools++;
        while (pools > 1 && mean[pools - 2] > mean[pools - 1]) {
            int a = pools - 2, b = pools - 1;
            mean[a] = (mean[a] * weight[a] + mean[b] * weight[b]) / (weight[a] + weight[b]);
            weight[a] += weight[b];
            last[a] = last[b];
            pools--;
        }
    }
    for (int p = 0; p < pools; p++)
        for (int i = first[p]; i <= last[p]; i++)
            result[i] = mean[p] + minimum * i;
    return result;
}

/* Eight-connected shortest path. Positive length and darkness costs penalize
 * shortcuts through inter-sheet voids. The endpoints, rather than proximity to
 * the cylindrical initializer, specify which continuation is requested. */
static int ri_path(Arena_T arena, RidgeTrackSampler sample, void *context, const float *a,
                   const float *b, int steps, double du, const float *guide, float *target,
                   const float *reference, const uint8_t *reference_valid, double phase_delta,
                   double axis_y, double axis_x, double *length_out)
{
    RiGrid g = {0};
    double chord = hypot((double)b[1] - a[1], (double)b[2] - a[2]);
    double budget = fmax(steps * du, chord) * QS_INFILL_LENGTH_RATIO;
    double margin = fmax(QS_INFILL_MARGIN_MIN, .5 * (budget - chord));
    double x0 = floor(fmin(a[2], b[2]) - margin), y0 = floor(fmin(a[1], b[1]) - margin);
    double wd = ceil(fmax(a[2], b[2]) + margin) - x0 + 1.;
    double hd = ceil(fmax(a[1], b[1]) + margin) - y0 + 1.;
    if (guide) {
        double xmin = fmin(a[2], b[2]), xmax = fmax(a[2], b[2]);
        double ymin = fmin(a[1], b[1]), ymax = fmax(a[1], b[1]);
        for (int i = 0; i <= steps; i++) {
            xmin = fmin(xmin, guide[i * 3 + 2]);
            xmax = fmax(xmax, guide[i * 3 + 2]);
            ymin = fmin(ymin, guide[i * 3 + 1]);
            ymax = fmax(ymax, guide[i * 3 + 1]);
        }
        x0 = floor(xmin - QS_INFILL_GUIDE_REACH);
        y0 = floor(ymin - QS_INFILL_GUIDE_REACH);
        wd = ceil(xmax + QS_INFILL_GUIDE_REACH) - x0 + 1.;
        hd = ceil(ymax + QS_INFILL_GUIDE_REACH) - y0 + 1.;
    }
    if (!isfinite(budget) || wd < 2. || hd < 2. || wd * hd > INT_MAX)
        return 0;
    g.w = (int)wd;
    g.h = (int)hd;
    g.z = .5 * ((double)a[0] + b[0]);
    g.x0 = x0;
    g.y0 = y0;
    g.sample = sample;
    g.context = context;
    if (isfinite(phase_delta)) {
        if (fabs(phase_delta) + 2. * QS_INFILL_PHASE_MARGIN >= RI_TWO_PI)
            return 0;
        double start_phase = atan2((double)a[2] - axis_x, (double)a[1] - axis_y);
        g.phase_guard = 1;
        g.axis_y = axis_y;
        g.axis_x = axis_x;
        g.phase_mid = start_phase + .5 * phase_delta;
        g.phase_min = fmin(start_phase, start_phase + phase_delta) - QS_INFILL_PHASE_MARGIN;
        g.phase_max = fmax(start_phase, start_phase + phase_delta) + QS_INFILL_PHASE_MARGIN;
    }
    size_t n = (size_t)g.w * g.h;
    g.ct = (float *)ARENA_ALLOC(arena, n * sizeof *g.ct);
    g.distance = (float *)ARENA_ALLOC(arena, n * sizeof *g.distance);
    g.parent = (int32_t *)ARENA_ALLOC(arena, n * sizeof *g.parent);
    g.heap = (int32_t *)ARENA_ALLOC(arena, n * sizeof *g.heap);
    g.slot = (int32_t *)ARENA_ALLOC(arena, n * sizeof *g.slot);
    for (size_t k = 0; k < n; k++) {
        g.ct[k] = -1.f;
        g.distance[k] = FLT_MAX;
        g.parent[k] = -1;
        g.slot[k] = -1;
    }
    if (guide) {
        g.guide = (float *)ARENA_ALLOC(arena, n * sizeof *g.guide);
        for (size_t k = 0; k < n; k++)
            g.guide[k] = FLT_MAX;
        int radius = (int)ceil(QS_INFILL_GUIDE_REACH);
        for (int i = 1; i <= steps; i++) {
            const float *p = guide + (i - 1) * 3, *q = guide + i * 3;
            int samples = 1 + (int)ceil(2. * hypot((double)q[1] - p[1], (double)q[2] - p[2]));
            for (int s = 0; s <= samples; s++) {
                double y = p[1] + ((double)q[1] - p[1]) * s / samples - y0;
                double x = p[2] + ((double)q[2] - p[2]) * s / samples - x0;
                int ix = (int)floor(x + .5), iy = (int)floor(y + .5);
                for (int dy = -radius; dy <= radius; dy++)
                    for (int dx = -radius; dx <= radius; dx++) {
                        int xx = ix + dx, yy = iy + dy;
                        if (xx < 0 || yy < 0 || xx >= g.w || yy >= g.h)
                            continue;
                        double d = (xx - x) * (xx - x) + (yy - y) * (yy - y);
                        size_t k = (size_t)yy * g.w + xx;
                        if (d < g.guide[k])
                            g.guide[k] = (float)d;
                    }
            }
        }
    }
    int start = (int)floor(a[1] - y0 + .5) * g.w + (int)floor(a[2] - x0 + .5);
    int end = (int)floor(b[1] - y0 + .5) * g.w + (int)floor(b[2] - x0 + .5);
    RiGrid reverse = g;
    reverse.distance = (float *)ARENA_ALLOC(arena, n * sizeof *reverse.distance);
    reverse.parent = (int32_t *)ARENA_ALLOC(arena, n * sizeof *reverse.parent);
    reverse.heap = (int32_t *)ARENA_ALLOC(arena, n * sizeof *reverse.heap);
    reverse.slot = (int32_t *)ARENA_ALLOC(arena, n * sizeof *reverse.slot);
    for (size_t k = 0; k < n; k++) {
        reverse.distance[k] = FLT_MAX;
        reverse.parent[k] = -1;
        reverse.slot[k] = -1;
    }
    g.distance[start] = 0.f;
    ri_up(&g, start);
    reverse.distance[end] = 0.f;
    ri_up(&reverse, end);
    double best = DBL_MAX;
    int meeting = -1;
    while (g.heap_n && reverse.heap_n) {
        double forward_min = g.distance[g.heap[0]],
               backward_min = reverse.distance[reverse.heap[0]];
        if (forward_min + backward_min >= best)
            break;
        RiGrid *front = forward_min <= backward_min ? &g : &reverse;
        RiGrid *other = front == &g ? &reverse : &g;
        int k = ri_pop(front), y = k / g.w, x = k % g.w;
        double ck = ri_cost(ri_ct(&g, x, y));
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                int xx = x + dx, yy = y + dy;
                if ((dx == 0 && dy == 0) || xx < 0 || yy < 0 || xx >= g.w || yy >= g.h)
                    continue;
                int q = yy * g.w + xx;
                if (front->slot[q] == -2)
                    continue;
                if (g.guide && g.guide[q] > QS_INFILL_GUIDE_REACH * QS_INFILL_GUIDE_REACH &&
                    q != end && q != start)
                    continue;
                double intensity = ri_ct(&g, xx, yy);
                if (intensity < 0.)
                    continue;
                double candidate =
                    front->distance[k] +
                    (dx && dy ? 1.4142135623730951 : 1.) *
                        (.5 * (ck + ri_cost(intensity)) +
                         (g.guide ? .5 * QS_INFILL_GUIDE_WEIGHT *
                                        (fmin(g.guide[q],
                                              QS_INFILL_GUIDE_REACH * QS_INFILL_GUIDE_REACH) +
                                         fmin(g.guide[k],
                                              QS_INFILL_GUIDE_REACH * QS_INFILL_GUIDE_REACH))
                                  : 0.));
                if (candidate < front->distance[q]) {
                    front->distance[q] = (float)candidate;
                    front->parent[q] = k;
                    ri_up(front, q);
                    if (other->distance[q] < FLT_MAX && candidate + other->distance[q] < best) {
                        best = candidate + other->distance[q];
                        meeting = q;
                    }
                }
            }
    }
    if (meeting < 0 || start == end)
        return 0;
    size_t count = 0;
    int at = meeting;
    while (at >= 0 && count < n) {
        g.heap[count++] = at;
        if (at == end)
            break;
        at = reverse.parent[at];
    }
    if (at != end)
        return 0;
    for (size_t k = 0; k < count / 2; k++) {
        int t = g.heap[k];
        g.heap[k] = g.heap[count - 1 - k];
        g.heap[count - 1 - k] = t;
    }
    at = g.parent[meeting];
    if (meeting == start)
        at = start;
    else
        while (at >= 0 && count < n) {
            g.heap[count++] = at;
            if (at == start)
                break;
            at = g.parent[at];
        }
    if (at != start || count < 2)
        return 0;
    /* Reuse released search storage for the ordered polyline and arc length. */
    double *arc = (double *)ARENA_ALLOC(arena, count * sizeof *arc);
    float *path = (float *)ARENA_ALLOC(arena, count * 2 * sizeof *path);
    double length = 0., dark_length = 0., dark_run = 0., max_dark_run = 0., max_dark_end = 0.;
    for (size_t k = 0; k < count; k++) {
        int node = g.heap[count - 1 - k];
        double y = y0 + node / g.w, x = x0 + node % g.w;
        if (k == 0) {
            y = a[1];
            x = a[2];
        }
        if (k + 1 == count) {
            y = b[1];
            x = b[2];
        }
        path[k * 2] = (float)y;
        path[k * 2 + 1] = (float)x;
        double edge = k ? hypot(y - path[(k - 1) * 2], x - path[(k - 1) * 2 + 1]) : 0.;
        length += edge;
        arc[k] = length;
    }
    for (size_t k = 1; k < count; k++) {
        int node = g.heap[count - 1 - k];
        double edge = arc[k] - arc[k - 1];
        double intensity = ri_ct(&g, node % g.w, node / g.w);
        if (intensity < QS_INFILL_CT_MIN)
            dark_length += edge;
        /* Weak fibres are still paper. The no-crossing gate measures void,
         * separately from the fraction supported by a bright CT ridge. */
        if (intensity < QS_DARK_U8) {
            /* Source anchors have a measured uncertainty envelope. Darkness
             * inside it must not reject an otherwise supported continuation. */
            if (arc[k] > QS_METRIC_SOURCE_MAX_VOX && length - arc[k] > QS_METRIC_SOURCE_MAX_VOX)
                dark_run += edge;
            if (dark_run > max_dark_run) {
                max_dark_run = dark_run;
                max_dark_end = arc[k];
            }
        } else
            dark_run = 0.;
    }
    if (length > budget || length < 1e-6 || dark_length > QS_INFILL_DARK_FRACTION * length ||
        max_dark_run > QS_INFILL_DARK_RUN) {
        fprintf(stderr,
                "[infill] refused z=%.2f span=%d length=%.1f/%.1f dark=%.3f run=%.2f at %.1f\n",
                g.z, steps, length, budget, dark_length / fmax(1e-9, length), max_dark_run,
                max_dark_end);
        return 0;
    }
    if (g.phase_guard) {
        double first_angle = atan2((double)path[1] - axis_x, (double)path[0] - axis_y);
        double previous = first_angle, change = 0.;
        for (size_t k = 1; k < count; k++) {
            double angle = atan2((double)path[k * 2 + 1] - axis_x, (double)path[k * 2] - axis_y);
            change += remainder(angle - previous, RI_TWO_PI);
            previous = angle;
        }
        if (fabs(change - phase_delta) > 0.5 * RI_TWO_PI)
            return 0;
    }
    double *parameter = ri_parameters(arena, path, arc, count, steps, reference, reference_valid);
    size_t k = 1;
    for (int i = 1; i < steps; i++) {
        double distance = parameter[i];
        while (k + 1 < count && arc[k] < distance)
            k++;
        double t = (distance - arc[k - 1]) / fmax(1e-9, arc[k] - arc[k - 1]);
        target[i * 3] = (float)((1. - (double)i / steps) * a[0] + ((double)i / steps) * b[0]);
        target[i * 3 + 1] = (float)((1. - t) * path[(k - 1) * 2] + t * path[k * 2]);
        target[i * 3 + 2] = (float)((1. - t) * path[(k - 1) * 2 + 1] + t * path[k * 2 + 1]);
    }
    *length_out = length;
    return 1;
}

static int ri_continue(RidgeTrackSampler sample, void *context, const float *pos,
                       const uint8_t *known, size_t cell, size_t ref, int width, float target[3])
{
    size_t row = ref / (size_t)width * (size_t)width, left = ref, right = ref;
    for (int d = 1; d <= QS_INFILL_TANGENT_REACH; d++) {
        if (left == ref && ref >= row + (size_t)d && known[ref - d])
            left = ref - d;
        if (right == ref && ref + (size_t)d < row + (size_t)width && known[ref + d])
            right = ref + d;
    }
    if (left == right)
        return 0;
    double ty = (double)pos[right * 3 + 1] - pos[left * 3 + 1],
           tx = (double)pos[right * 3 + 2] - pos[left * 3 + 2];
    double length = hypot(ty, tx);
    if (length < 1e-6)
        return 0;
    ty /= length;
    tx /= length;
    double best = DBL_MAX, best_value = 0., best_offset = 0.;
    int reach = (int)floor(QS_INFILL_GUIDE_REACH / QS_INFILL_CONTINUE_STEP);
    for (int k = -reach; k <= reach; k++) {
        double offset = k * QS_INFILL_CONTINUE_STEP;
        double y = pos[ref * 3 + 1] + offset * tx, x = pos[ref * 3 + 2] - offset * ty, value = 0.;
        for (int dz = -1; dz <= 1; dz++)
            for (int tangent = -1; tangent <= 1; tangent++) {
                double v = sample(context, pos[cell * 3] + dz, y + tangent * ty, x + tangent * tx);
                if (!isfinite(v))
                    v = 0.;
                value += (dz == 0 ? 2. : 1.) * (tangent == 0 ? 2. : 1.) * v / 16.;
            }
        double cost = ri_cost(value) + QS_INFILL_CONTINUE_PRIOR * offset * offset;
        if (cost < best) {
            best = cost;
            best_value = value;
            best_offset = offset;
        }
    }
    if (best_value < QS_INFILL_CT_MIN)
        return 0;
    target[0] = pos[cell * 3];
    target[1] = (float)(pos[ref * 3 + 1] + best_offset * tx);
    target[2] = (float)(pos[ref * 3 + 2] - best_offset * ty);
    return 1;
}

static int ri_project_row(const RibbonInfillConstraint *c, size_t v, int32_t hint,
                          const double point[3], double result[3])
{
    size_t row = v / (size_t)c->width * (size_t)c->width;
    int begin = hint - QS_INFILL_PROJECT_WINDOW, end = hint + QS_INFILL_PROJECT_WINDOW;
    if (begin < (int)row)
        begin = (int)row;
    if (end > (int)(row + c->width - 2))
        end = (int)(row + c->width - 2);
    double best = DBL_MAX;
    int selected = (int)v;
    for (int k = 0; k < 3; k++)
        result[k] = c->reference[v * 3 + k];
    for (int i = begin; i <= end; i++)
        if (c->known[i] && c->known[i + 1] && (!c->segments || c->segments[i])) {
            const float *a = c->reference + (size_t)i * 3, *b = a + 3;
            double dy = (double)b[1] - a[1], dx = (double)b[2] - a[2];
            double ry = point[1] - a[1], rx = point[2] - a[2];
            double t = fmax(0., fmin(1., (ry * dy + rx * dx) / fmax(1e-12, dy * dy + dx * dx)));
            double y = a[1] + t * dy, x = a[2] + t * dx,
                   d = (y - point[1]) * (y - point[1]) + (x - point[2]) * (x - point[2]);
            if (d < best) {
                best = d;
                result[1] = y;
                result[2] = x;
                selected = i;
            }
        }
    result[0] = point[0];
    return selected;
}

void RibbonInfill_project(void *context, const double *current, double *candidate, size_t n)
{
    RibbonInfillConstraint *c = (RibbonInfillConstraint *)context;
    int index;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (index = 0; index < (int)n; index++)
        if (c->supported[index]) {
            size_t i = (size_t)index;
            double on_curve[3], proposal[3];
            int at = ri_project_row(c, i, c->hint[i], current + i * 3, on_curve);
            c->hint[i] = at;
            double d = hypot(candidate[i * 3 + 1] - current[i * 3 + 1],
                             candidate[i * 3 + 2] - current[i * 3 + 2]);
            double scale = d > c->step ? c->step / d : 1.;
            for (int k = 0; k < 3; k++)
                proposal[k] =
                    current[i * 3 + k] + scale * (candidate[i * 3 + k] - current[i * 3 + k]);
            ri_project_row(c, i, at, proposal, on_curve);
            for (int k = 0; k < 3; k++)
                candidate[i * 3 + k] = on_curve[k];
        }
}

int RibbonInfill_solve(Arena_T arena, RidgeTrackSampler sample, void *context, float *pos,
                       const uint8_t *observed, const int32_t *material, const float *phase,
                       double axis_y, double axis_x, int height, int width, double du,
                       uint8_t *supported, RibbonInfillReport *report)
{
    RibbonInfillReport local = {0};
    if (!report)
        report = &local;
    memset(report, 0, sizeof *report);
    if (!arena || !sample || !pos || !observed || !supported || height < 1 || width < 1 ||
        !(du > 0.))
        return -1;
    if ((size_t)height * (size_t)width > SIZE_MAX / (3 * sizeof *pos))
        return -1;
    memset(supported, 0, (size_t)height * width);
    size_t cells = (size_t)height * width;
    uint8_t *anchors = (uint8_t *)ARENA_ALLOC(arena, cells);
    int32_t *labels = (int32_t *)ARENA_ALLOC(arena, cells * sizeof *labels);
    memcpy(anchors, observed, cells);
    for (size_t c = 0; c < cells; c++)
        labels[c] = material ? material[c] : 0;
    for (int j = 0; j < height; j++) {
        for (int i = 0; QS_INFILL_CONTINUE_ENABLE && i < width; i++) {
            size_t c = (size_t)j * width + i, ref = c;
            if (observed[c])
                continue;
            if (j > 0 && observed[c - width])
                ref = c - width;
            else if (j + 1 < height && observed[c + width])
                ref = c + width;
            else if (j > 0 && anchors[c - width])
                ref = c - width;
            if (ref == c || labels[ref] < 0)
                continue;
            float target[3];
            if (!ri_continue(sample, context, pos, anchors, c, ref, width, target))
                continue;
            if (phase) {
                double theta = atan2((double)target[2] - axis_x, (double)target[1] - axis_y);
                if (!isfinite(phase[c]) ||
                    fabs(remainder(theta - phase[c], RI_TWO_PI)) > QS_INFILL_PHASE_MARGIN)
                    continue;
            }
            double old = sample(context, pos[c * 3], pos[c * 3 + 1], pos[c * 3 + 2]);
            double next = sample(context, target[0], target[1], target[2]);
            double move =
                hypot((double)target[1] - pos[c * 3 + 1], (double)target[2] - pos[c * 3 + 2]);
            if (move > report->maximum_move)
                report->maximum_move = move;
            report->cells++;
            report->continued_cells++;
            report->on_before += old >= QS_INFILL_CT_MIN;
            report->on_after += next >= QS_INFILL_CT_MIN;
            memcpy(pos + c * 3, target, sizeof target);
            anchors[c] = 1;
            supported[c] = 1;
            labels[c] = labels[ref];
        }
        int left = -1;
        for (int i = 0; i < width; i++) {
            size_t c = (size_t)j * width + i;
            if (!anchors[c])
                continue;
            if (left >= 0 && i > left + 1) {
                size_t l = (size_t)j * width + left;
                int steps = i - left;
                report->attempted++;
                if (labels[l] < 0 || labels[l] != labels[c]) {
                    report->rejected_material++;
                    left = i;
                    continue;
                }
                Arena_Mark mark = Arena_save(arena);
                float *target =
                    (float *)ARENA_ALLOC(arena, (size_t)(steps + 1) * 3 * sizeof *target);
                const float *guide = NULL;
                float *reference =
                    (float *)ARENA_ALLOC(arena, ((size_t)steps + 1) * 3 * sizeof *reference);
                uint8_t *reference_valid = (uint8_t *)ARENA_CALLOC(arena, (size_t)steps + 1, 1);
                for (int k = 0; k <= steps; k++) {
                    size_t at = l + k, ref = at;
                    if (j > 0 && anchors[at - width]) {
                        ref = at - width;
                        reference_valid[k] = 1;
                    } else if (j + 1 < height && observed[at + width]) {
                        ref = at + width;
                        reference_valid[k] = 1;
                    }
                    memcpy(reference + (size_t)k * 3, pos + ref * 3, 3 * sizeof *reference);
                }
                if (j > 0) {
                    size_t previous = l - (size_t)width;
                    int complete = 1;
                    for (int k = 0; k <= steps; k++)
                        if (!anchors[previous + k]) {
                            complete = 0;
                            break;
                        }
                    if (complete) {
                        guide = pos + previous * 3;
                        report->guided++;
                    }
                }
                double length = 0.;
                if (ri_path(arena, sample, context, pos + l * 3, pos + c * 3, steps, du, guide,
                            target, reference, reference_valid,
                            phase ? (double)phase[c] - phase[l] : NAN, axis_y, axis_x, &length)) {
                    report->accepted++;
                    report->cells += (size_t)steps - 1;
                    report->length_sum += length;
                    for (int k = 1; k < steps; k++) {
                        size_t v = l + k;
                        double old = sample(context, pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]);
                        double next =
                            sample(context, target[k * 3], target[k * 3 + 1], target[k * 3 + 2]);
                        double move = hypot((double)target[k * 3 + 1] - pos[v * 3 + 1],
                                            (double)target[k * 3 + 2] - pos[v * 3 + 2]);
                        report->on_before += old >= QS_INFILL_CT_MIN;
                        report->on_after += next >= QS_INFILL_CT_MIN;
                        if (move > report->maximum_move)
                            report->maximum_move = move;
                        memcpy(pos + v * 3, target + k * 3, 3 * sizeof *pos);
                        supported[v] = 1;
                        anchors[v] = 1;
                        labels[v] = labels[l];
                    }
                } else
                    report->rejected_ct++;
                Arena_restore(arena, mark);
            }
            left = i;
        }
        if (j % 32 == 0)
            fprintf(stderr, "[infill] row %d/%d: %zu/%zu intervals, %zu cells\n", j + 1, height,
                    report->accepted, report->attempted, report->cells);
    }
    fprintf(stderr,
            "[infill] CT paths %zu/%zu (%zu guided); cells %zu (%zu continued); CT support %zu -> "
            "%zu; maximum "
            "move %.3f vox\n",
            report->accepted, report->attempted, report->guided, report->cells,
            report->continued_cells, report->on_before, report->on_after, report->maximum_move);
    return 0;
}

static double ri_distance2(const float *p, const float *q)
{
    double a = (double)p[0] - q[0], b = (double)p[1] - q[1], c = (double)p[2] - q[2];
    return a * a + b * b + c * c;
}

typedef struct RiMatchCost {
    double energy, distance;
    int missing;
    uint8_t legal;
} RiMatchCost;

static int ri_match_better(int missing, double energy, const RiMatchCost *best)
{
    return missing < best->missing || (missing == best->missing && energy < best->energy);
}

static int ri_edge_legal(const float *p, const uint8_t *keep, const int32_t *material, size_t a,
                         size_t b)
{
    return keep[a] && keep[b] &&
           (!material || material[a] < 0 || material[b] < 0 || material[a] == material[b]) &&
           ri_distance2(p + a * 3, p + b * 3) <= QS_WRAP_GATE_VOX * QS_WRAP_GATE_VOX;
}

size_t RibbonInfill_stitch(Arena_T arena, const float *positions, const uint8_t *keep,
                           const int32_t *material, int height, int width, int32_t *triangles)
{
    if (!arena || !positions || !keep || !triangles || height < 2 || width < 2)
        return 0;
    const int band = width - 1 < QS_INFILL_STITCH_BAND ? width - 1 : QS_INFILL_STITCH_BAND;
    const int stride = 2 * band + 1;
    Arena_Mark mark = Arena_save(arena);
    RiMatchCost *previous = ARENA_ALLOC(arena, (size_t)stride * sizeof *previous);
    RiMatchCost *current = ARENA_ALLOC(arena, (size_t)stride * sizeof *current);
    uint8_t *upper_edge = ARENA_ALLOC(arena, (size_t)width),
            *lower_edge = ARENA_ALLOC(arena, (size_t)width);
    uint8_t *trace = (uint8_t *)ARENA_ALLOC(arena, (size_t)width * stride);
    size_t count = 0, shifted = 0;
    int maximum_shift = 0;
    for (int row = 0; row + 1 < height; row++) {
        size_t upper = (size_t)row * width, lower = upper + width;
        for (int a = 0; a + 1 < width; a++) {
            upper_edge[a] =
                (uint8_t)ri_edge_legal(positions, keep, material, upper + a, upper + a + 1);
            lower_edge[a] =
                (uint8_t)ri_edge_legal(positions, keep, material, lower + a, lower + a + 1);
        }
        RiMatchCost unreachable = {DBL_MAX / 4., DBL_MAX / 4., INT_MAX / 4, 0};
        for (int k = 0; k < stride; k++)
            previous[k] = unreachable;
        for (int a = 0; a < width; a++) {
            for (int k = 0; k < stride; k++)
                current[k] = unreachable;
            int lo = a - band > 0 ? a - band : 0, hi = a + band < width ? a + band : width - 1;
            for (int b = lo; b <= hi; b++) {
                int k = b - a + band;
                size_t u = upper + a, v = lower + b;
                double distance = ri_distance2(positions + u * 3, positions + v * 3),
                       rung = distance;
                uint8_t legal = (uint8_t)(keep[u] && keep[v] &&
                                          distance <= QS_WRAP_GATE_VOX * QS_WRAP_GATE_VOX &&
                                          (!material || material[u] < 0 || material[v] < 0 ||
                                           material[u] == material[v]));
                if (!isfinite(rung))
                    rung = QS_INFILL_STITCH_MISS_COST;
                rung = fmin(rung, QS_INFILL_STITCH_MISS_COST);
                if (material && material[u] >= 0 && material[v] >= 0 && material[u] != material[v])
                    rung = QS_INFILL_STITCH_MISS_COST;
                /* Unknown perimeter samples carry no correspondence evidence.
                 * A tiny order prior makes their otherwise tied route stable. */
                if (!keep[u] || !keep[v])
                    rung = (double)(a - b) * (a - b) / width + 1.;
                RiMatchCost best = unreachable;
                uint8_t step = 0;
                if (a == 0 && b == 0) {
                    best.energy = 0.;
                    best.missing = 0;
                }
                if (a > 0 && b > 0) {
                    int left = k > 0 && current[k - 1].legal,
                        up = k + 1 < stride && previous[k + 1].legal;
                    int main_miss = 2 - (upper_edge[a - 1] && left && previous[k].legal) -
                                    (lower_edge[b - 1] && left && legal);
                    int alt_miss = 2 - (upper_edge[a - 1] && up && legal) -
                                   (lower_edge[b - 1] && up && previous[k].legal);
                    step = (uint8_t)(alt_miss < main_miss ? 4 : 3);
                    if (alt_miss == main_miss && k + 1 < stride && k > 0 &&
                        previous[k + 1].distance < current[k - 1].distance)
                        step = 4;
                    best.missing = previous[k].missing + (step == 4 ? alt_miss : main_miss);
                    best.energy = previous[k].energy + 2. * rung;
                }
                if (a > 0 && k + 1 < stride) {
                    int missing = previous[k + 1].missing +
                                  !(upper_edge[a - 1] && legal && previous[k + 1].legal);
                    double energy = previous[k + 1].energy + rung + QS_INFILL_STITCH_FAN_COST;
                    if (ri_match_better(missing, energy, &best)) {
                        best.missing = missing;
                        best.energy = energy;
                        step = 1;
                    }
                }
                if (b > 0 && k > 0) {
                    int missing = current[k - 1].missing +
                                  !(lower_edge[b - 1] && legal && current[k - 1].legal);
                    double energy = current[k - 1].energy + rung + QS_INFILL_STITCH_FAN_COST;
                    if (ri_match_better(missing, energy, &best)) {
                        best.missing = missing;
                        best.energy = energy;
                        step = 2;
                    }
                }
                best.distance = distance;
                best.legal = legal;
                current[k] = best;
                trace[(size_t)a * stride + k] = step;
            }
            RiMatchCost *swap = previous;
            previous = current;
            current = swap;
        }
        int a = width - 1, b = width - 1;
        while (a > 0 || b > 0) {
            int k = b - a + band;
            uint8_t step = trace[(size_t)a * stride + k];
            int32_t u = (int32_t)(upper + a), v = (int32_t)(lower + b);
            int shift = abs(a - b);
            if (shift > maximum_shift)
                maximum_shift = shift;
            shifted += shift > 0;
            if (step == 3 || step == 4) {
                /* The DP first maximizes the number of legal faces, then
                 * minimizes geometric mismatch. Proximity alone can prefer
                 * a path through a hole and needlessly discard valid paper. */
                if (step == 4) {
                    triangles[count * 3] = u - 1;
                    triangles[count * 3 + 1] = u;
                    triangles[count * 3 + 2] = v;
                    count++;
                    triangles[count * 3] = u - 1;
                    triangles[count * 3 + 1] = v;
                    triangles[count * 3 + 2] = v - 1;
                    count++;
                } else {
                    triangles[count * 3] = u - 1;
                    triangles[count * 3 + 1] = u;
                    triangles[count * 3 + 2] = v - 1;
                    count++;
                    triangles[count * 3] = u;
                    triangles[count * 3 + 1] = v;
                    triangles[count * 3 + 2] = v - 1;
                    count++;
                }
                a--;
                b--;
            } else if (step == 1) {
                triangles[count * 3] = u - 1;
                triangles[count * 3 + 1] = u;
                triangles[count * 3 + 2] = v;
                count++;
                a--;
            } else if (step == 2) {
                triangles[count * 3] = u;
                triangles[count * 3 + 1] = v;
                triangles[count * 3 + 2] = v - 1;
                count++;
                b--;
            } else {
                fprintf(stderr, "[infill] invalid row correspondence at %d,%d\n", a, b);
                Arena_restore(arena, mark);
                return 0;
            }
        }
    }
    fprintf(stderr,
            "[infill] row correspondence: %zu triangles, %zu shifted rungs, maximum %d columns\n",
            count, shifted, maximum_shift);
    Arena_restore(arena, mark);
    return count;
}

static double ri_test_sample(void *context, double z, double y, double x)
{
    if (context == (void *)1)
        return 0.;
    if (context == (void *)4)
        return fabs(hypot(y, x) - 20.) < 1.3 ? 220. : 10.;
    if (context == (void *)3) {
        double d = fmin(hypot(fmax(0., fmax(-x, x - 20.)), y),
                        hypot(fmax(0., fmax(-x, x - 20.)), y - 20.));
        d = fmin(d, hypot(x - 20., fmax(0., fmax(-y, y - 20.))));
        return d < 1.2 ? 220. : 10.;
    }
    double curve = 8. * sin(x * .07853981633974483) + .3 * z;
    if (context == (void *)2 && fabs(y - curve - 10.) < 1.2)
        return 240.;
    if (context == (void *)5 && x >= 20. && x <= 23. && fabs(y - curve) < 1.2)
        return 55.;
    return fabs(y - curve) < 1.2 ? 220. : 10.;
}

int RibbonInfill_selftest(void)
{
    enum { N = 41 };
    float pos[N * 3] = {0}, saved[N * 3];
    uint8_t obs[N] = {0}, supported[N] = {0};
    int32_t mat[N] = {0};
    for (int i = 0; i < N; i++)
        pos[i * 3 + 2] = (float)i;
    obs[0] = obs[N - 1] = 1;
    memcpy(saved, pos, sizeof pos);
    Arena_T arena = Arena_new();
    RibbonInfillReport r;
    int fail = RibbonInfill_solve(arena, ri_test_sample, NULL, pos, obs, mat, NULL, 0., 0., 1, N,
                                  1., supported, &r) != 0;
    if (r.accepted != 1 || r.cells != N - 2 || pos[20 * 3 + 1] < 6. ||
        memcmp(pos, saved, 3 * sizeof(float)) ||
        memcmp(pos + (N - 1) * 3, saved + (N - 1) * 3, 3 * sizeof(float)))
        fail++;
    memcpy(pos, saved, sizeof pos);
    RibbonInfill_solve(arena, ri_test_sample, (void *)5, pos, obs, mat, NULL, 0., 0., 1, N, 1.,
                       supported, &r);
    if (r.accepted != 1 || pos[20 * 3 + 1] < 6.)
        fail++;
    memcpy(pos, saved, sizeof pos);
    mat[N - 1] = 1;
    RibbonInfill_solve(arena, ri_test_sample, NULL, pos, obs, mat, NULL, 0., 0., 1, N, 1.,
                       supported, &r);
    if (r.accepted || r.rejected_material != 1 || memcmp(pos, saved, sizeof pos))
        fail++;
    mat[N - 1] = 0;
    RibbonInfill_solve(arena, ri_test_sample, (void *)1, pos, obs, mat, NULL, 0., 0., 1, N, 1.,
                       supported, &r);
    if (r.accepted || memcmp(pos, saved, sizeof pos))
        fail++;
    for (int i = 0; i < N; i++) {
        pos[i * 3] = 0.f;
        pos[i * 3 + 1] = .5f * i;
        pos[i * 3 + 2] = 0.f;
    }
    RibbonInfill_solve(arena, ri_test_sample, (void *)3, pos, obs, mat, NULL, 0., 0., 1, N, 1.,
                       supported, &r);
    if (r.accepted != 1 || pos[20 * 3 + 2] < 18. || r.on_after < 35)
        fail++;
    {
        enum { H = 5 };
        float surface[H * N * 3] = {0};
        uint8_t known[H * N] = {0}, tracked[H * N] = {0};
        for (int j = 0; j < H; j++)
            for (int i = 0; i < N; i++) {
                size_t k = (size_t)j * N + i;
                surface[k * 3] = (float)j;
                surface[k * 3 + 1] = (float)(.3 * j);
                surface[k * 3 + 2] = (float)i;
                known[k] = (uint8_t)(i == 0 || i == N - 1);
            }
        RibbonInfill_solve(arena, ri_test_sample, (void *)2, surface, known, NULL, NULL, 0., 0., H,
                           N, 1., tracked, &r);
        if (r.cells != H * (N - 2))
            fail++;
        for (int j = 0; j < H; j++)
            for (int i = 0; i < N; i++) {
                size_t k = (size_t)j * N + i;
                double expected = 8. * sin(surface[k * 3 + 2] * .07853981633974483) + .3 * j;
                if (fabs(surface[k * 3 + 1] - expected) > 1.8)
                    fail++;
                if (known[k] &&
                    (surface[k * 3] != (float)j || surface[k * 3 + 1] != (float)(.3 * j) ||
                     surface[k * 3 + 2] != (float)i))
                    fail++;
                if (j && hypot((double)surface[k * 3 + 1] - surface[(k - N) * 3 + 1],
                               (double)surface[k * 3 + 2] - surface[(k - N) * 3 + 2]) > 2.)
                    fail++;
            }
    }
    {
        enum { M = 61 };
        float circle[M * 3] = {0}, phase[M];
        uint8_t known[M] = {0}, tracked[M] = {0};
        for (int i = 0; i < M; i++) {
            double angle = -2.4 + 4.8 * i / (M - 1);
            circle[i * 3 + 1] = (float)(20. * cos(angle));
            circle[i * 3 + 2] = (float)(20. * sin(angle));
            phase[i] = (float)angle;
            known[i] = (uint8_t)(i == 0 || i == M - 1);
        }
        RibbonInfill_solve(arena, ri_test_sample, (void *)4, circle, known, NULL, phase, 0., 0., 1,
                           M, 2., tracked, &r);
        if (r.accepted != 1 || circle[(M / 2) * 3 + 1] < 18.)
            fail++;
    }
    {
        /* The observed row has nonuniform material coordinates. Uniform
         * arclength per row would create >10-voxel V edges through this fold. */
        enum { H = 3 };
        float surface[H * N * 3] = {0};
        uint8_t known[H * N] = {0}, tracked[H * N] = {0};
        for (int j = 0; j < H; j++)
            for (int i = 0; i < N; i++) {
                size_t k = (size_t)j * N + i;
                double x = 40. * i * i / ((N - 1.) * (N - 1.));
                surface[k * 3] = (float)j;
                surface[k * 3 + 1] = (float)(8. * sin(x * .07853981633974483) + .3 * j);
                surface[k * 3 + 2] = (float)x;
                known[k] = (uint8_t)(j == 0 || i == 0 || i == N - 1);
            }
        RibbonInfill_solve(arena, ri_test_sample, NULL, surface, known, NULL, NULL, 0., 0., H, N,
                           1., tracked, &r);
        if (r.cells != (H - 1) * (N - 2))
            fail++;
        uint8_t keep[H * N];
        int32_t triangles[2 * (H - 1) * (N - 1) * 3];
        memset(keep, 1, sizeof keep);
        size_t count = RibbonInfill_stitch(arena, surface, keep, NULL, H, N, triangles);
        if (count != 2 * (H - 1) * (N - 1))
            fail++;
        for (size_t t = 0; t < count; t++)
            for (int e = 0; e < 3; e++)
                if (ri_distance2(surface + (size_t)triangles[t * 3 + e] * 3,
                                 surface + (size_t)triangles[t * 3 + (e + 1) % 3] * 3) > 36.)
                    fail++;
    }
    {
        enum { H = 3, W = 21, V = H * W };
        float reference[V * 3], work[V * 3], uv[V * 2];
        uint8_t known[V], synthetic[V];
        int32_t hint[V];
        for (int j = 0; j < H; j++)
            for (int i = 0; i < W; i++) {
                size_t c = (size_t)j * W + i;
                reference[c * 3] = (float)(2 * j);
                reference[c * 3 + 1] = 0.f;
                reference[c * 3 + 2] = (float)(2 * i + .8 * sin((double)i));
                memcpy(work + c * 3, reference + c * 3, 3 * sizeof(float));
                synthetic[c] = (uint8_t)(i > 0 && i + 1 < W);
                known[c] = 1;
                hint[c] = (int32_t)c;
                if (synthetic[c])
                    work[c * 3 + 1] = .5f;
                uv[c * 2] = (float)(2 * i);
                uv[c * 2 + 1] = (float)(2 * j);
            }
        RibbonInfillConstraint constraint = {reference, synthetic, known, hint, W, 2.};
        QuadStripArapOpts options;
        QuadStripArapStats stats;
        QuadStripArap_defaults(&options);
        options.max_iterations = 50;
        options.source_weight = .25;
        options.fill_weight = .001;
        options.maximum_source_displacement = .1;
        options.preserve_axial = 1;
        options.verbose = 0;
        options.project_candidate = RibbonInfill_project;
        options.project_context = &constraint;
        if (QuadStrip_metric_arap(work, uv, synthetic, H, W, &options, &stats) != 0)
            fail++;
        if (stats.final_edge_log_rms > .5 * stats.initial_edge_log_rms)
            fail++;
        double tangential_move = 0.;
        for (size_t c = 0; c < V; c++) {
            if (synthetic[c]) {
                if (fabs(work[c * 3 + 1]) > .01)
                    fail++;
                tangential_move =
                    fmax(tangential_move, fabs((double)work[c * 3 + 2] - reference[c * 3 + 2]));
            } else if (hypot((double)work[c * 3 + 1] - reference[c * 3 + 1],
                             (double)work[c * 3 + 2] - reference[c * 3 + 2]) > .1001)
                fail++;
        }
        if (tangential_move < .2)
            fail++;
    }
    {
        enum { H = 3, W = 65, V = H * W };
        float points[V * 3];
        uint8_t keep[V];
        int32_t triangles[2 * (H - 1) * (W - 1) * 3];
        for (int pitch = 2; pitch <= 5; pitch += 3) {
            for (int row = 0; row < H; row++)
                for (int col = 0; col < W; col++) {
                    int c = row * W + col;
                    keep[c] = 1;
                    points[c * 3] = (float)(row * 2);
                    points[c * 3 + 1] = 0.f;
                    points[c * 3 + 2] =
                        (float)(pitch * (double)col +
                                (row == 1 ? 12. * sin(3.141592653589793 * col / (W - 1)) : 0.));
                }
            size_t count = RibbonInfill_stitch(arena, points, keep, NULL, H, W, triangles);
            if (count != 2 * (H - 1) * (W - 1))
                fail++;
            for (size_t t = 0; t < count; t++) {
                int a = triangles[t * 3], b = triangles[t * 3 + 1], c = triangles[t * 3 + 2];
                int signed_uv =
                    (b % W - a % W) * (c / W - a / W) - (b / W - a / W) * (c % W - a % W);
                if (signed_uv <= 0)
                    fail++;
                if (ri_distance2(points + a * 3, points + b * 3) > 36. ||
                    ri_distance2(points + a * 3, points + c * 3) > 36. ||
                    ri_distance2(points + b * 3, points + c * 3) > 36.)
                    fail++;
            }
        }
    }
    Arena_dispose(&arena);
    fprintf(stderr, "RibbonInfill_selftest: %s\n", fail ? "FAIL" : "PASS");
    return fail ? -1 : 0;
}

static double ri_zarr_sample(void *context, double z, double y, double x)
{
    return ZarrU8_sample((ZarrU8 *)context, z, y, x);
}

int RibbonInfill_trace_zarr(const char *raw, const double a[3], const double b[3], int steps,
                            double du, const char *csv_path)
{
    if (steps < 2 || steps == INT_MAX || !raw || !a || !b || !csv_path)
        return -1;
    ZarrU8 volume;
    Arena_T arena = Arena_new();
    RibbonInfillReport report;
    if (!arena)
        return -1;
    if (ZarrU8_open(&volume, raw) != 0) {
        Arena_dispose(&arena);
        return -1;
    }
    size_t n = (size_t)steps + 1;
    float *pos = (float *)ARENA_ALLOC(arena, n * 3 * sizeof *pos);
    uint8_t *observed = (uint8_t *)ARENA_CALLOC(arena, n, 1);
    uint8_t *supported = (uint8_t *)ARENA_CALLOC(arena, n, 1);
    for (int i = 0; i <= steps; i++)
        for (int d = 0; d < 3; d++)
            pos[(size_t)i * 3 + d] = (float)(a[d] + (b[d] - a[d]) * i / steps);
    observed[0] = observed[steps] = 1;
    int rc = RibbonInfill_solve(arena, ri_zarr_sample, &volume, pos, observed, NULL, NULL, 0., 0.,
                                1, steps + 1, du, supported, &report);
    FILE *file = fopen(csv_path, "w");
    if (!file)
        rc = -1;
    else {
        fprintf(file, "i,z,y,x,ct_supported,ct\n");
        for (int i = 0; i <= steps; i++)
            fprintf(file, "%d,%.6f,%.6f,%.6f,%d,%.3f\n", i, pos[i * 3], pos[i * 3 + 1],
                    pos[i * 3 + 2], supported[i],
                    ri_zarr_sample(&volume, pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]));
        if (fclose(file) != 0)
            rc = -1;
    }
    ZarrU8_close(&volume);
    Arena_dispose(&arena);
    return rc;
}
