#include "ribbon_metric.h"
#include "slim_refine.h"
#include "sparse_solve.h"
#include "../common/uv_guard.h"
#include "../common/union_find.h"
#include "../common/metric_cone.h"
#include "../common/ves_platform.h"
#include "../common/pipeline_constants.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ribbon_metric_seed.inc"
#include "ribbon_metric_attach.inc"

static double rm_det(const double *u, const int32_t *f)
{
    const double *a = u + 2 * (size_t)f[0], *b = u + 2 * (size_t)f[1], *c = u + 2 * (size_t)f[2];
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

/* Absolute physical metric, without the per-sheet median normalization that
 * can make a uniformly compressed sheet appear distortion-free. */
static void rm_measure(const float *p, const double *uv, const int32_t *faces, size_t nf,
                       double *physical_area, double *uv_area, double *outside, double *energy,
                       double *anisotropy)
{
    double total = 0.0, flat = 0.0, bad = 0.0, distortion = 0.0, qc = 0.0;
    for (size_t t = 0; t < nf; t++) {
        size_t a = (size_t)faces[3 * t], b = (size_t)faces[3 * t + 1], c = (size_t)faces[3 * t + 2];
        double d1[2] = {uv[2 * b] - uv[2 * a], uv[2 * b + 1] - uv[2 * a + 1]};
        double d2[2] = {uv[2 * c] - uv[2 * a], uv[2 * c + 1] - uv[2 * a + 1]};
        double det = d1[0] * d2[1] - d1[1] * d2[0], aa = 0.0, bb = 0.0, ab = 0.0;
        for (int k = 0; k < 3; k++) {
            double e = (double)p[3 * b + k] - p[3 * a + k], g = (double)p[3 * c + k] - p[3 * a + k];
            double u = (e * d2[1] - g * d1[1]) / det, v = (g * d1[0] - e * d2[0]) / det;
            aa += u * u;
            bb += v * v;
            ab += u * v;
        }
        double hi2 = 0.5 * (aa + bb + sqrt((aa - bb) * (aa - bb) + 4.0 * ab * ab));
        double gram = fmax(0.0, aa * bb - ab * ab), lo2 = hi2 > 0.0 ? gram / hi2 : 0.0;
        double area = 0.5 * fabs(det) * sqrt(gram);
        total += area;
        flat += 0.5 * fabs(det);
        if (lo2 < 0.64 || hi2 > 1.5625)
            bad += area;
        distortion += area * (hi2 + lo2 + 1. / hi2 + 1. / lo2);
        qc += area * sqrt(hi2 / lo2);
    }
    *physical_area = total;
    *uv_area = flat;
    *outside = total > 0.0 ? bad / total : 1.0;
    if (energy)
        *energy = distortion;
    if (anisotropy)
        *anisotropy = qc / total;
}

typedef struct RmRowVertex {
    double u, v;
    int32_t index;
} RmRowVertex;

static int rm_row_order(const void *aa, const void *bb)
{
    const RmRowVertex *a = aa, *b = bb;
    if (a->v != b->v)
        return a->v < b->v ? -1 : 1;
    return a->u < b->u ? -1 : a->u > b->u;
}

/* Column addresses cease to be material coordinates when recovered rows are
 * matched at different offsets. Integrate the actual row tangents on the
 * emitted graph once before nonlinear flattening. This scalar TAUCS solve
 * supplies vertex-scale correspondence, including offsets too sharp for the
 * coarse controls. V and each row's order stay fixed, so no strip is cut. */
static int rm_row_initial(Arena_T arena, const float *p, const double *source, size_t nv,
                          const int32_t *faces, size_t nf, double *target)
{
    if (nv > INT_MAX || nf > (INT_MAX - nv) / 9)
        return -1;
    for (size_t f = 0; f < nf; f++) {
        int horizontal = 0;
        for (int e = 0; e < 3; e++)
            horizontal |= source[2 * (size_t)faces[3 * f + e] + 1] ==
                          source[2 * (size_t)faces[3 * f + (e + 1) % 3] + 1];
        if (!horizontal)
            return 0; /* An arbitrary chart has no cross-section row field. */
    }
    Arena_Mark mark = Arena_save(arena);
    size_t cap = 9 * nf + nv;
    int *rows = ARENA_ALLOC(arena, cap * sizeof *rows),
        *cols = ARENA_ALLOC(arena, cap * sizeof *cols);
    double *values = ARENA_ALLOC(arena, cap * sizeof *values),
           *rhs = ARENA_CALLOC(arena, nv, sizeof *rhs),
           *delta = ARENA_CALLOC(arena, nv, sizeof *delta);
    int nt = 0;
    for (size_t f = 0; f < nf; f++) {
        int32_t a = 0, b = 0;
        for (int e = 0; e < 3; e++) {
            a = faces[3 * f + e];
            b = faces[3 * f + (e + 1) % 3];
            if (source[2 * (size_t)a + 1] == source[2 * (size_t)b + 1])
                break;
        }
        if (source[2 * (size_t)a] > source[2 * (size_t)b]) {
            int32_t tmp = a;
            a = b;
            b = tmp;
        }
        double tangent[3], length2 = 0.;
        for (int d = 0; d < 3; d++) {
            tangent[d] = (double)p[3 * (size_t)b + d] - p[3 * (size_t)a + d];
            length2 += tangent[d] * tangent[d];
        }
        double length = sqrt(fmax(length2, 1e-20));
        for (int d = 0; d < 3; d++)
            tangent[d] /= length;
        for (int e = 0; e < 3; e++) {
            int32_t i = faces[3 * f + e], j = faces[3 * f + (e + 1) % 3];
            double distance2 = 0., wanted = 0.;
            for (int d = 0; d < 3; d++) {
                double edge = (double)p[3 * (size_t)j + d] - p[3 * (size_t)i + d];
                distance2 += edge * edge;
                wanted += edge * tangent[d];
            }
            double weight = 1. / fmax(distance2, 1e-6);
            double residual = wanted - (source[2 * (size_t)j] - source[2 * (size_t)i]);
            rows[nt] = cols[nt] = i;
            values[nt++] = weight;
            rows[nt] = cols[nt] = j;
            values[nt++] = weight;
            rows[nt] = i > j ? i : j;
            cols[nt] = i > j ? j : i;
            values[nt++] = -weight;
            rhs[i] -= weight * residual;
            rhs[j] += weight * residual;
        }
    }
    for (size_t v = 0; v < nv; v++) {
        rows[nt] = cols[nt] = (int)v;
        values[nt++] = QS_FLATTEN_ROW_PRIOR;
    }
    double started = ves_clock_sec();
    int rc = Sparse_solve_sym((int)nv, nt, rows, cols, values, rhs, delta, SPARSE_SPD);
    if (rc) {
        Arena_restore(arena, mark);
        return -1;
    }
    RmRowVertex *order = ARENA_ALLOC(arena, nv * sizeof *order);
    double *mean = ARENA_ALLOC(arena, nv * sizeof *mean);
    size_t *first = ARENA_ALLOC(arena, nv * sizeof *first),
           *last = ARENA_ALLOC(arena, nv * sizeof *last);
    for (size_t v = 0; v < nv; v++) {
        order[v].u = source[2 * v];
        order[v].v = source[2 * v + 1];
        order[v].index = (int32_t)v;
        target[2 * v] = source[2 * v] + delta[v];
        target[2 * v + 1] = source[2 * v + 1];
    }
    qsort(order, nv, sizeof *order, rm_row_order);
    for (size_t start = 0; start < nv;) {
        size_t end = start + 1, pools = 0;
        while (end < nv && order[end].v == order[start].v)
            end++;
        for (size_t v = start; v < end; v++) {
            mean[pools] = target[2 * (size_t)order[v].index] - QS_FLATTEN_ROW_MIN * order[v].u;
            first[pools] = last[pools] = v;
            pools++;
            while (pools > 1 && mean[pools - 2] > mean[pools - 1]) {
                size_t a = pools - 2, b = pools - 1;
                double na = (double)(last[a] - first[a] + 1), nb = (double)(last[b] - first[b] + 1);
                mean[a] = (na * mean[a] + nb * mean[b]) / (na + nb);
                last[a] = last[b];
                pools--;
            }
        }
        for (size_t k = 0; k < pools; k++)
            for (size_t v = first[k]; v <= last[k]; v++)
                target[2 * (size_t)order[v].index] = mean[k] + QS_FLATTEN_ROW_MIN * order[v].u;
        start = end;
    }
    double area, uv_area, outside, before, after;
    rm_measure(p, source, faces, nf, &area, &uv_area, &outside, &before, NULL);
    rm_measure(p, target, faces, nf, &area, &uv_area, &outside, &after, NULL);
    int accepted = isfinite(after) && after < before && UvGuard_mesh(target, faces, nf);
    fprintf(stderr, "[ribbon metric] row-tangent initialization %.2fs: E %.9g -> %.9g (%s)\n",
            ves_clock_sec() - started, before, after, accepted ? "accepted" : "kept original");
    Arena_restore(arena, mark);
    return accepted;
}

/* Galerkin restriction of the full symmetric-Dirichlet proxy to continuous
 * bilinear quad controls. Every original face contributes to the objective;
 * this is a displacement subspace, never a decimated surrogate surface. */
typedef struct {
    int width, height, radius_u, radius_v;
    size_t slots;
    size_t count;
    double step;
    int32_t *index; /* four control indices per surface vertex */
    double *weight;
    size_t *patch_offset;
    int32_t *patch_vertices, *patch_local;
} RmControls;

static int rm_controls(Arena_T arena, const double *uv, size_t nv, const int32_t *faces, size_t nf,
                       RmControls *c)
{
    double lo[2] = {uv[0], uv[1]}, hi[2] = {uv[0], uv[1]}, step = QS_FLATTEN_CONTROL_STEP;
    for (size_t v = 0; v < nv; v++)
        for (int a = 0; a < 2; a++) {
            if (!isfinite(uv[2 * v + a]))
                return -1;
            lo[a] = fmin(lo[a], uv[2 * v + a]);
            hi[a] = fmax(hi[a], uv[2 * v + a]);
        }
    /* Empty atlas space must not consume more controls than input observations. */
    step = fmax(step, sqrt((hi[0] - lo[0]) * (hi[1] - lo[1]) / fmax((double)nv, 1.0)));
    double w = ceil((hi[0] - lo[0]) / step) + 2, h = ceil((hi[1] - lo[1]) / step) + 2;
    if (w > INT_MAX || h > INT_MAX || w * h > INT_MAX / 75)
        return -1;
    c->width = (int)w;
    c->height = (int)h;
    c->count = (size_t)c->width * (size_t)c->height;
    c->step = step;
    /* Geometric row matching can connect distant parameter columns. Enlarge
     * the matrix stencil, not the control spacing: a single sheared edge must
     * not coarsen the entire sheet and prevent its distortion from relaxing. */
    double span[2] = {0., 0.};
    for (size_t t = 0; t < nf; t++)
        for (int e = 0; e < 3; e++)
            for (int a = 0; a < 2; a++)
                span[a] = fmax(span[a], fabs(uv[2 * (size_t)faces[3 * t + e] + a] -
                                             uv[2 * (size_t)faces[3 * t + (e + 1) % 3] + a]));
    c->radius_u = (int)ceil(span[0] / step) + 1;
    c->radius_v = (int)ceil(span[1] / step) + 1;
    c->slots = (size_t)(2 * c->radius_u + 1) * (size_t)(2 * c->radius_v + 1);
    if (c->count > INT_MAX / (3 * c->slots))
        return -1;
    c->index = ARENA_ALLOC(arena, 4 * nv * sizeof *c->index);
    c->weight = ARENA_ALLOC(arena, 4 * nv * sizeof *c->weight);
    for (size_t v = 0; v < nv; v++) {
        double x = (uv[2 * v] - lo[0]) / step, y = (uv[2 * v + 1] - lo[1]) / step;
        int ix = (int)floor(x), iy = (int)floor(y);
        double fx = x - ix, fy = y - iy;
        for (int dy = 0; dy < 2; dy++)
            for (int dx = 0; dx < 2; dx++) {
                size_t k = 4 * v + (size_t)(2 * dy + dx);
                c->index[k] = (iy + dy) * c->width + ix + dx;
                c->weight[k] = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy);
            }
    }
    c->patch_offset = ARENA_CALLOC(arena, c->count + 1, sizeof *c->patch_offset);
    c->patch_vertices = ARENA_ALLOC(arena, nv * sizeof *c->patch_vertices);
    c->patch_local = ARENA_ALLOC(arena, nv * sizeof *c->patch_local);
    for (size_t v = 0; v < nv; v++)
        c->patch_offset[(size_t)c->index[4 * v] + 1]++;
    for (size_t i = 0; i < c->count; i++)
        c->patch_offset[i + 1] += c->patch_offset[i];
    size_t *cursor = ARENA_CALLOC(arena, c->count, sizeof *cursor);
    for (size_t v = 0; v < nv; v++) {
        size_t patch = (size_t)c->index[4 * v], local = cursor[patch]++;
        c->patch_vertices[c->patch_offset[patch] + local] = (int32_t)v;
        c->patch_local[v] = (int32_t)local;
    }
    fprintf(
        stderr,
        "[ribbon metric] %dx%d bilinear controls at %.3f voxel pitch; all %zu triangles retained\n",
        c->height, c->width, step, nf);
    return 0;
}

static int rm_add_block(double *matrix, const RmControls *c, int i, int j, const double *block,
                        double weight)
{
    if (fabs(weight) < 1e-30)
        return 0;
    if (i < j) {
        int tmp = i;
        i = j;
        j = tmp;
    }
    int dx = j % c->width - i % c->width, dy = j / c->width - i / c->width;
    if (abs(dx) > c->radius_u || abs(dy) > c->radius_v)
        return -1;
    size_t at = ((size_t)i * c->slots +
                 (size_t)((dy + c->radius_v) * (2 * c->radius_u + 1) + dx + c->radius_u)) *
                3;
    for (int a = 0; a < 3; a++)
        matrix[at + (size_t)a] += weight * block[a];
    return 0;
}

/* Fine Dirichlet subproblems complement the global controls. In particular a
 * matched row can need a different displacement from the very next row;
 * bilinear controls alone cannot represent that correction. Each disjoint
 * block solves the actual full proxy matrix through TAUCS. The outer SLIM
 * energy and orientation guards still accept or reject the combined proposal. */
static int rm_fine(Arena_T arena, const RmControls *c, size_t nv, size_t ne, const double *diagonal,
                   const int32_t *edge_a, const int32_t *edge_b, const double *blocks,
                   const double *rhs, double *x)
{
    double *residual = ARENA_ALLOC(arena, nv * 2 * sizeof *residual);
    size_t *offset = ARENA_CALLOC(arena, c->count + 1, sizeof *offset);
    for (size_t v = 0; v < nv; v++) {
        residual[2 * v] =
            rhs[2 * v] - diagonal[3 * v] * x[2 * v] - diagonal[3 * v + 1] * x[2 * v + 1];
        residual[2 * v + 1] =
            rhs[2 * v + 1] - diagonal[3 * v + 1] * x[2 * v] - diagonal[3 * v + 2] * x[2 * v + 1];
    }
    for (size_t e = 0; e < ne; e++) {
        size_t a = (size_t)edge_a[e], b = (size_t)edge_b[e];
        const double *q = blocks + e * 3;
        residual[2 * a] -= q[0] * x[2 * b] + q[1] * x[2 * b + 1];
        residual[2 * a + 1] -= q[1] * x[2 * b] + q[2] * x[2 * b + 1];
        residual[2 * b] -= q[0] * x[2 * a] + q[1] * x[2 * a + 1];
        residual[2 * b + 1] -= q[1] * x[2 * a] + q[2] * x[2 * a + 1];
        if (c->index[4 * a] == c->index[4 * b])
            offset[(size_t)c->index[4 * a] + 1]++;
    }
    for (size_t i = 0; i < c->count; i++)
        offset[i + 1] += offset[i];
    size_t *cursor = ARENA_CALLOC(arena, c->count, sizeof *cursor);
    int32_t *edges = ARENA_ALLOC(arena, (offset[c->count] + 1) * sizeof *edges);
    for (size_t e = 0; e < ne; e++) {
        int a = c->index[4 * (size_t)edge_a[e]], b = c->index[4 * (size_t)edge_b[e]];
        if (a == b)
            edges[offset[a] + cursor[a]++] = (int32_t)e;
    }
    int failed = 0, patch;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(| : failed)
#endif
    for (patch = 0; patch < (int)c->count; patch++) {
        size_t start = c->patch_offset[patch], count = c->patch_offset[patch + 1] - start;
        if (!count)
            continue;
        size_t nedge = offset[patch + 1] - offset[patch], cap = 3 * count + 4 * nedge;
        if (count > INT_MAX / 2 || cap > INT_MAX) {
            failed = 1;
            continue;
        }
        int *rows = malloc(cap * sizeof *rows), *cols = malloc(cap * sizeof *cols);
        double *values = malloc(cap * sizeof *values), *b = malloc(2 * count * sizeof *b),
               *delta = calloc(2 * count, sizeof *delta);
        if (!rows || !cols || !values || !b || !delta)
            failed = 1;
        else {
            int nt = 0;
            for (size_t i = 0; i < count; i++) {
                size_t v = (size_t)c->patch_vertices[start + i];
                for (int a = 0; a < 2; a++) {
                    b[2 * i + a] = residual[2 * v + a];
                    for (int d = 0; d <= a; d++) {
                        rows[nt] = (int)(2 * i) + a;
                        cols[nt] = (int)(2 * i) + d;
                        values[nt++] = diagonal[3 * v + a + d];
                    }
                }
            }
            for (size_t k = offset[patch]; k < offset[patch + 1]; k++) {
                size_t e = (size_t)edges[k];
                int i = c->patch_local[edge_a[e]], j = c->patch_local[edge_b[e]];
                for (int a = 0; a < 2; a++)
                    for (int d = 0; d < 2; d++) {
                        int r = 2 * i + a, col = 2 * j + d;
                        rows[nt] = r > col ? r : col;
                        cols[nt] = r > col ? col : r;
                        values[nt++] = blocks[3 * e + a + d];
                    }
            }
            if (Sparse_solve_sym((int)(2 * count), nt, rows, cols, values, b, delta, SPARSE_SPD))
                failed = 1;
            else
                for (size_t i = 0; i < count; i++)
                    for (int a = 0; a < 2; a++)
                        x[2 * (size_t)c->patch_vertices[start + i] + a] +=
                            QS_FLATTEN_FINE_DAMPING * delta[2 * i + a];
        }
        free(rows);
        free(cols);
        free(values);
        free(b);
        free(delta);
    }
    return failed ? -1 : 0;
}

static int rm_direct(Arena_T arena, void *context, size_t nv, size_t ne, const double *diagonal,
                     const int32_t *edge_a, const int32_t *edge_b, const double *blocks,
                     const double *rhs, double *x)
{
    const RmControls *c = context;
    size_t n = c->count;
    Arena_Mark mark = Arena_save(arena);
    SparseFactor_T factor = NULL;
    int rc = -1, nt = 0;
    double *matrix = ARENA_CALLOC(arena, n * c->slots * 3, sizeof *matrix);
    double *residual = ARENA_ALLOC(arena, 2 * nv * sizeof *residual);
    double *b = ARENA_CALLOC(arena, 2 * n, sizeof *b),
           *solution = ARENA_ALLOC(arena, 2 * n * sizeof *solution);
    /* r = b - A x: solve only a correction, preserving fine-scale information. */
    for (size_t v = 0; v < nv; v++) {
        residual[2 * v] =
            rhs[2 * v] - diagonal[3 * v] * x[2 * v] - diagonal[3 * v + 1] * x[2 * v + 1];
        residual[2 * v + 1] =
            rhs[2 * v + 1] - diagonal[3 * v + 1] * x[2 * v] - diagonal[3 * v + 2] * x[2 * v + 1];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j <= i; j++)
                if (rm_add_block(matrix, c, c->index[4 * v + i], c->index[4 * v + j],
                                 diagonal + 3 * v,
                                 c->weight[4 * v + i] * c->weight[4 * v + j]) != 0)
                    goto done;
    }
    for (size_t e = 0; e < ne; e++) {
        size_t a = (size_t)edge_a[e], b0 = (size_t)edge_b[e];
        const double *block = blocks + 3 * e;
        residual[2 * a] -= block[0] * x[2 * b0] + block[1] * x[2 * b0 + 1];
        residual[2 * a + 1] -= block[1] * x[2 * b0] + block[2] * x[2 * b0 + 1];
        residual[2 * b0] -= block[0] * x[2 * a] + block[1] * x[2 * a + 1];
        residual[2 * b0 + 1] -= block[1] * x[2 * a] + block[2] * x[2 * a + 1];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) {
                int ci = c->index[4 * a + i], cj = c->index[4 * b0 + j];
                double weight =
                    c->weight[4 * a + i] * c->weight[4 * b0 + j] * (ci == cj ? 2.0 : 1.0);
                if (rm_add_block(matrix, c, ci, cj, block, weight) != 0)
                    goto done;
            }
    }
    for (size_t v = 0; v < nv; v++)
        for (int i = 0; i < 4; i++)
            for (int a = 0; a < 2; a++)
                b[2 * (size_t)c->index[4 * v + i] + a] +=
                    c->weight[4 * v + i] * residual[2 * v + a];
    size_t cap = n * c->slots * 3;
    int *rows = ARENA_ALLOC(arena, cap * sizeof *rows),
        *cols = ARENA_ALLOC(arena, cap * sizeof *cols);
    double *values = ARENA_ALLOC(arena, cap * sizeof *values);
    for (size_t i = 0; i < n; i++)
        for (int dy = -c->radius_v; dy <= 0; dy++)
            for (int dx = -c->radius_u; dx <= c->radius_u; dx++) {
                int row = (int)(i / (size_t)c->width) + dy, col = (int)(i % (size_t)c->width) + dx;
                if (row < 0 || col < 0 || col >= c->width)
                    continue;
                size_t j = (size_t)row * (size_t)c->width + (size_t)col;
                if (j > i)
                    continue;
                double *block =
                    matrix + (i * c->slots + (size_t)((dy + c->radius_v) * (2 * c->radius_u + 1) +
                                                      dx + c->radius_u)) *
                                 3;
                /* A tiny gauge also makes unsupported controls harmless. */
                if (i == j) {
                    block[0] += 1e-10;
                    block[2] += 1e-10;
                }
                for (int a = 0; a < 2; a++)
                    for (int d = 0; d < 2; d++) {
                        if (i == j && d > a)
                            continue;
                        if (fabs(block[a + d]) < 1e-30 && i != j)
                            continue;
                        rows[nt] = (int)(2 * i) + a;
                        cols[nt] = (int)(2 * j) + d;
                        values[nt++] = block[a + d];
                    }
            }
    double started = ves_clock_sec();
    rc = Sparse_factor_spd((int)(2 * n), nt, rows, cols, values, &factor);
    if (rc == 0)
        rc = Sparse_factor_solve(factor, b, solution);
    if (rc == 0)
        for (size_t v = 0; v < nv; v++)
            for (int a = 0; a < 2; a++)
                for (int i = 0; i < 4; i++)
                    x[2 * v + a] +=
                        c->weight[4 * v + i] * solution[2 * (size_t)c->index[4 * v + i] + a];
    if (rc == 0)
        rc = rm_fine(arena, c, nv, ne, diagonal, edge_a, edge_b, blocks, rhs, x);
    fprintf(stderr, "[ribbon metric] TAUCS %zu controls, %.2fs (rc %d)\n", n,
            ves_clock_sec() - started, rc);
done:
    Sparse_factor_free(&factor);
    Arena_restore(arena, mark);
    return rc;
}

int RibbonMetric_run(Arena_T arena, const MeshBinData *m, int iterations, float *uv,
                     RibbonMetricReport *report)
{
    RibbonMetricReport local = {0};
    SlimRefineOpts opts;
    SlimRefineStats stats = {0};
    if (!report)
        report = &local;
    memset(report, 0, sizeof *report);
    if (!arena || !m || !m->uv || !m->verts || !m->faces || !uv || iterations < 1 || m->nv < 3 ||
        m->nf < 1 || m->nv > INT_MAX / 2)
        return -1;
    Arena_Mark mark = Arena_save(arena);
    /* The observation mesh deliberately retains samples with no incident face.
     * They have no surface metric. Exclude them from the numerical system only,
     * and copy their UV back exactly; never delete observations from the output. */
    int32_t *map = ARENA_ALLOC(arena, m->nv * sizeof *map);
    int32_t *faces = ARENA_ALLOC(arena, 3 * m->nf * sizeof *faces);
    float *positions = ARENA_ALLOC(arena, 3 * m->nv * sizeof *positions);
    for (size_t k = 0; k < m->nv; k++)
        map[k] = -1;
    for (size_t k = 0; k < 3 * m->nf; k++) {
        if (m->faces[k] < 0 || (size_t)m->faces[k] >= m->nv) {
            Arena_restore(arena, mark);
            return -1;
        }
        map[(size_t)m->faces[k]] = 0;
    }
    size_t count = 0;
    for (size_t k = 0; k < m->nv; k++)
        if (map[k] >= 0)
            map[k] = (int32_t)count++;
    double *source = ARENA_ALLOC(arena, 2 * m->nv * sizeof *source);
    double *result = ARENA_ALLOC(arena, 2 * m->nv * sizeof *result);
    for (size_t k = 0; k < m->nv; k++)
        if (map[k] >= 0) {
            size_t j = (size_t)map[k];
            for (int a = 0; a < 2; a++)
                source[2 * j + a] = m->uv[2 * k + a];
            memcpy(positions + 3 * j, m->verts + 3 * k, 3 * sizeof(float));
        }
    for (size_t k = 0; k < 3 * m->nf; k++)
        faces[k] = map[(size_t)m->faces[k]];
    double *initial = ARENA_ALLOC(arena, 2 * count * sizeof *initial);
    int initialized = rm_row_initial(arena, positions, source, count, faces, m->nf, initial);
    if (initialized < 0) {
        Arena_restore(arena, mark);
        return -1;
    }
    if (!initialized)
        memcpy(initial, source, 2 * count * sizeof *initial);
    report->row_initialized = initialized;
    RmControls controls = {0};
    if (rm_controls(arena, initial, count, faces, m->nf, &controls) != 0) {
        Arena_restore(arena, mark);
        return -1;
    }
    report->controls = controls.count;
    report->control_step = controls.step;
    SlimRefine_defaults(&opts);
    opts.iterations = iterations;
    opts.strip_pack = 0;
    opts.guard_boundary = 1;
    opts.linear_solve = rm_direct;
    opts.linear_context = &controls;
    opts.use_amg = 0;
    opts.verbose = 1;
    opts.local_steps = 1;
    opts.local_step_min_faces = 1;
    opts.proximal = QS_FLATTEN_PROXIMAL;
    int rc = SlimRefine_run_double(arena, positions, count, faces, m->nf, initial, &opts, result,
                                   &stats);
    if (rc == 0) {
        /* Validate the float representation actually consumed by the renderers. */
        for (size_t k = 0; k < 2 * count; k++)
            result[k] = (double)(float)result[k];
        for (size_t t = 0; t < m->nf; t++)
            if (!UvGuard_positive(result, faces + 3 * t)) {
                rc = -1;
                break;
            }
    }
    if (rc == 0)
        for (size_t k = 0; k < m->nv; k++)
            for (int a = 0; a < 2; a++)
                uv[2 * k + a] =
                    map[k] >= 0 ? (float)result[2 * (size_t)map[k] + a] : m->uv[2 * k + a];
    if (rc == 0) {
        double physical_after;
        rm_measure(positions, source, faces, m->nf, &report->physical_area, &report->uv_area_before,
                   &report->outside_before, &report->energy_before, &report->stretch_mean_before);
        rm_measure(positions, result, faces, m->nf, &physical_after, &report->uv_area_after,
                   &report->outside_after, NULL, NULL);
        fprintf(stderr,
                "[ribbon metric] physical area outside [0.8,1.25] stretch: %.3f%% -> %.3f%%\n",
                100.0 * report->outside_before, 100.0 * report->outside_after);
    }
    report->iterations = (int)stats.iterations_run;
    report->converged = stats.converged;
    report->energy_after_initialization = stats.energy_before;
    report->energy_after = stats.energy_after;
    report->step_scale = stats.accepted_alpha_min;
    report->flips = stats.flips_after;
    report->boundary_intersections = stats.boundary_intersections_after;
    report->stretch_mean_after = stats.qc_mean_after;
    Arena_restore(arena, mark);
    return rc;
}

int RibbonMetric_write(const char *input, const char *output, int iterations)
{
    Arena_T arena = Arena_new();
    MeshBinData mesh = {0};
    RibbonMetricReport r = {0};
    int rc = -1;
    if (!arena)
        return -1;
    if (MeshBin_read_arena(arena, input, &mesh) == 0) {
        float *uv = ARENA_ALLOC(arena, mesh.nv * 2 * sizeof *uv);
        if (RibbonMetric_run(arena, &mesh, iterations, uv, &r) == 0 &&
            ves_ensure_parent_dir(output) == 0 &&
            MeshBin_write(output, mesh.verts, mesh.nv, mesh.faces, mesh.nf, uv) == 0) {
            char path[2048];
            if (snprintf(path, sizeof path, "%s.metric.json", output) < (int)sizeof path) {
                FILE *f = fopen(path, "wb");
                if (f) {
                    fprintf(
                        f,
                        "{\"schema\":\"%s\",\"solver\":\"TAUCS symmetric Dirichlet with bilinear "
                        "controls and vertex "
                        "blocks\",\"requested_iterations\":%d,\"control_step_requested\":%.9g,"
                        "\"controls\":%zu,\"control_step\":%.9g,\"iterations\":%d,\"converged\":%d,"
                        "\"row_initialized\":%d,\"energy_after_initialization\":%.12g,"
                        "\"energy_before\":%.12g,\"energy_after\":%.12g,\"minimum_step\":%.9g,"
                        "\"flips\":%zu,\"within_component_boundary_intersections\":%zu,\"mean_"
                        "anisotropy_before\":%.9g,\"mean_anisotropy_after\":%.9g,\"geometry_"
                        "changed\":false,\"physical_metric\":{\"stretch_band\":[0.8,1.25],"
                        "\"surface_area\":%.12g,\"uv_area_before\":%.12g,\"uv_area_after\":%.12g,"
                        "\"fraction_outside_before\":%.9g,\"fraction_outside_after\":%.9g}}\n",
                        RIBBON_METRIC_SCHEMA, iterations, QS_FLATTEN_CONTROL_STEP, r.controls,
                        r.control_step, r.iterations, r.converged, r.row_initialized,
                        r.energy_after_initialization, r.energy_before, r.energy_after,
                        r.step_scale, r.flips, r.boundary_intersections, r.stretch_mean_before,
                        r.stretch_mean_after, r.physical_area, r.uv_area_before, r.uv_area_after,
                        r.outside_before, r.outside_after);
                    int failed = ferror(f);
                    if (fclose(f) == 0 && !failed)
                        rc = 0;
                }
            }
        }
    }
    Arena_dispose(&arena);
    return rc;
}

#include "ribbon_metric_seed_test.inc"
#include "ribbon_metric_attach_test.inc"

int RibbonMetric_selftest(void)
{
    enum { W = 15, H = 9, N = W * H, F = 2 * (W - 1) * (H - 1) };
    float p[(N + 1) * 3], uv[(N + 1) * 2], result[(N + 1) * 2];
    int32_t faces[F * 3];
    size_t nf = 0;
    Arena_T arena = Arena_new();
    RibbonMetricReport report = {0};
    int fails = rm_seed_selftest() + rma_selftest();
    if (!arena)
        return 1;
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) {
            int k = r * W + c;
            p[3 * k] = (float)r;
            p[3 * k + 1] = 0.0f;
            p[3 * k + 2] = (float)c;
            uv[2 * k] = 1000.0f + 0.65f * c + 0.4f * r;
            uv[2 * k + 1] = 2000.0f + 1.3f * r;
        }
    for (int r = 0; r + 1 < H; r++)
        for (int c = 0; c + 1 < W; c++) {
            int a = r * W + c, b = a + 1, d = a + W;
            faces[3 * nf] = a;
            faces[3 * nf + 1] = b;
            faces[3 * nf + 2] = d;
            nf++;
            faces[3 * nf] = b;
            faces[3 * nf + 1] = d + 1;
            faces[3 * nf + 2] = d;
            nf++;
        }
    /* Exercise restriction across many controls, including the coupled 01
     * blocks. An affine displacement lies exactly in the bilinear subspace;
     * solving its known SPD right hand side must recover it. */
    {
        double coords[2 * N], target[2 * N], solution[2 * N] = {0}, rhs[2 * N] = {0};
        double diagonal[3 * N] = {0}, blocks[9 * F];
        int32_t ea[3 * F], eb[3 * F];
        RmControls controls = {0};
        size_t ne = 3 * nf;
        for (int r = 0; r < H; r++)
            for (int c = 0; c < W; c++) {
                int v = r * W + c;
                coords[2 * v] = 8.0 * c + 32.0 * r;
                coords[2 * v + 1] = 8.0 * r;
                target[2 * v] = 0.3 * c + 0.7 * r;
                target[2 * v + 1] = 0.4 * c - 0.1 * r + 2.0;
                diagonal[3 * v] = 2.0;
                diagonal[3 * v + 1] = 0.2;
                diagonal[3 * v + 2] = 1.0;
            }
        for (size_t e = 0; e < ne; e++) {
            int32_t a = faces[e], b = faces[3 * (e / 3) + (e + 1) % 3];
            ea[e] = a;
            eb[e] = b;
            blocks[3 * e] = -1.0;
            blocks[3 * e + 1] = -0.1;
            blocks[3 * e + 2] = -0.7;
            for (int k = 0; k < 3; k++) {
                diagonal[3 * a + k] -= blocks[3 * e + k];
                diagonal[3 * b + k] -= blocks[3 * e + k];
            }
            rhs[2 * a] += blocks[3 * e] * target[2 * b] + blocks[3 * e + 1] * target[2 * b + 1];
            rhs[2 * a + 1] +=
                blocks[3 * e + 1] * target[2 * b] + blocks[3 * e + 2] * target[2 * b + 1];
            rhs[2 * b] += blocks[3 * e] * target[2 * a] + blocks[3 * e + 1] * target[2 * a + 1];
            rhs[2 * b + 1] +=
                blocks[3 * e + 1] * target[2 * a] + blocks[3 * e + 2] * target[2 * a + 1];
        }
        for (int v = 0; v < N; v++) {
            rhs[2 * v] += diagonal[3 * v] * target[2 * v] + diagonal[3 * v + 1] * target[2 * v + 1];
            rhs[2 * v + 1] +=
                diagonal[3 * v + 1] * target[2 * v] + diagonal[3 * v + 2] * target[2 * v + 1];
        }
        if (rm_controls(arena, coords, N, faces, nf, &controls) != 0 ||
            rm_direct(arena, &controls, N, ne, diagonal, ea, eb, blocks, rhs, solution) != 0)
            fails++;
        if (controls.step > QS_FLATTEN_CONTROL_STEP + 1e-8 || controls.radius_u < 3)
            fails++;
        for (int k = 0; k < 2 * N; k++)
            if (fabs(solution[k] - target[k]) > 1e-6) {
                fails++;
                break;
            }
    }
    MeshBinData m = {0};
    m.verts = p;
    m.uv = uv;
    m.faces = faces;
    m.nv = N;
    m.nf = nf;
    if (RibbonMetric_run(arena, &m, 40, result, &report) != 0 ||
        report.energy_after > 0.8 * report.energy_before)
        fails++;
    if (report.outside_before < 0.99 || report.outside_after > 0.01)
        fails++;
    double original[2 * N], fitted[2 * N];
    for (size_t k = 0; k < 2 * N; k++) {
        original[k] = uv[k];
        fitted[k] = result[k];
    }
    for (size_t t = 0; t < nf; t++)
        if (rm_det(original, faces + 3 * t) * rm_det(fitted, faces + 3 * t) <= 0)
            fails++;
    p[3 * N] = p[3 * N + 1] = p[3 * N + 2] = 0.0f;
    uv[2 * N] = 50.0f;
    uv[2 * N + 1] = 60.0f;
    m.nv = N + 1;
    if (RibbonMetric_run(arena, &m, 10, result, &report) != 0 ||
        fabs(result[2 * N] - 50.0) > 1e-8 || fabs(result[2 * N + 1] - 60.0) > 1e-8)
        fails++;
    /* Alternating row offsets are invisible to a coarse bilinear displacement.
     * They need vertex degrees of freedom while preserving every triangle. */
    m.nv = N;
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) {
            int v = r * W + c;
            uv[2 * v] = (float)(c + (r % 2 ? .8 : -.8));
            uv[2 * v + 1] = (float)(r + .01 * c);
        }
    if (RibbonMetric_run(arena, &m, 40, result, &report) != 0 || report.outside_before < .99 ||
        report.outside_after > .03 || report.flips || report.boundary_intersections)
        fails++;
    /* Same physical rows with severely shifted column addresses. Integrating
     * the row field must recover their material coordinates before SLIM. */
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) {
            int v = r * W + c;
            uv[2 * v] = (float)(c + (r % 2 ? 64. : 0.));
            uv[2 * v + 1] = (float)r;
        }
    if (RibbonMetric_run(arena, &m, 20, result, &report) != 0 || !report.row_initialized ||
        report.outside_before < .99 || report.outside_after > .01 || report.flips ||
        report.boundary_intersections ||
        report.energy_after_initialization > 1.01 * 4. * (W - 1) * (H - 1))
        fails++;
    m.nf = 0;
    if (RibbonMetric_run(arena, &m, 10, result, &report) == 0)
        fails++;
    Arena_dispose(&arena);
    fprintf(stderr, "RibbonMetric_selftest: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails;
}
