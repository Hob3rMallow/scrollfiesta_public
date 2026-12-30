/* strip_unroll.c -- pieces of a wound sheet on a strip by turn and height (see strip_unroll.h). */

#include "strip_unroll.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/pipeline_constants.h"
#include "sparse_solve.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* The mean of one piece's points in one quarter cell of the frame. */
typedef struct Point {
    int32_t piece;
    int32_t node;               /* lower corner of its cell: step * nz + level */
    int32_t down;               /* its half level: points of one piece on one half level follow each other */
    double  a, b;               /* place inside the cell: 0..1 along; down 0..1, beyond it in the outer half cells */
    double  weight;             /* points behind it, at most UNROLL_CELL_POINTS_MAX */
    double  u, v;
    double  step, radius;
} Point;

typedef struct Frame {
    double  first;              /* turn * UNROLL_STEPS_PER_TURN of node column 0 */
    int32_t w, nz;              /* node columns along the sheet, nodes down it */
} Frame;

typedef struct KeyedSample { uint64_t key; uint32_t i; } KeyedSample;

static int by_key(const void *pa, const void *pb)
{
    const KeyedSample *a = pa, *b = pb;
    if (a->key != b->key) return a->key < b->key ? -1 : 1;
    return a->i < b->i ? -1 : a->i > b->i;
}

/* Height in nodes.  Node j lies at (j + 1/2) node heights, so the outer half cells are extrapolated, never held flat. */
static double level_of(const Frame *f, double z)
{
    const double l = z / UNROLL_NODE_HEIGHT_VOX - 0.5, end = (double)f->nz;
    return l < -1.0 ? -1.0 : l > end ? end : l;
}

/* Average the points per piece and quarter cell.  Points come out by piece, then along, then down. */
static Point *average_points(Arena_T arena, const UnrollSample *s, size_t n, const Frame *f, size_t *n_points)
{
    KeyedSample *k = ARENA_ALLOC(arena, (n ? n : 1) * sizeof *k);
    const uint64_t along = 2u * (uint64_t)f->w, down = 2u * (uint64_t)f->nz + 3u;
    size_t cells = 0;
    for (size_t i = 0; i < n; i++) {
        const double fi = (double)s[i].turn * UNROLL_STEPS_PER_TURN - f->first, fj = level_of(f, s[i].z);
        k[i].key = ((uint64_t)s[i].piece * along + (uint64_t)floor(2.0 * fi)) * down + (uint64_t)floor(2.0 * (fj + 1.0));
        k[i].i = (uint32_t)i;
    }
    qsort(k, n, sizeof *k, by_key);
    for (size_t i = 0; i < n; i++) cells += i == 0 || k[i].key != k[i - 1].key;
    Point *out = ARENA_CALLOC(arena, cells ? cells : 1, sizeof *out);
    size_t c = 0;
    for (size_t i = 0; i < n;) {
        size_t e = i;
        double step = 0.0, level = 0.0, u = 0.0, v = 0.0, r = 0.0;
        for (; e < n && k[e].key == k[i].key; e++) {
            const UnrollSample *p = &s[k[e].i];
            step += (double)p->turn * UNROLL_STEPS_PER_TURN - f->first;
            level += level_of(f, p->z);
            u += p->u;
            v += p->v;
            r += p->radius;
        }
        const double m = (double)(e - i);
        Point *q = &out[c++];
        step /= m;
        level /= m;
        const int32_t si = (int32_t)floor(step), below = (int32_t)floor(level);
        const int32_t li = below < 0 ? 0 : below > f->nz - 2 ? f->nz - 2 : below;
        q->piece = s[k[i].i].piece;
        q->down = (int32_t)(k[i].key % down);
        q->node = si * f->nz + li;
        q->a = step - si;
        q->b = level - li;
        q->weight = m < UNROLL_CELL_POINTS_MAX ? m : UNROLL_CELL_POINTS_MAX;
        q->u = u / m;
        q->v = v / m;
        q->step = step;
        q->radius = r / m;
        i = e;
    }
    *n_points = c;
    return out;
}

/* Radius of the roll at every node column: cubic in the turn, weighted by the points.  Falls back to the mean. */
static void radius_of_steps(const Point *p, size_t n, const Frame *f, double *radius)
{
    double m[4][5] = {{0.0}}, mean = 0.0, total = 0.0;
    const double mid = 0.5 * f->w, half = mid > 1.0 ? mid : 1.0;
    int ok = 1;
    for (size_t i = 0; i < n; i++) {
        const double t = (p[i].step - mid) / half, b[4] = {1.0, t, t * t, t * t * t};
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) m[r][c] += p[i].weight * b[r] * b[c];
            m[r][4] += p[i].weight * b[r] * p[i].radius;
        }
        mean += p[i].weight * p[i].radius;
        total += p[i].weight;
    }
    mean = total > 0.0 ? mean / total : 1.0;
    for (int c = 0; c < 4 && ok; c++) {                     /* elimination with row exchange */
        int best = c;
        for (int r = c + 1; r < 4; r++) if (fabs(m[r][c]) > fabs(m[best][c])) best = r;
        if (fabs(m[best][c]) < 1e-9 * (1.0 + total)) { ok = 0; break; }
        for (int k = 0; k < 5; k++) { const double t = m[c][k]; m[c][k] = m[best][k]; m[best][k] = t; }
        for (int r = 0; r < 4; r++) {
            if (r == c) continue;
            const double g = m[r][c] / m[c][c];
            for (int k = c; k < 5; k++) m[r][k] -= g * m[c][k];
        }
    }
    for (int32_t i = 0; i < f->w; i++) {
        const double t = ((double)i - mid) / half;
        double r = ok ? m[0][4] / m[0][0] + t * (m[1][4] / m[1][1] + t * (m[2][4] / m[2][2] + t * m[3][4] / m[3][3])) : mean;
        if (r < 0.1 * mean) r = 0.1 * mean;                 /* a cubic may dip where there are no points */
        if (r > 3.0 * mean) r = 3.0 * mean;
        radius[i] = r;
    }
}

/* Length of every step along the sheet: the circle's, times the roll's own shape.  The shape (length per angle step
 * against the circle) is what the pieces measure at this angle, the turns nearby counting most, then all turns; 1 where
 * nothing is known.  It matters where a turn has no papyrus: an off-centre roll is much shorter on one side. */
static void length_of_steps(Arena_T arena, const Point *p, size_t n, const Frame *f, const double *radius, double *step)
{
    const Arena_Mark mark = Arena_save(arena);
    const int32_t turn = UNROLL_STEPS_PER_TURN, levels = 2 * f->nz + 3;
    double *sum = ARENA_CALLOC(arena, 4 * (size_t)f->w, sizeof *sum), *many = sum + f->w, *back = many + f->w, *seen = back + f->w;
    size_t *last = ARENA_CALLOC(arena, levels, sizeof *last);           /* the piece's last point on a half level, + 1 */
    int32_t piece = -1;
    for (size_t i = 0; i < n; i++) {
        if (p[i].piece != piece) memset(last, 0, (size_t)levels * sizeof *last);
        piece = p[i].piece;
        const size_t before = last[p[i].down];
        last[p[i].down] = i + 1;
        if (before == 0) continue;
        const Point *a = &p[before - 1];
        const double d = p[i].step - a->step;
        if (d < 0.3 || d > 1.6) continue;                               /* neighbouring quarter cells only */
        int32_t c = (int32_t)(0.5 * (p[i].step + a->step));
        c = c < 0 ? 0 : c >= f->w ? f->w - 1 : c;
        const double r = (p[i].u - a->u) / d / (2.0 * M_PI * radius[c] / UNROLL_STEPS_PER_TURN);
        if (r < 0.2 || r > 3.0) continue;                               /* not a length along the sheet */
        const double w = p[i].weight < a->weight ? p[i].weight : a->weight;
        sum[c] += w * r;
        many[c] += w;
    }
    double all[UNROLL_STEPS_PER_TURN], seen_all[UNROLL_STEPS_PER_TURN];  /* the shape over all turns: what far turns fall back to */
    for (int32_t k = 0; k < turn; k++) {
        all[k] = seen_all[k] = UNROLL_SHAPE_TRUST;
        for (int32_t i = k; i < f->w; i += turn) {
            all[k] += sum[i];
            seen_all[k] += many[i];
        }
    }
    memcpy(back, sum, 2 * (size_t)f->w * sizeof *back);
    for (int32_t i = turn; i < f->w; i++) {
        sum[i] += UNROLL_SHAPE_FADE * sum[i - turn];
        many[i] += UNROLL_SHAPE_FADE * many[i - turn];
    }
    /* step[i] = own + turns before; the turns after are added on the way back, the own turn once */
    for (int32_t i = f->w - 1; i >= 0; i--) {
        const double s1 = i + turn < f->w ? UNROLL_SHAPE_FADE * back[i + turn] : 0.0;
        const double m1 = i + turn < f->w ? UNROLL_SHAPE_FADE * seen[i + turn] : 0.0;
        step[i] = 2.0 * M_PI * radius[i] / UNROLL_STEPS_PER_TURN *
                  (sum[i] + s1 + UNROLL_SHAPE_TRUST * all[i % turn] / seen_all[i % turn]) / (many[i] + m1 + UNROLL_SHAPE_TRUST);
        back[i] += s1;
        seen[i] += m1;
    }
    Arena_restore(arena, mark);
}

/* px of piece height per voxel of scan height: slope of v against z inside the pieces. */
static double rise_of(Arena_T arena, const UnrollSample *s, size_t n, int32_t n_pieces)
{
    const Arena_Mark mark = Arena_save(arena);
    double *m = ARENA_CALLOC(arena, 3 * (size_t)n_pieces, sizeof *m), vz = 0.0, zz = 0.0;
    for (size_t i = 0; i < n; i++) {
        double *q = &m[3 * (size_t)s[i].piece];
        q[0] += 1.0;
        q[1] += s[i].z;
        q[2] += s[i].v;
    }
    for (size_t i = 0; i < n; i++) {
        const double *q = &m[3 * (size_t)s[i].piece], dz = s[i].z - q[1] / q[0], dv = s[i].v - q[2] / q[0];
        vz += dz * dv;
        zz += dz * dz;
    }
    Arena_restore(arena, mark);
    const double r = zz > 0.0 ? vz / zz : 1.0;
    return r > 0.5 && r < 2.0 ? r : 1.0;
}

/* Lower-triangle triplets of the normal matrix and the right-hand side of one axis. */
typedef struct System {
    int    *row, *col;
    double *val, *rhs;
    size_t  n, max;
} System;

static void put(System *s, int32_t i, int32_t j, double v)
{
    s->row[s->n] = i > j ? i : j;
    s->col[s->n] = i > j ? j : i;
    s->val[s->n++] = v;
}

/* w * (sum c[k] x[id[k]] - want)^2 */
static void add_equation(System *s, const int32_t *id, const double *c, int n, double want, double w)
{
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) put(s, id[i], id[j], w * c[i] * c[j]);
        s->rhs[id[i]] += w * c[i] * want;
    }
}

static void add_frame(System *s, const Frame *f, const double *step, double rise, int axis)
{
    const double drop = UNROLL_NODE_HEIGHT_VOX * rise;
    for (int32_t i = 0; i < f->w; i++)
        for (int32_t j = 0; j < f->nz; j++) {
            const int32_t at = i * f->nz + j;
            if (i + 1 < f->w) {                             /* both axes keep the entry, so the pattern is shared */
                const int32_t id[2] = {at, at + f->nz};
                const double c[2] = {-1.0, 1.0};
                add_equation(s, id, c, 2, axis == 0 ? step[i] : 0.0, axis == 0 ? UNROLL_LENGTH_WEIGHT : 0.0);
            }
            if (i > 0 && i + 1 < f->w) {
                const int32_t id[3] = {at - f->nz, at, at + f->nz};
                const double c[3] = {1.0, -2.0, 1.0};
                add_equation(s, id, c, 3, axis == 0 ? step[i] - step[i - 1] : 0.0, UNROLL_BEND_WEIGHT);
            }
            if (j + 1 < f->nz) {
                const int32_t id[2] = {at, at + 1};
                const double c[2] = {-1.0, 1.0};
                add_equation(s, id, c, 2, axis == 0 ? 0.0 : drop, UNROLL_SHEAR_WEIGHT);
            }
            const double one = 1.0;                         /* along the strip only the first node is held: many small
                                                             * pulls to zero would add up and squeeze empty stretches */
            add_equation(s, &at, &one, 1, axis == 0 ? 0.0 : ((double)j + 0.5) * drop,
                         axis == 0 ? (at == 0 ? 1.0 : 0.0) : UNROLL_LEVEL_WEIGHT);
        }
}

static double contact_weight(const UnrollContact *c)
{
    const double s = c->spread / UNROLL_CONTACT_SPREAD_PX, many = c->count < UNROLL_CONTACT_MAX ? c->count : UNROLL_CONTACT_MAX;
    return many / UNROLL_CONTACT_POINTS / (1.0 + s * s);
}

/* What the frame itself costs at these positions (the equations of add_frame, both axes). */
static double frame_cost(const Frame *f, const double *step, double rise, const double *x, const double *y)
{
    const double drop = UNROLL_NODE_HEIGHT_VOX * rise;
    const size_t w = (size_t)f->w, nz = (size_t)f->nz;
    double sum = 0.0;
    for (size_t i = 0; i < w; i++)
        for (size_t j = 0; j < nz; j++) {
            const size_t at = i * nz + j;
            if (i + 1 < w) {
                const double e = x[at + nz] - x[at] - step[i];
                sum += UNROLL_LENGTH_WEIGHT * e * e;
            }
            if (i > 0 && i + 1 < w) {
                const double e = x[at - nz] - 2.0 * x[at] + x[at + nz] - (step[i] - step[i - 1]);
                const double g = y[at - nz] - 2.0 * y[at] + y[at + nz];
                sum += UNROLL_BEND_WEIGHT * (e * e + g * g);
            }
            if (j + 1 < nz) {
                const double e = x[at + 1] - x[at], g = y[at + 1] - y[at] - drop;
                sum += UNROLL_SHEAR_WEIGHT * (e * e + g * g);
            }
            const double level = y[at] - ((double)j + 0.5) * drop;
            sum += UNROLL_LEVEL_WEIGHT * level * level;
        }
    return sum;
}

static void point_equation(const Point *p, int32_t nz, int32_t piece_unknown, int32_t *id, double *c)
{
    id[0] = p->node;
    id[1] = p->node + nz;
    id[2] = p->node + 1;
    id[3] = p->node + nz + 1;
    id[4] = piece_unknown;
    c[0] = (1.0 - p->a) * (1.0 - p->b);
    c[1] = p->a * (1.0 - p->b);
    c[2] = (1.0 - p->a) * p->b;
    c[3] = p->a * p->b;
    c[4] = -1.0;
}

static double residual(const int32_t *id, const double *c, int n, const double *x, double want)
{
    double r = -want;
    for (int i = 0; i < n; i++) r += c[i] * x[id[i]];
    return r;
}

/* w * r^2 / (1 + (r/soft)^2): a tie that is far off costs a fixed amount and stops pulling. */
static double soft_cost(double r2, double soft) { return r2 / (1.0 + r2 / (soft * soft)); }

/* Its weight in the next round.  A pull that never quite fades would add up over thousands of points and squeeze the
 * stretches without papyrus, which only a weak length holds. */
static double soft_weight(double r2, double soft)
{
    const double t = 1.0 + r2 / (soft * soft);
    return 1.0 / (t * t);
}

static double capped(double d) { return d < UNROLL_FAR_PX ? d : UNROLL_FAR_PX; }

/* The best turn of every piece against the frame, about the middle of its points; far points fade as in the fit.
 * Points of one piece follow each other. */
static void turn_pieces(const Point *pt, size_t np, int32_t nz, const double *const x[2], UnrollPlace *place)
{
    enum { ROUNDS = 12 };
    for (size_t i = 0; i < np;) {
        size_t e = i;
        double angle = 0.0, wide = UNROLL_SOFT_START, mu = 0.0, mv = 0.0, mx = 0.0, my = 0.0;
        while (e < np && pt[e].piece == pt[i].piece) e++;
        for (int round = 0; round < ROUNDS; round++) {
            const double co = cos(angle), si = sin(angle);
            double sw = 0.0, su = 0.0, sv = 0.0, sx = 0.0, sy = 0.0, uu = 0.0, uv = 0.0, far = 0.0, all = 0.0;
            for (int pass = 0; pass < 2; pass++)            /* the weighted middle first, then the turn about it */
                for (size_t k = i; k < e; k++) {
                    int32_t id[5];
                    double c[5];
                    point_equation(&pt[k], nz, 0, id, c);
                    const double gx = residual(id, c, 4, x[0], 0.0), gy = residual(id, c, 4, x[1], 0.0);
                    double w = pt[k].weight;
                    if (round > 0) {
                        const double a = co * (pt[k].u - mu) - si * (pt[k].v - mv) + mx - gx;
                        const double b = si * (pt[k].u - mu) + co * (pt[k].v - mv) + my - gy;
                        if (pass == 0) {
                            far += w * capped(hypot(a, b));
                            all += w;
                        }
                        w *= soft_weight(a * a + b * b, UNROLL_POINT_SOFT_PX * wide);
                    }
                    if (pass == 0) {
                        sw += w;
                        su += w * pt[k].u;
                        sv += w * pt[k].v;
                        sx += w * gx;
                        sy += w * gy;
                    } else {
                        const double du = pt[k].u - su / sw, dv = pt[k].v - sv / sw, dx = gx - sx / sw, dy = gy - sy / sw;
                        uu += w * (du * dx + dv * dy);
                        uv += w * (du * dy - dv * dx);
                    }
                }
            if (all > 0.0) place[pt[i].piece].misfit_turned = far / all;    /* of the turn of the round before */
            if (round > 0) wide = wide > 2.0 ? 0.5 * wide : 1.0;
            place[pt[i].piece].angle = angle;
            if (!(sw > 0.0) || round == ROUNDS - 1) break;
            angle = uu != 0.0 || uv != 0.0 ? atan2(uv, uu) : 0.0;
            mu = su / sw;
            mv = sv / sw;
            mx = sx / sw;
            my = sy / sw;
        }
        i = e;
    }
}

typedef struct Gap { double d, w; } Gap;

static int by_gap(const void *pa, const void *pb)
{
    const Gap *a = pa, *b = pb;
    return a->d < b->d ? -1 : a->d > b->d;
}

/* share of the contact length (0..1) -> distance not exceeded by it */
static double gap_quantile(const Gap *g, size_t n, double q)
{
    double total = 0.0, sum = 0.0;
    for (size_t i = 0; i < n; i++) total += g[i].w;
    for (size_t i = 0; i < n; i++) {
        sum += g[i].w;
        if (sum >= q * total) return g[i].d;
    }
    return 0.0;
}

static int input_ok(int32_t n_pieces, const UnrollSample *s, size_t n, const UnrollContact *c, size_t nc)
{
    if (n > UINT32_MAX || n_pieces < 0) return 0;
    for (size_t i = 0; i < n; i++)
        if (s[i].piece < 0 || s[i].piece >= n_pieces || !isfinite(s[i].turn) || !isfinite(s[i].z) || !isfinite(s[i].radius) ||
            !isfinite(s[i].u) || !isfinite(s[i].v) || fabsf(s[i].turn) > 1e5f)
            return 0;
    for (size_t i = 0; i < nc; i++)
        if (c[i].p < 0 || c[i].q < 0 || c[i].p >= n_pieces || c[i].q >= n_pieces || c[i].p == c[i].q || !isfinite(c[i].dx) ||
            !isfinite(c[i].dy) || !(c[i].spread >= 0.0f) || !(c[i].count >= 0.0f))
            return 0;
    return 1;
}

int StripUnroll_place(Arena_T arena, int32_t n_pieces, const UnrollSample *samples, size_t n_samples,
                      const UnrollContact *contacts, size_t n_contacts, double height_vox, UnrollPlace *place,
                      UnrollReport *report)
{
    UnrollReport rep;
    memset(&rep, 0, sizeof rep);
    rep.converged = 1;
    if (report) *report = rep;
    if (!input_ok(n_pieces, samples, n_samples, contacts, n_contacts) || !(height_vox > 0.0)) return -1;
    if (n_pieces > 0) memset(place, 0, (size_t)n_pieces * sizeof *place);
    if (n_samples == 0) return 0;

    const Arena_Mark mark = Arena_save(arena);
    Frame f;
    double lo = samples[0].turn, hi = lo;
    for (size_t i = 0; i < n_samples; i++) {
        if (samples[i].turn < lo) lo = samples[i].turn;
        if (samples[i].turn > hi) hi = samples[i].turn;
    }
    f.first = floor(lo * UNROLL_STEPS_PER_TURN) - 2.0;
    f.w = (int32_t)(hi * UNROLL_STEPS_PER_TURN - f.first) + 3;
    f.nz = (int32_t)ceil(height_vox / UNROLL_NODE_HEIGHT_VOX);
    if (f.nz < 2) f.nz = 2;

    size_t np = 0;
    Point *pt = average_points(arena, samples, n_samples, &f, &np);
    double *radius = ARENA_ALLOC(arena, (size_t)f.w * sizeof *radius), *step = ARENA_ALLOC(arena, (size_t)f.w * sizeof *step);
    radius_of_steps(pt, np, &f, radius);
    length_of_steps(arena, pt, np, &f, radius, step);
    rep.rise = rise_of(arena, samples, n_samples, n_pieces);
    rep.first_turn = lo;
    rep.last_turn = hi;

    /* unknowns: the frame's nodes, then the pieces that have points */
    int32_t *unknown = ARENA_ALLOC(arena, (size_t)n_pieces * sizeof *unknown), n = f.w * f.nz;
    for (int32_t i = 0; i < n_pieces; i++) unknown[i] = -1;
    for (size_t i = 0; i < np; i++) if (unknown[pt[i].piece] < 0) unknown[pt[i].piece] = n++;
    for (size_t i = 0; i < n_samples; i++) place[samples[i].piece].samples++;

    size_t nk = 0;
    UnrollContact *ct = ARENA_ALLOC(arena, (n_contacts ? n_contacts : 1) * sizeof *ct);
    for (size_t i = 0; i < n_contacts; i++)
        if (unknown[contacts[i].p] >= 0 && unknown[contacts[i].q] >= 0) ct[nk++] = contacts[i];
    rep.contacts = nk;

    const size_t max = (size_t)f.w * (size_t)f.nz * 13 + np * 15 + nk * 3;
    int status = max > (size_t)INT32_MAX ? -1 : 0;
    System sys = {ARENA_ALLOC(arena, max * sizeof(int)), ARENA_ALLOC(arena, max * sizeof(int)),
                  ARENA_ALLOC(arena, max * sizeof(double)), ARENA_ALLOC(arena, (size_t)n * sizeof(double)), 0, max};
    double *x[2], *before = ARENA_CALLOC(arena, 2 * (size_t)n, sizeof *before);
    double *trust = ARENA_ALLOC(arena, (np ? np : 1) * sizeof *trust), *hold = ARENA_ALLOC(arena, (nk ? nk : 1) * sizeof *hold);
    Gap *gap = ARENA_ALLOC(arena, (nk ? nk : 1) * sizeof *gap);
    x[0] = ARENA_CALLOC(arena, n, sizeof(double));
    x[1] = ARENA_CALLOC(arena, n, sizeof(double));
    for (size_t i = 0; i < np; i++) trust[i] = 1.0;
    for (size_t i = 0; i < nk; i++) hold[i] = 1.0;

    SparseRepeat_T cache = NULL;
    rep.converged = 0;
    double wide = UNROLL_SOFT_START;        /* the soft limits start wide and close in, so the start does not decide */
    while (status == 0 && !rep.converged && rep.rounds < UNROLL_ROUNDS_MAX) {
        for (int axis = 0; axis < 2 && status == 0; axis++) {
            sys.n = 0;
            memset(sys.rhs, 0, (size_t)n * sizeof *sys.rhs);
            add_frame(&sys, &f, step, rep.rise, axis);
            for (size_t i = 0; i < np; i++) {
                int32_t id[5];
                double c[5];
                point_equation(&pt[i], f.nz, unknown[pt[i].piece], id, c);
                add_equation(&sys, id, c, 5, axis == 0 ? pt[i].u : pt[i].v, pt[i].weight * trust[i]);
            }
            for (size_t i = 0; i < nk; i++) {
                const int32_t id[2] = {unknown[ct[i].p], unknown[ct[i].q]};
                const double c[2] = {-1.0, 1.0};
                add_equation(&sys, id, c, 2, axis == 0 ? ct[i].dx : ct[i].dy, contact_weight(&ct[i]) * hold[i]);
            }
            if (Sparse_repeat_solve(&cache, n, (int)sys.n, sys.row, sys.col, sys.val, sys.rhs, x[axis]) != 0) status = -1;
        }
        if (status != 0) break;
        double cost = frame_cost(&f, step, rep.rise, x[0], x[1]);
        for (size_t i = 0; i < np; i++) {
            int32_t id[5];
            double c[5];
            point_equation(&pt[i], f.nz, unknown[pt[i].piece], id, c);
            const double a = residual(id, c, 5, x[0], pt[i].u), b = residual(id, c, 5, x[1], pt[i].v), r2 = a * a + b * b;
            cost += pt[i].weight * soft_cost(r2, UNROLL_POINT_SOFT_PX);
            trust[i] = soft_weight(r2, UNROLL_POINT_SOFT_PX * wide);
        }
        for (size_t i = 0; i < nk; i++) {
            const int32_t a = unknown[ct[i].p], b = unknown[ct[i].q];
            const double dx = x[0][b] - x[0][a] - ct[i].dx, dy = x[1][b] - x[1][a] - ct[i].dy, r2 = dx * dx + dy * dy;
            cost += contact_weight(&ct[i]) * soft_cost(r2, UNROLL_CONTACT_SOFT_PX);
            gap[i].d = sqrt(r2);
            gap[i].w = ct[i].count;
            hold[i] = soft_weight(r2, UNROLL_CONTACT_SOFT_PX * wide);
        }
        rep.last_move = 0.0;
        for (int axis = 0; axis < 2; axis++)
            for (int32_t i = f.w * f.nz; i < n; i++) {
                /* against the strip's own drift: the first piece is the reference */
                const double m = fabs((x[axis][i] - x[axis][f.w * f.nz]) - (before[axis * n + i] - before[axis * n + f.w * f.nz]));
                if (m > rep.last_move) rep.last_move = m;
            }
        memcpy(before, x[0], (size_t)n * sizeof *before);
        memcpy(before + n, x[1], (size_t)n * sizeof *before);
        rep.rounds++;
        /* done when the true cost (final soft limits) falls no more; a group held only across an empty stretch may
         * still creep, and last_move says so */
        rep.converged = wide <= 1.0 && rep.rounds > 1 && rep.cost - cost < UNROLL_DONE_SHARE * cost;
        rep.cost = cost;
        wide = wide > 2.0 ? 0.5 * wide : 1.0;
    }
    Sparse_repeat_free(&cache);

    if (status == 0) {
        double left = INFINITY, right = -INFINITY;
        double *sum = ARENA_CALLOC(arena, 2 * (size_t)n_pieces, sizeof *sum);
        for (int32_t i = 0; i < n_pieces; i++)
            if (unknown[i] >= 0) {
                place[i].x = x[0][unknown[i]];
                place[i].y = x[1][unknown[i]];
                if (place[i].x < left) left = place[i].x;
            }
        for (size_t i = 0; i < np; i++) {
            int32_t id[5];
            double c[5];
            point_equation(&pt[i], f.nz, unknown[pt[i].piece], id, c);
            sum[2 * pt[i].piece] += pt[i].weight * capped(hypot(residual(id, c, 5, x[0], pt[i].u), residual(id, c, 5, x[1], pt[i].v)));
            sum[2 * pt[i].piece + 1] += pt[i].weight;
        }
        for (int32_t i = 0; i < n_pieces; i++)
            if (unknown[i] >= 0) {
                place[i].x -= left;
                place[i].misfit = sum[2 * i] / sum[2 * i + 1];
            }
        turn_pieces(pt, np, f.nz, (const double *const *)x, place);
        for (size_t i = 0; i < n_samples; i++) {
            const double e = place[samples[i].piece].x + samples[i].u;
            if (e > right) right = e;
        }
        rep.length = right;
        qsort(gap, nk, sizeof *gap, by_gap);
        rep.contact_median = gap_quantile(gap, nk, 0.5);
        rep.contact_p90 = gap_quantile(gap, nk, 0.9);
    }
    Arena_restore(arena, mark);
    if (report) *report = rep;
    return status;
}

void StripUnroll_upright(Arena_T arena, int32_t n_pieces, const UnrollSample *s, size_t n, double *angle)
{
    enum { COUNT, U, V, Z, UU, UV, VV, UZ, VZ, ZZ, SUMS };
    const Arena_Mark mark = Arena_save(arena);
    double *m = ARENA_CALLOC(arena, (size_t)SUMS * ((size_t)n_pieces + 1), sizeof *m);
    for (size_t i = 0; i < n; i++) {
        double *q = &m[(size_t)SUMS * (size_t)s[i].piece];
        q[COUNT] += 1.0;
        q[U] += s[i].u;
        q[V] += s[i].v;
        q[Z] += s[i].z;
    }
    for (size_t i = 0; i < n; i++) {
        double *q = &m[(size_t)SUMS * (size_t)s[i].piece];
        const double u = s[i].u - q[U] / q[COUNT], v = s[i].v - q[V] / q[COUNT], z = s[i].z - q[Z] / q[COUNT];
        q[UU] += u * u;
        q[UV] += u * v;
        q[VV] += v * v;
        q[UZ] += u * z;
        q[VZ] += v * z;
        q[ZZ] += z * z;
    }
    for (int32_t i = 0; i < n_pieces; i++) {                /* height as a plane over the piece */
        const double *q = &m[(size_t)SUMS * (size_t)i], det = q[UU] * q[VV] - q[UV] * q[UV];
        angle[i] = 0.0;
        if (q[COUNT] < UNROLL_UPRIGHT_POINTS || !(det > 1e-6 * q[UU] * q[VV]) || !(q[ZZ] > 0.0)) continue;
        const double a = (q[UZ] * q[VV] - q[VZ] * q[UV]) / det, b = (q[VZ] * q[UU] - q[UZ] * q[UV]) / det;
        const double rest = 1.0 - (a * q[UZ] + b * q[VZ]) / q[ZZ];
        if (hypot(a, b) >= UNROLL_UPRIGHT_SLOPE && rest <= UNROLL_UPRIGHT_REST * UNROLL_UPRIGHT_REST) angle[i] = atan2(a, b);
    }
    Arena_restore(arena, mark);
}

int StripUnroll_rows(const uint32_t *papyrus, int32_t columns, int32_t row_width, int32_t n_rows, int32_t reach, int32_t *cut)
{
    if (columns < 0 || row_width <= 0 || n_rows <= 0 || (int64_t)row_width * n_rows < columns) return -1;
    cut[0] = 0;
    for (int32_t k = 1; k < n_rows; k++) {
        const int32_t ideal = (int32_t)((int64_t)columns * k / n_rows);
        int32_t lo = ideal - reach, hi = ideal + reach, best = -1;
        const int64_t rest = (int64_t)row_width * (n_rows - k);     /* room in the rows after this break */
        if (lo < cut[k - 1]) lo = cut[k - 1];
        if ((int64_t)columns - lo > rest) lo = (int32_t)((int64_t)columns - rest);
        if (hi > cut[k - 1] + row_width) hi = cut[k - 1] + row_width;
        if (hi > columns) hi = columns;
        for (int32_t c = lo; c <= hi; c++) {
            const uint32_t here = c < columns ? papyrus[c] : 0u, least = best >= 0 && best < columns ? papyrus[best] : 0u;
            if (best < 0 || here < least || (here == least && abs(c - ideal) < abs(best - ideal))) best = c;
        }
        if (best < 0) return -1;
        cut[k] = best;
    }
    cut[n_rows] = columns;
    return 0;
}

int32_t StripUnroll_shorten(const uint32_t *papyrus, int32_t columns, int32_t longest, int32_t *moved)
{
    int32_t out = 0;
    for (int32_t i = 0; i < columns;) {
        int32_t e = i;
        while (e < columns && papyrus[e] == 0) e++;
        const int32_t run = e - i, keep = run > longest ? longest : run, head = keep / 2;
        for (int32_t k = 0; k < run; k++) {
            const int32_t tail = k - (run - keep);          /* kept: the first `head` columns and the last keep - head */
            moved[i + k] = out + (k < head ? k : tail > head ? tail : head);
        }
        out += keep;
        i = e;
        if (i < columns) moved[i++] = out++;
    }
    moved[columns] = out;
    return out;
}

/* Pixels of the mask at (x, y) that lie on marked cells; stops at the first one when `any`. */
static uint32_t count_marked(const UnrollMask *m, int32_t x, int32_t y, const uint8_t *ground, int32_t columns, int32_t rows,
                             int any)
{
    uint32_t n = 0;
    for (int32_t r = 0; r < m->h; r++) {
        if (y + r < 0 || y + r >= rows) continue;
        const uint8_t *g = ground + (size_t)(y + r) * (size_t)columns, *on = m->on + (size_t)r * (size_t)m->w;
        const int32_t from = x < 0 ? -x : 0, to = x + m->w > columns ? columns - x : m->w;
        for (int32_t c = from; c < to; c++)
            if (on[c] && g[x + c]) {
                n++;
                if (any) return n;
            }
    }
    return n;
}

static void mark_mask(const UnrollMask *m, uint8_t *ground, int32_t columns, int32_t rows)
{
    for (int32_t r = 0; r < m->h; r++) {
        if (m->y + r < 0 || m->y + r >= rows) continue;
        uint8_t *g = ground + (size_t)(m->y + r) * (size_t)columns;
        const uint8_t *on = m->on + (size_t)r * (size_t)m->w;
        for (int32_t c = 0; c < m->w; c++)
            if (on[c] && m->x + c >= 0 && m->x + c < columns) g[m->x + c] = 1;
    }
}

int32_t StripUnroll_overlaps(Arena_T arena, const UnrollMask *mask, int32_t n, const int32_t *rank, int32_t columns,
                             int32_t rows, double share, int32_t max_w, int32_t max_h, uint8_t *parked, uint32_t *hidden)
{
    const Arena_Mark mark = Arena_save(arena);
    uint8_t *ground = ARENA_CALLOC(arena, (size_t)columns * (size_t)rows, 1);
    int32_t count = 0;
    for (int32_t k = 0; k < n; k++) {
        const int32_t i = rank[k];
        uint32_t all = 0;
        hidden[i] = 0;
        if (!parked[i]) {
            for (size_t c = 0; c < (size_t)mask[i].w * (size_t)mask[i].h; c++) all += mask[i].on[c] != 0;
            hidden[i] = count_marked(&mask[i], mask[i].x, mask[i].y, ground, columns, rows, 0);
            parked[i] = (uint8_t)((double)hidden[i] > share * (double)all && mask[i].w <= max_w && mask[i].h <= max_h);
        }
        if (parked[i]) count++;
        else mark_mask(&mask[i], ground, columns, rows);
    }
    Arena_restore(arena, mark);
    return count;
}

/* 1 when columns [x, x + w) lie inside one row of the page. */
static int inside_row(const int32_t *cut, int32_t n_rows, int32_t x, int32_t w)
{
    for (int32_t r = 0; r < n_rows; r++) if (x >= cut[r] && x + w <= cut[r + 1]) return 1;
    return 0;
}

int StripUnroll_park(Arena_T arena, UnrollMask *mask, int32_t n, const int32_t *rank, int32_t columns, int32_t rows,
                     int32_t band_top, int32_t band_end, const int32_t *cut, int32_t n_rows, const uint8_t *parked)
{
    enum { STEP = 4 };
    const Arena_Mark mark = Arena_save(arena);
    uint8_t *ground = ARENA_CALLOC(arena, (size_t)columns * (size_t)rows, 1);
    int status = 0;
    for (int32_t i = 0; i < n; i++) if (!parked[i]) mark_mask(&mask[i], ground, columns, rows);
    for (int32_t k = 0; k < n && status == 0; k++) {
        const int32_t i = rank[k];
        if (!parked[i]) continue;
        const int32_t x0 = mask[i].x < 0 ? 0 : mask[i].x > columns ? columns : mask[i].x;
        int found = 0;
        for (int32_t d = 0; d <= columns + STEP && !found; d += STEP)
            for (int side = 0; side < (d ? 2 : 1) && !found; side++) {
                const int32_t x = side ? x0 - d : x0 + d;
                if (x < 0 || x + mask[i].w > columns || !inside_row(cut, n_rows, x, mask[i].w)) continue;
                for (int32_t y = band_top; y + mask[i].h <= band_end && !found; y += STEP)
                    if (count_marked(&mask[i], x, y, ground, columns, rows, 1) == 0) {
                        mask[i].x = x;
                        mask[i].y = y;
                        found = 1;
                    }
            }
        if (found) mark_mask(&mask[i], ground, columns, rows);
        else status = -1;
    }
    Arena_restore(arena, mark);
    return status;
}

/* ---------------------------------------------------------------- selftest */

static uint32_t rnd(uint32_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    return *s;
}

static double unit(uint32_t *s) { return (double)(rnd(s) % 100000u) / 100000.0; }

/* length of the sheet from turn 0 to turn t of a roll whose radius falls from 620 by 17 a turn */
static double roll_length(double t) { return 2.0 * M_PI * (620.0 * t - 8.5 * t * t); }

static int test_place(Arena_T arena)
{
    enum { TURNS = 14, ACROSS = 3, DOWN = 3, N = TURNS * ACROSS * DOWN, PER = 220 };
    const Arena_Mark mark = Arena_save(arena);
    const double height = 1200.0;
    UnrollSample *s = ARENA_ALLOC(arena, (size_t)N * PER * sizeof *s);
    UnrollContact *c = ARENA_ALLOC(arena, 4 * (size_t)N * sizeof *c);
    UnrollPlace place[N];
    UnrollReport r;
    double tx[N], ty[N], worst = 0.0;
    size_t ns = 0, nc = 0;
    uint32_t q = 99u;
    int bad = 0;
    for (int32_t i = 0; i < N; i++) {                       /* a third of a turn wide, a third of the height */
        const double t0 = (double)(i / DOWN) / ACROSS, z0 = (double)(i % DOWN) * height / DOWN;
        tx[i] = roll_length(t0);
        ty[i] = 1.02 * z0;
        if (i / DOWN % 7 == 5) continue;                    /* a stretch without papyrus: no points there */
        for (int k = 0; k < PER; k++) {
            const double t = t0 + unit(&q) / ACROSS, z = z0 + unit(&q) * height / DOWN;
            s[ns++] = (UnrollSample){i, (float)t, (float)z, (float)(620.0 - 17.0 * t), (float)(roll_length(t) - tx[i] + 2.0 * unit(&q)),
                                     (float)(1.02 * z - ty[i] + 2.0 * unit(&q))};
        }
    }
    for (int32_t i = 0; i < N; i++) {
        const int32_t other[2] = {i + DOWN, i % DOWN + 1 < DOWN ? i + 1 : N};
        for (int k = 0; k < 2; k++) {
            const int32_t j = other[k];
            const int wrong = rnd(&q) % 12u == 0;           /* a contact with the wrong wrap */
            if (j < N)
                c[nc++] = (UnrollContact){i, j, (float)(tx[j] - tx[i] + (wrong ? 900.0 : 0.0)), (float)(ty[j] - ty[i]), 3.0f, 300.0f};
        }
    }
    if (StripUnroll_place(arena, N, s, ns, c, nc, height, place, &r) != 0 || !r.converged) bad++;
    int32_t ref = 0;
    for (int32_t i = 0; i < N; i++) {
        if (place[i].samples == 0) { bad += i / DOWN % 7 != 5; continue; }
        const double e = hypot((place[i].x - place[ref].x) - (tx[i] - tx[ref]), (place[i].y - place[ref].y) - (ty[i] - ty[ref]));
        if (e > worst) worst = e;
    }
    /* an empty third of a turn (about 1,000 px) is bridged by the circle's length and the frame: 1% of the strip */
    if (worst > 0.01 * roll_length(TURNS)) bad++;
    if (r.contact_median > 3.0 || fabs(r.rise - 1.02) > 0.01) bad++;
    fprintf(stderr, "  strip_unroll: %d pieces, worst %.1f px of %.0f, contacts %.2f px, %d rounds\n", N, worst, roll_length(TURNS),
            r.contact_median, r.rounds);
    s[0].piece = N;
    if (StripUnroll_place(arena, N, s, ns, c, nc, height, place, &r) != -1) bad++;
    if (StripUnroll_place(arena, 0, NULL, 0, NULL, 0, height, NULL, &r) != 0) bad++;
    Arena_restore(arena, mark);
    return bad;
}

/* Papyrus on one half of every turn only, on an off-centre roll whose other half is 0.6 times as long per degree (the
 * innermost turns have both halves and show it).  One piece slips a wrap inside, and a crumb at the rim of an empty half is
 * shown far too short.  The empty halves must keep their length: nothing may squeeze them. */
static int test_empty_half(Arena_T arena)
{
    enum { TURNS = 40, FULL = 8, N = 2 * TURNS, PER = 400, RIM = 34 };
    const Arena_Mark mark = Arena_save(arena);
    UnrollSample *s = ARENA_ALLOC(arena, (size_t)(N + 1) * PER * sizeof *s);
    UnrollPlace *place = ARENA_ALLOC(arena, (N + 1) * sizeof *place);
    double at[N + 1], worst = 0.0;
    UnrollReport r;
    size_t ns = 0;
    uint32_t q = 5u;
    at[0] = 0.0;
    for (int32_t i = 0; i < N; i++) {                       /* half turn i: long half when even */
        const double radius = 2300.0 - 7.5 * i, length = M_PI * radius * (i % 2 ? 0.75 : 1.25);
        at[i + 1] = at[i] + length;
        if (i % 2 && i < N - 2 * FULL) continue;
        for (int k = 0; k < PER; k++) {
            const double f = unit(&q), z = unit(&q) * 1000.0;
            const int slipped = i == 20 && f > 0.9;         /* a tenth of this piece counts one turn too many */
            s[ns++] = (UnrollSample){i, (float)(0.5 * (i + f) + slipped), (float)z, (float)radius, (float)(f * length), (float)z};
        }
        for (int k = 0; k < PER && i == RIM; k++) {         /* the crumb: 0.12 of a half turn, two thirds of it beyond the rim */
            const double f = 0.12 * unit(&q), z = unit(&q) * 1000.0;
            s[ns++] = (UnrollSample){N, (float)(0.5 * (i + 0.96 + f)), (float)z, (float)radius, (float)(0.4 * f * length), (float)z};
        }
    }
    int bad = StripUnroll_place(arena, N + 1, s, ns, NULL, 0, 1000.0, place, &r) != 0 || !r.converged;
    for (int32_t i = 2; i < N; i++) {
        if (place[i].samples == 0 || i == 20) continue;
        const int32_t before = place[i - 1].samples && i - 1 != 20 ? i - 1 : i - 2;
        if (before == 20) continue;
        const double e = fabs((place[i].x - place[before].x) - (at[i] - at[before])) / (at[i] - at[before]);
        if (e > worst) worst = e;
    }
    bad += worst > 0.04;                                    /* the shape fades to the circle towards the outside */
    fprintf(stderr, "  strip_unroll: empty halves: worst step %.1f%% off, %d rounds\n", 100.0 * worst, r.rounds);
    Arena_restore(arena, mark);
    return bad;
}

static int test_rows(void)
{
    uint32_t p[100];
    int32_t cut[4];
    int bad = 0;
    for (int i = 0; i < 100; i++) p[i] = 10u;
    p[30] = 2u;
    p[70] = 0u;
    if (StripUnroll_rows(p, 100, 50, 3, 8, cut) != 0 || cut[0] != 0 || cut[1] != 30 || cut[2] != 70 || cut[3] != 100) bad++;
    if (StripUnroll_rows(p, 100, 34, 3, 8, cut) != 0) bad++;
    for (int k = 0; k < 3; k++) bad += cut[k + 1] - cut[k] > 34;
    if (StripUnroll_rows(p, 100, 33, 3, 8, cut) != -1) bad++;
    if (StripUnroll_rows(p, 0, 33, 3, 8, cut) != 0 || cut[3] != 0) bad++;
    return bad;
}

static int test_shorten(void)
{
    /* papyrus at 0, 4..5, 16: the run of 3 stays, the run of 10 loses its middle, the end run of 2 stays */
    uint32_t p[19] = {0};
    int32_t moved[20];
    int bad = 0;
    p[0] = p[4] = p[5] = p[16] = 7u;
    bad += StripUnroll_shorten(p, 19, 4, moved) != 13;
    bad += moved[0] != 0 || moved[4] != 4 || moved[5] != 5 || moved[6] != 6 || moved[7] != 7 || moved[15] != 9 || moved[14] != 8;
    bad += moved[16] != 10 || moved[18] != 12 || moved[19] != 13 || moved[10] != 8;
    for (int i = 0; i < 19; i++) bad += moved[i + 1] < moved[i];
    bad += StripUnroll_shorten(p, 0, 4, moved) != 0 || moved[0] != 0;
    return bad;
}

static int test_park(Arena_T arena)
{
    enum { W = 200, H = 100 };
    uint8_t on[40 * 40], parked[5] = {0, 0, 0, 0, 1};
    uint32_t hidden[5];
    int bad = 0;
    memset(on, 1, sizeof on);
    /* 0 large; 1 just touches it (stays); 2 and 3 lie on it (parked side by side); 4 has no place on the strip */
    UnrollMask m[5] = {{on, 40, 40, 50, 5}, {on, 20, 20, 85, 10}, {on, 16, 16, 60, 12}, {on, 16, 16, 62, 14}, {on, 10, 10, 95, 10}};
    const int32_t rank[5] = {0, 1, 2, 3, 4}, cut[3] = {0, 70, W};
    if (StripUnroll_overlaps(arena, m, 5, rank, W, H, 0.35, 30, 30, parked, hidden) != 3) bad++;
    bad += parked[0] || parked[1] || !parked[2] || !parked[3] || !parked[4] || hidden[0] != 0 || hidden[1] != 5u * 20u;
    if (StripUnroll_park(arena, m, 5, rank, W, H, 60, 90, cut, 2, parked) != 0) bad++;
    bad += m[2].y != 60 || m[3].y < 60 || m[0].x != 50 || m[4].x != 95;
    for (int k = 2; k < 4; k++) bad += m[k].x < 70 && m[k].x + 16 > 70;                 /* not across the row break */
    bad += abs(m[2].x - m[3].x) < 16 && abs(m[2].y - m[3].y) < 16;                      /* not on each other */
    bad += StripUnroll_park(arena, m, 5, rank, W, H, 60, 70, cut, 2, parked) != -1;     /* no room */
    /* too tall for the band: it stays where it is */
    memset(parked, 0, sizeof parked);
    m[2].x = 60;
    m[2].y = 12;
    if (StripUnroll_overlaps(arena, m, 3, rank, W, H, 0.35, 30, 10, parked, hidden) != 0 || hidden[2] != 256u) bad++;
    return bad;
}

/* Three rows of pieces, one of them shown turned by 50 degrees, and a turned one that is alone at its place: their own
 * height finds both, and after turning them back the frame finds nothing left to turn. */
static int test_turn(Arena_T arena)
{
    enum { ACROSS = 9, DOWN = 3, N = ACROSS * DOWN + 1, PER = 300, ODD = 4 * DOWN + 1, ALONE = N - 1 };
    const Arena_Mark mark = Arena_save(arena);
    const double turn = 50.0 * M_PI / 180.0;
    UnrollSample *s = ARENA_ALLOC(arena, (size_t)N * PER * sizeof *s);
    UnrollPlace place[N];
    UnrollReport r;
    double up[N];
    uint32_t q = 17u;
    int bad = 0;
    for (int32_t i = 0; i < N; i++)
        for (int k = 0; k < PER; k++) {
            const double t0 = (i / DOWN) / 6.0, t = t0 + unit(&q) / 6.0, z = 600.0 * (i % DOWN + unit(&q));
            const double u = roll_length(t) - roll_length(t0), v = z, a = i == ODD || i == ALONE ? turn : 0.0;
            s[(size_t)i * PER + (size_t)k] = (UnrollSample){i, (float)t, (float)z, (float)(620.0 - 17.0 * t),
                (float)(cos(a) * u + sin(a) * v), (float)(cos(a) * v - sin(a) * u)};               /* frame = R(a) * piece */
        }
    StripUnroll_upright(arena, N, s, (size_t)N * PER, up);
    for (int32_t i = 0; i < N; i++) bad += fabs(up[i] - (i == ODD || i == ALONE ? turn : 0.0)) > 0.01;
    for (size_t i = 0; i < (size_t)N * PER; i++) {
        const double c = cos(up[s[i].piece]), e = sin(up[s[i].piece]), u = s[i].u, v = s[i].v;
        s[i].u = (float)(c * u - e * v);
        s[i].v = (float)(e * u + c * v);
    }
    bad += StripUnroll_place(arena, N, s, (size_t)N * PER, NULL, 0, 600.0 * DOWN, place, &r) != 0;
    for (int32_t i = 0; i < N; i++) bad += fabs(place[i].angle) > 0.02 || place[i].misfit > 25.0;
    /* a small turn among neighbours is the frame's to find */
    for (size_t i = (size_t)ODD * PER; i < (size_t)(ODD + 1) * PER; i++) {
        const double u = s[i].u, v = s[i].v;
        s[i].u = (float)(cos(0.15) * u + sin(0.15) * v);
        s[i].v = (float)(cos(0.15) * v - sin(0.15) * u);
    }
    bad += StripUnroll_place(arena, N, s, (size_t)N * PER, NULL, 0, 600.0 * DOWN, place, &r) != 0;
    bad += place[ODD].angle < 0.02 || place[ODD].angle > 0.18 || place[ODD].misfit_turned > place[ODD].misfit;
    fprintf(stderr, "  strip_unroll: turned pieces found at %.1f and %.1f of 50 deg\n", up[ODD] * 180.0 / M_PI, up[ALONE] * 180.0 / M_PI);
    Arena_restore(arena, mark);
    return bad;
}

int StripUnroll_selftest(void)
{
    Arena_T arena = Arena_new();
    const int a = test_place(arena), e = test_empty_half(arena), t = test_turn(arena), b = test_rows() + test_shorten(), c = test_park(arena);
    Arena_dispose(&arena);
    fprintf(stderr, "  strip_unroll selftest: %s (place %d, empty %d, turn %d, rows %d, park %d)\n", a + e + t + b + c ? "FAILED" : "ok", a,
            e, t, b, c);
    return a + e + t + b + c ? 1 : 0;
}
