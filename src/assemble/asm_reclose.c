#include "asm_reclose.h"
#include "../flatten/sparse_solve.h"
#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define ARC_ROUNDS 8                       /* Gauss-Newton rounds, each re-linearized at the current motion */
#define ARC_DAMP 1e-3                      /* per-chart step damping (witness weights are vox of boundary) */
#define ARC_PIN 1e9                        /* the gauge chart's damping */
#define ARC_SIGMA 4.0   /* Retain the baseline robust force scale while relaxing seam admission. */

static int arc_used(const AsmFieldSeam *s, const int32_t *local)
{
    return s->required && s->complete && s->a != s->b && local[s->a] >= 0 && local[s->b] >= 0;
}

/* every field vertex under the charts' motions x = (tx, ty, theta) per local chart, rotating about its pivot */
static void arc_apply(const AsmField *f, const int32_t *local, const double *pivot, const double *x, double *uv)
{
    for (size_t v = 0; v < f->nv; v++) {
        size_t l = (size_t)local[f->vertex_chart[v]];
        const double *p = pivot + 2*l, *m = x + 3*l;
        double c = cos(m[2]), s = sin(m[2]), u = f->uv[2*v] - p[0], w = f->uv[2*v+1] - p[1];
        uv[2*v] = c*u - s*w + p[0] + m[0];
        uv[2*v+1] = s*u + c*w + p[1] + m[1];
    }
}

static size_t arc_failing(const AsmField *f, const int32_t *local, const double *uv)
{
    size_t failing = 0;
    for (size_t s = 0; s < f->n_seams; s++) {
        if (!arc_used(f->seams + s, local)) continue;
        AsmSeamMeasure m; AsmField_seam(f, s, uv, &m);
        failing += !m.pass;
    }
    return failing;
}

/* the robust (Cauchy) energy of the used seams' witness rows at uv */
static double arc_energy(const AsmField *f, const int32_t *local, const double *uv)
{
    double e = 0.0, s2 = ARC_SIGMA * ARC_SIGMA;
    for (size_t s = 0; s < f->n_seams; s++) {
        const AsmFieldSeam *seam = f->seams + s;
        if (!arc_used(seam, local)) continue;
        for (size_t k = 0; k < seam->count; k++) {
            const AsmWitness *w = f->witness + seam->first + k;
            if (!w->valid || !(w->weight > 0)) continue;
            for (int dir = 0; dir < 2; dir++) {
                double r[2]; AsmField_residual(w, dir, uv, r);
                e += 0.5 * w->weight * s2 * log1p((r[0]*r[0] + r[1]*r[1]) / s2);
            }
        }
    }
    return e;
}

int AsmReclose_solve(Arena_T scratch, const AsmField *f, double *uv_out, AsmRecloseStats *st)
{
    memset(st, 0, sizeof *st);
    double started = ves_clock_sec();
    if (!f || !f->run || !f->uv || !f->vertex_chart || !f->vertex_offset || !uv_out) return -1;
    memcpy(uv_out, f->uv, 2*f->nv * sizeof *uv_out);
    size_t ncr = f->run->n_charts;
    Arena_Mark mark = Arena_save(scratch);
    int rc = -1;
    int32_t *local = ARENA_ALLOC(scratch, (ncr ? ncr : 1) * sizeof *local);
    size_t n = 0;
    for (size_t c = 0; c < ncr; c++) local[c] = f->vertex_offset[c] == SIZE_MAX ? -1 : (int32_t)n++;
    st->charts = n;
    size_t used = 0;
    for (size_t s = 0; s < f->n_seams; s++) used += arc_used(f->seams + s, local);
    st->seams = used;
    st->failing_before = st->failing_after = arc_failing(f, local, f->uv);
    if (!st->failing_before || n < 2) { rc = 0; goto done; }
    if (3*n > (size_t)INT_MAX / 2 || used > ((size_t)INT_MAX - 3*n) / 21) goto done;
    /* pivots (uv centroids), mean squared radii and vertex counts of the charts */
    double *pivot = ARENA_CALLOC(scratch, 2*n, sizeof *pivot), *radius2 = ARENA_CALLOC(scratch, n, sizeof *radius2);
    size_t *count = ARENA_CALLOC(scratch, n, sizeof *count);
    for (size_t v = 0; v < f->nv; v++) {
        size_t l = (size_t)local[f->vertex_chart[v]];
        pivot[2*l] += f->uv[2*v]; pivot[2*l+1] += f->uv[2*v+1]; count[l]++;
    }
    size_t gauge = 0;
    for (size_t l = 0; l < n; l++) {
        if (count[l]) { pivot[2*l] /= (double)count[l]; pivot[2*l+1] /= (double)count[l]; }
        if (count[l] > count[gauge]) gauge = l;
    }
    for (size_t v = 0; v < f->nv; v++) {
        size_t l = (size_t)local[f->vertex_chart[v]];
        double dx = f->uv[2*v] - pivot[2*l], dy = f->uv[2*v+1] - pivot[2*l+1];
        radius2[l] += dx*dx + dy*dy;
    }
    for (size_t l = 0; l < n; l++) radius2[l] = count[l] ? fmax(radius2[l] / (double)count[l], 1.0) : 1.0;
    /* one 6x6 normal block per used seam (its two charts' unknowns), plus the damped diagonal */
    size_t cap = 21*used + 3*n;
    int *rows = ARENA_ALLOC(scratch, cap * sizeof *rows), *cols = ARENA_ALLOC(scratch, cap * sizeof *cols);
    double *vals = ARENA_ALLOC(scratch, cap * sizeof *vals);
    double *x = ARENA_CALLOC(scratch, 3*n, sizeof *x), *trial = ARENA_ALLOC(scratch, 3*n * sizeof *trial);
    double *step = ARENA_ALLOC(scratch, 3*n * sizeof *step), *rhs = ARENA_ALLOC(scratch, 3*n * sizeof *rhs);
    double *uv = ARENA_ALLOC(scratch, 2*f->nv * sizeof *uv), *uv_try = ARENA_ALLOC(scratch, 2*f->nv * sizeof *uv_try);
    memcpy(uv, f->uv, 2*f->nv * sizeof *uv);
    double energy = arc_energy(f, local, uv), s2 = ARC_SIGMA * ARC_SIGMA;
    if (!isfinite(energy)) goto done;
    for (int round = 0; round < ARC_ROUNDS; round++) {
        size_t nt = 0;
        memset(rhs, 0, 3*n * sizeof *rhs);
        for (size_t s = 0; s < f->n_seams; s++) {
            const AsmFieldSeam *seam = f->seams + s;
            if (!arc_used(seam, local)) continue;
            int32_t la = local[seam->a], lb = local[seam->b];
            double H[6][6] = {{0}}, g[6] = {0};
            for (size_t k = 0; k < seam->count; k++) {
                const AsmWitness *w = f->witness + seam->first + k;
                if (!w->valid || !(w->weight > 0)) continue;
                for (int dir = 0; dir < 2; dir++) {
                    double r[2]; AsmField_residual(w, dir, uv, r);
                    /* IRLS weight of the row: d/dr of the Cauchy energy is weight * r / (1 + |r|^2 / sigma^2) */
                    double omega = 0.5 * w->weight / (1.0 + (r[0]*r[0] + r[1]*r[1]) / s2);
                    /* d r / d (a's three, b's three unknowns): the row is sum_t a_t uv[v_t], a_3 = -(a_0+a_1+a_2) */
                    double A[2][6] = {{0}};
                    int ok = 1;
                    double origin = -(w->coefficient[dir][0] + w->coefficient[dir][1] + w->coefficient[dir][2]);
                    for (int t = 0; t < 4 && ok; t++) {
                        double a = t < 3 ? w->coefficient[dir][t] : origin;   /* exactly AsmField_residual's row */
                        if (!(a > 0.0 || a < 0.0)) continue;
                        size_t v = (size_t)w->vertex[dir][t];
                        int32_t l = local[f->vertex_chart[v]];
                        int side = l == la ? 0 : l == lb ? 1 : -1;
                        if (side < 0) { ok = 0; break; }
                        /* d uv[v] / d (tx, ty, theta) = [[1, 0, -dy], [0, 1, dx]], d = uv[v] - pivot - t */
                        const double *p = pivot + 2*(size_t)l, *m = x + 3*(size_t)l;
                        double dx = uv[2*v] - p[0] - m[0], dy = uv[2*v+1] - p[1] - m[1];
                        A[0][3*side] += a; A[0][3*side+2] -= a*dy;
                        A[1][3*side+1] += a; A[1][3*side+2] += a*dx;
                    }
                    if (!ok) continue;
                    for (int i = 0; i < 6; i++) {
                        g[i] += omega * (A[0][i]*r[0] + A[1][i]*r[1]);
                        for (int j = 0; j <= i; j++) H[i][j] += omega * (A[0][i]*A[0][j] + A[1][i]*A[1][j]);
                    }
                }
            }
            int base[2] = { 3*(int)la, 3*(int)lb };
            for (int i = 0; i < 6; i++) {
                int gi = base[i / 3] + i % 3;
                rhs[gi] -= g[i];
                for (int j = 0; j <= i; j++) {
                    int gj = base[j / 3] + j % 3;
                    if (!(H[i][j] > 0.0 || H[i][j] < 0.0)) continue;
                    rows[nt] = gi > gj ? gi : gj; cols[nt] = gi > gj ? gj : gi; vals[nt] = H[i][j]; nt++;
                }
            }
        }
        for (size_t l = 0; l < n; l++) for (int j = 0; j < 3; j++) {
            double d = l == gauge ? ARC_PIN : ARC_DAMP;
            rows[nt] = cols[nt] = (int)(3*l + (size_t)j);
            vals[nt] = j < 2 ? d : d * radius2[l]; nt++;
        }
        memset(step, 0, 3*n * sizeof *step);
        if (Sparse_solve_sym((int)(3*n), (int)nt, rows, cols, vals, rhs, step, SPARSE_SPD)) goto done;
        /* a step that lowers the robust energy, halved up to four times */
        int moved = 0;
        double previous = energy;
        for (double alpha = 1.0; alpha > 0.06; alpha *= 0.5) {
            for (size_t i = 0; i < 3*n; i++) trial[i] = x[i] + alpha * step[i];
            arc_apply(f, local, pivot, trial, uv_try);
            double e = arc_energy(f, local, uv_try);
            if (isfinite(e) && e < energy) {
                memcpy(x, trial, 3*n * sizeof *x); memcpy(uv, uv_try, 2*f->nv * sizeof *uv); energy = e; moved = 1; break;
            }
        }
        st->iterations++;
        if (!moved || previous - energy <= 1e-9 * previous) break;
    }
    st->failing_after = arc_failing(f, local, uv);
    for (size_t v = 0; v < f->nv; v++) {
        double dx = uv[2*v] - f->uv[2*v], dy = uv[2*v+1] - f->uv[2*v+1];
        st->max_move = fmax(st->max_move, sqrt(dx*dx + dy*dy));
    }
    memcpy(uv_out, uv, 2*f->nv * sizeof *uv_out);
    rc = 0;
done:
    st->seconds = ves_clock_sec() - started;
    Arena_restore(scratch, mark);
    return rc;
}

int AsmReclose_contacts(AsmField *f, const double *uv, AsmContactStats *before, AsmContactStats *after)
{
    memset(before, 0, sizeof *before); memset(after, 0, sizeof *after);
    if (!f || !uv) return -1;
    if (!f->nf) return 0;
    if (!f->contacts && AsmField_build_contacts(f)) return -1;
    if (!f->contacts || AsmContacts_refit(f->contacts, f->uv)) return -1;
    if (AsmContacts_measure(f->contacts, f->uv, NULL, NULL, NULL, before)) return -1;
    int rc = AsmContacts_rebuild(f->contacts, uv) || AsmContacts_refit(f->contacts, uv) ||
             AsmContacts_measure(f->contacts, uv, NULL, NULL, NULL, after) ? -1 : 0;
    /* leave the query partitioned for the field's own coordinates */
    if (AsmContacts_rebuild(f->contacts, f->uv) || AsmContacts_refit(f->contacts, f->uv)) rc = -1;
    return rc;
}

/* ---- selftest -------------------------------------------------------------------------------------------- */

typedef struct ArcFixture { Arena_T arena; AsmRun run; AsmField f; } ArcFixture;

/* nc charts of v vertices each, seams with s point witnesses each (filled by the caller) */
static void arc_fixture(ArcFixture *x, size_t nc, size_t v, size_t seams, size_t s)
{
    memset(x, 0, sizeof *x);
    x->arena = Arena_new();
    x->run.n_charts = nc;
    AsmField *f = &x->f;
    f->arena = x->arena; f->run = &x->run; f->nv = nc * v; f->charts = nc;
    f->uv = ARENA_CALLOC(x->arena, 2 * f->nv, sizeof *f->uv);
    f->vertex_chart = ARENA_ALLOC(x->arena, f->nv * sizeof *f->vertex_chart);
    f->vertex_offset = ARENA_ALLOC(x->arena, nc * sizeof *f->vertex_offset);
    f->seams = ARENA_CALLOC(x->arena, seams, sizeof *f->seams);
    f->witness = ARENA_CALLOC(x->arena, seams * s, sizeof *f->witness);
    f->n_seams = seams; f->n_witness = seams * s;
    for (size_t c = 0; c < nc; c++) {
        f->vertex_offset[c] = c * v;
        for (size_t k = 0; k < v; k++) f->vertex_chart[c*v + k] = (int32_t)c;
    }
}

/* seam `index` between charts a and b: witness j pairs field vertices va[j] and vb[j] */
static void arc_point_seam(AsmField *f, size_t index, int32_t a, int32_t b, const int32_t *va, const int32_t *vb, size_t s)
{
    AsmFieldSeam *seam = f->seams + index;
    seam->relation = index; seam->first = index * s; seam->count = s; seam->a = a; seam->b = b;
    seam->complete = seam->parity = seam->source_run = seam->required = 1;
    for (size_t j = 0; j < s; j++) {
        AsmWitness *w = f->witness + seam->first + j;
        w->valid = 1; w->weight = 2.0;
        for (int dir = 0; dir < 2; dir++) {
            int32_t self = dir ? vb[j] : va[j], other = dir ? va[j] : vb[j];
            w->vertex[dir][0] = w->vertex[dir][1] = w->vertex[dir][2] = self; w->vertex[dir][3] = other;
            w->coefficient[dir][0] = 1.0; w->coefficient[dir][3] = -1.0;
        }
    }
}

/* A ring of six charts round a circle, each spanning 60 degrees, with a seam of six point witnesses (radii 55..65)
 * along each shared radial edge. The layout carries a loop-closure drift: chart c is turned by 0.03 c rad about
 * the ring's centre, so each seam is off by ~1.8 vox (passing) except the closing one (chart 5 to chart 0, ~9 vox),
 * and rigid motions can close the ring exactly (chart 5 moves ~10 vox). With `wrong`, a seventh seam ties chart 0's
 * edge to points ~82 vox away inside chart 3: it must stay failing without holding the ring open, and the ring must
 * not fold onto it. Its seams are 10 vox long on 60 vox charts, so each is a cheap hinge: the outlier's Cauchy pull
 * bends the ring within tolerance (~26 vox at chart 3, the robust optimum here; cube seams are ~128 vox long). */
static int arc_ring_case(int wrong)
{
    enum { NC = 6, S = 6, V = 3 * S };   /* vertex groups per chart: left edge, right edge, interior */
    ArcFixture x; arc_fixture(&x, NC, V, NC + (wrong ? 1 : 0), S);
    AsmField *f = &x.f;
    const double step = 2.0 * 3.14159265358979323846 / NC, drift = 0.03;
    for (int c = 0; c < NC; c++) {
        double turn = c * drift, ct = cos(turn), sn = sin(turn);
        for (int e = 0; e < 3; e++) for (int j = 0; j < S; j++) {
            double ang = e < 2 ? (c + e) * step : (c + 0.5) * step, rr = (e < 2 ? 55.0 : 20.0) + 2.0 * j;
            double px = rr * cos(ang), py = rr * sin(ang);
            size_t v = (size_t)(c * V + e * S + j);
            f->uv[2*v] = ct * px - sn * py; f->uv[2*v+1] = sn * px + ct * py;
        }
    }
    int32_t va[S], vb[S];
    for (int s = 0; s < NC; s++) {
        int a = s, b = (s + 1) % NC;
        for (int j = 0; j < S; j++) { va[j] = a * V + S + j; vb[j] = b * V + j; }   /* a's right edge meets b's left */
        arc_point_seam(f, (size_t)s, a, b, va, vb, S);
    }
    if (wrong) {
        for (int j = 0; j < S; j++) { va[j] = j; vb[j] = 3 * V + 2 * S + j; }
        arc_point_seam(f, NC, 0, 3, va, vb, S);
    }
    double *uv = ARENA_ALLOC(x.arena, 2 * f->nv * sizeof *uv);
    AsmRecloseStats st;
    int rc = AsmReclose_solve(x.arena, f, uv, &st);
    int ring = 1;
    for (size_t s = 0; s < NC; s++) { AsmSeamMeasure m; AsmField_seam(f, s, uv, &m); ring &= m.pass; }
    AsmSeamMeasure mw; memset(&mw, 0, sizeof mw);
    if (wrong) AsmField_seam(f, NC, uv, &mw);
    int ok = rc == 0 && ring && !mw.pass && st.failing_before == (size_t)(wrong ? 2 : 1) &&
             st.failing_after == (size_t)(wrong ? 1 : 0) && st.max_move < (wrong ? 40.0 : 15.0);
    if (!ok)
        fprintf(stderr, "  asm_reclose ring%s FAIL: rc %d failing %zu -> %zu, ring %d, wrong pass %d, %zu rounds, max move %.2f\n",
                wrong ? " + wrong seam" : "", rc, st.failing_before, st.failing_after, ring, mw.pass, st.iterations, st.max_move);
    Arena_dispose(&x.arena);
    return !ok;
}

/* A field with no failing seam is proposed unchanged. */
static int arc_clean_case(void)
{
    enum { NC = 2, S = 6 };
    ArcFixture x; arc_fixture(&x, NC, S, 1, S);
    AsmField *f = &x.f;
    for (int c = 0; c < NC; c++) for (int j = 0; j < S; j++) {
        size_t v = (size_t)(c * S + j); f->uv[2*v] = 2.0 * j; f->uv[2*v+1] = 0.5 * c;
    }
    int32_t va[S], vb[S];
    for (int j = 0; j < S; j++) { va[j] = j; vb[j] = S + j; }
    arc_point_seam(f, 0, 0, 1, va, vb, S);
    double *uv = ARENA_ALLOC(x.arena, 2 * f->nv * sizeof *uv);
    AsmRecloseStats st;
    int rc = AsmReclose_solve(x.arena, f, uv, &st);
    int ok = rc == 0 && st.failing_before == 0 && st.failing_after == 0 && !memcmp(uv, f->uv, 2 * f->nv * sizeof *uv);
    if (!ok) fprintf(stderr, "  asm_reclose clean field FAIL: rc %d failing %zu -> %zu\n", rc, st.failing_before, st.failing_after);
    Arena_dispose(&x.arena);
    return !ok;
}

int AsmReclose_selftest(void)
{
    int fails = arc_ring_case(0) + arc_ring_case(1) + arc_clean_case();
    fprintf(stderr, "[selftest] asm_reclose (a drifted loop closes; a wrong seam stays open; a clean field is untouched) %s (%d failures)\n",
            fails ? "FAIL" : "PASS", fails);
    return fails;
}
