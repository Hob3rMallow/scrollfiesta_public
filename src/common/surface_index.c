#include "surface_index.h"
#include "kdtree.h"
#include "closest_tri.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

struct SurfIndex_T {
    const float   *V;
    const int32_t *F;
    size_t         nf;
    KDTree_T       tree;
    double         rmax;     /* largest centroid-to-corner distance */
};

SurfIndex_T SurfIndex_new(Arena_T arena, const float *verts, size_t nv,
                          const int32_t *faces, size_t nf)
{
    if (!arena || !verts || !faces || nf == 0) return NULL;
    for (size_t k = 0; k < nf * 3; k++)
        if (faces[k] < 0 || (size_t)faces[k] >= nv) return NULL;
    SurfIndex_T s = (SurfIndex_T)ARENA_ALLOC(arena, sizeof(*s));
    float *c = (float *)ARENA_ALLOC(arena, nf * 3 * sizeof(float));
    double rmax = 0.0;
    for (size_t f = 0; f < nf; f++) {
        for (int k = 0; k < 3; k++)
            c[f*3 + (size_t)k] = (verts[(size_t)faces[f*3+0]*3 + (size_t)k] +
                                  verts[(size_t)faces[f*3+1]*3 + (size_t)k] +
                                  verts[(size_t)faces[f*3+2]*3 + (size_t)k]) / 3.0f;
        for (int m = 0; m < 3; m++) {
            double d2 = 0.0;
            for (int k = 0; k < 3; k++) {
                double d = (double)verts[(size_t)faces[f*3 + (size_t)m]*3 + (size_t)k] - c[f*3 + (size_t)k];
                d2 += d * d;
            }
            if (d2 > rmax * rmax) rmax = sqrt(d2);
        }
    }
    s->V = verts; s->F = faces; s->nf = nf; s->rmax = rmax;
    s->tree = KDTree_new(arena, c, nf);
    return s->tree ? s : NULL;
}

double SurfIndex_closest(SurfIndex_T s, const double p[3], double reach,
                         const float *normal, double min_dot, double out[3])
{
    if (!s || !(reach >= 0.0)) return -1.0;
    const float q[3] = { (float)p[0], (float)p[1], (float)p[2] };
    int32_t cand[SURF_INDEX_BALL_MAX];
    double r = reach + s->rmax, best = -1.0;
    size_t n = KDTree_ball_query(s->tree, q, (float)(r * r), cand, SURF_INDEX_BALL_MAX);
    for (size_t c = 0; c < n; c++) {
        const int32_t *t = &s->F[(size_t)cand[c] * 3];
        double a[3], b[3], d[3], o[3], u = 0.0, v = 0.0;
        for (int k = 0; k < 3; k++) {
            a[k] = s->V[(size_t)t[0]*3 + (size_t)k];
            b[k] = s->V[(size_t)t[1]*3 + (size_t)k];
            d[k] = s->V[(size_t)t[2]*3 + (size_t)k];
        }
        if (normal) {
            double e1[3], e2[3], nt[3], len;
            for (int k = 0; k < 3; k++) { e1[k] = b[k] - a[k]; e2[k] = d[k] - a[k]; }
            nt[0] = e1[1]*e2[2] - e1[2]*e2[1];
            nt[1] = e1[2]*e2[0] - e1[0]*e2[2];
            nt[2] = e1[0]*e2[1] - e1[1]*e2[0];
            len = sqrt(nt[0]*nt[0] + nt[1]*nt[1] + nt[2]*nt[2]);
            if (!(len > 0.0)) continue;
            if ((nt[0]*normal[0] + nt[1]*normal[1] + nt[2]*normal[2]) / len < min_dot) continue;
        }
        ClosestTri_point(p, a, b, d, o, &u, &v);
        double dist = sqrt((o[0]-p[0])*(o[0]-p[0]) + (o[1]-p[1])*(o[1]-p[1]) + (o[2]-p[2])*(o[2]-p[2]));
        if (dist <= reach && (best < 0.0 || dist < best)) {
            best = dist;
            if (out) { out[0] = o[0]; out[1] = o[1]; out[2] = o[2]; }
        }
    }
    return best;
}

/* A 20 x 20 grid at z = 0 (unit spacing, normals +z): a point 0.8 above it is 0.8 away with its foot below it;
 * 3 above is out of a reach of 2; a -z normal filter finds nothing; a point beyond the edge measures to the rim. */
int SurfIndex_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    enum { N = 21 };
    float *V = (float *)ARENA_ALLOC(arena, N * N * 3 * sizeof(float));
    int32_t *F = (int32_t *)ARENA_ALLOC(arena, (N - 1) * (N - 1) * 2 * 3 * sizeof(int32_t));
    size_t nf = 0;
    for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) {
        size_t v = (size_t)(j * N + i);
        V[v*3] = (float)i; V[v*3+1] = (float)j; V[v*3+2] = 0.0f;
    }
    for (int j = 0; j + 1 < N; j++) for (int i = 0; i + 1 < N; i++) {
        int32_t a = j * N + i, b = a + 1, c = a + N, d = c + 1;
        F[nf*3] = a; F[nf*3+1] = b; F[nf*3+2] = d; nf++;
        F[nf*3] = a; F[nf*3+1] = d; F[nf*3+2] = c; nf++;
    }
    SurfIndex_T s = SurfIndex_new(arena, V, (size_t)(N * N), F, nf);
    const float up[3] = { 0.0f, 0.0f, 1.0f }, down[3] = { 0.0f, 0.0f, -1.0f };
    double o[3] = { 0, 0, 0 };
    const double p1[3] = { 5.3, 7.1, 0.8 }, p2[3] = { 5.0, 5.0, 3.0 }, p3[3] = { 22.0, 10.0, 0.0 };
    double d1 = SurfIndex_closest(s, p1, 2.0, up, 0.5, o);
    if (!s || fabs(d1 - 0.8) > 1e-6 || fabs(o[0] - 5.3) > 1e-6 || fabs(o[1] - 7.1) > 1e-6 || fabs(o[2]) > 1e-9) {
        fprintf(stderr, "  SurfIndex selftest FAIL: plane distance %g foot (%g %g %g)\n", d1, o[0], o[1], o[2]); fails++;
    }
    if (SurfIndex_closest(s, p2, 2.0, NULL, 0.0, NULL) >= 0.0) {
        fprintf(stderr, "  SurfIndex selftest FAIL: a point 3 above answered within reach 2\n"); fails++;
    }
    if (SurfIndex_closest(s, p1, 2.0, down, 0.5, NULL) >= 0.0) {
        fprintf(stderr, "  SurfIndex selftest FAIL: the normal filter let opposite-facing triangles answer\n"); fails++;
    }
    double d3 = SurfIndex_closest(s, p3, 3.0, NULL, 0.0, o);
    if (fabs(d3 - 2.0) > 1e-6 || fabs(o[0] - 20.0) > 1e-6) {
        fprintf(stderr, "  SurfIndex selftest FAIL: rim distance %g foot x %g\n", d3, o[0]); fails++;
    }
    Arena_dispose(&arena);
    return fails;
}
