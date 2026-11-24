/* cut_surface_test.inc -- CutSurface_selftest (included by cut_surface.c) */

typedef int (*CstInside)(long z, long y, long x);

static int cst_plane(long z, long y, long x) { return (double)x + 0.37 * (double)y + 0.21 * (double)z < 150.0; }
/* a wall with a fin three voxels thick standing on it: the surface runs up one side of the fin and down the other */
static int cst_fin(long z, long y, long x) { return x < 60 || (x < 140 && y >= 126 && y <= 128 && z >= 20 && z < 236); }
static int cst_ball(long z, long y, long x)
{
    const double a = (double)z - 128.0, b = (double)y - 128.0, c = (double)x - 128.0;
    return a * a + b * b + c * c < 50.0 * 50.0;
}
/* two boxes of side 1 that touch along one voxel edge only: two closed surfaces, not one pinched */
static int cst_touch(long z, long y, long x)
{
    return (z >= 40 && z < 80 && y >= 40 && y < 80 && x >= 40 && x < 80) || (z >= 40 && z < 80 && y >= 80 && y < 120 && x >= 80 && x < 120);
}

static uint8_t **cst_volume(const long n[3], CstInside inside)
{
    const size_t nc = (size_t)(n[0] * n[1] * n[2]);
    uint8_t **side = (uint8_t **)calloc(nc, sizeof *side);
    size_t c = 0;
    if (!side) return NULL;
    for (c = 0; c < nc; c++) {
        const long cz = (long)c / (n[1] * n[2]), cy = ((long)c / n[2]) % n[1], cx = (long)c % n[2];
        long z = 0, y = 0, x = 0;
        side[c] = (uint8_t *)calloc((size_t)CS_N * CS_N * CS_N / 8, 1);
        if (!side[c]) return side;
        for (z = 0; z < CS_N; z++) for (y = 0; y < CS_N; y++) for (x = 0; x < CS_N; x++)
            if (inside(cz * CS_N + z, cy * CS_N + y, cx * CS_N + x)) {
                const size_t i = ((size_t)z * CS_N + (size_t)y) * CS_N + (size_t)x;
                side[c][i >> 3] |= (uint8_t)(1u << (i & 7u));
            }
    }
    return side;
}

static void cst_free(uint8_t **side, size_t nc)
{
    size_t c = 0;
    if (!side) return;
    for (c = 0; c < nc; c++) free(side[c]);
    free(side);
}

/* one scene: the mesh's Euler characteristic, pieces and area against what the surface is */
static int cst_scene(const char *name, CstInside inside, int block, long want_euler, size_t want_pieces, int closed, double area,
                     double area_tol)
{
    const long n[3] = { 2, 2, 2 }, box[6] = { 0, 256, 0, 256, 0, 256 };
    uint8_t **side = cst_volume(n, inside);
    CutSurface cs;
    CutSurfaceStats st;
    long euler = 0;
    size_t pieces = 0;
    double a = 0.0;
    int rc = 0, bad = 0;
    memset(&cs, 0, sizeof cs);
    if (!side) return 1;
    rc = CutSurface_build(box, NULL, side, NULL, block, &cs, &st);
    if (rc == 0) CutSurface_measure(&cs, &euler, &pieces, &a);
    bad = rc != 0 || euler != want_euler || pieces != want_pieces || st.edges_bad != 0 || st.polygons_repeat != 0 ||
          (closed && st.edges_border != 0) || fabs(a - area) > area_tol * area;
    fprintf(stderr, "[cut_surface] selftest: %s (block %d): %zu faces, %zu patches (%zu in no triangle), %zu triangles (%zu met twice); "
                    "Euler %ld (want %ld), pieces %zu (want %zu), border edges %zu, bad edges %zu, rings with a patch twice %zu, "
                    "area %.0f (want %.0f +- %.0f%%): %s\n", name, block, st.faces, st.patches, st.patches_bare, st.triangles,
            st.triangles_twice, euler, want_euler, pieces, want_pieces, st.edges_border, st.edges_bad, st.polygons_repeat, a, area,
            100.0 * area_tol, bad ? "FAILED" : "ok");
    CutSurface_free(&cs);
    cst_free(side, 8);
    return bad;
}

int CutSurface_selftest(void)
{
    const double pi = 3.14159265358979323846;
    int bad = 0;
    /* a tilted plane through the box: a disc; the mesh ends half a patch inside the box's walls */
    bad += cst_scene("tilted plane", cst_plane, 8, 1, 1, 0, 65536.0 * sqrt(1.0 + 0.37 * 0.37 + 0.21 * 0.21), 0.12);
    bad += cst_scene("tilted plane", cst_plane, 4, 1, 1, 0, 65536.0 * sqrt(1.0 + 0.37 * 0.37 + 0.21 * 0.21), 0.08);
    /* the fin: still a disc; both of its sides are there (two limbs in one block are two patches) */
    bad += cst_scene("wall with a thin fin", cst_fin, 8, 1, 1, 0, 65536.0 + 2.0 * 80.0 * 216.0, 0.12);
    bad += cst_scene("ball", cst_ball, 8, 2, 1, 1, 4.0 * pi * 50.0 * 50.0, 0.10);
    bad += cst_scene("two boxes touching along an edge", cst_touch, 2, 4, 2, 1, 2.0 * 6.0 * 40.0 * 40.0, 0.10);
    {   /* the same mesh whatever the thread count; a mask of cubes leaves the rest out */
        const long n[3] = { 2, 2, 2 }, box[6] = { 0, 256, 0, 256, 0, 256 };
        uint8_t **side = cst_volume(n, cst_plane), roi[8] = { 1, 1, 0, 0, 1, 1, 0, 0 };
        CutSurface a, b, c;
        CutSurfaceStats sa, sb, sc;
        int same = 0, ra = 0, rb = 0, rc2 = 0;
        size_t k = 0, outside = 0;
        memset(&a, 0, sizeof a); memset(&b, 0, sizeof b); memset(&c, 0, sizeof c);
        if (!side) return bad + 1;
#ifdef _OPENMP
        {
            const int threads = omp_get_max_threads();
            omp_set_num_threads(1);
            ra = CutSurface_build(box, NULL, side, NULL, 8, &a, &sa);
            omp_set_num_threads(threads);
        }
#else
        ra = CutSurface_build(box, NULL, side, NULL, 8, &a, &sa);
#endif
        rb = CutSurface_build(box, NULL, side, NULL, 8, &b, &sb);
        rc2 = CutSurface_build(box, NULL, side, roi, 8, &c, &sc);
        same = ra == 0 && rb == 0 && a.nt == b.nt && a.np == b.np && a.nf == b.nf && memcmp(a.tri, b.tri, a.nt * 3 * sizeof *a.tri) == 0 &&
               memcmp(a.pv, b.pv, a.np * 3 * sizeof *a.pv) == 0;
        for (k = 0; rc2 == 0 && k < c.nf; k++) outside += (c.face[k].y >> 7) != 0;       /* roi: the cubes with cy == 0 */
        if (!same || rc2 != 0 || outside != 0 || c.nf == 0 || c.nf >= a.nf) bad++;
        fprintf(stderr, "[cut_surface] selftest: one thread and all threads give %s mesh (%zu triangles); a mask of cubes keeps %zu of %zu "
                        "faces, %zu outside it: %s\n", same ? "the same" : "A DIFFERENT", a.nt, c.nf, a.nf, outside,
                same && rc2 == 0 && outside == 0 && c.nf > 0 && c.nf < a.nf ? "ok" : "FAILED");
        CutSurface_free(&a); CutSurface_free(&b); CutSurface_free(&c);
        cst_free(side, 8);
    }
    return bad;
}
