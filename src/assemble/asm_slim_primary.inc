/* SLIM metric optimization for every new inventory map. Feasible embeddings
 * initialize the solve; only a successful, certified SLIM result is returned.
 * This candidate is isolated from the served engine until qualification. */

static int af_slim_linear(Arena_T arena, void *context, size_t nv, size_t ne,
                          const double *diagonal, const int32_t *edge_a,
                          const int32_t *edge_b, const double *blocks,
                          const double *rhs, double *result)
{
    (void)context;
    if (nv > (size_t)INT_MAX / 3 || ne > ((size_t)INT_MAX - 3 * nv) / 4)
        return -1;
    Arena_Mark mark = Arena_save(arena);
    size_t count = 3 * nv + 4 * ne, at = 0;
    int *row = ARENA_ALLOC(arena, count * sizeof *row);
    int *col = ARENA_ALLOC(arena, count * sizeof *col);
    double *value = ARENA_ALLOC(arena, count * sizeof *value);
    for (size_t v = 0; v < nv; v++) {
        int x = (int)(2 * v), y = x + 1;
        row[at] = col[at] = x; value[at++] = diagonal[3 * v];
        row[at] = y; col[at] = x; value[at++] = diagonal[3 * v + 1];
        row[at] = col[at] = y; value[at++] = diagonal[3 * v + 2];
    }
    for (size_t e = 0; e < ne; e++) {
        if (edge_a[e] < 0 || edge_b[e] < 0 || (size_t)edge_a[e] >= nv ||
            (size_t)edge_b[e] >= nv || edge_a[e] == edge_b[e]) {
            Arena_restore(arena, mark); return -1;
        }
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) {
            int i = 2 * edge_a[e] + a, j = 2 * edge_b[e] + b;
            row[at] = i > j ? i : j; col[at] = i > j ? j : i;
            value[at++] = blocks[3 * e + (size_t)(a + b)];
        }
    }
    int rc = Sparse_solve_sym((int)(2 * nv), (int)count, row, col, value,
                              rhs, result, SPARSE_SPD);
    Arena_restore(arena, mark);
    return rc;
}

static int af_slim_primary(Arena_T arena, const float *xyz, size_t nv,
                           const int32_t *faces, size_t nf, double *uv,
                           const uint8_t *pinned, int max_iters, int *out_iters)
{
    *out_iters = 0;
    if (nv < 3 || !nf || max_iters <= 0 || af_expired()) return ASM_FLAT_SOLVE;
    if (!UvGuard_mesh(uv, faces, nf)) return ASM_FLAT_FOLDED;
    Arena_Mark mark = Arena_save(arena);
    double *target = ARENA_ALLOC(arena, 2 * nv * sizeof *target);
    double *encoded = ARENA_ALLOC(arena, 2 * nv * sizeof *encoded);
    uint8_t *fixed = NULL;
    if (!pinned) {
        fixed = ARENA_CALLOC(arena, nv, 1); fixed[0] = 1; pinned = fixed;
    }
    SlimRefineOpts opts; SlimRefine_defaults(&opts);
    opts.iterations = max_iters;
    opts.energy_tolerance = ASM_FLATTEN_SLIM_ENERGY_TOLERANCE;
    opts.threads = 1; opts.strip_pack = 0; opts.guard_boundary = 1;
    opts.local_steps = 1; opts.local_step_min_faces = 1;
    opts.fixed_vertices = pinned; opts.linear_solve = af_slim_linear;
    SlimRefineStats result = {0};
    int rc = SlimRefine_run_double(arena, xyz, nv, faces, nf, uv, &opts, target, &result);
    int accepted = !rc && !result.reverted && !result.flips_after &&
        !result.boundary_intersections_after && !af_expired() &&
        isfinite(result.energy_after) &&
        result.energy_after <= result.energy_before + 64 * DBL_EPSILON * fmax(1., result.energy_before) &&
        af_encoded_feasible(target, encoded, nv, faces, nf);
    for (size_t v = 0; accepted && v < nv; v++) if (pinned[v]) {
        if (target[2*v] != uv[2*v] || target[2*v+1] != uv[2*v+1]) accepted = 0;
    }
    if (accepted) {
        AsmContacts *query = AsmContacts_new(arena, nv, faces, nf, encoded, 1e-7);
        AsmContactStats contacts = {0};
        accepted = query && !AsmContacts_measure(query, encoded, NULL, NULL, NULL, &contacts) && !contacts.pairs;
    }
    if (accepted) {
        memcpy(uv, target, 2 * nv * sizeof *uv);
        *out_iters = (int)result.iterations_run;
    }
    if (!accepted || result.total_seconds >= 1.)
        fprintf(stderr, "[assemble SLIM] %zu faces: %s; rc %d, iterations %zu, energy %.8g -> %.8g, %.3f s\n",
                nf, accepted ? "accepted" : "rejected; prior map retained", rc,
                result.iterations_run, result.energy_before, result.energy_after, result.total_seconds);
    Arena_restore(arena, mark);
    return accepted ? ASM_FLAT_OK : ASM_FLAT_SOLVE;
}

static int af_slim_primary_selftest(void)
{
    Arena_T arena = Arena_new();
    int fails = 0, iters = 0;
    const float xyz[12] = {0,0,0, 1,0,0, 1,1,0, 0,1,0};
    const int32_t faces[6] = {0,1,2, 0,2,3};
    double uv[8] = {0,0, 2,0, 2,2, 0,2};
    double before[8]; memcpy(before, uv, sizeof before);
    int rc = af_slim_primary(arena, xyz, 4, faces, 2, uv, NULL, 60, &iters);
    double edge = hypot(uv[2]-uv[0], uv[3]-uv[1]);
    if (rc != ASM_FLAT_OK || iters <= 0 || fabs(edge-1.) > 1e-3 ||
        uv[0] != before[0] || uv[1] != before[1]) {
        fprintf(stderr,"  SLIM primary selftest FAIL: planar metric/pin rc %d edge %.9g\n",rc,edge); fails++;
    }
    memcpy(uv, before, sizeof uv);
    rc = af_slim_primary(arena, xyz, 4, faces, 2, uv, NULL, 0, &iters);
    if (rc == ASM_FLAT_OK || memcmp(uv,before,sizeof uv)) {
        fprintf(stderr,"  SLIM primary selftest FAIL: rejected budget changed prior map\n"); fails++;
    }
    uv[4] = -2.; memcpy(before, uv, sizeof before);
    rc = af_slim_primary(arena, xyz, 4, faces, 2, uv, NULL, 60, &iters);
    if (rc == ASM_FLAT_OK || memcmp(uv,before,sizeof uv)) {
        fprintf(stderr,"  SLIM primary selftest FAIL: folded input accepted or mutated\n"); fails++;
    }
    {
        const double diagonal[6] = {4,1,5, 6,2,7};
        const int32_t a[1] = {0}, b[1] = {1};
        const double block[3] = {-.2,.3,-.4};
        const double expected[4] = {1,2,3,4};
        const double rhs[4] = {6.6,10.3,26.4,33.5};
        double result[4] = {0};
        rc = af_slim_linear(arena,NULL,2,1,diagonal,a,b,block,rhs,result);
        for (size_t i = 0; i < 4; i++) if (rc || fabs(result[i]-expected[i]) > 1e-10) {
            fprintf(stderr,"  SLIM primary selftest FAIL: TAUCS block adapter\n"); fails++; break;
        }
    }
    Arena_dispose(&arena);
    return fails;
}
