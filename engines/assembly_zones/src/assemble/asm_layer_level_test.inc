/* asm_layer_level_test.inc -- (2026-12-25, vesuvius-c-a0) the unit tests of asm_layer_level.inc. */

static double ala_level_test_sum(const AlaLevel *L, const AlaBlocksSheet *z) { double e = 0; for (size_t c = 0; c < z->n; c++) e += ala_level_chart(L, &z->f, c); return e; }

/* A strip turned by 35 degrees: its direction and heights are found, and no other ones fit better.  The same from the sums of rigid charts, turned and shifted at
 * random, and their derivatives against differences of the points themselves. */
static int ala_level_test_fit(void)
{
    Arena_T arena = Arena_new(); int fails = 0, first = 0; AlaBlocksSheet z; ala_blocks_test_strip(arena, &z, 24, 12, 5, 0, 0, 0, 3); AsmField *f = &z.f; double co = cos(35/57.29577951308232), si = sin(35/57.29577951308232);
    double *flat = ARENA_ALLOC(arena, 2*f->nv*sizeof *flat); memcpy(flat, z.uv, 2*f->nv*sizeof *flat);
    for (size_t v = 0; v < f->nv; v++) { z.uv[2*v] = co*flat[2*v]-si*flat[2*v+1]+5000; z.uv[2*v+1] = si*flat[2*v]+co*flat[2*v+1]-700; }
    AlaLevel L; fails += ALA_POSE_BAD(ala_level_open(arena, &L, f, z.chart, z.n, 1) != 0 || L.n < 4); double *work = ARENA_ALLOC(arena, 7*L.n*sizeof *work), papyrus = 0; for (size_t v = 0; v < f->nv; v++) papyrus += f->mass[v];
    ala_level_fit(&L, f, z.chart, z.n, work); double best = ala_level_test_sum(&L, &z), off = sqrt(best/papyrus); fails += ALA_POSE_BAD(hypot(L.up[0]+si, L.up[1]-co) > 1e-4 || !(off < 1));
    for (size_t k = 0; k < L.n; k++) for (int way = -1; way < 2; way += 2) { double kept = L.h[k]; L.h[k] += way*.1; fails += ALA_POSE_BAD(ala_level_test_sum(&L, &z) < best*(1-1e-9)); L.h[k] = kept; }
    for (size_t v = 0; v < 3; v++) { double part, z0 = L.z0+(double)v*17.3; size_t k = ala_level_node(&L, z0, &part); fails += ALA_POSE_BAD(!(part >= 0 && part < 1) || fabs(L.z0+((double)k+part)*L.step-z0) > 1e-9); }
    /* rigid charts */
    double *centre = ARENA_CALLOC(arena, 2*z.n, sizeof *centre), *turn = ARENA_ALLOC(arena, z.n*sizeof *turn), *shift = ARENA_ALLOC(arena, 2*z.n*sizeof *shift), *start = ARENA_ALLOC(arena, 2*f->nv*sizeof *start); uint32_t state = 5; memcpy(start, z.uv, 2*f->nv*sizeof *start);
    for (size_t c = 0; c < z.n; c++) { for (size_t v = 0; v < z.per; v++) for (size_t d = 0; d < 2; d++) centre[2*c+d] += z.uv[2*(c*z.per+v)+d]/(double)z.per; turn[c] = .5*ala_pose_test_random(&state); for (size_t d = 0; d < 2; d++) shift[2*c+d] = 40*ala_pose_test_random(&state); }
    AlaLevelRigid R; fails += ALA_POSE_BAD(ala_level_rigid_open(arena, &R, f, z.chart, z.n, centre, 1) != 0 || R.fit.n != L.n); double worst = 0;
    for (int shaken = 0; shaken < 2; shaken++) {
        if (!shaken) { memset(turn, 0, z.n*sizeof *turn); memset(shift, 0, 2*z.n*sizeof *shift); }
        else for (size_t c = 0; c < z.n; c++) { turn[c] = .5*ala_pose_test_random(&state); for (size_t d = 0; d < 2; d++) shift[2*c+d] = 40*ala_pose_test_random(&state); }
        for (size_t c = 0; c < z.n; c++) for (size_t v = c*z.per; v < (c+1)*z.per; v++) {
            double x = start[2*v]-centre[2*c], y = start[2*v+1]-centre[2*c+1]; z.uv[2*v] = cos(turn[c])*x-sin(turn[c])*y+centre[2*c]+shift[2*c]; z.uv[2*v+1] = sin(turn[c])*x+cos(turn[c])*y+centre[2*c+1]+shift[2*c+1];
        }
        ala_level_fit(&L, f, z.chart, z.n, work); ala_level_rigid_fit(arena, &R, centre, turn, shift); best = ala_level_test_sum(&L, &z); double sums = ala_level_rigid_sum(&R, centre, turn, shift);
        fails += ALA_POSE_BAD(hypot(L.up[0]-R.fit.up[0], L.up[1]-R.fit.up[1]) > 1e-9 || !(fabs(sums-best) < 1e-6*best+1e-6)); for (size_t k = 0; k < L.n; k++) fails += ALA_POSE_BAD(!(fabs(L.h[k]-R.fit.h[k]) < 1e-5));
    }
    for (size_t c = 0; c < z.n; c += 7) {   /* the derivatives */
        double out[5], want[5] = {0, 0, 0, 0, 0}; ala_level_rigid_at(&R, c, centre, turn, shift, out);
        for (size_t v = c*z.per; v < (c+1)*z.per; v++) {
            double x = z.uv[2*v]-centre[2*c]-shift[2*c], y = z.uv[2*v+1]-centre[2*c+1]-shift[2*c+1], r = L.up[0]*z.uv[2*v]+L.up[1]*z.uv[2*v+1]-ala_level_at(&L, f->xyz[3*v]), t = -L.up[0]*y+L.up[1]*x, a = f->mass[v];
            want[0] += a*r*t; want[1] += a*r; want[2] += a*t*t; want[3] += a*t; want[4] += a;
        }
        for (int e = 0; e < 5; e++) { double scale = e == 3 ? want[4]*30 : e < 2 ? (e ? 1 : 30)*want[4]*10 : fabs(want[e]); worst = fmax(worst, fabs(out[e]-want[e])/scale); }
    }
    fails += ALA_POSE_BAD(!(worst < 1e-6));
    /* a pose for all charts at once is no change: the sum stays, and ala_pose_home brings slot 5 back */
    double before = ala_level_rigid_sum(&R, centre, turn, shift); ala_pose_home(z.n, 5, centre, turn, shift); ala_level_rigid_fit(arena, &R, centre, turn, shift);
    fails += ALA_POSE_BAD(turn[5] != 0 || shift[10] != 0 || shift[11] != 0 || !(fabs(ala_level_rigid_sum(&R, centre, turn, shift)-before) < 1e-6*before));
    fprintf(stderr, "  layer assembly pull on the height (LEVEL): the direction and the heights of a turned strip are found (off by %.2f vox rms, %zu heights), the same from the sums of rigid charts, derivatives to %.1g: %s (%d failed, the first on line %d)\n", off, L.n, worst, fails ? "FAIL" : "ok", fails, first);
    Arena_dispose(&arena); return fails != 0;
}

/* The second derivatives of a face's energy against differences; no way of moving a face has a negative one; turning an undistorted face costs nothing. */
static int ala_level_test_face(void)
{
    int fails = 0, first = 0; uint32_t state = 9; double worst[2] = {0, 0}, free_turn = 0;
    for (int k = 0; k < 400; k++) {
        double a = 3*ala_pose_test_random(&state), b = 3*ala_pose_test_random(&state), s1 = k < 200 ? 1.1+.1*ala_pose_test_random(&state) : 1+.25*ala_pose_test_random(&state), s2 = k < 200 ? 1.1+.1*ala_pose_test_random(&state) : 1+.25*ala_pose_test_random(&state), A = 7;
        double j[4] = {cos(a)*s1*cos(b)+sin(a)*s2*sin(b), cos(a)*s1*sin(b)-sin(a)*s2*cos(b), sin(a)*s1*cos(b)-cos(a)*s2*sin(b), sin(a)*s1*sin(b)+cos(a)*s2*cos(b)}, g[2][2], d[2][2], at[2][2], total = 0, slope = 0;
        for (int n = 0; n < 2; n++) for (int e = 0; e < 2; e++) { g[n][e] = ala_pose_test_random(&state); d[n][e] = ala_pose_test_random(&state); }
        AlaBendFace z; if (ala_bend_face(j, A, &z)) { fails += ALA_POSE_BAD(1); continue; }
        for (int n = 0; n < 2; n++) { double side[2] = {0, 0}; ala_bend_axes(&z, g[n], at[n]); ala_bend_pull(&z, at[n], side); slope -= 2*(side[0]*d[n][0]+side[1]*d[n][1]); }
        for (int p = 0; p < 2; p++) for (int q = 0; q < 2; q++) { double m[4] = {0, 0, 0, 0}; ala_bend_pair(&z, at[p], at[q], m); total += 2*(d[p][0]*(m[0]*d[q][0]+m[1]*d[q][1])+d[p][1]*(m[2]*d[q][0]+m[3]*d[q][1])); }
        double e[3], step = 1e-4; for (int way = -1; way < 2; way++) {
            double x[4]; for (int r = 0; r < 2; r++) for (int c = 0; c < 2; c++) x[2*r+c] = j[2*r+c]+way*step*(d[0][r]*g[0][c]+d[1][r]*g[1][c]);
            double det = x[0]*x[3]-x[1]*x[2], fro = x[0]*x[0]+x[1]*x[1]+x[2]*x[2]+x[3]*x[3]; e[way+1] = A*fro*(1+1/(det*det));
        }
        worst[0] = fmax(worst[0], fabs((e[2]-e[0])/(2*step)-slope)/(A*10)); if (k < 200) worst[1] = fmax(worst[1], fabs((e[2]-2*e[1]+e[0])/(step*step)-total)/(A*10)); else fails += ALA_POSE_BAD(!(total >= -1e-12));   /* stretched faces: nothing was left out */
    }
    double turned[4] = {cos(.7), -sin(.7), sin(.7), cos(.7)}, m[4] = {0, 0, 0, 0}, g[2] = {.3, -.8}, at[2]; AlaBendFace z; fails += ALA_POSE_BAD(ala_bend_face(turned, 1, &z) != 0);
    for (int way = 0; way < 2; way++) {   /* the whole face turning: both columns of the turn, x -> -y and y -> x, at once */
        double e[2] = {way ? 0 : 1, way ? 1 : 0}, r[2] = {turned[way], turned[2+way]}, d[2] = {-r[1], r[0]}; double other[2] = {way ? 1 : 0, way ? 0 : 1}, r2[2] = {turned[1-way], turned[3-way]}, d2[2] = {-r2[1], r2[0]}, at2[2], both[4] = {0, 0, 0, 0}, own[4] = {0, 0, 0, 0};
        ala_bend_axes(&z, e, at); ala_bend_axes(&z, other, at2); ala_bend_pair(&z, at, at, own); ala_bend_pair(&z, at, at2, both);
        for (int p = 0; p < 2; p++) free_turn = fmax(free_turn, fabs(own[2*p]*d[0]+own[2*p+1]*d[1]+both[2*p]*d2[0]+both[2*p+1]*d2[1]));
    }
    ala_bend_axes(&z, g, at); ala_bend_pair(&z, at, at, m); fails += ALA_POSE_BAD(!(free_turn < 1e-12) || !(m[0]*m[3]-m[1]*m[2] > 0)); double none[4] = {1, 0, 0, -1}; fails += ALA_POSE_BAD(!ala_bend_face(none, 1, &z));
    fails += ALA_POSE_BAD(!(worst[0] < 1e-6) || !(worst[1] < 1e-4));
    fprintf(stderr, "  layer assembly pull on the height (LEVEL): a face's first and second derivatives to %.1g and %.1g, a turn of an undistorted face costs %.1g: %s (%d failed, the first on line %d)\n", worst[0], worst[1], free_turn, fails ? "FAIL" : "ok", fails, first);
    return fails != 0;
}

/* A strip 15 times as long as high whose papyrus gets longer upwards, so that it would rather lie bent by 40 degrees.  The rigid fit and the flattening without the
 * pull bend it.  With the pull only its two ends curl, each over the length l of a beam on an elastic bed (asm_layer_level.inc; for rigid charts of the width D
 * l = (10 D H^2/(3 w))^(1/4), as their seams give way), whether it starts from the seed or from the bent layout.  From the bent one it comes to rest a little early: the
 * cells of the smooth step are as large as this strip is high, and square cells resist a bend across their whole height. */
static int ala_level_test_strip(void)
{
    Arena_T arena = Arena_new(); int fails = 0, first = 0; const size_t wide = 60, tall = 4, cells = 5; const double pitch = 20.5, curl = .7/(60*20.5), pull = 1e-4, high = 82, want[2] = {115*curl*pow(10*pitch*high*high/(3*pull), .25), 115*curl*pow(4*high*high/(3*pull), .25)}; AlaBlocksSheet z; ala_blocks_test_strip(arena, &z, wide, tall, cells, .005, 1, curl, 7);
    double was = ala_blocks_size, kept = ala_level_weight, *start = ARENA_ALLOC(arena, 2*z.f.nv*sizeof *start), *bent = ARENA_ALLOC(arena, 2*z.f.nv*sizeof *bent), rigid[2], flat[4], open[2]; int steps[2], passes[4], cores = VesPool_cores(); uint8_t *placed = ARENA_ALLOC(arena, z.n); memset(placed, 1, z.n);
    for (size_t c = 0; c < z.n; c++) {   /* the charts in their own shapes, near their places */
        double *uv = z.uv+2*c*z.per, y0 = pitch*(double)(c/wide), x0 = uv[0], y1 = uv[1], turn = atan2(uv[2*cells+1]-uv[1], uv[2*cells]-uv[0]);
        for (size_t v = 0; v < z.per; v++) { double y = 4*(double)(v/(cells+1)), x = 4*(double)(v%(cells+1))*(1+curl*(y0+y-.5*pitch*(double)tall)); uv[2*v] = x0+cos(turn)*x-sin(turn)*y; uv[2*v+1] = y1+sin(turn)*x+cos(turn)*y; }
    }
    memcpy(start, z.uv, 2*z.f.nv*sizeof *start); ala_blocks_size = 1000; VesPool_configure(2); AlaSlimStats st; AlaPoseStats fit;
    for (int on = 0; on < 2; on++) {
        ala_level_weight = on ? pull : 0; memcpy(z.uv, start, 2*z.f.nv*sizeof *start); double root[2] = {z.uv[2*(z.n/2)*z.per], z.uv[2*(z.n/2)*z.per+1]};
        fails += ALA_POSE_BAD(ala_pose_group(arena, &z.f, z.chart, z.n, z.n/2, z.active, placed, 0, ala_level_weight, NULL, &fit) != 0 || !fit.kept || fit.open_after); steps[on] = fit.steps; rigid[on] = ala_blocks_test_bend(&z, wide); open[on] = fit.high[1];
        fails += ALA_POSE_BAD(hypot(z.uv[2*(z.n/2)*z.per]-root[0], z.uv[2*(z.n/2)*z.per+1]-root[1]) > 1e-9 || (on != 0) != (fit.high[1] > 0));   /* the largest chart stays */
        fails += ALA_POSE_BAD(ala_blocks_solve(arena, &z.sys, &z.f, z.chart, z.n, 0, &st) != 0 || !st.converged || ala_blocks_test_failing(&z)); passes[on] = st.iterations; flat[on] = ala_blocks_test_bend(&z, wide);
        if (!on) memcpy(bent, z.uv, 2*z.f.nv*sizeof *bent);
    }
    for (int turns = 0; turns < 2; turns++) {   /* from the bent layout: with the flattening's own matrix in the smooth step, then with the one that lets a face turn */
        ala_bend_turns = turns; memcpy(z.uv, bent, 2*z.f.nv*sizeof *bent); fails += ALA_POSE_BAD(ala_blocks_solve(arena, &z.sys, &z.f, z.chart, z.n, 0, &st) != 0 || ala_blocks_test_failing(&z)); passes[2+turns] = st.iterations; flat[2+turns] = ala_blocks_test_bend(&z, wide);
    }
    fails += ALA_POSE_BAD(!(fabs(rigid[0]) > 38) || !(fabs(flat[0]) > 38) || !(fabs(fabs(rigid[1])-want[0]) < .25*want[0]) || !(fabs(fabs(flat[1])-want[1]) < .25*want[1]) || !(fabs(fabs(flat[3])-want[1]) < .25*want[1]) || passes[1] > 12 || passes[3] > 12);
    double *one = ARENA_ALLOC(arena, 2*z.f.nv*sizeof *one); memcpy(one, z.uv, 2*z.f.nv*sizeof *one); VesPool_configure(4); memcpy(z.uv, bent, 2*z.f.nv*sizeof *bent);   /* the same bits whatever the number of threads */
    fails += ALA_POSE_BAD(ala_blocks_solve(arena, &z.sys, &z.f, z.chart, z.n, 0, &st) != 0 || memcmp(one, z.uv, 2*z.f.nv*sizeof *one) != 0);
    VesPool_configure(cores); ala_blocks_size = was; ala_level_weight = kept; memset(&ala_blocks_total, 0, sizeof ala_blocks_total); memset(&ala_level_total, 0, sizeof ala_level_total);
    fprintf(stderr, "  layer assembly pull on the height (LEVEL): a strip that would rather bend by 40 degrees bends by %.1f in the rigid fit (%d steps) and %.1f flattened (%d passes); with the pull %.1f (%d steps, %.1f vox off; expected %.1f) and %.2f (%d passes; expected %.1f); from the bent layout %.2f "
            "(%d passes; with the flattening's own matrix %.1f in %d): %s (%d failed, the first on line %d)\n", rigid[0], steps[0], flat[0], passes[0], rigid[1], steps[1], open[1], want[0], flat[1], passes[1], want[1], flat[3], passes[3], flat[2], passes[2], fails ? "FAIL" : "ok", fails, first);
    Arena_dispose(&arena); return fails != 0;
}

static int ala_selftest_level(void) { return ala_level_test_fit()+ala_level_test_face()+ala_level_test_strip(); }
