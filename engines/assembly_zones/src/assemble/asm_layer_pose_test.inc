/* asm_layer_pose_test.inc -- (2026-12-25, vesuvius-c-a0) the unit tests of asm_layer_pose.inc. */

static double ala_pose_test_random(uint32_t *state) { *state = *state*1664525u+1013904223u; return (double)(*state >> 8)/16777216.0*2-1; }   /* [-1, 1) */

/* counts a failed check and keeps the line of the first one */
static int ala_pose_test_bad(int bad, int line, int *first) { if (bad && !*first) *first = line; return bad != 0; }
#define ALA_POSE_BAD(x) ala_pose_test_bad(!!(x), __LINE__, &first)

/* A seam from n point pairs p (a's side) and q (b's side) of equal weight. */
static AlaPoseSeam ala_pose_test_seam(size_t a, size_t b, const double *p, const double *q, size_t n, double weight)
{
    AlaPoseSeam s; memset(&s, 0, sizeof s); s.a = a; s.b = b; s.w = weight*(double)n;
    for (size_t k = 0; k < n; k++) for (int d = 0; d < 2; d++) { s.p[d] += p[2*k+(size_t)d]/(double)n; s.q[d] += q[2*k+(size_t)d]/(double)n; }
    for (size_t k = 0; k < n; k++) {
        double px = p[2*k]-s.p[0], py = p[2*k+1]-s.p[1], qx = q[2*k]-s.q[0], qy = q[2*k+1]-s.q[1];
        s.vp += weight*(px*px+py*py); s.vq += weight*(qx*qx+qy*qy); s.dot += weight*(px*qx+py*qy); s.cross += weight*(px*qy-py*qx);
    }
    return s;
}

/* side x side squares of 100, each turned and shifted at random; the shared edges (five points) of neighbours as seams.  every: the
 * seams 0, every, 2 every, ... want their second side `gap` farther along x (0: none).  Returns the seams. */
static size_t ala_pose_test_grid(size_t side, double turn, double shift, uint32_t seed, const uint8_t *skip, size_t every, double gap, double *centre, double *radius, AlaPoseSeam *seam)
{
    size_t ns = 0; double th[256], at[512]; uint32_t state = seed;
    for (size_t c = 0; c < side*side; c++) {
        th[c] = c ? turn*ala_pose_test_random(&state) : 0; radius[c] = 50*sqrt(2);
        for (int d = 0; d < 2; d++) { at[2*c+(size_t)d] = 100*(double)(d ? c/side : c%side); centre[2*c+(size_t)d] = at[2*c+(size_t)d]+(c ? shift*ala_pose_test_random(&state) : 0); }
    }
    for (size_t c = 0; c < side*side; c++) for (int d = 0; d < 2; d++) {
        size_t o = c+(d ? side : 1); if (d ? c/side+1 == side : c%side+1 == side) continue;
        if (skip && (skip[c] || skip[o])) continue;
        double p[10], q[10];
        for (int k = 0; k < 5; k++) {
            double x[2] = {at[2*c]+(d ? 25.*k-50 : 50), at[2*c+1]+(d ? 50 : 25.*k-50)};
            for (int e = 0; e < 2; e++) {
                size_t s = e ? o : c; double dx = x[0]-at[2*s]+(e && every && ns%every == 0 ? gap : 0), dy = x[1]-at[2*s+1], *out = (e ? q : p)+2*k;
                out[0] = cos(th[s])*dx-sin(th[s])*dy+centre[2*s]; out[1] = sin(th[s])*dx+cos(th[s])*dy+centre[2*s+1];
            }
        }
        seam[ns++] = ala_pose_test_seam(c, o, p, q, 5, 2+(double)(ns%3));
    }
    return ns;
}

/* exact answers: a shuffled grid closes; a gap in a ring spreads; no nudge of the answer is cheaper; a single point holds no turn;
 * with the pull fading beyond the tolerance, five wrong seams of a grid stay the only open ones */
static int ala_selftest_pose_solve(void)
{
    static const double plain[1] = {INFINITY}, fading[6] = {INFINITY, 64, 32, 16, 8, 4};
    Arena_T arena = Arena_new(); int fails = 0, first = 0; double centre[512], radius[256], turn[256], shift[512]; AlaPoseSeam *seam = ARENA_ALLOC(arena, 600*sizeof *seam); AlaPoseStats st;
    for (int seed = 1; seed <= 6; seed++) {   /* the last three with every bound: the same answer */
        size_t n = 144, ns = ala_pose_test_grid(12, .15, 30, (uint32_t)seed, NULL, 0, 0, centre, radius, seam);
        memset(turn, 0, sizeof turn); memset(shift, 0, sizeof shift);
        fails += ALA_POSE_BAD(ns != 264 || ala_pose_solve(arena, n, 0, centre, radius, seam, ns, NULL, seed > 3 ? fading : plain, seed > 3 ? 6 : 1, turn, shift, &st) || st.cost_after > 1e-9*st.cost_before ||
                 turn[0] != 0 || shift[0] != 0 || shift[1] != 0);
        for (size_t s = 0; s < ns; s++) { AlaPoseAt at = ala_pose_at(seam+s, centre, turn, shift); fails += ALA_POSE_BAD(hypot(at.m[0], at.m[1]) > 1e-3); }
        for (size_t c = 0; c < n; c++) fails += ALA_POSE_BAD(hypot(centre[2*c]+shift[2*c]-100*(double)(c%12), centre[2*c+1]+shift[2*c+1]-100*(double)(c/12)) > .02);   /* where they came from */
    }
    double shuffled = st.cost_before; int steps = st.steps;
    uint8_t hole[25] = {0}; for (size_t c = 0; c < 25; c++) hole[c] = c%5 > 0 && c%5 < 4 && c/5 > 0 && c/5 < 4;   /* a ring of 16 squares, one seam 1.6 off */
    size_t ns = ala_pose_test_grid(5, 0, 0, 1, hole, 99, 1.6, centre, radius, seam); double w = 0, worst = 0;
    memset(turn, 0, sizeof turn); memset(shift, 0, sizeof shift); fails += ALA_POSE_BAD(ns != 16 || ala_pose_solve(arena, 25, 0, centre, radius, seam, ns, NULL, plain, 1, turn, shift, &st));
    for (size_t s = 0; s < ns; s++) { AlaPoseAt at = ala_pose_at(seam+s, centre, turn, shift); worst = fmax(worst, hypot(at.m[0], at.m[1])); w += 1/seam[s].w; }
    double even = 1.6*1.6/w; fails += ALA_POSE_BAD(!(st.cost_after <= even*(1+1e-6)) || !(st.cost_after > 0) || worst > .4);   /* no dearer than shifts alone; the ring may bend instead */
    for (size_t c = 1; c < 25; c++) for (int e = 0; e < 3 && !hole[c]; e++) for (int way = -1; way < 2; way += 2) {
        double *u = e ? shift+2*c+(size_t)e-1 : turn+c, old = *u; *u = old+way*(e ? 1e-2 : 1e-4); fails += ALA_POSE_BAD(ala_pose_cost(seam, ns, centre, turn, shift, INFINITY) < st.cost_after*(1-1e-12)); *u = old;
    }
    double pulled[2] = {0, 0}, wrong = INFINITY;   /* a shuffled grid with five seams 40 vox off: the plain fit opens their neighbours, the fading one does not */
    for (int way = 0; way < 2; way++) {
        ns = ala_pose_test_grid(12, .15, 30, 9, NULL, 53, 40, centre, radius, seam); memset(turn, 0, sizeof turn); memset(shift, 0, sizeof shift);
        fails += ALA_POSE_BAD(ala_pose_solve(arena, 144, 0, centre, radius, seam, ns, NULL, way ? fading : plain, way ? 6 : 1, turn, shift, &st) || !(st.cost_after < st.cost_before));
        for (size_t s = 0; s < ns; s++) { double r = sqrt(fmax(ala_pose_at(seam+s, centre, turn, shift).cost, 0)/seam[s].w); if (s%53) pulled[way] = fmax(pulled[way], r); else if (way) wrong = fmin(wrong, r); }
    }
    fails += ALA_POSE_BAD(!(pulled[0] > 4) || !(pulled[1] < 1) || !(wrong > 36));
    for (size_t c = 1; c < 144; c++) for (int e = 0; e < 3; e++) for (int way = -1; way < 2; way += 2) {
        double *u = e ? shift+2*c+(size_t)e-1 : turn+c, old = *u; *u = old+way*(e ? .1 : 1e-3); fails += ALA_POSE_BAD(ala_pose_cost(seam, ns, centre, turn, shift, 4) < st.cost_after*(1-1e-9)); *u = old;
    }
    {   /* what the closed seams hold together: slots 0-1-2 and 3-4, the seam between 2 and 3 five vox open; and which of two layouts is better */
        AlaPoseSeam row_[4]; memset(row_, 0, sizeof row_); double mid[10] = {0}, bend[5] = {0}, move[10] = {0}, size[5] = {1, 2, 3, 4, 5}, big = 0;
        for (size_t k = 0; k < 4; k++) { row_[k].a = k+1; row_[k].b = k; row_[k].w = 2; row_[k].q[0] = k == 2 ? 5 : .5; }
        fails += ALA_POSE_BAD(fabs(ala_pose_held(arena, 5, size, row_, 4, mid, bend, move, 4, &big)-(36+81)/15.) > 1e-12 || fabs(big-9/15.) > 1e-12 || fabs(ala_pose_held(arena, 5, NULL, row_, 4, mid, bend, move, 4, NULL)-13/5.) > 1e-12);
        fails += ALA_POSE_BAD(fabs(ala_pose_held(arena, 5, size, row_, 4, mid, bend, move, 6, &big)-15) > 1e-12 || big < 1 || fabs(ala_pose_held(arena, 5, size, row_, 0, mid, bend, move, 6, NULL)-55/15.) > 1e-12);
        static const double pick[5][5] = {{10, 8, 9, 1, 1}, {8, 10, 1, 9, 0}, {10, 9.7, 9, 5, 0}, {9.7, 10, 5, 9, 1}, {10, 9.7, 9, 8.95, 1}};   /* open, open, held, held, the better one */
        for (int k = 0; k < 5; k++) fails += ALA_POSE_BAD(ala_pose_second(pick[k], pick[k]+2) != (int)pick[k][4]);
    }
    {   /* of two ways the one that leaves less open: a long false claim counts like a short one, so the start that keeps the grid closed wins */
        AlaPoseStats way; memset(&way, 0, sizeof way); memset(turn, 0, sizeof turn); memset(shift, 0, sizeof shift);
        fails += ALA_POSE_BAD(ala_pose_best(arena, 144, 0, centre, radius, NULL, 4, seam, ns, NULL, fading, 6, turn, shift, &way)); double open = ala_pose_open(seam, ns, centre, turn, shift, 4), five = 0;
        for (size_t s = 0; s < ns; s += 53) five += 16*seam[s].w;
        fails += ALA_POSE_BAD(!(open >= five) || !(open < five*1.2) || fabs(open-way.cost_after) > 1e-9*open || !(way.cost_after < way.cost_before));   /* the five wrong seams at the bound, the rest nearly closed */
    }
    for (int limit = 1; limit < 3; limit++) {   /* a fit that ends at the step limit says so, one that settles does not */
        ns = ala_pose_test_grid(12, .15, 30, 9, NULL, 0, 0, centre, radius, seam); memset(turn, 0, sizeof turn); memset(shift, 0, sizeof shift); ala_pose_steps = limit == 1 ? 1 : ASM_LAYER_POSE_STEPS;
        fails += ALA_POSE_BAD(ala_pose_solve(arena, 144, 0, centre, radius, seam, ns, NULL, plain, 1, turn, shift, &st) || st.capped != (limit == 1) || (limit == 1 && st.steps != 1)); ala_pose_steps = ASM_LAYER_POSE_STEPS;
    }
    double p[2] = {50, 0}, q[2] = {58, 3}, r[2] = {150, 0}, t[2] = {153, -2}; double c3[6] = {0, 0, 100, 0, 200, 0}, r3[3] = {50, 50, 50};   /* a row of three held by one point each */
    seam[0] = ala_pose_test_seam(0, 1, p, q, 1, 1); seam[1] = ala_pose_test_seam(2, 1, t, r, 1, 1); memset(turn, 0, sizeof turn); memset(shift, 0, sizeof shift);
    fails += ALA_POSE_BAD(ala_pose_solve(arena, 3, 0, c3, r3, seam, 2, NULL, plain, 1, turn, shift, &st) || !(st.cost_after < 1e-6)); for (int c = 0; c < 3; c++) fails += ALA_POSE_BAD(!(fabs(turn[c]) < .2) || !isfinite(shift[2*c]));
    fails += ALA_POSE_BAD(ala_pose_solve(arena, 1, 0, c3, r3, seam, 0, NULL, plain, 1, turn, shift, &st) || st.steps);
    fprintf(stderr, "  layer assembly rigid fit of all charts at once (POSE): shuffled squares close (cost %.3g in %d steps), a gap in a ring spreads to its least cost, five wrong seams "
            "open their neighbours by %.1f vox in the plain fit and %.2f in the fading one, a single point holds no turn: %s (%d failed, the first on line %d)\n", shuffled, steps, pulled[0], pulled[1], fails ? "FAIL" : "ok", fails, first);
    Arena_dispose(&arena); return fails != 0;
}



static void ala_pose_real(const char *path)
{
    FILE *fp = fopen(path, "rb"); uint64_t head[8] = {0}; if (!fp || fread(head, 8, 8, fp) != 8 || head[0] != 31000001) { fprintf(stderr, "  POSE real group %s: not readable\n", path); if (fp) fclose(fp); return; }
    size_t n = (size_t)head[2], ns = (size_t)head[3]; Arena_T arena = Arena_new(); double *chart = ARENA_ALLOC(arena, 8*n*sizeof *chart), *row = ARENA_ALLOC(arena, 20*ns*sizeof *row);
    int io = fread(chart, 64, n, fp) == n && fread(row, 160, ns, fp) == ns; fclose(fp); if (!io) { Arena_dispose(&arena); return; }
    AlaPoseSeam *seam = ARENA_ALLOC(arena, ns*sizeof *seam); double *centre = ARENA_CALLOC(arena, 2*n, sizeof *centre), *radius = ARENA_CALLOC(arena, n, sizeof *radius), *mass = ARENA_CALLOC(arena, n, sizeof *mass);
    double *turn = ARENA_ALLOC(arena, n*sizeof *turn), *shift = ARENA_ALLOC(arena, 2*n*sizeof *shift); size_t root = 0;
    for (size_t s = 0; s < ns; s++) {
        const double *x = row+20*s; AlaPoseSeam *q = seam+s; q->a = (size_t)x[0]; q->b = (size_t)x[1]; q->w = x[6]; q->p[0] = x[11]; q->p[1] = x[12]; q->q[0] = x[13]; q->q[1] = x[14];
        q->vp = x[15]; q->vq = x[16]; q->dot = x[17]; q->cross = x[18]; mass[q->a] += q->w; mass[q->b] += q->w;
        for (int d = 0; d < 2; d++) { centre[2*q->a+(size_t)d] += q->w*q->p[d]; centre[2*q->b+(size_t)d] += q->w*q->q[d]; }
    }
    for (size_t c = 0; c < n; c++) { radius[c] = sqrt(chart[8*c+4]/3.14159265358979); if (chart[8*c+4] > chart[8*root+4]) root = c; for (int d = 0; d < 2; d++) if (mass[c] > 0) centre[2*c+(size_t)d] /= mass[c]; }
    for (int way = 1; way >= (getenv("VESUVIUS_LAYER_POSE_OUT") ? 1 : -1); way -= 2) {   /* the file's sign of the cross sums is not written down: the smaller cost tells */
        for (size_t s = 0; s < ns; s++) seam[s].cross = way*row[20*s+18];
        size_t *first = ARENA_CALLOC(arena, n+1, sizeof *first), *list = ARENA_ALLOC(arena, 2*ns*sizeof *list), *queue = ARENA_ALLOC(arena, n*sizeof *queue), tail = 0; uint8_t *seen = ARENA_CALLOC(arena, n, 1);
        for (size_t s = 0; s < ns; s++) { first[seam[s].a+1]++; first[seam[s].b+1]++; } for (size_t c = 0; c < n; c++) first[c+1] += first[c];
        size_t *fill = ARENA_ALLOC(arena, n*sizeof *fill); memcpy(fill, first, n*sizeof *fill); for (size_t s = 0; s < ns; s++) { list[fill[seam[s].a]++] = s; list[fill[seam[s].b]++] = s; }
        memset(turn, 0, n*sizeof *turn); memset(shift, 0, 2*n*sizeof *shift); queue[tail++] = root; seen[root] = 1;
        for (size_t k = 0; k < tail; k++) for (size_t t = first[queue[k]]; t < first[queue[k]+1]; t++) {   /* breadth first, each chart on the one that reached it */
            const AlaPoseSeam *q = seam+list[t]; size_t c = queue[k], o = q->a == c ? q->b : q->a; if (seen[o]) continue;
            double psi = atan2(q->cross, q->dot); turn[o] = 0; double th = q->a == c ? turn[c]-psi : turn[c]+psi; const double *mc = q->a == c ? q->p : q->q, *mo = q->a == c ? q->q : q->p;
            double cc = cos(turn[c]), sc = sin(turn[c]), co = cos(th), so = sin(th), cx = mc[0]-centre[2*c], cy = mc[1]-centre[2*c+1], ox = mo[0]-centre[2*o], oy = mo[1]-centre[2*o+1];
            turn[o] = th; shift[2*o] = cc*cx-sc*cy+centre[2*c]+shift[2*c]-(co*ox-so*oy)-centre[2*o]; shift[2*o+1] = sc*cx+cc*cy+centre[2*c+1]+shift[2*c+1]-(so*ox+co*oy)-centre[2*o+1]; seen[o] = 1; queue[tail++] = o;
        }
        static const double fading[6] = {INFINITY, 64, 32, 16, 8, 4};
        double *turn0 = ARENA_ALLOC(arena, n*sizeof *turn0), *shift0 = ARENA_ALLOC(arena, 2*n*sizeof *shift0); memcpy(turn0, turn, n*sizeof *turn); memcpy(shift0, shift, 2*n*sizeof *shift);
        if (getenv("VESUVIUS_LAYER_POSE_STOP_TEST") && way == 1) {                             /* when a bound may be left, and longer steps */
            static const struct { double on, last; int most; } set[5] = {{1e-7, 1e-7, 30}, {1e-3, 1e-6, 300}, {1e-2, 1e-4, 300}, {1e-2, 1e-5, 300}, {3e-2, 1e-5, 300}};
            double was[2] = {ala_pose_gain[0], ala_pose_gain[1]}, *part = ARENA_ALLOC(arena, n*sizeof *part); int most = ala_pose_steps; for (size_t c = 0; c < n; c++) part[c] = chart[8*c+4];
            for (int k = 0; k < 5; k++) for (int from = 0; from < 2; from++) {
                AlaPoseStats st; memset(&st, 0, sizeof st); double begin = ves_clock_sec(); memcpy(turn, turn0, n*sizeof *turn); memcpy(shift, shift0, 2*n*sizeof *shift);
                ala_pose_gain[0] = set[k].on; ala_pose_gain[1] = set[k].last; ala_pose_steps = set[k].most;
                int bad = ala_pose_solve(arena, n, root, centre, radius, seam, ns, NULL, fading+from, 6-from, turn, shift, &st); size_t in = 0; for (size_t s = 0; s < ns; s++) in += sqrt(fmax(ala_pose_at(seam+s, centre, turn, shift).cost, 0)/seam[s].w) <= 4;
                double took = ves_clock_sec()-begin, big[2] = {0, 0}, held = ala_pose_held(arena, n, part, seam, ns, centre, turn, shift, 12, big); ala_pose_held(arena, n, part, seam, ns, centre, turn, shift, 4, big+1);
                fprintf(stderr, "  POSE stop at %.0e/%.0e, %d steps at most, %s: %zu of %zu seams within 4 vox, still open %.5g, the largest part %.1f%% of the area by seams within 12 vox (mean part %.4g), %.1f%% within 4, cost %.6g, %d steps%s, %.1f s%s\n", set[k].on, set[k].last, set[k].most,
                        from ? "from the seed" : "by way of the plain fit", in, ns, ala_pose_open(seam, ns, centre, turn, shift, 4), 100*big[0], held, 100*big[1], st.cost_after, st.steps, st.capped ? " (the last bound at its limit)" : "", took, bad ? " (failed)" : "");
            }
            ala_pose_gain[0] = was[0]; ala_pose_gain[1] = was[1]; ala_pose_steps = most; continue;
        }
        for (int run = 0; run < 4; run++) {
            AlaPoseStats st; memset(&st, 0, sizeof st); double begin = ves_clock_sec(); memcpy(turn, turn0, n*sizeof *turn); memcpy(shift, shift0, 2*n*sizeof *shift);
            int bad = run ? ala_pose_solve(arena, n, root, centre, radius, seam, ns, NULL, fading+(run == 3), run == 1 ? 1 : run == 2 ? 6 : 5, turn, shift, &st) : 0;
            size_t in[5] = {0, 0, 0, 0, 0}; for (size_t s = 0; s < ns; s++) { double r = sqrt(fmax(ala_pose_at(seam+s, centre, turn, shift).cost, 0)/seam[s].w); in[r <= 4 ? 0 : r <= 8 ? 1 : r <= 12 ? 2 : r <= 20 ? 3 : 4]++; }
            fprintf(stderr, "  POSE real group %s, sign %+d, %s: %zu charts (%zu reached), %zu seams: %zu within 4 vox, %zu to 8, %zu to 12, %zu to 20, %zu beyond; still open %.4g, %d steps, %.1f s%s\n", path, way,
                    !run ? "the seed" : run == 1 ? "plain fit" : run == 2 ? "fading fit by way of the plain one" : "fading fit from the seed", n, tail, ns, in[0], in[1], in[2], in[3], in[4], ala_pose_open(seam, ns, centre, turn, shift, 4), st.steps, ves_clock_sec()-begin, bad ? " (a system could not be solved)" : "");
            const char *folder = getenv("VESUVIUS_LAYER_POSE_OUT"); size_t base = strlen(path); while (base && path[base-1] != '/' && path[base-1] != '\\') base--;
            if (folder && *folder && way == 1 && run) {   /* where every chart went (x, y, turn) and how far every seam is open, for a look from outside */
                char name[1200]; snprintf(name, sizeof name, "%s/%s.pose%d", folder, path+base, run); FILE *fo = fopen(name, "wb");
                if (fo) {
                    for (size_t c = 0; c < n; c++) { double at[3] = {centre[2*c]+shift[2*c], centre[2*c+1]+shift[2*c+1], turn[c]}; fwrite(at, sizeof *at, 3, fo); }
                    for (size_t s = 0; s < ns; s++) { double r = sqrt(fmax(ala_pose_at(seam+s, centre, turn, shift).cost, 0)/seam[s].w); fwrite(&r, sizeof r, 1, fo); }
                    fclose(fo);
                }
            }
        }
    }
    Arena_dispose(&arena);
}

/* the field: a closed ring of 40 squares seated outward, every one turned a little too far.  Eight sweeps leave it open; the fit of all
 * at once closes it.  An unseated chart, one outside the group and the largest one do not move. */
static int ala_selftest_pose_group(void)
{
    enum { SIDE = 11, RING = 4*(SIDE-1), NC = RING+2, PTS = 5, NV = 4+2*PTS };   /* a chart: its corners, the points on its edge to the next chart, those to the one before */
    Arena_T arena = Arena_new(); int fails = 0, first = 0; uint32_t state = 7; size_t cell[NC][2], n = 0;
    for (size_t i = 0; i+1 < SIDE; i++) { cell[n][0] = i; cell[n++][1] = 0; }
    for (size_t i = 0; i+1 < SIDE; i++) { cell[n][0] = SIDE-1; cell[n++][1] = i; }
    for (size_t i = 0; i+1 < SIDE; i++) { cell[n][0] = SIDE-1-i; cell[n++][1] = SIDE-1; }
    for (size_t i = 0; i+1 < SIDE; i++) { cell[n][0] = 0; cell[n++][1] = SIDE-1-i; }
    for (; n < NC; n++) cell[n][0] = cell[n][1] = 2*n;
    AsmChart ch[NC]; memset(ch, 0, sizeof ch); AsmRun run; memset(&run, 0, sizeof run); run.charts = ch; run.n_charts = NC;
    AsmField f; memset(&f, 0, sizeof f); f.run = &run; f.nv = NV*NC; f.n_seams = RING; f.uv = ARENA_CALLOC(arena, 2*f.nv, sizeof *f.uv);
    f.vertex_offset = ARENA_ALLOC(arena, NC*sizeof *f.vertex_offset); f.seams = ARENA_CALLOC(arena, RING+1, sizeof *f.seams); f.witness = ARENA_CALLOC(arena, (RING+1)*PTS, sizeof *f.witness);
    for (size_t c = 0; c < NC; c++) {
        ch[c].nv = NV; f.vertex_offset[c] = NV*c; double *uv = f.uv+2*NV*c, x0 = 100*(double)cell[c][0], y0 = 100*(double)cell[c][1];
        for (size_t v = 0; v < 4; v++) { uv[2*v] = x0+(v == 1 || v == 2 ? 100 : 0); uv[2*v+1] = y0+(v > 1 ? 100 : 0); }
        for (int e = 0; e < 2; e++) {   /* the shared edge with the next chart and with the one before */
            size_t o = c < RING ? (c+(e ? RING-1 : 1))%RING : c; int across = cell[c][0] != cell[o][0];
            double x1 = 100*(double)(cell[c][0] > cell[o][0] ? cell[c][0] : cell[o][0]), y1 = 100*(double)(cell[c][1] > cell[o][1] ? cell[c][1] : cell[o][1]);
            for (int k = 0; k < PTS; k++) { uv[2*(4+PTS*e+k)] = across ? x1 : x1+10+20*k; uv[2*(4+PTS*e+k)+1] = across ? y1+10+20*k : y1; }
        }
    }
    for (size_t c = 0; c < RING; c++) {   /* each point of one chart, read in the other's corners a third of a vox off at most */
        size_t o = (c+1)%RING; AsmFieldSeam *s = f.seams+c; s->a = (int32_t)c; s->b = (int32_t)o; s->relation = c; s->first = c*PTS; s->count = PTS; s->complete = s->parity = s->source_run = 1;
        for (int k = 0; k < PTS; k++) for (int dir = 0; dir < 2; dir++) {
            AsmWitness *w = f.witness+s->first+k; size_t face = dir ? o : c, vert = NV*(dir ? c : o)+(size_t)(4+(dir ? 0 : PTS)+k); w->valid = 1; w->weight = 20;
            double u = (f.uv[2*vert]+.33*ala_pose_test_random(&state)-100*(double)cell[face][0])/100, v = (f.uv[2*vert+1]+.33*ala_pose_test_random(&state)-100*(double)cell[face][1])/100;
            w->vertex[dir][0] = (int32_t)(NV*face); w->vertex[dir][1] = (int32_t)(NV*face+1); w->vertex[dir][2] = (int32_t)(NV*face+3); w->vertex[dir][3] = (int32_t)vert;
            w->coefficient[dir][0] = 1-u-v; w->coefficient[dir][1] = u; w->coefficient[dir][2] = v; w->coefficient[dir][3] = -1;
        }
    }
    double *truth = ARENA_ALLOC(arena, 2*f.nv*sizeof *truth); memcpy(truth, f.uv, 2*f.nv*sizeof *truth);
    uint8_t active[RING+1], placed[NC]; memset(active, 1, sizeof active); memset(placed, 0, sizeof placed); placed[0] = 1; size_t order[NC]; for (size_t c = 0; c < NC; c++) order[c] = c;
    double src[8*PTS], dst[8*PTS];
    for (size_t c = 1; c < RING; c++) {
        size_t m = ala_fit_points(&f, active, placed, c, src, dst), v0 = NV*c; ala_fit_apply(&f, c, src, dst, m); placed[c] = 1;
        double x0 = f.uv[2*v0], y0 = f.uv[2*v0+1], co = cos(.004), si = sin(.004);
        for (size_t v = v0; v < v0+NV; v++) { double x = f.uv[2*v]-x0, y = f.uv[2*v+1]-y0; f.uv[2*v] = x0+co*x-si*y; f.uv[2*v+1] = y0+si*x+co*y; }
    }
    for (int sweep = 0; sweep < ASM_LAYER_POSE_SWEEPS; sweep++) for (size_t c = 1; c < RING; c++) { size_t m = ala_fit_points(&f, active, placed, c, src, dst); ala_fit_apply(&f, c, src, dst, m); }
    double still[3][2*NV], was = 0, worst = 0; const size_t fixed[3] = {0, RING, RING+1}; for (int e = 0; e < 3; e++) memcpy(still[e], f.uv+2*NV*fixed[e], sizeof still[e]);
    for (size_t s = 0; s < RING; s++) was = fmax(was, ala_seam_rms(&f, s));
    AlaPoseStats st; int status = ala_pose_group(arena, &f, order, RING+1, 0, active, placed, 0, 0, NULL, &st);
    for (size_t s = 0; s < RING; s++) worst = fmax(worst, ala_seam_rms(&f, s));
    fails += ALA_POSE_BAD(status || !st.kept || st.charts != RING || st.seams != RING || !(was > ASM_SEAM_TOLERANCE_VOX) || !(worst < 1));
    for (int e = 0; e < 3; e++) fails += ALA_POSE_BAD(memcmp(still[e], f.uv+2*NV*fixed[e], sizeof still[e]) != 0);
    for (size_t c = 0; c < RING; c++) { const double *uv = f.uv+2*NV*c; fails += ALA_POSE_BAD(fabs(hypot(uv[2]-uv[0], uv[3]-uv[1])-100) > 1e-9 || fabs(hypot(uv[4]-uv[0], uv[5]-uv[1])-100*sqrt(2)) > 1e-9); }   /* rigid */
    AlaPoseStats again; double *kept = ARENA_ALLOC(arena, 2*f.nv*sizeof *kept); memcpy(kept, f.uv, 2*f.nv*sizeof *kept);   /* once more: nothing left to gain */
    fails += ALA_POSE_BAD(ala_pose_group(arena, &f, order, RING+1, 0, active, placed, 0, 0, NULL, &again) != 0); for (size_t v = 0; v < 2*f.nv; v++) fails += ALA_POSE_BAD(fabs(kept[v]-f.uv[v]) > .05);
    size_t swapped[3] = {1, 0, 2}; fails += ALA_POSE_BAD(ala_pose_group(arena, &f, swapped, 3, 0, active, placed, 0, 0, NULL, &again) || again.seams || !again.unordered);   /* not ascending: left alone, and said */
    /* one more seam, a claim that the edge of a chart touches that of the chart across the ring, 1,000 vox away: marked and out of the flattening, back for the measure at its end */
    AsmFieldSeam *far_one = f.seams+RING; far_one->a = 5; far_one->b = 25; far_one->relation = RING; far_one->first = RING*PTS; far_one->count = PTS; far_one->complete = far_one->parity = far_one->source_run = 1;
    for (int k = 0; k < PTS; k++) for (int dir = 0; dir < 2; dir++) {
        AsmWitness *w = f.witness+far_one->first+k; size_t face = dir ? 25 : 5, other = dir ? 5 : 25, vert = NV*other+(size_t)(4+k); w->valid = 1; w->weight = 20;
        double u = (truth[2*vert]-100*(double)cell[other][0])/100, v = (truth[2*vert+1]-100*(double)cell[other][1])/100;   /* its place in its own chart, read in the other */
        w->vertex[dir][0] = (int32_t)(NV*face); w->vertex[dir][1] = (int32_t)(NV*face+1); w->vertex[dir][2] = (int32_t)(NV*face+3); w->vertex[dir][3] = (int32_t)vert;
        w->coefficient[dir][0] = 1-u-v; w->coefficient[dir][1] = u; w->coefficient[dir][2] = v; w->coefficient[dir][3] = -1;
    }
    f.n_seams = RING+1; double was_apart = ala_pose_apart; ala_pose_apart = 12; size_t closed_was = ala_pose_total.closed_later, apart_was = ala_pose_total.apart; double open = 0, others = 0;
    uint8_t *out = ala_pose_job(arena, &f, order, RING+1, 0, active, placed); fails += ALA_POSE_BAD(!out || !out[RING] || active[RING] || ala_pose_total.apart != apart_was+1);
    for (size_t s = 0; s < RING; s++) { fails += ALA_POSE_BAD(!active[s] || (out && out[s])); others = fmax(others, ala_seam_rms(&f, s)); } open = ala_seam_rms(&f, RING);
    ala_pose_back(&f, out, active); fails += ALA_POSE_BAD(!active[RING] || ala_pose_total.closed_later != closed_was || !(others < 1) || !(open > 900));
    ala_pose_apart = 0; fails += ALA_POSE_BAD(ala_pose_job(arena, &f, order, RING+1, 0, active, placed) != NULL || !active[RING]); ala_pose_apart = was_apart; memset(&ala_pose_total, 0, sizeof ala_pose_total);
    fprintf(stderr, "  layer assembly rigid fit of all charts at once (POSE): a ring of %d charts, its worst seam %.1f vox open after %d sweeps and %.2f after the fit; a wrong seam across it stays %.0f open, is left out, the others %.2f: %s (%d failed, the first on line %d)\n", (int)RING, was,
            ASM_LAYER_POSE_SWEEPS, worst, open, others, fails ? "FAIL" : "ok", fails, first);
    Arena_dispose(&arena); return fails != 0;
}

/* VESUVIUS_LAYER_STEPS: two whole numbers from 1 to 1000, or the engine's own */
static int ala_selftest_steps(void)
{
    static const char *bad[] = {NULL, "", "3", "3,", "0,4", "4,0", "3,4x", "-1,5", "2000,3"}; int fails = 0, steps[2];
    ala_steps_read("3,40", steps); fails += steps[0] != 3 || steps[1] != 40;
    for (size_t k = 0; k < sizeof bad/sizeof *bad; k++) { ala_steps_read(bad[k], steps); fails += steps[0] != ASM_LAYER_SLIM_ITERS || steps[1] != ASM_LAYER_SOURCE_SLIM_ITERS; }
    fprintf(stderr, "  layer assembly the rounds' step limits for a test (STEPS): %s\n", fails ? "FAIL" : "ok"); return fails != 0;
}

/* VESUVIUS_LAYER_TRIM_SHARE: .25 to .9 moves the three limits together, anything else is the engine's own */
static int ala_selftest_trim_share(void)
{
    static const char *bad[] = {NULL, "", "x", ".6x", "0", ".2", ".95", "-1", "nan"}; int fails = 0;
    for (size_t k = 0; k < sizeof bad/sizeof *bad; k++) {
        ala_trim_share_read(bad[k]); fails += ala_overlap_share != ASM_LAYER_OVERLAP_FRACTION || ala_trim_share != ASM_LAYER_FIX_TRIM_MAX_FRACTION || ala_trim_rest != ASM_LAYER_FIX_TRIM_KEEP;
    }
    ala_trim_share_read(".6"); fails += fabs(ala_overlap_share-.6) > 1e-15 || fabs(ala_trim_share-.6) > 1e-15 || fabs(ala_trim_rest-.4) > 1e-15;
    ala_trim_share_read(NULL); fprintf(stderr, "  layer assembly the share of a chart the face-level trim may take (TRIM_SHARE): %s\n", fails ? "FAIL" : "ok"); return fails != 0;
}

static int ala_selftest_pose(void)
{
    for (const char *list = getenv("VESUVIUS_LAYER_POSE_GRAPH"); list && *list; ) {   /* files, ';' between them */
        char path[1024]; size_t n = strcspn(list, ";"); snprintf(path, sizeof path, "%.*s", (int)(n < 1000 ? n : 1000), list); if (n) ala_pose_real(path);
        list += n+(list[n] == ';');
    }
    return ala_selftest_pose_solve()+ala_selftest_pose_group();
}
