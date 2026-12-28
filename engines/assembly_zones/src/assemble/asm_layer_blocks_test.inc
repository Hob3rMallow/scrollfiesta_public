/* asm_layer_blocks_test.inc -- (2026-12-25, vesuvius-c-a0) the unit tests of asm_layer_blocks.inc. */

static double ala_blocks_peak(void)   /* the most memory this process has held, GB */
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS m; memset(&m, 0, sizeof m); m.cb = sizeof m; return GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof m) ? (double)m.PeakPagefileUsage/1e9 : 0;
#else
    FILE *fp = fopen("/proc/self/status", "rb"); char line[256]; unsigned long long kb = 0;
    if (fp) { while (fgets(line, sizeof line, fp)) if (sscanf(line, "VmHWM: %llu kB", &kb) == 1) break; fclose(fp); }
    return (double)kb*1024/1e9;
#endif
}

/* wide x tall square charts of cells x cells cells of 4 vox, half a vox apart.  Every chart's own shape is a little longer and narrower than its place (up to
 * `misfit`) and it starts up to `off` vox and off/100 rad away from it: no layout closes all seams for nothing.  curl: every vox farther up the papyrus is longer by that
 * share, so the strip would rather lie bent.  The scan height is a crooked function of the height on the strip (ala_blocks_test_scan). */
typedef struct AlaBlocksSheet { AsmRun run; AsmField f; AlaSystem sys; uint8_t *active; size_t *chart, n, per, faces; double *uv; } AlaBlocksSheet;
#define ALA_BT(x, y) ((int32_t)((x)+(y)*(cells+1)))

static double ala_blocks_test_scan(double y) { return 100+.9*y+15*sin(y/60); }
static void ala_blocks_test_strip(Arena_T arena, AlaBlocksSheet *z, size_t wide, size_t tall, size_t cells, double misfit, double off, double curl, uint32_t seed)
{
    const double h = 4, gap = .5, s = gap/h, pitch = h*(double)cells+gap; uint32_t state = seed; size_t n = wide*tall, per = (cells+1)*(cells+1), nf = 2*cells*cells;
    memset(z, 0, sizeof *z); z->n = n; z->per = per; z->faces = nf;
    AsmChart *ch = ARENA_CALLOC(arena, n, sizeof *ch); z->run.charts = ch; z->run.n_charts = n; AsmField *f = &z->f; f->run = &z->run; f->nv = n*per; f->nf = n*nf; f->charts = n;
    f->vertex_offset = ARENA_ALLOC(arena, n*sizeof *f->vertex_offset); f->face_offset = ARENA_ALLOC(arena, n*sizeof *f->face_offset); f->uv = ARENA_ALLOC(arena, 2*f->nv*sizeof *f->uv);
    f->faces = ARENA_ALLOC(arena, 3*f->nf*sizeof *f->faces); f->face_chart = ARENA_ALLOC(arena, f->nf*sizeof *f->face_chart); f->vertex_chart = ARENA_ALLOC(arena, f->nv*sizeof *f->vertex_chart);
    f->metric = ARENA_ALLOC(arena, f->nf*sizeof *f->metric); z->active = ARENA_ALLOC(arena, 2*n); memset(z->active, 1, 2*n); z->chart = ARENA_ALLOC(arena, n*sizeof *z->chart);
    f->mass = ARENA_CALLOC(arena, f->nv, sizeof *f->mass); f->xyz = ARENA_CALLOC(arena, 3*f->nv, sizeof *f->xyz);
    f->seams = ARENA_CALLOC(arena, 2*n, sizeof *f->seams); f->witness = ARENA_CALLOC(arena, 2*n*(cells+1), sizeof *f->witness); z->uv = f->uv;
    for (size_t c = 0; c < n; c++) {
        double x0 = pitch*(double)(c%wide), y0 = pitch*(double)(c/wide), turn = off*.01*ala_pose_test_random(&state), dx = off*ala_pose_test_random(&state), dy = off*ala_pose_test_random(&state);
        double sx = 1+misfit*ala_pose_test_random(&state), sy = 1+misfit*ala_pose_test_random(&state), mid = .5*h*(double)cells, *uv = f->uv+2*c*per;
        z->chart[c] = c; ch[c].nv = per; ch[c].nf = nf; f->vertex_offset[c] = c*per; f->face_offset[c] = c*nf;
        for (size_t y = 0; y <= cells; y++) for (size_t x = 0; x <= cells; x++) {
            size_t v = (size_t)ALA_BT(x, y); double px = h*(double)x-mid, py = h*(double)y-mid; f->vertex_chart[c*per+v] = (int32_t)c; f->xyz[3*(c*per+v)] = (float)ala_blocks_test_scan(y0+h*(double)y);
            uv[2*v] = x0+mid+dx+cos(turn)*px-sin(turn)*py; uv[2*v+1] = y0+mid+dy+sin(turn)*px+cos(turn)*py;
        }
        for (size_t y = 0; y < cells; y++) for (size_t x = 0; x < cells; x++) for (size_t half = 0; half < 2; half++) {
            size_t t = c*nf+2*(x+y*cells)+half, at[3][2] = {{x, y}, {x+1, half ? y+1 : y}, {half ? x : x+1, y+1}}; double p[3][2];
            for (int k = 0; k < 3; k++) { f->faces[3*t+(size_t)k] = (int32_t)(c*per)+ALA_BT(at[k][0], at[k][1]); p[k][0] = sx*h*(double)at[k][0]*(1+curl*(y0+h*(double)at[k][1]-.5*pitch*(double)tall)); p[k][1] = sy*h*(double)at[k][1]; }
            double ex = p[1][0]-p[0][0], ey = p[1][1]-p[0][1], gx = p[2][0]-p[0][0], gy = p[2][1]-p[0][1], len = hypot(ex, ey); AsmMetricFace *m = f->metric+t;
            m->length = len; m->along = (gx*ex+gy*ey)/len; m->height = (ex*gy-ey*gx)/len; m->area = .5*m->length*m->height; f->face_chart[t] = (int32_t)c; ch[c].area3d += m->area; for (int k = 0; k < 3; k++) f->mass[f->faces[3*t+(size_t)k]] += m->area/3;
        }
    }
    size_t rows = 0; z->sys.row = ARENA_ALLOC(arena, 4*n*(cells+1)*sizeof *z->sys.row);
    for (size_t c = 0; c < n; c++) for (int up = 0; up < 2; up++) {
        if (up ? c/wide+1 == tall : c%wide+1 == wide) continue;
        size_t o = c+(up ? wide : 1); AsmFieldSeam *q = f->seams+f->n_seams; q->a = (int32_t)c; q->b = (int32_t)o; q->relation = f->n_seams++; q->first = f->n_witness; q->count = cells+1; q->complete = q->parity = q->source_run = 1;
        for (size_t k = 0; k <= cells; k++) {
            size_t e = k < cells ? k : k-1; double t = k < cells ? 0 : 1; AsmWitness *w = f->witness+f->n_witness++; w->valid = 1; w->weight = h;   /* the edge from e to e+1, t along it */
            int32_t near_face[3] = {up ? ALA_BT(e, cells-1) : ALA_BT(cells-1, e), up ? ALA_BT(e+1, cells) : ALA_BT(cells, e), up ? ALA_BT(e, cells) : ALA_BT(cells, e+1)};
            int32_t next_face[3] = {ALA_BT(up ? e : 0, up ? 0 : e), up ? ALA_BT(e+1, 0) : ALA_BT(1, e+1), up ? ALA_BT(e+1, 1) : ALA_BT(0, e+1)};
            double near_c[3] = {-s, up ? t : 1+s-t, up ? 1+s-t : t}, next_c[3] = {1-t, up ? t+s : -s, up ? -s : t+s};
            for (int j = 0; j < 3; j++) { w->vertex[0][j] = (int32_t)(c*per)+near_face[j]; w->coefficient[0][j] = near_c[j]; w->vertex[1][j] = (int32_t)(o*per)+next_face[j]; w->coefficient[1][j] = next_c[j]; }
            w->vertex[0][3] = (int32_t)(o*per)+(up ? ALA_BT(k, 0) : ALA_BT(0, k)); w->vertex[1][3] = (int32_t)(c*per)+(up ? ALA_BT(k, cells) : ALA_BT(cells, k)); w->coefficient[0][3] = w->coefficient[1][3] = -1;
            for (int dir = 0; dir < 2; dir++) { AlaRow *r = z->sys.row+rows++; r->w = .5*w->weight; for (int j = 0; j < 4; j++) { r->v[j] = w->vertex[dir][j]; r->c[j] = w->coefficient[dir][j]; } }
        }
    }
    AlaSystem *y = &z->sys; y->nv = f->nv; y->nf = f->nf; y->rows = rows; y->faces = f->faces; y->metric = f->metric; y->seam_weight = ASM_LAYER_SEAM_WEIGHT; y->preserve_source_metric = 1;
    y->source_metric_barrier = ASM_LAYER_SOURCE_BARRIER_WEIGHT; y->work_chart = y->source_face_chart = f->face_chart; y->layer_group_solve = 1;
}

static void ala_blocks_test_sheet(Arena_T arena, AlaBlocksSheet *z, size_t side, size_t cells, double misfit, double off, uint32_t seed) { ala_blocks_test_strip(arena, z, side, side, cells, misfit, off, 0, seed); }

/* by how many degrees a strip turns from its first column of charts to its last */
static double ala_blocks_test_bend(const AlaBlocksSheet *z, size_t wide)
{
    double was = 0, bend = 0; size_t top = (z->n/wide-1)*wide;
    for (size_t x = 0; x < wide; x++) {
        double d[2] = {0, 0}; for (size_t v = 0; v < z->per; v++) for (size_t e = 0; e < 2; e++) d[e] += z->uv[2*((top+x)*z->per+v)+e]-z->uv[2*(x*z->per+v)+e];
        double at = atan2(-d[0], d[1]), turn = at-was; if (x) bend += turn-6.283185307179586*floor(turn/6.283185307179586+.5);
        was = at;
    }
    return bend*57.29577951308232;
}

static size_t ala_blocks_test_failing(const AlaBlocksSheet *z)
{
    size_t bad = 0; AsmSeamMeasure q; for (size_t k = 0; k < z->f.n_seams; k++) { AsmField_seam(&z->f, k, z->f.uv, &q); bad += !q.pass; }
    for (size_t c = 0; c < z->n; c++) bad += !apa_chart_metric(&z->f, c);
    return bad;
}

/* the division: every chart once, blocks of like size, no two touching ones of one colour, other borders in the next pass; the same twice */
static int ala_blocks_test_divide(void)
{
    Arena_T arena = Arena_new(); int fails = 0, first = 0; AlaBlocksSheet z; ala_blocks_test_sheet(arena, &z, 12, 4, .01, 1, 3); double was = ala_blocks_size; ala_blocks_size = 500;
    AlaBlocks B; memset(&B, 0, sizeof B); B.sys = &z.sys; B.f = &z.f; B.chart = z.chart; B.n = z.n; fails += ALA_POSE_BAD(ala_blocks_open(arena, &B) != 0 || B.links != z.f.n_seams);
    size_t rows = 0, always = 0; for (size_t k = 0; k < B.links; k++) rows += B.link[k].count; fails += ALA_POSE_BAD(rows != z.sys.rows);
    uint8_t *border = ARENA_ALLOC(arena, z.f.n_seams); memset(border, 1, z.f.n_seams); int32_t again[144];
    for (int pass = 0; pass < 6; pass++) {
        ala_blocks_divide(arena, &B, pass); memcpy(again, B.of, sizeof again); ala_blocks_divide(arena, &B, pass); fails += ALA_POSE_BAD(memcmp(again, B.of, sizeof again) != 0);
        size_t *colour = ARENA_ALLOC(arena, B.blocks*sizeof *colour), seen = 0; double small = INFINITY, large = 0;
        for (size_t c = 0; c < B.colours; c++) for (size_t k = B.colour_first[c]; k < B.colour_first[c+1]; k++) { colour[B.by_colour[k]] = c; seen++; }
        fails += ALA_POSE_BAD(seen != B.blocks || B.first[B.blocks] != z.n || B.blocks != 7);
        for (size_t b = 0; b < B.blocks; b++) {
            double nv = 0; for (size_t m = B.first[b]; m < B.first[b+1]; m++) { fails += ALA_POSE_BAD(B.of[B.member[m]] != (int32_t)b || (m > B.first[b] && B.member[m] <= B.member[m-1])); nv += 25; }
            small = fmin(small, nv); large = fmax(large, nv);
        }
        fails += ALA_POSE_BAD(!(small > 250) || !(large < 850));
        for (size_t k = 0; k < z.f.n_seams; k++) { size_t p = (size_t)B.of[z.f.seams[k].a], q = (size_t)B.of[z.f.seams[k].b]; fails += ALA_POSE_BAD(p != q && colour[p] == colour[q]); if (p == q) border[k] = 0; }
    }
    for (size_t k = 0; k < z.f.n_seams; k++) always += border[k];
    fails += ALA_POSE_BAD(always != 0); ala_blocks_size = was;
    fprintf(stderr, "  layer assembly neighbourhoods (BLOCKS): the division takes every chart once, touching blocks differ in colour, no seam is a border in six passes: %s (%d failed, the first on line %d)\n", fails ? "FAIL" : "ok", fails, first);
    Arena_dispose(&arena); return fails != 0;
}



static int ala_blocks_test_solve(void)
{
    Arena_T arena = Arena_new(); int fails = 0, first = 0; AlaBlocksSheet z; ala_blocks_test_sheet(arena, &z, 14, 7, .02, 4, 5);
    double was = ala_blocks_size, *start = ARENA_ALLOC(arena, 2*z.f.nv*sizeof *start), *best = ARENA_ALLOC(arena, 2*z.f.nv*sizeof *best), *one = ARENA_ALLOC(arena, 2*z.f.nv*sizeof *one); memcpy(start, z.uv, 2*z.f.nv*sizeof *start);
    size_t open = ala_blocks_test_failing(&z); AlaSlimStats st, whole, sheared; AlaSystem plain = z.sys; plain.preserve_source_metric = 0; plain.source_metric_barrier = 0; plain.source_face_chart = NULL;
    Arena_Mark mark = Arena_save(arena); fails += ALA_POSE_BAD(ala_slim(arena, &plain, z.uv, 60, 1e-9, &whole) != 0); Arena_restore(arena, mark); memcpy(best, z.uv, 2*z.f.nv*sizeof *best);
    double excess = whole.energy_after-whole.isometric; fails += ALA_POSE_BAD(!open || ala_blocks_test_failing(&z) != 0 || !(excess > 0));
    ala_blocks_size = 1400; int cores = VesPool_cores();
    for (int threads = 1; threads < 5; threads += 3) {
        memcpy(z.uv, start, 2*z.f.nv*sizeof *start); VesPool_configure(threads); fails += ALA_POSE_BAD(ala_blocks_solve(arena, &z.sys, &z.f, z.chart, z.n, 0, &st) != 0);
        fails += ALA_POSE_BAD(!st.converged || st.cap_stopped || ala_blocks_test_failing(&z) || !(st.energy_after-whole.energy_after < .02*excess) || !(st.energy_after > whole.energy_after-1e-6*excess));
        if (threads > 1) fails += ALA_POSE_BAD(memcmp(one, z.uv, 2*z.f.nv*sizeof *one) != 0); else memcpy(one, z.uv, 2*z.f.nv*sizeof *one);
    }
    double over = (st.energy_after-whole.energy_after)/excess; int passes = st.iterations;
    fails += ALA_POSE_BAD(ala_blocks_solve(arena, &z.sys, &z.f, z.chart, z.n, 1, &st) != 0 || !st.converged || st.iterations > 2 || ala_blocks_test_failing(&z) || !(fabs(st.energy_after-st.energy_before) < .02*excess));   /* again, nothing changed */
    size_t gone = 13*14+6, kept = z.sys.rows, rows = 0; AlaRow *row = z.sys.row, *less = ARENA_ALLOC(arena, kept*sizeof *less);   /* again, after the chart in the middle of an edge lost its joins to the left and right */
    for (size_t r = 0; r < kept; r++) { size_t a = (size_t)z.f.vertex_chart[row[r].v[0]], b = (size_t)z.f.vertex_chart[row[r].v[3]]; if (a+b == 2*gone+1 && (a == gone || b == gone)) continue; if (a+b == 2*gone-1 && (a == gone || b == gone)) continue; less[rows++] = row[r]; }
    memcpy(z.uv, best, 2*z.f.nv*sizeof *best); z.sys.row = less; z.sys.rows = rows; plain.row = less; plain.rows = rows; AlaSlimStats loose, target;
    fails += ALA_POSE_BAD(ala_blocks_solve(arena, &z.sys, &z.f, z.chart, z.n, 1, &loose) != 0 || !loose.converged); mark = Arena_save(arena);
    fails += ALA_POSE_BAD(ala_slim(arena, &plain, z.uv, 60, 1e-9, &target) != 0 || rows+4*8 != kept || !(target.energy_after < whole.energy_after) || !(loose.energy_after-target.energy_after < .01*excess)); Arena_restore(arena, mark);
    z.sys.row = row; z.sys.rows = kept; int repeat = loose.iterations;
    double *bounds = ala_blocks_bounds(arena, &z.sys, z.uv); fails += ALA_POSE_BAD(!bounds || !(bounds[0] > .75) || !(bounds[1] < 1.25));
    double width = 14*28.5, smooth[2]; int needed[2] = {0, 0};   /* the best layout bent by a smooth field, a sixth of a chart at most, in blocks of two sizes */
    for (int fine = 0; fine < 2; fine++) {
        for (size_t v = 0; v < z.f.nv; v++) { z.uv[2*v] = best[2*v]+5*sin(3.14159265*best[2*v+1]/width); z.uv[2*v+1] = best[2*v+1]; }
        ala_blocks_size = fine ? 500 : 1400; fails += ALA_POSE_BAD(ala_blocks_solve(arena, &z.sys, &z.f, z.chart, z.n, 0, &sheared) != 0);
        needed[fine] = sheared.iterations; smooth[fine] = (sheared.energy_after-whole.energy_after)/excess; fails += ALA_POSE_BAD(ala_blocks_test_failing(&z) != 0 || !sheared.converged || !(smooth[fine] < .03));
    }
    VesPool_configure(cores); ala_blocks_size = was; memset(&ala_blocks_total, 0, sizeof ala_blocks_total);
    fprintf(stderr, "  layer assembly neighbourhoods (BLOCKS): 196 charts with %zu open seams or strained charts close in %d passes, %.2f%% of the excess energy above the one solve of the whole, the same with 1 and 4 threads; without two joins again in %d; "
            "a smooth bend across the group takes %d passes (left: %.1f%%), in blocks a third the size %d (%.1f%%): %s (%d failed, the first on line %d)\n", open, passes, 100*over, repeat, needed[0], 100*smooth[0], needed[1], 100*smooth[1],
            fails ? "FAIL" : "ok", fails, first);
    Arena_dispose(&arena); return fails != 0;
}

static void ala_blocks_test_setenv(const char *name, const char *value)
{
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (value[0]) setenv(name, value, 1); else unsetenv(name);
#endif
}

/* The free stage: after a settled layout one chart is pressed to half its width and another pushed away.  Only their neighbourhoods are solved: both come
 * back, the energy is the whole group's again, and a chart farther off than two neighbourhoods are wide keeps every bit; the same with 1 and 4 threads.
 * Nothing outside: nothing is solved. */
static int ala_blocks_test_free(void)
{
    Arena_T arena = Arena_new(); int fails = 0, first = 0; AlaBlocksSheet z; ala_blocks_test_sheet(arena, &z, 22, 7, .02, 1, 5); double was = ala_blocks_size; ala_blocks_size = 1400; int cores = VesPool_cores();
    AlaSlimStats whole, st; size_t bytes = 2*z.f.nv*sizeof *z.uv, hurt = 6*22+7, away = 2*22+3, still = 0, failing; double *best = ARENA_ALLOC(arena, bytes), *start = ARENA_ALLOC(arena, bytes), *one = ARENA_ALLOC(arena, bytes);
    fails += ALA_POSE_BAD(ala_blocks_solve(arena, &z.sys, &z.f, z.chart, z.n, 0, &whole) != 0 || !whole.converged || ala_blocks_test_failing(&z)); memcpy(best, z.uv, bytes); double excess = whole.energy_after-whole.isometric;
    fails += ALA_POSE_BAD(ala_blocks_free(arena, &z.sys, &z.f, z.active, z.chart, z.n, NULL, &st) != 0 || st.iterations || !st.converged || memcmp(best, z.uv, bytes) != 0);
    double mid = 0; for (size_t v = 0; v < z.per; v++) mid += z.uv[2*(hurt*z.per+v)]/(double)z.per;
    for (size_t v = 0; v < z.per; v++) { double *x = z.uv+2*(hurt*z.per+v); *x = mid+.5*(*x-mid); z.uv[2*(away*z.per+v)+1] += 9; }
    memcpy(start, z.uv, bytes); failing = ala_blocks_test_failing(&z); fails += ALA_POSE_BAD(failing < 6);
    for (int threads = 1; threads < 5; threads += 3) {
        memcpy(z.uv, start, bytes); VesPool_configure(threads); fails += ALA_POSE_BAD(ala_blocks_free(arena, &z.sys, &z.f, z.active, z.chart, z.n, NULL, &st) != 0);
        fails += ALA_POSE_BAD(!st.converged || ala_blocks_test_failing(&z) || !(fabs(st.energy_after-whole.energy_after) < .02*excess));
        if (threads > 1) fails += ALA_POSE_BAD(memcmp(one, z.uv, bytes) != 0); else memcpy(one, z.uv, bytes);
    }
    int passes = st.iterations; double over = (st.energy_after-whole.energy_after)/excess;
    double wide = sqrt(ala_blocks_size/(double)z.per), reach = 0;   /* a neighbourhood's side, in charts; how far from the two charts anything changed */
    for (size_t c = 0; c < z.n; c++) {
        double r = (double)(c/22), q = (double)(c%22), gone = fmin(fmax(fabs(r-6), fabs(q-7)), fmax(fabs(r-2), fabs(q-3)));
        if (!memcmp(best+2*c*z.per, z.uv+2*c*z.per, 2*z.per*sizeof *best)) still++; else reach = fmax(reach, gone);
    }
    fails += ALA_POSE_BAD(still < z.n/2 || still > z.n-10 || reach > 2*wide+1);
    uint8_t *fresh = ARENA_CALLOC(arena, z.n, 1); fresh[hurt] = 1; memcpy(z.uv, best, bytes);   /* it passes, but starts afresh: its neighbourhood is solved */
    fails += ALA_POSE_BAD(ala_blocks_free(arena, &z.sys, &z.f, z.active, z.chart, z.n, fresh, &st) != 0 || st.iterations < 1 || !st.converged || ala_blocks_test_failing(&z) || !(fabs(st.energy_after-whole.energy_after) < .02*excess));
    VesPool_configure(cores); ala_blocks_size = was; memset(&ala_blocks_total, 0, sizeof ala_blocks_total);
    fprintf(stderr, "  layer assembly neighbourhoods (BLOCKS), the free stage: %zu open seams and strained charts about 2 of %zu charts close in %d passes, %.2f%% of the excess energy off the settled layout; %zu charts keep every bit, "
            "those that moved lie within %.0f of the two (a neighbourhood is %.1f wide); the same with 1 and 4 threads: %s (%d failed, the first on line %d)\n", failing, z.n, passes, 100*over, still, reach, wide, fails ? "FAIL" : "ok", fails, first);
    Arena_dispose(&arena); return fails != 0;
}

/* Fine faces under stiff seams: the free solve leaves some outside the certificate.  The record goes over to the guarded solve; the firm rounds go on from where
 * they are, close every seam, bring every chart inside and end near the free solve's energy.  Without rounds nothing changes. */
static int ala_selftest_firm(void)
{
    Arena_T arena = Arena_new(); AlaBlocksSheet z; int fails = 0, first = 0, kept = ala_firm_rounds; AlaSlimStats st[3]; double span[3] = {0, 0, 0};
    const char *bad[6] = {NULL, "", "0", "-1", "3x", "101"}; for (int k = 0; k < 6; k++) { ala_firm_rounds = 7; ala_firm_read(bad[k]); fails += ALA_POSE_BAD(ala_firm_rounds != 0); }
    ala_firm_read("12"); fails += ALA_POSE_BAD(ala_firm_rounds != 12);
    double *start = NULL, misfit = .03; size_t open = 0, outside = 0;
    for (; misfit < .16 && !outside; misfit += .01) {   /* the free solve alone, on charts that fit worse and worse */
        ala_blocks_test_sheet(arena, &z, 5, 16, misfit, 1, 11); start = ARENA_ALLOC(arena, 2*z.f.nv*sizeof *start); memcpy(start, z.uv, 2*z.f.nv*sizeof *start); open = ala_blocks_test_failing(&z);
        AlaSystem plain = z.sys; plain.preserve_source_metric = 0; plain.source_metric_barrier = 0; fails += ALA_POSE_BAD(ala_slim(arena, &plain, z.uv, ASM_LAYER_SLIM_ITERS, ASM_LAYER_SLIM_TOLERANCE, st) != 0);
        for (size_t c = 0; c < z.n; c++) outside += !apa_chart_metric(&z.f, c);
        fails += ALA_POSE_BAD(outside && ala_blocks_test_failing(&z) != outside);   /* only charts, no seams */
    }
    misfit -= .01; fails += ALA_POSE_BAD(!outside); AlaQualification q = {&z.f, z.active, z.chart, z.n, 0};
    for (int k = 1; k < 3; k++) {
        ala_firm_rounds = k == 1 ? 0 : 12; memcpy(z.uv, start, 2*z.f.nv*sizeof *start); double begin = ves_clock_sec(); AlaFirmTotal was = ala_firm_total;
        fails += ALA_POSE_BAD(ala_source_solve(arena, &z.sys, z.uv, ASM_LAYER_SOURCE_SLIM_ITERS, ASM_LAYER_SLIM_TOLERANCE, &q, st+k) != 0); span[k] = ves_clock_sec()-begin;
        fails += ALA_POSE_BAD((k == 1) != (ala_firm_total.groups == was.groups)); fails += ALA_POSE_BAD(st[k].source_ordinary_accepted != (k == 2));
    }
    double best = st[0].energy_after, excess = best-st[0].isometric, after = 0; AlaSystem plain = z.sys; plain.preserve_source_metric = 0; plain.source_metric_barrier = 0; after = ala_energy(&plain, z.uv);
    fails += ALA_POSE_BAD(!open || ala_blocks_test_failing(&z) != 0 || !(after < best+.1*excess) || !(after > best-1e-3*excess));
    ala_firm_rounds = kept; fprintf(stderr, "  layer assembly firm faces (FIRM): %zu charts up to %.0f%% too long, the free solve is refused for %zu of them: %d steps in all and %.2f s, %.2g of the excess above it (the guarded solve: %d steps, %.2f s, converged %d); every chart inside, "
                                    "every seam closed: %s (%d failed, the first on line %d)\n", z.n, 100*misfit, outside, st[2].iterations, span[2], (after-best)/fmax(excess, 1e-300), st[1].iterations, span[1], st[1].converged, fails ? "FAIL" : "ok", fails, first);
    Arena_dispose(&arena); return fails;
}

/* (not a test: with VESUVIUS_LAYER_BLOCKS_BENCH="wide,cells,size,whole[,drift[,tall[,curl]]]", VESUVIUS_LAYER_LEVEL as well) time and memory on a large sheet, in neighbourhoods and, with whole = 1, in one solve.
 * drift > 0 (vox): the charts start on a bent sheet, off by about so much at its ends, and the rigid fit of all of them comes first (asm_layer_pose.inc). */
static void ala_blocks_bench(const char *env)
{
    int side = 0, cells = 0, size = 0, both = 0, tall = 0; double drift = 0, curl = 0; if (sscanf(env, "%d,%d,%d,%d,%lf,%d,%lf", &side, &cells, &size, &both, &drift, &tall, &curl) < 4 || side < 2 || cells < 2 || size < 1 || tall < 0) { fprintf(stderr, "  BLOCKS bench: not understood: %s\n", env); return; }
    Arena_T arena = Arena_new(); AlaBlocksSheet z; if (tall < 2) tall = side; ala_blocks_test_strip(arena, &z, (size_t)side, (size_t)tall, (size_t)cells, .02, 4, curl, 11); double kept = ala_level_weight; ala_level_weight = ala_env_number(getenv("VESUVIUS_LAYER_LEVEL"), 0, 1, 0); double *start = ARENA_ALLOC(arena, 2*z.f.nv*sizeof *start), was = ala_blocks_size; memcpy(start, z.uv, 2*z.f.nv*sizeof *start);
    int cores = VesPool_cores(); const char *t = getenv("VESUVIUS_LAYER_BLOCKS_THREADS"); VesPool_configure(t ? (int)strtol(t, NULL, 10) : 1); ala_blocks_size = size; AlaSlimStats st; double begin = ves_clock_sec();
    if (drift > 0) {   /* turned about its middle by an angle that grows along the sheet, as a seed built from chart to chart drifts */
        double width = (double)side*(4*(double)cells+.5); uint8_t *placed = ARENA_ALLOC(arena, z.n); memset(placed, 1, z.n);
        for (size_t c = 0; c < z.n; c++) {
            double *uv = z.uv+2*c*z.per, x = uv[0]/width-.5, y = uv[1]/width-.5, bend = 4*drift/width, turn = bend*sin(9*x)*cos(7*y), dx = drift*(sin(5*y)*x*2-cos(4*x)*y*y*4), dy = drift*(x*x*4-sin(6*x)*y*2), mx = 0, my = 0;
            for (size_t v = 0; v < z.per; v++) { mx += uv[2*v]/(double)z.per; my += uv[2*v+1]/(double)z.per; }
            for (size_t v = 0; v < z.per; v++) { double px = uv[2*v]-mx, py = uv[2*v+1]-my; uv[2*v] = mx+dx+cos(turn)*px-sin(turn)*py; uv[2*v+1] = my+dy+sin(turn)*px+cos(turn)*py; }
        }
        AlaPoseStats fit; int bad = ala_pose_group(arena, &z.f, z.chart, z.n, z.n/2, z.active, placed, 0, ala_level_weight, NULL, &fit);
        fprintf(stderr, "  BLOCKS bench: the rigid fit of %zu charts: status %d, %zu of %zu seams open before, %zu after, %d steps, the better %s, farthest %.0f vox, %.1f s, peak so far %.2f GB; the strip bends by %.2f degrees, its height is off by %.1f vox (%.1f before)\n", fit.charts, bad, fit.open_before, fit.seams, fit.open_after,
                fit.steps, fit.straight ? "straight from the seed" : "by way of the plain fit", fit.moved, fit.seconds, ala_blocks_peak(), ala_blocks_test_bend(&z, (size_t)side), fit.high[1], fit.high[0]); begin = ves_clock_sec();
    }
    int rc = ala_blocks_solve(arena, &z.sys, &z.f, z.chart, z.n, 0, &st);
    fprintf(stderr, "  BLOCKS bench: %zu charts, %zu vertices in neighbourhoods of %d: status %d, %d passes, E/E_iso %.6f -> %.6f, %zu failing, %.1f s, %d cores, peak so far %.2f GB; the strip bends by %.2f degrees\n", z.n, z.f.nv, size, rc, st.iterations,
            st.energy_before/st.isometric, st.energy_after/st.isometric, ala_blocks_test_failing(&z), ves_clock_sec()-begin, VesPool_cores(), ala_blocks_peak(), ala_blocks_test_bend(&z, (size_t)side));
    if (both) {
        memcpy(z.uv, start, 2*z.f.nv*sizeof *start); begin = ves_clock_sec(); AlaQualification q = {&z.f, z.active, z.chart, z.n, 0};
        rc = ala_source_solve(arena, &z.sys, z.uv, ASM_LAYER_SOURCE_SLIM_ITERS, ASM_LAYER_SLIM_TOLERANCE, &q, &st);
        fprintf(stderr, "  BLOCKS bench: the same in one solve: status %d, %d steps%s, E/E_iso %.6f -> %.6f, %zu failing, %.1f s, peak %.2f GB\n", rc, st.iterations, st.source_ordinary_accepted ? "" : " (guarded)",
                st.energy_before/st.isometric, st.energy_after/st.isometric, ala_blocks_test_failing(&z), ves_clock_sec()-begin, ala_blocks_peak());
    }
    VesPool_configure(cores); ala_blocks_size = was; ala_level_weight = kept; Arena_dispose(&arena);
}

static int ala_selftest_blocks(void)
{
    if (getenv("VESUVIUS_LAYER_BLOCKS_BENCH")) ala_blocks_bench(getenv("VESUVIUS_LAYER_BLOCKS_BENCH"));
    int fails = 0; double m = ala_blocks_min, size = ala_blocks_size;
    ala_blocks_read("1000,50"); fails += !(ala_blocks_min == 1000 && ala_blocks_size == 50) || ala_blocks_use(999) || !ala_blocks_use(1000) || ala_blocks_free_use(999) || !ala_blocks_free_use(1000);
    ala_blocks_read("1000,50,20"); fails += !(ala_blocks_min == 1000 && ala_blocks_size == 50) || ala_blocks_use(999) || ala_blocks_free_use(19) || !ala_blocks_free_use(20); ala_blocks_read("1000,50,0"); fails += ala_blocks_use(1000) || ala_blocks_free_use(1000);
    ala_blocks_read("2e6"); fails += !(ala_blocks_min == 2e6 && ala_blocks_size == ASM_LAYER_BLOCKS_SIZE); ala_blocks_read("1000,x"); fails += !(ala_blocks_min == 1000);
    ala_blocks_read("1000,-4"); fails += ala_blocks_min > 0; ala_blocks_read("0"); fails += ala_blocks_use(1u<<30); ala_blocks_read(NULL); fails += ala_blocks_use(1u<<30) || ala_blocks_free_use(1u<<30);
    ala_blocks_min = m; ala_blocks_size = size; if (fails) fprintf(stderr, "  layer assembly neighbourhoods (BLOCKS): the switch is misread: FAIL\n");
    char dir[1024], path[1100]; int bad = 0;   /* FINISH: the file's being there is the question, nothing else */
    if (getenv("VESUVIUS_LAYER_FINISH") || ves_selftest_dir(dir, sizeof dir, "a0_layer_finish")) fprintf(stderr, "  layer assembly (FINISH): not tested (the switch is set, or no scratch folder)\n");
    else {
        snprintf(path, sizeof path, "%s/finish", dir); bad += ala_finish_asked("-") != 0; ala_blocks_test_setenv("VESUVIUS_LAYER_FINISH", path); bad += ala_finish_asked("-") != 0;
        FILE *fp = fopen(path, "wb"); bad += !fp || fclose(fp) || !ala_finish_asked("(the unit test of the switch)"); remove(path); bad += ala_finish_asked("-") != 0;
        ala_blocks_test_setenv("VESUVIUS_LAYER_FINISH", ""); bad += ala_finish_asked("-") != 0; if (!bad) ves_selftest_clean(dir);
        fails += bad; fprintf(stderr, "  layer assembly (FINISH): asked only while the file is there: %s\n", bad ? "FAIL" : "ok");
    }
    return (fails != 0)+ala_blocks_test_divide()+ala_blocks_test_solve()+ala_blocks_test_free();
}
#undef ALA_BT
