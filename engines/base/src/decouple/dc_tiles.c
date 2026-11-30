/* dc_tiles.c -- the decoupler over a grid of any size, one window at a time (dc_tiles.h). */
#include "dc_tiles.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "dc_fields.h"
#include "dc_tangle.h"
#include "dc_stack.h"
#include "dc_match.h"
#include "dc_solve.h"
#include "dc_layers.h"
#include "dc_paint.h"
#include "dc_ledger.h"
#include "../common/pipeline_constants.h"
#include "../common/tiff_io.h"
#include "../common/ves_platform.h"

/* one stage's wall and CPU seconds since the last lap */
static void lap(double *wall, double *cpu, double *t, double *c)
{
    double tn = ves_clock_sec(), cn = ves_process_cpu_sec();
    *wall = tn - *t; *cpu = cn - *c; *t = tn; *c = cn;
}

static double cores(double cpu, double wall) { return wall > 1e-6 ? cpu / wall : 0.0; }

int DcTiles_run_window(const char *in_dir, const char *out_dir, const DcCubeId *win_ids, size_t n_win,
                       const DcCubeId *core_ids, size_t n_core, int colour_offset, int colour_budget,
                       const char *ledger_dir, int write_marker, const char *tag, DcTileReport *rep)
{
    assert(in_dir && out_dir && win_ids && core_ids && ledger_dir && tag && rep);
    memset(rep, 0, sizeof *rep);
    double t0 = ves_clock_sec(), t = t0, c0 = ves_process_cpu_sec(), c = c0;
    DcLedgerTimes tm, cp; memset(&tm, 0, sizeof tm); memset(&cp, 0, sizeof cp);     /* wall and CPU seconds per stage */
    Arena_T arena = Arena_new();
    int rc = 0;
    DcWin win;
    if (DcWindow_single(arena, win_ids, n_win, &win)) {
        fprintf(stderr, "sheet_decouple %s: the window spans more than %d cubes on an axis\n", tag, DC_WINDOW_SINGLE_MAX_CUBES);
        Arena_dispose(&arena); return 1;
    }
    fprintf(stderr, "[decouple]%s %zu cubes (%zu written), window %dx%dx%d voxels (%d x %d x %d cubes)\n", tag, n_win, n_core,
            win.D, win.H, win.W, win.ncube[0], win.ncube[1], win.ncube[2]);
    uint8_t *raw = NULL;
    if (DcWindow_load(arena, in_dir, win_ids, n_win, &win, &raw)) { fprintf(stderr, "sheet_decouple%s: load failed\n", tag); free(raw); Arena_dispose(&arena); return 1; }
    lap(&tm.load, &cp.load, &t, &c);
    fprintf(stderr, "[decouple]%s load %.1f s\n", tag, tm.load);

    DcFields f;
    int fields_rc = DcFields_run(arena, raw, win.D, win.H, win.W, &f);
    if (fields_rc != 0) {                       /* no foreground: the (empty) cubes go through unchanged -- every listed cube is written */
        int wrc = DcWindow_write(out_dir, core_ids, n_core, &win, raw);
        free(raw);
        fprintf(stderr, "[decouple]%s no foreground: %zu empty cubes written unchanged\n", tag, n_core);
        Arena_dispose(&arena);
        return wrc ? 1 : 3;
    }
    free(raw);                                  /* the fields hold their own copy; the raw volume's N bytes go */
    raw = NULL;
    lap(&tm.fields, &cp.fields, &t, &c);
    fprintf(stderr, "[decouple]%s fields: medial %zu, t_med %.2f vox (%.1f s)\n", tag, f.n_medial, f.t_med, tm.fields);

    DcTangle tg;
    if (DcTangle_run(arena, &win, &f, &tg)) { Arena_dispose(&arena); return 1; }
    lap(&tm.tangle, &cp.tangle, &t, &c);
    fprintf(stderr, "[decouple]%s tangle: fg %zu, merged %zu, junction seeds %zu + bridges %zu (%zu path vox) -> %zu vox, collar %zu, tiny returned %zu, skins %zu; segments %d, regions %d, ports %d (%.1f s)\n",
            tag, tg.n_fg, tg.n_merged, tg.n_junction_seeds, tg.n_bridges, tg.n_bridge_vox, tg.n_junction_vox, tg.n_collar, tg.n_tiny_returned, tg.n_skins, tg.n_segs, tg.n_regions, tg.n_ports, tm.tangle);

    DcStack st;
    if (DcStack_run(arena, &win, &f, &tg, &st)) { fprintf(stderr, "sheet_decouple%s: the stack stage failed (out of memory)\n", tag); Arena_dispose(&arena); return 1; }
    lap(&tm.stack, &cp.stack, &t, &c);
    fprintf(stderr, "[decouple]%s stack: pitch %.1f vox, patches %d (intra edges %d), probes %zu, pairs %d (hard %d) (%.1f s)\n", tag, st.pitch, st.n_patches, st.n_intra, st.n_probes, st.n_pairs, st.n_hard, tm.stack);

    DcMatch mt;
    DcMatch_run(arena, &tg, &mt);
    lap(&tm.match, &cp.match, &t, &c);
    fprintf(stderr, "[decouple]%s match: %d candidate matchings over %d decidable regions, %d too complex (%.1f s)\n", tag, mt.n_cand, mt.n_decidable, mt.n_too_complex, tm.match);

    DcSolve sv;
    DcSolve_run(arena, &tg, &st, &mt, &sv);
    lap(&tm.solve, &cp.solve, &t, &c);
    fprintf(stderr, "[decouple]%s solve: violations greedy %d -> final %d; decided by evidence %d; exact clusters %d, annealed regions %d (%.1f s)\n",
            tag, sv.v_greedy_total, sv.v_final_total, sv.n_decided_by_evidence, sv.n_exact_clusters, sv.n_annealed, tm.solve);

    DcLayers ly;
    memset(&ly, 0, sizeof ly);
    if (DC_LAYERS_ENABLE) {
        if (DcLayers_run(arena, &st, &ly)) { fprintf(stderr, "sheet_decouple%s: out of memory in the layers\n", tag); Arena_dispose(&arena); return 1; }
        lap(&tm.layers, &cp.layers, &t, &c);
        fprintf(stderr, "[decouple]%s layers: %d clusters over %d patches (%d merges); intra edges cut %d of %d; hard stacks inside one cluster %d (inside one segment %d) (%.1f s)\n",
                tag, ly.n_clusters, st.n_patches, ly.n_merges, ly.n_intra_cut, st.n_intra, ly.n_stack_inside, ly.n_stack_inside_seg, tm.layers);
    }

    DcPaint pt;
    uint8_t *colours = NULL;
    if (DcPaint_run(arena, &win, &f, &tg, &st, &mt, &sv, DC_LAYERS_ENABLE ? &ly : NULL, &pt, &colours)) {
        fprintf(stderr, "sheet_decouple%s: painting failed (%d sheets, %d colours needed)\n", tag, pt.n_sheets, pt.n_colours);
        Arena_dispose(&arena); return 2;
    }
    lap(&tm.paint, &cp.paint, &t, &c);
    fprintf(stderr, "[decouple]%s paint: %d sheets, %d colours, ended ports %d, port-lane regions %d, gap regions %d, erased %zu vox (%.1f s)\n",
            tag, pt.n_sheets, pt.n_colours, pt.n_ended_ports, pt.n_port_lane_regions, pt.n_gap_regions, pt.n_erased, tm.paint);
    if (pt.n_colours > colour_budget) {
        fprintf(stderr, "sheet_decouple%s: %d colours exceed this window's budget of %d\n", tag, pt.n_colours, colour_budget);
        Arena_dispose(&arena); return 2;
    }
    if (colour_offset) {
        size_t N = (size_t)win.D * (size_t)win.H * (size_t)win.W;
        for (size_t i = 0; i < N; i++) if (colours[i]) colours[i] = (uint8_t)(colours[i] + colour_offset);
    }

    if (DcWindow_write(out_dir, core_ids, n_core, &win, colours)) { fprintf(stderr, "sheet_decouple%s: write failed\n", tag); rc = 1; }
    lap(&tm.write, &cp.write, &t, &c);
    tm.total = ves_clock_sec() - t0; cp.total = ves_process_cpu_sec() - c0;
    (void)ves_mkdir(ledger_dir);
    if (!rc && DcLedger_write(ledger_dir, in_dir, &win, &f, &tg, &st, &mt, &sv, DC_LAYERS_ENABLE ? &ly : NULL, &pt, &tm, write_marker)) {
        fprintf(stderr, "sheet_decouple%s: ledger write failed\n", tag); rc = 1;
    }
    fprintf(stderr, "[decouple]%s done (%.1f s total: load %.1f fields %.1f tangle %.1f stack %.1f match %.1f solve %.1f layers %.1f paint %.1f write %.1f)\n",
            tag, tm.total, tm.load, tm.fields, tm.tangle, tm.stack, tm.match, tm.solve, tm.layers, tm.paint, tm.write);
    fprintf(stderr, "[decouple]%s cores busy (CPU s / wall s): %.1f overall; load %.1f fields %.1f tangle %.1f stack %.1f solve %.1f paint %.1f write %.1f\n",
            tag, cores(cp.total, tm.total), cores(cp.load, tm.load), cores(cp.fields, tm.fields), cores(cp.tangle, tm.tangle),
            cores(cp.stack, tm.stack), cores(cp.solve, tm.solve), cores(cp.paint, tm.paint), cores(cp.write, tm.write));
    rep->seconds = tm.total; rep->n_colours = pt.n_colours; rep->n_sheets = pt.n_sheets; rep->n_erased = pt.n_erased; rep->n_fg = tg.n_fg;
    Arena_dispose(&arena);
    return rc;
}

int DcTiles_plan(Arena_T arena, const DcCubeId *ids, size_t n, int core_cubes, DcTile **out, size_t *n_out)
{
    assert(arena && out && n_out && core_cubes > 0);
    *out = NULL; *n_out = 0;
    if (n == 0) return 0;
    int64_t lo[3] = { ids[0].oz, ids[0].oy, ids[0].ox }, hi[3] = { ids[0].oz, ids[0].oy, ids[0].ox };
    for (size_t k = 1; k < n; k++) {
        int64_t o[3] = { ids[k].oz, ids[k].oy, ids[k].ox };
        for (int a = 0; a < 3; a++) { if (o[a] < lo[a]) lo[a] = o[a]; if (o[a] > hi[a]) hi[a] = o[a]; }
    }
    int nt[3];
    const int64_t span = (int64_t)core_cubes * DC_CUBE;
    for (int a = 0; a < 3; a++) nt[a] = (int)((hi[a] - lo[a]) / span) + 1;
    size_t total = (size_t)nt[0] * (size_t)nt[1] * (size_t)nt[2];
    DcTile *t = (DcTile *)ARENA_CALLOC(arena, total, sizeof *t);
    size_t m = 0;
    for (int tz = 0; tz < nt[0]; tz++) for (int ty = 0; ty < nt[1]; ty++) for (int tx = 0; tx < nt[2]; tx++) {
        int ti[3] = { tz, ty, tx };
        for (int a = 0; a < 3; a++) { t[m].t[a] = ti[a]; t[m].lo[a] = lo[a] + ti[a] * span; t[m].hi[a] = t[m].lo[a] + span; }
        m++;
    }
    *out = t; *n_out = m;
    return 0;
}

static int in_box(const DcCubeId *c, const int64_t lo[3], const int64_t hi[3])
{
    return c->oz >= lo[0] && c->oz < hi[0] && c->oy >= lo[1] && c->oy < hi[1] && c->ox >= lo[2] && c->ox < hi[2];
}

int DcTiles_run_single(const char *in_dir, const char *out_dir, const DcCubeId *ids, size_t n)
{
    assert(in_dir && out_dir && ids);
    DcTileReport rep;
    int rc = DcTiles_run_window(in_dir, out_dir, ids, n, ids, n, 0, DC_MAX_COLOURS, out_dir, 1, "", &rep);
    if (rc == 3) {                              /* no foreground: the cubes are written unchanged; an empty marker */
        rc = DcLedger_empty_marker(out_dir, in_dir) ? 1 : 0;
        fprintf(stderr, "[decouple] no foreground: %zu cubes written unchanged, an empty marker%s\n", n, rc ? " FAILED" : "");
    }
    if (rc == 0) DcWindow_copy_sidecars(in_dir, out_dir);
    return rc;
}

int DcTiles_run(const char *in_dir, const char *out_dir, const DcCubeId *ids, size_t n, int core_cubes, int halo_cubes,
                int part, int parts)
{
    assert(in_dir && out_dir && ids && core_cubes > 0 && halo_cubes >= 0 && parts > 0 && part >= 0 && part < parts);
    Arena_T arena = Arena_new();
    DcTile *tiles = NULL; size_t nt = 0;
    DcTiles_plan(arena, ids, n, core_cubes, &tiles, &nt);
    char dir[2048], path[2200];
    snprintf(dir, sizeof dir, "%s/tiles", out_dir);
    (void)ves_mkdir(out_dir); (void)ves_mkdir(dir);
    snprintf(path, sizeof path, "%s/tiles_part%dof%d.csv", dir, part, parts);
    FILE *csv = fopen(path, "wb");
    if (csv) fputs("tile,tz,ty,tx,core_cubes,window_cubes,class,colour_offset,colours,sheets,erased_vox,fg_vox,seconds,status\n", csv);
    DcCubeId *win_ids = (DcCubeId *)ARENA_ALLOC(arena, (n ? n : 1) * sizeof *win_ids);
    DcCubeId *core_ids = (DcCubeId *)ARENA_ALLOC(arena, (n ? n : 1) * sizeof *core_ids);
    int failed = 0, done = 0;
    const int64_t halo = (int64_t)halo_cubes * DC_CUBE;
    for (size_t k = 0; k < nt; k++) {
        if ((int)(k % (size_t)parts) != part) continue;
        const DcTile *T = &tiles[k];
        int64_t wlo[3], whi[3];
        for (int a = 0; a < 3; a++) { wlo[a] = T->lo[a] - halo; whi[a] = T->hi[a] + halo; }
        size_t nc = 0, nw = 0;
        for (size_t i = 0; i < n; i++) {
            if (in_box(&ids[i], T->lo, T->hi)) core_ids[nc++] = ids[i];
            if (in_box(&ids[i], wlo, whi)) win_ids[nw++] = ids[i];
        }
        if (nc == 0) continue;
        int cls = 4 * (T->t[0] & 1) + 2 * (T->t[1] & 1) + (T->t[2] & 1);
        char name[64], tag[96], ldir[2200];
        snprintf(name, sizeof name, "t%02d_%02d_%02d", T->t[0], T->t[1], T->t[2]);
        snprintf(tag, sizeof tag, " tile %s (%zu of %zu)", name, k + 1, nt);
        snprintf(ldir, sizeof ldir, "%s/%s", dir, name);
        DcTileReport rep;
        int rc = DcTiles_run_window(in_dir, out_dir, win_ids, nw, core_ids, nc, cls * DC_TILE_CLASS_COLOURS, DC_TILE_CLASS_COLOURS,
                                    ldir, 0, tag, &rep);
        if (rc == 3) rc = 0;                    /* an empty tile writes its (zero) cubes unchanged: not a failure */
        if (rc) failed++;
        done++;
        if (csv) {
            fprintf(csv, "%s,%d,%d,%d,%zu,%zu,%d,%d,%d,%d,%zu,%zu,%.1f,%s\n", name, T->t[0], T->t[1], T->t[2], nc, nw, cls,
                    cls * DC_TILE_CLASS_COLOURS, rep.n_colours, rep.n_sheets, rep.n_erased, rep.n_fg, rep.seconds, rc ? "failed" : "ok");
            fflush(csv);
        }
    }
    if (csv) fclose(csv);
    DcWindow_copy_sidecars(in_dir, out_dir);
    if (!failed && DcLedger_tile_marker(out_dir, in_dir, (int)nt, core_cubes, halo_cubes, DC_TILE_CLASS_COLOURS)) failed++;
    fprintf(stderr, "[decouple] tiles: %d of %zu tiles run in part %d of %d, %d failed\n", done, nt, part, parts, failed);
    Arena_dispose(&arena);
    return failed ? 1 : 0;
}

/* ---------------------------------------------------------------- selftest */

static void fix_box(uint8_t *v, int z0, int z1, int y0, int y1, int x0, int x1, int H, int W)
{
    for (int z = z0; z <= z1; z++) for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) v[((size_t)z * H + y) * W + x] = 255;
}

/* a 1 x 1 x 3 cube grid: two slabs across all three cubes (z 40-44, z 60-64), joined by a wall at x 180-188 (the middle
 * cube): sheets cross both cube faces */
static int write_fixture(const char *dir, DcCubeId *ids)
{
    const int C = DC_CUBE, W3 = 3 * C;
    uint8_t *v = (uint8_t *)calloc((size_t)C * C * W3, 1), *cube = (uint8_t *)malloc((size_t)C * C * C);
    if (!v || !cube) { free(v); free(cube); return -1; }
    fix_box(v, 40, 44, 8, C - 9, 4, W3 - 5, C, W3); fix_box(v, 60, 64, 8, C - 9, 4, W3 - 5, C, W3);
    fix_box(v, 45, 59, 8, C - 9, 180, 188, C, W3);
    char pred[1200]; snprintf(pred, sizeof pred, "%s/cubes_PRED", dir); (void)ves_mkdir(pred);
    int rc = 0;
    for (int c = 0; c < 3; c++) {
        for (int z = 0; z < C; z++) for (int y = 0; y < C; y++) memcpy(cube + ((size_t)z * C + y) * C, v + ((size_t)z * C + y) * W3 + (size_t)c * C, (size_t)C);
        memset(&ids[c], 0, sizeof ids[c]);
        snprintf(ids[c].id, sizeof ids[c].id, "z00000_y00000_x%05d", c * C);
        ids[c].oz = 0; ids[c].oy = 0; ids[c].ox = (int64_t)c * C;
        char path[1400]; snprintf(path, sizeof path, "%s/%s.tif", pred, ids[c].id);
        if (TiffIO_save(path, cube, C, C, C)) rc = -1;
    }
    free(v); free(cube);
    return rc;
}

static int load_cube(Arena_T arena, const char *grid, const char *id, uint8_t **out)
{
    char path[1400]; snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", grid, id);
    int D = 0, H = 0, W = 0;
    return TiffIO_load(arena, path, out, &D, &H, &W) || D != DC_CUBE || H != DC_CUBE || W != DC_CUBE;
}

/* a 1 x 2 x 2 cube grid holding a small scroll: an Archimedean spiral of 5-voxel bands, pitch 13, about the z axis, with
 * radial struts joining neighbouring wraps and a stretch where the band thickens to 11 (two wraps nearly touch): every
 * stage has work -- merged and junction regions, bridges, ports, stacked pairs, the solve, lanes */
static int write_spiral(const char *dir, DcCubeId *ids)
{
    const int C = DC_CUBE, H2 = 2 * C, W2 = 2 * C;
    uint8_t *v = (uint8_t *)calloc((size_t)C * H2 * W2, 1), *cube = (uint8_t *)malloc((size_t)C * C * C);
    if (!v || !cube) { free(v); free(cube); return -1; }
    const double TWO_PI = 6.283185307179586;
    for (int z = 4; z < 44; z++) for (int y = 0; y < H2; y++) for (int x = 0; x < W2; x++) {
        double dy = y - C + 0.5, dx = x - C + 0.5, r = sqrt(dy * dy + dx * dx), th = atan2(dy, dx) + 3.14159265358979;
        if (r < 18.0 || r > 72.0) continue;
        double t = (r - 18.0) / 13.0 - th / TWO_PI, fr = (t - floor(t)) * 13.0;
        double band = (th > 3.0 && th < 3.4 && z > 12 && z < 36) ? 11.0 : 5.0;
        int in = fr < band;
        for (int s = 0; s < 3 && !in; s++) {             /* struts: radial walls 3 voxels wide at three angles over z 30..70 */
            double a = 0.6 + 2.1 * s, d = fabs(th - a) * r;
            if (d < 1.5 && z > 10 && z < 30) in = 1;
        }
        if (in) v[((size_t)z * H2 + y) * W2 + x] = 255;
    }
    char pred[1200]; snprintf(pred, sizeof pred, "%s/cubes_PRED", dir); (void)ves_mkdir(dir); (void)ves_mkdir(pred);
    int rc = 0;
    for (int c = 0; c < 4; c++) {
        int cy = c / 2, cx = c % 2;
        for (int z = 0; z < C; z++) for (int y = 0; y < C; y++)
            memcpy(cube + ((size_t)z * C + y) * C, v + ((size_t)z * H2 + (size_t)(cy * C + y)) * W2 + (size_t)cx * C, (size_t)C);
        memset(&ids[c], 0, sizeof ids[c]);
        snprintf(ids[c].id, sizeof ids[c].id, "z00000_y%05d_x%05d", cy * C, cx * C);
        ids[c].oz = 0; ids[c].oy = (int64_t)cy * C; ids[c].ox = (int64_t)cx * C;
        char path[1400]; snprintf(path, sizeof path, "%s/%s.tif", pred, ids[c].id);
        if (TiffIO_save(path, cube, C, C, C)) rc = -1;
    }
    free(v); free(cube);
    return rc;
}

/* 0 when the two files hold the same bytes */
static int same_file(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int same = fa && fb;
    while (same) {
        int ca = fgetc(fa), cb = fgetc(fb);
        if (ca != cb) same = 0;
        if (ca == EOF || cb == EOF) break;
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same ? 0 : 1;
}

/* the whole decoupler on one thread and on four: the same cubes and the same ledger, byte for byte (every parallel step
 * must give the serial result) */
static int threads_identity(const char *dir)
{
    int fails = 0;
    char in[1100], o1[1100], o4[1100];
    snprintf(in, sizeof in, "%s/spiral", dir); snprintf(o1, sizeof o1, "%s/spiral_t1", dir); snprintf(o4, sizeof o4, "%s/spiral_t4", dir);
    DcCubeId ids[4];
    if (write_spiral(in, ids)) { fprintf(stderr, "[selftest] dc_tiles: cannot write the spiral\n"); return 1; }
    int prev = 1;
#ifdef _OPENMP
    prev = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    int r1 = DcTiles_run_single(in, o1, ids, 4);
#ifdef _OPENMP
    omp_set_num_threads(4);
#endif
    int r4 = DcTiles_run_single(in, o4, ids, 4);
#ifdef _OPENMP
    omp_set_num_threads(prev);
#endif
    (void)prev;
    if (r1 || r4) { fprintf(stderr, "[selftest] dc_tiles: spiral runs returned %d %d\n", r1, r4); return 1; }
    char a[1400], b[1400];
    for (int c = 0; c < 4; c++) {
        snprintf(a, sizeof a, "%s/cubes_PRED/%s.tif", o1, ids[c].id); snprintf(b, sizeof b, "%s/cubes_PRED/%s.tif", o4, ids[c].id);
        if (same_file(a, b)) { fails++; fprintf(stderr, "[selftest] dc_tiles: spiral cube %s differs between 1 and 4 threads\n", ids[c].id); }
    }
    static const char *ledger[] = { "decisions.csv", "ports.csv", "segments.csv", "patches.csv", "intra.csv", "stacks.csv" };
    for (size_t k = 0; k < sizeof ledger / sizeof ledger[0]; k++) {
        snprintf(a, sizeof a, "%s/%s", o1, ledger[k]); snprintf(b, sizeof b, "%s/%s", o4, ledger[k]);
        if (same_file(a, b)) { fails++; fprintf(stderr, "[selftest] dc_tiles: spiral %s differs between 1 and 4 threads\n", ledger[k]); }
    }
    return fails;
}

int DcTiles_selftest(void)
{
    int fails = 0;
    char dir[1024];
    if (ves_selftest_dir(dir, sizeof dir, "dc_tiles")) { fprintf(stderr, "[selftest] dc_tiles: no scratch dir\n"); return 1; }
    char in[1100], single[1100], tiled[1100], one[1100];
    snprintf(in, sizeof in, "%s/in", dir); snprintf(single, sizeof single, "%s/single", dir);
    snprintf(tiled, sizeof tiled, "%s/tiled", dir); snprintf(one, sizeof one, "%s/one", dir);
    (void)ves_mkdir(in);
    DcCubeId ids[3];
    if (write_fixture(in, ids)) { fprintf(stderr, "[selftest] dc_tiles: cannot write the fixture\n"); return 1; }
    Arena_T arena = Arena_new();
    /* the single window, then three tiles of one cube with a one-cube halo, then ONE tile over all */
    int r1 = DcTiles_run_single(in, single, ids, 3);
    int r2 = DcTiles_run(in, tiled, ids, 3, 1, 1, 0, 1);
    int r3 = DcTiles_run(in, one, ids, 3, 4, 1, 0, 1);
    if (r1 || r2 || r3) { fails++; fprintf(stderr, "[selftest] dc_tiles: runs returned %d %d %d\n", r1, r2, r3); }
    else {
        size_t NC = (size_t)DC_CUBE * DC_CUBE * DC_CUBE;
        for (int c = 0; c < 3; c++) {
            uint8_t *a = NULL, *b = NULL, *o = NULL, *src = NULL;
            if (load_cube(arena, single, ids[c].id, &a) || load_cube(arena, tiled, ids[c].id, &b) || load_cube(arena, one, ids[c].id, &o) ||
                load_cube(arena, in, ids[c].id, &src)) { fails++; fprintf(stderr, "[selftest] dc_tiles: cube %d not written\n", c); continue; }
            /* one tile == the single window, byte for byte */
            if (memcmp(a, o, NC)) { fails++; fprintf(stderr, "[selftest] dc_tiles: one tile differs from the single window in cube %d\n", c); }
            /* three tiles: cube c is tile x = c, class c & 1 -> colours in [1 + 31 (c & 1), 31 (c & 1 + 1)]; nothing gained */
            int lo = 1 + DC_TILE_CLASS_COLOURS * (c & 1), hi = DC_TILE_CLASS_COLOURS * ((c & 1) + 1);
            size_t outside = 0, gained = 0, kept = 0;
            for (size_t i = 0; i < NC; i++) {
                if (b[i] && (b[i] < lo || b[i] > hi)) outside++;
                if (b[i] && !src[i]) gained++;
                kept += (size_t)(b[i] != 0);
            }
            if (outside || gained || kept == 0) { fails++; fprintf(stderr, "[selftest] dc_tiles: tile %d: %zu voxels outside colours %d..%d, %zu gained, %zu kept\n", c, outside, lo, hi, gained, kept); }
        }
        char marker[1300]; snprintf(marker, sizeof marker, "%s/cubes_PRED/sheet_colours.json", tiled);
        FILE *fp = fopen(marker, "rb");
        if (!fp) { fails++; fprintf(stderr, "[selftest] dc_tiles: the tiled run wrote no marker\n"); } else fclose(fp);
        char stray[1400]; snprintf(stray, sizeof stray, "%s/tiles/t00_00_00/cubes_PRED/sheet_colours.json", tiled);
        fp = fopen(stray, "rb");
        if (fp) { fclose(fp); fails++; fprintf(stderr, "[selftest] dc_tiles: a tile ledger wrote a marker\n"); }
        /* the same three tiles as two parts into one grid (--tile-part 0 2, 1 2): the cubes and the marker of one process */
        char parts[1100]; snprintf(parts, sizeof parts, "%s/parts", dir);
        int p0 = DcTiles_run(in, parts, ids, 3, 1, 1, 0, 2), p1 = DcTiles_run(in, parts, ids, 3, 1, 1, 1, 2);
        if (p0 || p1) { fails++; fprintf(stderr, "[selftest] dc_tiles: parts returned %d %d\n", p0, p1); }
        else {
            char a[1400], b[1400];
            for (int c = 0; c < 3; c++) {
                snprintf(a, sizeof a, "%s/cubes_PRED/%s.tif", tiled, ids[c].id); snprintf(b, sizeof b, "%s/cubes_PRED/%s.tif", parts, ids[c].id);
                if (same_file(a, b)) { fails++; fprintf(stderr, "[selftest] dc_tiles: two parts differ from one process in cube %d\n", c); }
            }
            snprintf(a, sizeof a, "%s/cubes_PRED/sheet_colours.json", tiled); snprintf(b, sizeof b, "%s/cubes_PRED/sheet_colours.json", parts);
            if (same_file(a, b)) { fails++; fprintf(stderr, "[selftest] dc_tiles: two parts wrote another marker\n"); }
        }
    }
    /* a grid without foreground (rule 18): the single window succeeds, writes its cube unchanged (all zero) and an empty
     * marker; a tiled run over it succeeds too and writes the cube */
    {
        char ein[1100], eout[1100], etiled[1100], epred[1200], path[1400];
        snprintf(ein, sizeof ein, "%s/empty_in", dir); snprintf(eout, sizeof eout, "%s/empty_out", dir);
        snprintf(etiled, sizeof etiled, "%s/empty_tiled", dir); snprintf(epred, sizeof epred, "%s/cubes_PRED", ein);
        (void)ves_mkdir(ein); (void)ves_mkdir(epred);
        DcCubeId e;
        memset(&e, 0, sizeof e);
        snprintf(e.id, sizeof e.id, "z00000_y00000_x00000");
        size_t NC = (size_t)DC_CUBE * DC_CUBE * DC_CUBE;
        uint8_t *zero = (uint8_t *)ARENA_CALLOC(arena, NC, 1);
        snprintf(path, sizeof path, "%s/%s.tif", epred, e.id);
        int wr = TiffIO_save(path, zero, DC_CUBE, DC_CUBE, DC_CUBE);
        int er = wr ? -1 : DcTiles_run_single(ein, eout, &e, 1);
        int et = wr ? -1 : DcTiles_run(ein, etiled, &e, 1, 8, 1, 0, 1);
        uint8_t *got = NULL, *gt = NULL;
        size_t nz = 0;
        int ok = er == 0 && et == 0 && !load_cube(arena, eout, e.id, &got) && !load_cube(arena, etiled, e.id, &gt);
        if (ok) for (size_t i = 0; i < NC; i++) nz += (size_t)((got[i] != 0) + (gt[i] != 0));
        char marker[1300]; snprintf(marker, sizeof marker, "%s/cubes_PRED/sheet_colours.json", eout);
        FILE *fp = ok ? fopen(marker, "rb") : NULL;
        if (fp) fclose(fp);
        if (!ok || nz || !fp) { fails++; fprintf(stderr, "[selftest] dc_tiles: empty grid: single %d, tiled %d, %zu nonzero, marker %s\n", er, et, nz, fp ? "yes" : "no"); }
    }
    /* the plan: 32 cubes per axis in tiles of 8 -> 4 x 4 x 4 */
    {
        DcCubeId *g = (DcCubeId *)ARENA_CALLOC(arena, 2, sizeof *g);
        g[0].oz = g[0].oy = g[0].ox = 0; g[1].oz = g[1].oy = g[1].ox = 31 * DC_CUBE;
        DcTile *t = NULL; size_t m = 0;
        DcTiles_plan(arena, g, 2, 8, &t, &m);
        if (m != 64 || t[63].lo[0] != 24 * DC_CUBE || t[63].hi[2] != 32 * DC_CUBE) { fails++; fprintf(stderr, "[selftest] dc_tiles: plan of a 32^3 grid gave %zu tiles\n", m); }
    }
    Arena_dispose(&arena);
    fails += threads_identity(dir);
    if (!fails) (void)ves_selftest_clean(dir);
    fprintf(stderr, "[selftest] dc_tiles (one tile == the single window, three tiles in their parity classes with nothing gained, one marker, an empty grid, 32^3 plan, a spiral on 1 and 4 threads byte-identical, two parts == one process) -> %s\n", fails ? "FAIL" : "ok");
    return fails;
}
