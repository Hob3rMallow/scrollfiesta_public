/*
 * sheet_decouple.c -- search-based decoupling of touching wraps in a prediction grid.
 *
 *   sheet_decouple <in_grid> <out_grid> [--threads N]
 *   sheet_decouple --selftest
 *
 * Reads <in_grid>/cubes_PRED/*.tif (128^3 uint8 binary prediction cubes, present.json optional), finds the
 * tangled places (merged bands, junctions), the clean segments between them and the ports where they meet,
 * decides at every tangle which ports continue into which by a search over non-crossing matchings whose
 * consistency is checked against the stacking evidence elsewhere, paints the decision back as SHEET COLOURS
 * (uint8: 0 background, 1..255 a proper colouring of the sheet-contact graph, so every reader still sees a
 * binary prediction) into <out_grid>/cubes_PRED/*.tif, and writes the ledgers (decisions.csv, ports.csv,
 * stacks.csv), sheet_colours.json (the marker the mesher reads) and decouple_summary.json.
 *
 * Policy lives in src/common/pipeline_constants.h (DC_*); no tuning flags. Exit: 0 ok, 1 IO error,
 * 2 usage, 3 selftest failure.
 */
#include "../common/ves_platform.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/arena.h"
#include "../common/edt3d.h"
#include "../common/pipeline_constants.h"
#include "../common/tiff_io.h"
#include "../decouple/dc_fields.h"
#include "../decouple/dc_tangle.h"
#include "../decouple/dc_window.h"
#include "../decouple/dc_stack.h"
#include "../decouple/dc_match.h"
#include "../decouple/dc_solve.h"
#include "../decouple/dc_layers.h"
#include "../decouple/dc_paint.h"
#include "../decouple/dc_ledger.h"
#include "../decouple/dc_tiles.h"
#include "../decouple/dc_stitch.h"

static int selftest(void)
{
    int fails = 0;
    fails += Edt3D_selftest();
    fails += DcFields_selftest();
    fails += DcTangle_selftest();
    fails += DcWindow_selftest();
    fails += DcStack_selftest();
    fails += DcMatch_selftest();
    fails += DcSolve_selftest();
    fails += DcLayers_selftest();
    fails += DcPaint_selftest();
    fails += DcTiles_selftest();
    fails += DcStitch_selftest();
    {   /* the cube IO (2026-11-04: loads and saves through memory outside the libtiff lock == direct) */
        char tiff_dir[256];
        int t = ves_selftest_dir(tiff_dir, sizeof tiff_dir, "sheet_decouple_tiff") == 0 ? TiffIO_selftest(tiff_dir) : 1;
        fprintf(stderr, "[selftest] tiff_io (memory == direct saves and loads, strips, BigTIFF, deflate, pages) -> %s\n", t ? "FAIL" : "ok");
        if (t == 0) ves_selftest_clean(tiff_dir);
        fails += t;
    }
    fprintf(stderr, "=== sheet_decouple selftest %s (%d failure%s) ===\n", fails ? "FAILED" : "PASSED", fails, fails == 1 ? "" : "s");
    return fails ? 3 : 0;
}

static void usage(void)
{
    fprintf(stderr, "usage: sheet_decouple <in_grid> <out_grid> [--threads N] [--subgrid z0 z1 y0 y1 x0 x1] [--tiled] [--tile-part K N]\n"
                    "       sheet_decouple --stitch <tiled_grid> <out_grid> [--threads N]\n"
                    "       sheet_decouple --selftest\n"
                    "  --subgrid: only the cubes whose origins lie in the half-open box (grid voxels), as grid_pipeline\n"
                    "  --tiled: tiles of DC_WINDOW_CORE_CUBES (+ DC_WINDOW_HALO_CUBES) even when one window would do; a grid wider\n"
                    "           than DC_WINDOW_SINGLE_MAX_CUBES on an axis is always tiled\n"
                    "  --tile-part K N: only the tiles whose index %% N == K (N processes share one output grid)\n");
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "--selftest") == 0) return selftest();
    if (argc >= 4 && strcmp(argv[1], "--stitch") == 0) {      /* colours continued across the tile faces of a tiled grid */
        if (argc == 6 && strcmp(argv[4], "--threads") == 0) {
#ifdef _OPENMP
            omp_set_num_threads(atoi(argv[5]));
#endif
        } else if (argc != 4) { usage(); return 2; }
        DcStitchReport rep;
        return DcStitch_run(argv[2], argv[3], &rep) ? 1 : 0;
    }
    if (argc < 3) { usage(); return 2; }
    const char *in_dir = argv[1], *out_dir = argv[2];
    int threads = 0, tiled = 0, part = 0, parts = 1;
    long long box[6] = {0, 0, 0, 0, 0, 0}; int have_box = 0;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--subgrid") == 0 && i + 6 < argc) { for (int a = 0; a < 6; a++) box[a] = atoll(argv[++i]); have_box = 1; }
        else if (strcmp(argv[i], "--tiled") == 0) tiled = 1;
        else if (strcmp(argv[i], "--tile-part") == 0 && i + 2 < argc) { part = atoi(argv[++i]); parts = atoi(argv[++i]); tiled = 1; }
        else { usage(); return 2; }
    }
    if (parts < 1 || part < 0 || part >= parts) { usage(); return 2; }
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif
    double t0 = ves_clock_sec();
    Arena_T arena = Arena_new();
    DcCubeId *ids = NULL; size_t n_ids = 0;
    if (DcWindow_scan_grid(arena, in_dir, &ids, &n_ids)) { fprintf(stderr, "sheet_decouple: no cubes under %s/cubes_PRED\n", in_dir); return 1; }
    const size_t n_empty_in = DcWindow_count_empty(ids, n_ids);
    if (n_empty_in)
        fprintf(stderr, "[decouple] %zu cubes, %zu of them listed empty in cubes_PRED/empty.json (known zeros, no file, never written)\n",
                n_ids, n_empty_in);
    if (have_box) {
        size_t kept = 0;
        for (size_t k = 0; k < n_ids; k++)
            if (ids[k].oz >= box[0] && ids[k].oz < box[1] && ids[k].oy >= box[2] && ids[k].oy < box[3] && ids[k].ox >= box[4] && ids[k].ox < box[5]) ids[kept++] = ids[k];
        fprintf(stderr, "[decouple] subgrid: %zu of %zu cubes\n", kept, n_ids);
        n_ids = kept;
        if (!n_ids) { fprintf(stderr, "sheet_decouple: no cubes in the subgrid\n"); return 1; }
    }
    int rc = 0;
    DcWin probe;
    if (!tiled && DcWindow_single(arena, ids, n_ids, &probe) == 0) {
        rc = DcTiles_run_single(in_dir, out_dir, ids, n_ids);    /* no foreground: the cubes unchanged + an empty marker, 0 */
    } else {
        fprintf(stderr, "[decouple] tiled: %zu cubes in tiles of %d cubes + a %d-cube halo, part %d of %d\n", n_ids, DC_WINDOW_CORE_CUBES, DC_WINDOW_HALO_CUBES, part, parts);
        rc = DcTiles_run(in_dir, out_dir, ids, n_ids, DC_WINDOW_CORE_CUBES, DC_WINDOW_HALO_CUBES, part, parts);
    }
    /* a subgrid run holds only its own cubes: its present.json lists those, not the input grid's; so does its empty.json */
    if (rc == 0 && have_box && DcWindow_write_present(out_dir, ids, n_ids)) rc = 1;
    if (rc == 0 && have_box && n_empty_in && DcWindow_write_empty(out_dir, ids, n_ids)) rc = 1;
    fprintf(stderr, "[decouple] done: %s (%.1f s)\n", out_dir, ves_clock_sec() - t0);
    Arena_dispose(&arena);
    return rc ? 1 : 0;
}
