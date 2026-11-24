#ifndef DC_TILES_INCLUDED
#define DC_TILES_INCLUDED

/* ============================================================================
 * dc_tiles.h -- the decoupler over a grid of any size: one WINDOW at a time.
 *
 * DcTiles_run_window: the whole decouple of one window (load -> fields ->
 * tangle -> stack -> match -> solve -> layers -> paint), writing the cubes of
 * `core_ids` (colours + colour_offset) and the window's ledgers. A single
 * window over a small grid is DcTiles_run_window(ids, ids, offset 0).
 *
 * DcTiles_run: TILES of core_cubes per axis from the grid's lowest cube, each
 * decoupled in its own window (core + halo_cubes, clipped to the grid's cubes)
 * that writes only its core cubes. A tile's colours live in its PARITY CLASS's
 * range (k = 4 (tz & 1) + 2 (ty & 1) + (tx & 1); colours 1 + k * class .. (k+1)
 * * class), so no colour value is shared across a tile face: the mesher's
 * halo never joins two tiles' sheets (they split at the tile face, a cube face
 * the assembler rejoins like any). A decision near a tile face sees only that
 * tile's halo, so a multi-tile run is not the single window; ONE tile over the
 * whole grid is (class 0, offset 0) -- the identity the selftest checks.
 * Tiles with index % parts == part only (two processes share a grid).
 * Ledgers: <out>/tiles/<tile>/ and <out>/tiles/tiles_part<k>of<n>.csv; the
 * mesher's marker once (DcLedger_tile_marker).
 * ==========================================================================*/

#include "dc_window.h"

typedef struct { int t[3]; int64_t lo[3], hi[3]; } DcTile;         /* tile index; core box in grid voxels, half-open */

typedef struct { double seconds; int n_colours, n_sheets; size_t n_erased, n_fg; } DcTileReport;

/* 0 ok, 1 an IO error, 2 the window needs more than colour_budget colours, 3 no foreground (the core cubes are written
 * unchanged, all zero, and no ledger) */
int DcTiles_run_window(const char *in_dir, const char *out_dir, const DcCubeId *win_ids, size_t n_win,
                       const DcCubeId *core_ids, size_t n_core, int colour_offset, int colour_budget,
                       const char *ledger_dir, int write_marker, const char *tag, DcTileReport *rep);

/* The whole grid in ONE window (DcTiles_run_window over every cube, ledgers + marker in out_dir, the sidecars copied).
 * A grid without foreground is not a failure: its cubes are written unchanged with an empty marker. 0 ok, 1 an IO error,
 * 2 too many colours. */
int DcTiles_run_single(const char *in_dir, const char *out_dir, const DcCubeId *ids, size_t n);

/* the tiles over ids (z, y, x order); 0 ok */
int DcTiles_plan(Arena_T arena, const DcCubeId *ids, size_t n, int core_cubes, DcTile **out, size_t *n_out);

/* 0 when every tile of this part succeeded */
int DcTiles_run(const char *in_dir, const char *out_dir, const DcCubeId *ids, size_t n, int core_cubes, int halo_cubes,
                int part, int parts);

int DcTiles_selftest(void);

#endif
