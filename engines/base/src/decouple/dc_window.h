#ifndef DC_WINDOW_INCLUDED
#define DC_WINDOW_INCLUDED

/* ============================================================================
 * dc_window.h -- the cube grid as windows: which cubes a grid holds, the
 * geometry of a window over them, loading a window's padded volume (missing
 * cubes stay zero and unknown) and writing a window's cubes back.
 *
 * A grid is <dir>/cubes_PRED/z%05d_y%05d_x%05d.tif (128^3 uint8) with an
 * optional present.json (a JSON list of cube ids). Without it the directory
 * is listed.
 *
 * An optional cubes_PRED/empty.json (region_job's F0 with f0.skip_empty;
 * 2026-11-05) lists cubes that have NO file and are KNOWN all-zero predictions
 * (their RAW chunk and every RAW neighbour are unstored in the masked zarr):
 * {"cubes": ["z.._y.._x..", ...], ...}. A listed cube joins the id list with
 * .empty = 1, is known (never "unknown") and reads as zeros, so every window,
 * tile plan and decision equals the run over the same grid with the cube as a
 * zero file. It is never written (the decoupler only erases and recolours),
 * and empty.json travels with the sidecars. A cube in both present.json and
 * empty.json is an error.
 * ==========================================================================*/

#include "dc_types.h"
#include "../common/arena.h"

typedef struct { char id[24]; int64_t oz, oy, ox; uint8_t empty; } DcCubeId;   /* empty: listed in empty.json, no file */

/* the cube ids of a grid (present.json first, else the *.tif listing) plus the cubes listed in cubes_PRED/empty.json
 * (.empty = 1), sorted by id; 0 on success, -1 when there are no cubes, empty.json is unreadable or a cube is in both */
int DcWindow_scan_grid(Arena_T arena, const char *grid_dir, DcCubeId **out_ids, size_t *out_n);

/* one window over every cube of the list (cores = all of them, no halo); -1 when the grid exceeds
 * DC_WINDOW_SINGLE_MAX_CUBES per axis (the tiled path is phase 5). */
int DcWindow_single(Arena_T arena, const DcCubeId *ids, size_t n, DcWin *out_win);

/* the window's raw volume [D*H*W] from the grid (values as stored, 0 where a cube is missing or listed empty), calloc'ed:
 * the CALLER free()s it (after the fields have their copy); sets win->known_cube (a listed-empty cube is known, read as
 * zeros, no file opened). 0 on success, -1 on a read failure (*out_vol is still set when the volume was allocated). */
int DcWindow_load(Arena_T arena, const char *grid_dir, const DcCubeId *ids, size_t n, DcWin *win, uint8_t **out_vol);

/* writes <out_dir>/cubes_PRED/<id>.tif for every known cube of the window from vol, except listed-empty cubes (which must
 * still be all zero in vol: foreground there is an error, -1); 0 on success */
int DcWindow_write(const char *out_dir, const DcCubeId *ids, size_t n, const DcWin *win, const uint8_t *vol);

/* copies <src_dir>/cubes_PRED/present.json, <src_dir>/cubes_PRED/empty.json and <src_dir>/manifest.json when present
 * (best effort) */
void DcWindow_copy_sidecars(const char *src_dir, const char *out_dir);

/* writes <out_dir>/cubes_PRED/present.json listing exactly the ids that have a file (listed-empty ids are left out; a
 * subgrid run writes only its own cubes; the input's present.json would list cubes the output does not hold). 0 on
 * success */
int DcWindow_write_present(const char *out_dir, const DcCubeId *ids, size_t n);

/* keeps (in place, order kept) the ids whose <grid_dir>/cubes_PRED/<id>.tif exists and the listed-empty ids; the new
 * count */
size_t DcWindow_keep_existing(const char *grid_dir, DcCubeId *ids, size_t n);

/* the number of listed-empty ids */
size_t DcWindow_count_empty(const DcCubeId *ids, size_t n);

/* writes <out_dir>/cubes_PRED/empty.json listing exactly the listed-empty ids among ids (a subgrid run: the copied input
 * empty.json would list cubes outside the subgrid). 0 on success */
int DcWindow_write_empty(const char *out_dir, const DcCubeId *ids, size_t n);

int DcWindow_selftest(void);

#endif
