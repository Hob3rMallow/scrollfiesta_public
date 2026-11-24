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
 * ==========================================================================*/

#include "dc_types.h"
#include "../common/arena.h"

typedef struct { char id[24]; int64_t oz, oy, ox; } DcCubeId;

/* the cube ids of a grid (present.json first, else the *.tif listing), sorted by id; 0 on success */
int DcWindow_scan_grid(Arena_T arena, const char *grid_dir, DcCubeId **out_ids, size_t *out_n);

/* one window over every cube of the list (cores = all of them, no halo); -1 when the grid exceeds
 * DC_WINDOW_SINGLE_MAX_CUBES per axis (the tiled path is phase 5). */
int DcWindow_single(Arena_T arena, const DcCubeId *ids, size_t n, DcWin *out_win);

/* the window's raw volume [D*H*W] from the grid (values as stored, 0 where a cube is missing), calloc'ed: the CALLER
 * free()s it (after the fields have their copy); sets win->known_cube. 0 on success, -1 on a read failure (*out_vol is
 * still set when the volume was allocated). */
int DcWindow_load(Arena_T arena, const char *grid_dir, const DcCubeId *ids, size_t n, DcWin *win, uint8_t **out_vol);

/* writes <out_dir>/cubes_PRED/<id>.tif for every known cube of the window from vol; 0 on success */
int DcWindow_write(const char *out_dir, const DcCubeId *ids, size_t n, const DcWin *win, const uint8_t *vol);

/* copies <src_dir>/cubes_PRED/present.json and <src_dir>/manifest.json when present (best effort) */
void DcWindow_copy_sidecars(const char *src_dir, const char *out_dir);

/* writes <out_dir>/cubes_PRED/present.json listing exactly ids (a subgrid run writes only its own cubes; the input's
 * present.json would list cubes the output does not hold). 0 on success */
int DcWindow_write_present(const char *out_dir, const DcCubeId *ids, size_t n);

/* keeps (in place, order kept) the ids whose <grid_dir>/cubes_PRED/<id>.tif exists; the new count */
size_t DcWindow_keep_existing(const char *grid_dir, DcCubeId *ids, size_t n);

int DcWindow_selftest(void);

#endif
