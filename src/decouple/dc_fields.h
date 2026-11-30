#ifndef DC_FIELDS_INCLUDED
#define DC_FIELDS_INCLUDED

/* ============================================================================
 * dc_fields.h -- the per-window fields of sheet_decouple: foreground, squared
 * EDT, medial voxels, and at every foreground voxel a unit normal and the band
 * thickness (fitted at the medial voxels by local PCA, propagated to the rest of
 * the band by a breadth-first walk through the foreground).
 *
 * DcFields_run(arena, pred, D, H, W, out): pred != 0 is foreground. Allocates
 * every array of *out in `arena` (fg, d2, nrm, thick, medial). out->t_med is the
 * window's median thickness; a grid run overwrites it with the grid median
 * (DcFields_thickness_hist) before the tangle stage.
 * DcFields_thickness_hist(f, hist[256]): adds the medial thickness x8 counts.
 * DcFields_median_from_hist(hist): the median thickness in voxels.
 * Returns 0 on success; -1 on an empty volume (no foreground).
 * ==========================================================================*/

#include "dc_types.h"
#include "../common/arena.h"

int   DcFields_run(Arena_T arena, const uint8_t *pred, int D, int H, int W, DcFields *out);
void  DcFields_thickness_hist(const DcFields *f, uint64_t hist[256]);
float DcFields_median_from_hist(const uint64_t hist[256]);

int DcFields_selftest(void);

#endif
