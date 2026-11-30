#ifndef PRED_EXTENT_INCLUDED
#define PRED_EXTENT_INCLUDED

#include <stddef.h>

/* f0_boundary's extent mask (2026-11-06, vesuvius-c-42; vesuvius-c-28's decision under the user's rule "We shouldn't
 * hallucinate geometry; we should do zeroes"). With zeros past the scan's extent, the frozen F0 paints a false sheet
 * along the cut (output/f0_boundary_20261105/REPORT.html). For the listed cubes of an F0 prediction grid -- region_job's
 * targets at the volume's edge, at the merge, before the fixer -- the prediction is zeroed at every voxel within `band`
 * voxels of the volume's extent planes and past them: a world coordinate c on an axis of extent s is masked when
 * c < band or c >= s - band (F0_EXTENT_BAND_VOX, pipeline_constants.h).
 *
 * Both of a cube's files are masked: <grid>/cubes_PRED/<id>.tif (uint8) and <grid>/probability/<id>.tif (F0's float16,
 * kept as raw 16-bit words: a masked voxel becomes +0, every other word is unchanged). Either file may be absent. A
 * cube with no voxel in the band, or nothing nonzero there, is not rewritten. A changed file is written beside the
 * original, read back and compared, then renamed over it: a hard link to the original (the F0 band's own output, which
 * region_job's merge links) keeps F0's cube. */
typedef struct PredExtentStats {
    size_t cubes_listed;        /* ids given */
    size_t cubes_in_band;       /* cubes with a voxel in the band (by geometry) */
    size_t files_rewritten;     /* cubes_PRED and probability files replaced */
    size_t files_missing;       /* listed cubes' files that are absent (a listed-empty cube has none) */
    size_t band_voxels;         /* voxels of the listed cubes inside the band */
    size_t pred_voxels_zeroed;  /* binary foreground removed */
    size_t prob_voxels_zeroed;  /* nonzero probability words zeroed */
} PredExtentStats;

/* 0 on success (*st filled); -1 on a malformed id, an unreadable or malformed cube, or a write failure (stderr says
 * which). shape[3] = the volume's zyx extent in voxels; band >= 0. */
int PredExtent_mask(const char *grid, const char *const *ids, size_t n_ids, const long shape[3], int band,
                    PredExtentStats *st);

/* grid_carve --extent-mask: the cube ids of list_path (one per line, '#' comments) masked in grid, and the record
 * <grid>/extent_mask.json (the shape, the band, the stats, the list). 0 on success. */
int PredExtent_run(const char *grid, const char *list_path, const long shape[3], int band);

/* 0 on a pass (scratch under selftest/, removed after a pass). */
int PredExtent_selftest(void);

#endif
