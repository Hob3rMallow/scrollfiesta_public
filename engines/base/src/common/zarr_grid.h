#ifndef ZARR_GRID_INCLUDED
#define ZARR_GRID_INCLUDED

/* Copy an in-bounds, 128-aligned region from a local Zarr v2 array directory
 * to the pipeline's world-indexed 128^3 TIFF cubes. Supports C-order uint8,
 * slash-separated chunks, compressor null or Blosc. Missing/corrupt chunks
 * fail; no absent data is silently replaced by zero. Binary maps nonzero
 * source values to 255. Every TIFF is decoded and compared before commit.
 * Existing output cubes are never overwritten. */
int ZarrGrid_export(const char *array_dir, const char *out_dir,
                    const long bbox[6], int binary);

/* The same copy for an explicit list of 128^3 cubes (region_job's f0.skip_empty carve, 2026-11-05: the RAW cubes F0
 * reads, not the whole context box). plan_path is text, one cube per line: "z#####_y#####_x##### data" or "... zero"
 * ('#' lines are comments). A data cube is copied exactly as ZarrGrid_export does (its chunks must exist). A zero cube
 * is unstored in the source volume's listing: it is written as the fill value 0 without its chunks, and any of its chunks
 * that does exist locally (an older download's zero fill) must hold only zeros, else the plan is refused.
 * Frame mode (region_job's f0_boundary, 2026-11-05): a first non-comment line "offset dz dy dx" (multiples of 128; not a
 * comment, so a carve without frame mode refuses the plan) makes the plan's names OUTPUT names, world = name - offset.
 * A data cube may then be a partial last chunk: the voxels inside the array are copied and the rest is zero (a stored
 * edge chunk's bytes past the array's shape are never read). A zero cube may lie partly or wholly outside the array
 * (out-of-volume context = known zeros); a local chunk its in-array part overlaps must hold only zeros inside the array.
 * A data cube must start inside the array. Without the directive the plan's rules are unchanged.
 * A "fill" cube (f0_skip_empty.fill_known_empty, 2026-11-06): a stored chunk that holds only the reconstruction's fill
 * (one value, or one nonzero value and 0) is a known-empty cube like an unstored one, written as zeros. The carve
 * verifies it: every local chunk under the cube's in-array part must exist and hold at most one nonzero value, else the
 * plan is refused (a wrong line can never erase scan data). */
int ZarrGrid_export_plan(const char *array_dir, const char *out_dir,
                         const char *plan_path, int binary);

/* The array's zyx shape from its .zarray (validated as the exports validate it): 0, or -1 when it cannot be read. */
int ZarrGrid_shape(const char *array_dir, long shape[3]);
int ZarrGrid_selftest(void);

#endif
