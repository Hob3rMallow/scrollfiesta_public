/* Native input extraction only. Geometry remains in the existing C tools.
 * 2026-10-28: also a region job's priors (src/common/region_priors.h): --umbilicus-rows, --pitch. */
#include "../common/zarr_grid.h"
#include "../common/region_priors.h"
#include "../common/pred_extent.h"
#include "../common/pipeline_constants.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    long bbox[6];
    if (argc == 2 && strcmp(argv[1],"--selftest") == 0)
        return (ZarrGrid_selftest() != 0) | (RegionPriors_selftest() != 0) | (PredExtent_selftest() != 0);
    /* 2026-11-06 (f0_boundary): F0's prediction zeroed within F0_EXTENT_BAND_VOX of the scan's extent (pred_extent.h);
     * the extent is the zarr's own shape */
    if (argc == 5 && strcmp(argv[3],"--extent-mask") == 0) {
        long shape[3];
        if (ZarrGrid_shape(argv[1],shape)) return 1;
        return PredExtent_run(argv[2],argv[4],shape,F0_EXTENT_BAND_VOX) != 0;
    }
    if (argc == 4 && strcmp(argv[1],"--umbilicus-rows") == 0) return RegionPriors_umbilicus(argv[2],argv[3]);
    if (argc == 4 && strcmp(argv[1],"--pitch") == 0) return RegionPriors_pitch(argv[2],argv[3]);
    if (argc == 4 && strcmp(argv[1],"--np-trig") == 0) return RegionPriors_trig_file(argv[2],argv[3]);
    /* 2026-11-05 (f0.skip_empty): an explicit cube list instead of the context box (zarr_grid.h, ZarrGrid_export_plan) */
    if ((argc == 5 || argc == 6) && strcmp(argv[3],"--plan") == 0) {
        if (argc == 6 && strcmp(argv[5],"binary") != 0) goto usage;
        return ZarrGrid_export_plan(argv[1],argv[2],argv[4],argc == 6) != 0;
    }
    if (argc != 9 && argc != 10) goto usage;
    if (argc == 10 && strcmp(argv[9],"binary") != 0) goto usage;
    for (int k = 0; k < 6; k++) {
        char *end = NULL;
        errno = 0;
        bbox[k] = strtol(argv[3+k],&end,10);
        if (errno || end == argv[3+k] || *end) goto usage;
    }
    return ZarrGrid_export(argv[1],argv[2],bbox,argc == 10) != 0;
usage:
    fprintf(stderr,"usage: grid_carve <local_zarr_array_dir> <new_cube_dir> "
                   "z0 z1 y0 y1 x0 x1 [binary]\n"
                   "       grid_carve <local_zarr_array_dir> <new_cube_dir> --plan <plan.txt> [binary]\n"
                   "         plan lines \"z#####_y#####_x##### data|zero\": a zero cube is unstored in the source listing\n"
                   "         a first line \"offset dz dy dx\": names = world + offset; partial cubes zero past the\n"
                   "         array's shape, zero cubes may lie outside it (frame mode, f0_boundary)\n"
                   "         \"... fill\": a stored chunk of the reconstruction's fill, zeros (verified: one nonzero value)\n"
                   "       grid_carve <local_zarr_array_dir> <pred_grid> --extent-mask <cubes.txt>\n"
                   "         F0's prediction of the listed cubes zeroed near and past the array's extent (pred_extent.h)\n"
                   "       grid_carve --umbilicus-rows <job.json> <out.json>   (region_priors.h)\n"
                   "       grid_carve --pitch <job.json> <out.json>\n"
                   "       grid_carve --np-trig <in.f32> <out.f32>            (numpy float32 cos, sin pairs)\n"
                   "       grid_carve --selftest\n"
                   "Bounds are 128-aligned, half-open original voxel coordinates.\n"
                   "Every source chunk must exist; every output TIFF is read back.\n");
    return 2;
}
