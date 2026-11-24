#ifndef LABEL_SNAP_CLOSEUP_INCLUDED
#define LABEL_SNAP_CLOSEUP_INCLUDED

#include <stdint.h>
#include <stdio.h>

#include "label_snap_seg.h"

/* ============================================================================
 * label_snap_closeup.h -- a close-up's one-voxel tifxyz through the C
 * snapper, as scripts/ink/label_snap_closeups.py's prep + snap + native stages
 * ran it on the PHerc1203 close-ups (output/label_snap_pherc1203_20261104):
 *   prep    every LSNAP_STRIDE-th node of the grid (the snapper's 3-voxel
 *           sample spacing, so its samples ARE our surface), VC3D validity and
 *           mask; the recto side from OUR scroll axis: papyrus -> gap points at
 *           the axis at each vertex's own z (strongly radial normals vote);
 *   snap    LabelSnapSeg_run (label_snap_seg.h);
 *   native  every native node moved by the snapper's 3-D displacement (the
 *           snapped dense sample minus the input sample), bilinear between the
 *           samples; samples the snapper left without a value take the nearest
 *           valid sample's (scipy's Euclidean feature transform, its order);
 *           the native validity and mask kept.
 * The output is a new tifxyz folder (written as <out>.partial, then renamed);
 * an existing one is refused: a snapped surface is a separate draft, never a
 * replacement of the close-up it came from.
 * ==========================================================================*/

/* Run the three stages. work_dir receives <name>_snapped_dense.tifxyz (the samples' snapped surface), label_snap.json
 * (the snap's summary), native.json and label_snap.log; out_dir the snapped one-voxel tifxyz (x/y/z, mask, bridge when
 * the close-up has one, meta.json with the provenance). 0, or -1 with a message on stderr. */
int LabelSnapCloseup_run(const char *mesh_dir, const char *volume, const char *axis_csv, const char *out_dir,
                         const char *work_dir, int threads);

/* The recto side of a sample grid from an axis CSV (rows z, y, x; '#' comments and a header skipped): +1 when
 * papyrus -> gap is the grid normal, -1 the flipped one; *agree = the share of strongly radial normals (|n . r| > 0.5)
 * voting for it, *radial = that share of all normals. 0, or -1. */
int LabelSnapCloseup_recto_sign(Arena_T arena, const float *P, const uint8_t *valid, int H, int W, const char *axis_csv,
                                int *sign, double *agree, double *radial);

/* scipy.ndimage.distance_transform_edt(~have, return_indices=True)'s indices for an h x w mask: (fi, fj) of the nearest
 * pixel with have != 0, every pixel (NI_EuclideanFeatureTransform: Maurer, Qi and Raghavan's lower envelope, axis 0
 * then axis 1, ties to the lower index). fi = fj = -1 everywhere when nothing has. Scratch from the arena. */
void LabelSnapCloseup_feature_transform(Arena_T arena, const uint8_t *have, int h, int w, int32_t *fi, int32_t *fj);

/* Unit tests: the feature transform against brute force, the recto vote on a synthetic cylinder, the bilinear
 * transfer and a close-up end to end on an in-memory scan (scratch under selftest/). Returns 0 if all pass. */
int LabelSnapCloseup_selftest(void);

#endif
