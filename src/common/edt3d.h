#ifndef EDT3D_INCLUDED
#define EDT3D_INCLUDED

/* ============================================================================
 * edt3d.h -- 3-D squared Euclidean distance transform of a binary volume
 * (Felzenszwalb & Huttenlocher, three separable 1-D passes; OpenMP over lines).
 *
 * Edt3D_sq_u16(fg, D, H, W, out): for every voxel, the squared distance to the
 * nearest voxel with fg == 0, in voxel units, capped at 65535. Background voxels
 * read 0. The volume border is NOT background: a foreground voxel reads the
 * distance to the nearest background voxel inside the volume, or the cap when
 * there is none (the caller's halo decides what lies beyond the border).
 * Memory: the output (2 bytes/voxel) plus per-thread line scratch.
 * Returns 0; the only failure is an allocation failure, which the arena raises.
 * ==========================================================================*/

#include <stddef.h>
#include <stdint.h>
#include "arena.h"

int Edt3D_sq_u16(Arena_T scratch, const uint8_t *fg, int D, int H, int W, uint16_t *out_d2);

/* 0 on pass, else the failure count. Scratch: none on disk. */
int Edt3D_selftest(void);

#endif
