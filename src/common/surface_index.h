#ifndef SURFACE_INDEX_INCLUDED
#define SURFACE_INDEX_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "arena.h"

/*
 * surface_index -- closest points on a triangle mesh (2026-10-21).
 *
 * A k-d tree over the triangles' centroids answers "the closest point of the
 * surface within `reach` of p": every triangle whose centroid lies within
 * reach plus the largest centroid-to-corner distance is tested exactly
 * (ClosestTri_point).  A normal (unit) with min_dot restricts the answer to
 * triangles facing the same way, so the other limb of a fold is never it.
 * Users: Remesh_isotropic's REMESH_REPROJECT_SOURCE and the remesh winding
 * certificate's off-surface test (pipeline_cube.c, CVT_WIND_GEOMETRIC).
 */
typedef struct SurfIndex_T *SurfIndex_T;

/* NULL when nf == 0 or an index is out of range.  The arrays are referenced,
 * not copied: they must outlive the index. */
SurfIndex_T SurfIndex_new(Arena_T arena, const float *verts, size_t nv,
                          const int32_t *faces, size_t nf);

/* Distance from p to the closest surface point within reach (that point in out
 * when out != NULL), or -1 when no triangle within reach qualifies.  At most
 * SURF_INDEX_BALL_MAX candidate triangles are examined per query. */
double SurfIndex_closest(SurfIndex_T s, const double p[3], double reach,
                         const float *normal, double min_dot, double out[3]);

#define SURF_INDEX_BALL_MAX 256

/* Plane and normal-filter controls. 0 = pass. */
int SurfIndex_selftest(void);

#endif
