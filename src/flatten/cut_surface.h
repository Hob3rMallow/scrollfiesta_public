#ifndef CUT_SURFACE_INCLUDED
#define CUT_SURFACE_INCLUDED
/* ============================================================================
 * cut_surface.h -- the surface between the two sides of a sheet cut, as a mesh.
 *
 * sheet_cut (sheet_cut.h) labels every voxel of a box with one of two sides;
 * the layer it found is the surface between them.  That surface is watertight
 * by construction: a set of voxel faces, each between a voxel of side 1 and a
 * voxel of side 0.  Where four of them meet at one voxel edge (two voxels of a
 * side touching diagonally) the faces are paired round the side-1 voxels, so
 * the faces form an oriented 2-manifold with boundary (the boundary lies where
 * the cubes that take part end).
 *
 * This module turns that surface into a coarse triangle mesh WITHOUT losing
 * its connectivity (no stitching of separately meshed pieces, 2026-11-10: the
 * welder of record stopped on the single-layer cube meshes).  The faces are
 * grouped into patches: the faces of one block of `block` voxels a side that
 * hang together inside the block (two limbs of a fold through one block are
 * two patches).  The mesh is the dual of that partition: one vertex per patch
 * (the mean of its face centres), one polygon per voxel corner where three or
 * more patches meet, triangulated.
 *
 * Coordinates are world (z, y, x) with a voxel's centre at its integer
 * position, as the close-up surfaces have them.
 * ==========================================================================*/
#include <stddef.h>
#include <stdint.h>

#define CUT_SURFACE_CUBE 128

typedef struct CutSurfaceFace {
    int16_t z, y, x;      /* the lower voxel, box-relative */
    uint8_t axis;         /* the face lies between that voxel and the next along this axis (0 z, 1 y, 2 x) */
    uint8_t up;           /* 1: the lower voxel is of side 1 (the normal, from side 1 to side 0, points up the axis) */
} CutSurfaceFace;

typedef struct CutSurface {
    long box[6];             /* z0, z1, y0, y1, x0, x1 of the cut's box */
    long n[3];               /* cubes along z, y, x */
    size_t nf;               /* voxel faces of the surface, cube by cube, sorted by voxel and axis inside a cube */
    size_t *cube_first;      /* [cubes + 1] the faces of cube c: cube_first[c] .. cube_first[c + 1] - 1 */
    CutSurfaceFace *face;    /* [nf] */
    int32_t *fpatch;         /* [nf] the face's patch */
    size_t np;               /* patches = the mesh's vertices */
    float *pv;               /* [np*3] a patch's centre (z, y, x) */
    float *pn;               /* [np*3] its mean unit normal, from side 1 to side 0 */
    uint32_t *pfirst;        /* [np + 1] the faces of patch p: pface[pfirst[p]] .. pface[pfirst[p + 1] - 1] */
    uint32_t *pface;         /* [nf] */
    size_t nt;
    int32_t *tri;            /* [nt*3], one orientation throughout */
} CutSurface;

typedef struct CutSurfaceStats {
    size_t cubes;              /* cubes meshed */
    size_t faces, patches, triangles;
    size_t open_edges;         /* face edges where the surface ends (the cubes that take part end there) */
    size_t corners;            /* voxel corners with a closed ring of faces */
    size_t polygons;           /* ... where three or more patches meet */
    size_t polygons_repeat;    /* ... left out: a patch came round twice */
    size_t triangles_twice;    /* triangles met twice (two corners between the same three patches); kept once */
    size_t edges_border;       /* mesh edges with one triangle */
    size_t edges_bad;          /* mesh edges with more than two triangles, or two of one direction */
    size_t patches_bare;       /* patches in no triangle */
    double seconds;
} CutSurfaceStats;

/* The mesh of the surface in the cubes roi marks (roi NULL: every cube that takes part).  mask (cubes, NULL: all) and
 * side (cubes, 128^3 bits each, NULL: a cube without) are the cut's; block is a power of two from 1 to 64.  0 ok, -1 no
 * memory, -2 bad arguments. */
int CutSurface_build(const long box[6], const uint8_t *mask, uint8_t *const *side, const uint8_t *roi, int block,
                     CutSurface *out, CutSurfaceStats *st);
void CutSurface_free(CutSurface *cs);

/* a face's centre, world (z, y, x) */
static inline void CutSurface_centre(const CutSurface *cs, size_t f, double c[3])
{
    const CutSurfaceFace *F = &cs->face[f];
    c[0] = (double)(cs->box[0] + F->z); c[1] = (double)(cs->box[2] + F->y); c[2] = (double)(cs->box[4] + F->x);
    c[F->axis] += 0.5;
}

/* the Euler characteristic of the mesh, the number of its connected pieces (patches in a triangle) and its area */
void CutSurface_measure(const CutSurface *cs, long *euler, size_t *pieces, double *area);

int CutSurface_selftest(void);

#endif
