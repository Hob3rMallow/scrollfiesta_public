#ifndef LABEL_SNAP_INCLUDED
#define LABEL_SNAP_INCLUDED

#include <stdint.h>
#include <stddef.h>

#include "../common/arena.h"

/* ============================================================================
 * label_snap.h -- one tile of scroll-label-snap's mesh snapper, in C (the user,
 * 2026-11-04: "C port first", then a before / after snapped preview for every
 * new close-up; plan output/label_snap_c_port_20261104/PLAN.md).
 *
 * The reference is vendor/scroll-label-snap @ 90de368e, the mesh path only
 * (mesh.prepare_mesh + core.solve_surface as snap_segment.run_tile calls them),
 * every Params value at its default (LSNAP_* in pipeline_constants.h), dense
 * factor 1 (the window's vertices ARE the 3-voxel samples). The arithmetic
 * follows numpy's: float32 where numpy keeps float32 (scipy's gaussian_filter,
 * map_coordinates order 1 'nearest', pairwise sums, comparisons against Python
 * floats), float64 where numpy promotes (edge_strength's interpolation, the
 * cost table); the graph cut is exact (double capacities, the residual sink
 * set -- common/bkflow.h). Not bit-exact: the template scores' 17-term dot
 * products, which numpy hands to OpenBLAS sgemv.
 *
 * A window: H x W vertices, P[(r*W + c)*3 + {0,1,2}] = (z, y, x) in VOLUME
 * voxels, valid[r*W + c] = the vertex exists (tifxyz rule and mask). The crop:
 * the CT box around the window (snap_segment.read_crop). normal_sign: +1 when
 * papyrus -> gap is the grid normal cross(d/dcol, d/drow), -1 for the flipped.
 * ==========================================================================*/

/* Where the raw CT comes from: fill out[a][b][c] (nz x ny x nx, z-major) with the volume voxels at (zs[a], ys[b],
 * xs[c]) -- volume coordinates, always inside the crop box. 0, or -1 on a read failure. The zarr reader is in
 * label_snap_seg.c; tests use an in-memory volume. */
typedef int (*LabelSnapRawBox)(void *ctx, const long *zs, int nz, const long *ys, int ny, const long *xs, int nx,
                               uint8_t *out);

/* The CT around a window (snap_segment.read_crop): the box [lo, lo + dims) of the volume. It is smoothed LAZILY, in
 * LSNAP_SMOOTH_BLOCK^3 blocks where the rays read, each block bit-identical to smoothing the whole box (scipy's
 * gaussian_filter, mode reflect at the box's faces): a window over a stretched bridge spans a box of ~1e9 voxels, of
 * which the rays read a few million. */
typedef struct LabelSnapCrop {
    LabelSnapRawBox raw;
    void           *ctx;
    long            lo[3];       /* z, y, x of the box's first voxel in the volume */
    int             dims[3];     /* its size, voxels */
} LabelSnapCrop;

typedef struct LabelSnapTile {
    /* per window vertex, H * W, row-major; arena-allocated by LabelSnap_tile */
    float   *shift;              /* along the oriented normal, voxels; 0 where !valid */
    float   *conf;               /* the learned profile's match at the chosen shift, 0..1 */
    uint8_t *flag;               /* on a face of the opposite polarity (reversed_faces) */
    uint8_t *limit;              /* the shift reached the +-t_max search limit */
    uint8_t *valid;              /* a dense sample (vertex with a normal, mesh.densify's vd) */
    long     n_dense, n_movable;
    double   own_offset, scale;  /* estimate_convention over the movable samples */
    double   mean_abs_shift, frac_at_limit, frac_reversed;
    int      no_movable;         /* samples but none movable: snap_segment's "no samples inside the scan" tile error */
    long     blocks_smoothed;    /* lazy smoothing: blocks the rays touched (of blocks_total) */
    long     blocks_total;
} LabelSnapTile;

/* Tests and the A/B harness only: the per-sample tables (n dense samples x nt candidates, row-major), arena-allocated
 * by LabelSnap_tile when one is passed. */
typedef struct LabelSnapDebug {
    long     n, nt;
    int32_t *where;              /* window index of each sample */
    float   *E, *S;              /* edge strength / scale; template score */
    uint8_t *inside, *movable, *rev;
    double  *D;                  /* the cost table solved */
    int32_t *labels;
    double   thr;                /* inside_sheet's papyrus level */
} LabelSnapDebug;

/* scipy.ndimage.gaussian_filter(vox.astype(float32), sigma) of a whole box -> out (nz*ny*nx): one 1-D pass per axis
 * (z, y, x), radius int(4 sigma + 0.5), mode 'reflect', each pass accumulated in double in scipy's symmetric order and
 * stored as float32. scratch: LabelSnap_smooth_scratch(...) doubles. (The tiles smooth lazily; this is the reference
 * the lazy blocks are tested against.) */
size_t LabelSnap_smooth_scratch(int nz, int ny, int nx, double sigma);
void   LabelSnap_smooth(const uint8_t *vox, int nz, int ny, int nx, double sigma, float *out, double *scratch);

/* mesh.vertex_normals of an H x W grid P (z, y, x): unit normals cross(d/dcol, d/drow) (z, y, x order) and ok = valid,
 * a valid neighbour along both grid directions, |cross| > 1e-6; N = 0 where !ok. Scratch from the arena. */
void LabelSnap_vertex_normals(Arena_T arena, const float *P, const uint8_t *valid, int H, int W, float *N, uint8_t *ok);

/* mesh.densify at factor 1 of n normals times normal_sign: renormalised Nd, vd = ok and the normal's norm > 0.5. */
void LabelSnap_densify_normals(const float *N, const uint8_t *ok, size_t n, int normal_sign, float *Nd, uint8_t *vd);

/* The window's own face offset over ALL its dense samples (snap_segment.tile_convention). 0 and *offset; 1 when it has
 * no dense sample or none inside the crop (the tool's "no samples ..." tiles, left out of the median); -1 when the CT
 * could not be read. */
int LabelSnap_tile_offset(Arena_T arena, const LabelSnapCrop *crop, const float *P, const uint8_t *valid,
                          int H, int W, int normal_sign, double *offset);

/* Snap one window with the segment's face offset c_off (Params.convention_offset; template_follows_offset off, as
 * snap_segment runs without --target-offset). dbg: NULL, or tables for tests. 0, or -1 on bad input / a CT read
 * failure. Raises Arena_Failed when memory runs out. */
int LabelSnap_tile(Arena_T arena, const LabelSnapCrop *crop, const float *P, const uint8_t *valid,
                   int H, int W, int normal_sign, double c_off, LabelSnapTile *out, LabelSnapDebug *dbg);

/* The Ishikawa solve on its own (core.solve_shifts) for tests: D[N * L] (row per sample), pairs (i[k], j[k]),
 * smoothness w per level, hard limit K levels (K < 0: none) -> labels[N]. 0, or -1. */
int LabelSnap_solve_shifts(Arena_T arena, const double *D, int32_t N, int32_t L, const int32_t *pi, const int32_t *pj,
                           int32_t n_pairs, double w, int32_t K, int32_t *labels);

/* Unit tests (synthetic sheets with known faces, the graph cut against brute force, the lazy smoothing against the
 * whole-box one, numpy's sums). Returns 0 if all pass. */
int LabelSnap_selftest(void);

#endif
