#ifndef DC_TYPES_INCLUDED
#define DC_TYPES_INCLUDED

/* ============================================================================
 * dc_types.h -- shared records of sheet_decouple (src/decouple/).
 *
 * Volumes are flat, zyx, x fastest: v = z*H*W + y*W + x. A WINDOW is one
 * padded volume (a core of cubes plus a halo); everything below is window-local.
 * Positions are window voxel coordinates (float z, y, x = voxel centre).
 * ==========================================================================*/

#include <stddef.h>
#include <stdint.h>

#define DC_CUBE 128

/* a voxel index of a window: unsigned 32 bits. A single window is at most DC_WINDOW_SINGLE_MAX_CUBES (12) cubes per
 * axis, 1536^3 = 3.6e9 voxels: above INT32_MAX (the 10^3 box with its ring, 2026-11-02), below UINT32_MAX
 * (DcWindow_single refuses a window of 2^32 voxels or more). */
typedef uint32_t DcVox;

typedef struct {
    int64_t origin[3];          /* grid voxel of window voxel (0,0,0), zyx */
    int D, H, W;                /* window size in voxels */
    int core_lo[3], core_hi[3]; /* owned core, window voxel coordinates, half-open */
    int ncube[3];               /* cubes per axis in the window */
    uint8_t *known_cube;        /* [ncube z*y*x]: 1 where the cube was loaded */
} DcWin;

/* the per-window fields (dc_fields) */
typedef struct {
    uint8_t  *fg;       /* [N] 0/1 prediction */
    uint16_t *d2;       /* [N] squared EDT to background (0 on background) */
    int8_t   *nrm;      /* [3N] unit normal x127 at every foreground voxel (0,0,0 = none) */
    uint8_t  *thick;    /* [N] band thickness x8, capped 255, at every foreground voxel */
    DcVox    *medial;   /* [n_medial] voxel indices of the medial voxels */
    uint8_t  *nonplanar;/* [n_medial] 1 where the local PCA found no plane (fork, crossing, ragged end) */
    size_t    n_medial;
    DcVox    *scratch;  /* [N] one shared 32-bit scratch (breadth-first queues, the patch map): every stage in turn */
    float     t_med;    /* median band thickness (vox) over the medial voxels; set by the caller for a grid */
} DcFields;

typedef struct {
    int32_t id;         /* 1-based segment id (lab > 0) */
    int32_t n_vox;
    float   c[3];       /* centroid */
    int32_t bbox[6];    /* z0,z1,y0,y1,x0,x1 (inclusive) */
    int32_t medial0, n_medial;   /* its medial voxels in DcTangle.medial_by_seg */
    uint8_t touches_unknown;
    uint8_t skin;       /* merged into a region (no longer a segment) */
    int32_t sheet;      /* sheet id after the solve (union-find root) */
} DcSegment;

typedef struct {
    int32_t seg, region;
    int32_t n_contact;
    DcVox   seed_vox;           /* a contact voxel of the segment nearest the contact centroid (the frame's ball centre) */
    float   c[3], n[3], t[3];   /* contact centroid, sign-aligned normal, outward tangent */
    float   thick, reach;
    int16_t side, rank;
    float   s;                  /* stacking coordinate in the region gauge */
    int8_t  gsign;              /* sign of the port normal (region gauge) against the segment's propagated gauge */
    uint8_t oblique, cut_by_unknown, valid;
} DcPort;

enum { DC_REGION_MIXED = 0, DC_REGION_MERGED = 1, DC_REGION_JUNCTION = 2 };

typedef struct {
    int32_t id;         /* 1-based region id (lab < 0: lab == -id) */
    int32_t n_vox;
    int32_t bbox[6];
    float   c[3], n[3]; /* centroid, gauge normal */
    uint8_t kind;
    float   t_ratio;    /* t90 of the medial thickness in the region / t_med */
    int16_t capacity, n_ports, n_sides;
    int32_t port0;      /* ports[port0 .. port0 + n_ports) (ports are sorted by region) */
    int32_t cand0, n_cand;      /* candidate matchings in the pool */
    int32_t chosen, greedy, runner_up;
    float   chosen_score, runner_score;
    int32_t v_greedy, v_chosen;
    uint8_t decided_by_evidence, too_complex;
    int32_t medial0, n_medial;
    float   dist_to_core_edge;
} DcRegion;

#define DC_MATCH_MAX_PAIRS 6
typedef struct {
    int8_t  n_pairs;
    int16_t pair[DC_MATCH_MAX_PAIRS][2];   /* port indices local to the region (int16: DcRegion.n_ports; a region of the 10^3
                                            * box has valid ports past index 127 since the shell ports, 2026-11-02) */
    float   local_score;
} DcMatching;

/* a PATCH: the voxels of one segment inside one DC_PATCH_CELL-voxel cell of the window -- the node of the evidence
 * graph, so that walks are spatially bounded along a sheet and a sheet can be stacked on another part of itself */
#define DC_PATCH_CELL 32
typedef struct {
    int32_t seg, cell;  /* segment id (1-based), cell index */
    int32_t n_vox;
    float   c[3];       /* centroid */
} DcPatch;

typedef struct {
    int32_t a, b;       /* patch ids, a < b after symmetrisation; stored both ways in the adjacency */
    int8_t  k;          /* layer offset of b relative to a, in a's gauge (signed crossing order) */
    int8_t  rho;        /* sign(n_a . n_b) */
    int16_t hits;
    float   d_median;
    uint8_t hard;
} DcStackPair;

#endif
