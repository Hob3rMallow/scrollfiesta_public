#ifndef LABEL_SNAP_SEG_INCLUDED
#define LABEL_SNAP_SEG_INCLUDED

#include <stdint.h>
#include <stdio.h>

#include "label_snap.h"
#include "../common/pipeline_constants.h"

/* ============================================================================
 * label_snap_seg.h -- a whole segment through the C snapper: what
 * vendor/scroll-label-snap/tools/snap_segment.py does with the PHerc1203
 * experiment's settings (--level 0, --tile LSNAP_TILE, --overlap LSNAP_OVERLAP,
 * --margin 24, --sample-tiles 12, no --target-offset, the recto side given):
 *   tile_windows on the full-grid normals' ok mask; the segment's face offset =
 *   the double median of the own offsets of 12 windows picked by numpy's
 *   default_rng(0).choice; every window snapped with that offset (threads,
 *   one arena and one volume reader each); the blend (blend_weights ramps,
 *   float32 weights, float64 sums, in window order); the dense surface
 *   P + shift * N (full-grid normals, the sign, renormalised).
 * Dense factor 1 only: the input grid must already be the 3-voxel samples
 * (snap_segment's factor = round(median neighbour distance / 3) must be 1).
 * Not written: snap_segment's <name>_snapped.tifxyz (the input grid refitted;
 * at factor 1 the dense shift / 1.001) -- the close-ups use the dense surface.
 *
 * Grids are H x W row-major; P[(r*W + c)*3 + {0,1,2}] = (z, y, x) volume voxels,
 * -1 where the vertex does not exist.
 * ==========================================================================*/

/* The scan: shape and a raw-box reader with one context per thread (ctx[t] for OpenMP thread t). */
typedef struct LabelSnapVol {
    long            shape[3];
    LabelSnapRawBox raw;
    void          **ctx;
    int             n_ctx;
} LabelSnapVol;

typedef struct LabelSnapWin {
    int     r0, r1, c0, c1;          /* the window, end exclusive */
    int     cr0, cr1, cc0, cc1;      /* its core */
    long    lo[3];                   /* the CT crop: [lo, lo + dims) */
    int     dims[3];
    int     status;                  /* 0 snapped; 1 "no samples inside the scan, away from its edge" (kept, as upstream);
                                      * -1 failed: left unsnapped (upstream: its exception handler) */
    char    error[120];
    double  seconds, mean_abs_shift, frac_at_limit, frac_flagged, own_offset, scale;
    long    n_dense, n_movable, blocks_smoothed, blocks_total;
    float  *shift, *conf;            /* (r1 - r0) x (c1 - c0) */
    uint8_t *flag, *limit, *valid;
} LabelSnapWin;

typedef struct LabelSnapSeg {
    int      H, W, normal_sign, threads;
    double   spacing;                /* median neighbour distance (mesh.mean_spacing), voxels */
    float   *N;                      /* full-grid unit normals (unsigned), H*W*3 */
    uint8_t *ok;                     /* vertices with a normal */
    int      n_wins;
    LabelSnapWin *wins;
    int      n_pick;                 /* the offset's sample windows (indices into wins, ascending) */
    int64_t  pick[LSNAP_SAMPLE_TILES];
    double   pick_off[LSNAP_SAMPLE_TILES];
    int      pick_rc[LSNAP_SAMPLE_TILES];   /* 0 offset, 1 "no samples ...", -1 failed */
    double   c_off;                  /* the segment's face offset */
    /* the blend */
    float   *shift, *conf;
    uint8_t *flag, *limit, *have;
    /* the dense surface: P + shift * Nd where vd (ok, a normal, have), else -1 */
    float   *dense;
    uint8_t *vd;
    long     n_dense, n_failed, n_no_movable;
    double   seconds_offset, seconds_tiles;
} LabelSnapSeg;

/* Snap a segment. Arrays are allocated in arena (per-window results too; tile scratch uses per-thread arenas).
 * log: progress lines (NULL: none). 0, or -1 with a message on stderr (factor != 1, too few sample windows, ...). */
int LabelSnapSeg_run(Arena_T arena, LabelSnapSeg *S, const float *P, const uint8_t *valid, int H, int W,
                     int normal_sign, const LabelSnapVol *vol, int threads, FILE *log);

/* A tifxyz folder as the vendored reader returns it: P (z, y, x) with -1 where invalid (VC3D's rule: a coordinate -1
 * or not finite, or z <= 0; mask.tif of the grid's size or a whole multiple, every covered value >= 255).
 * *meta_text: meta.json's text (NULL when absent). 0, or -1. */
int LabelSnapSeg_read_tifxyz(Arena_T arena, const char *dir, float **P, uint8_t **valid, int *H, int *W,
                             char **meta_text);

/* <out_dir>/<name>_snapped_dense.tifxyz as snap_segment writes it: x/y/z.tif (float32, -1 off the surface),
 * meta.json, snap_shift.tif (float32), snap_confidence / snap_flag / snap_limit.tif (uint8). meta_text: the input's
 * meta.json (kept as "source_meta"). 0, or -1. */
int LabelSnapSeg_write_dense(const LabelSnapSeg *S, const char *out_dir, const char *name, const char *meta_text,
                             const char *provenance_json);

/* The uncompressed uint8 zarr v2 at root (<root>/0/.zarray) as a LabelSnapVol with one reader per thread. */
int  LabelSnapSeg_open_zarr(LabelSnapVol *vol, const char *root, int threads);
void LabelSnapSeg_close_zarr(LabelSnapVol *vol);

/* Unit tests: windows and blend ramps against snap_segment's numbers, a synthetic segment end to end (an in-memory
 * volume, two sheets, a seam-free blend), the tifxyz round trip under selftest/. Returns 0 if all pass. */
int LabelSnapSeg_selftest(void);

#endif
