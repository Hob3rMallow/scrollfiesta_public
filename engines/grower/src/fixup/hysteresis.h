#ifndef HYSTERESIS_INCLUDED
#define HYSTERESIS_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "../common/arena.h"

/* ============================================================================
 * hysteresis.h -- additive, bridge-free growth of a binary prediction mask
 * along the faint ridges of its own sub-threshold probability.
 *
 * A network trained on flat papyrus is least confident where a crushed layer
 * turns back on itself: the thin, faint turn apex falls just below the mask
 * threshold (PHerc1447 eye slab, 2026-09-26: at 69 broken loop ends the forward
 * cone holds a median of 29 connected voxels at p 0.15-0.35, against 1 across
 * well-meshed sheets).  Growing the mask into that signal restores the surface
 * the mesher never saw.  Plain hysteresis (every p >= t_low voxel reachable
 * from the mask) is wrong here: nearly all such voxels in a crushed stack are
 * the convex tails of confident sheets or the haze between them, so it thickens
 * every sheet and fills inter-layer gaps.  Growth therefore enters a weak voxel
 * only where the probability is a RIDGE (locally concave across a faint sheet)
 * and not a faint layer lying against its own source sheet (LATERAL).
 *
 * Contract:
 *  - out is a superset of the strong mask (label > 0);
 *  - a voxel is added only if p >= t_low, it is a ridge voxel, and it is reached
 *    from strong material through added voxels in at most `leash` 6-steps;
 *  - components grow separately and never touch: a voxel whose claimed
 *    neighbours belong to two components, or which would become face-adjacent
 *    to another component's same-step claim, is excluded.  The output has
 *    exactly the 6-connected components of the strong mask -- no new fusion;
 *  - growth is SYNCHRONOUS (layer by layer, each layer decided from the state
 *    of the previous one), so the result is independent of scan order and a
 *    window of the volume reproduces the whole-volume answer exactly wherever
 *    the window extends Hysteresis_margin() voxels beyond, given the same
 *    labels.  Per-cube processing with a global labelling is therefore exact.
 * ==========================================================================*/

typedef struct HysteresisParams {
    float t_low;          /* weak threshold on the probability */
    int   leash;          /* max 6-steps from strong material, 1..250 */
    float sigma;          /* Gaussian smoothing before the Hessian, voxels */
    float concave_eps;    /* ridge: lambda_min <= -eps (probability / vox^2) */
    float concave_kappa;  /* ridge: lambda_min <= -kappa * max(lambda_max, 0) */
    int   lateral_max;    /* lateral: nearest strong voxel of the growing component */
                          /*   within this of the voxel or its ridge centre; 0 = off */
    int   lateral_face;   /* ... is a face point: strong this far out on >= 3 sides */
    int64_t min_source;   /* only components of >= this many strong voxels grow; 0 = all */
} HysteresisParams;

typedef struct HysteresisStats {
    size_t strong;        /* strong voxels */
    size_t added;         /* weak voxels added */
    size_t contested;     /* refused: two components met */
    size_t lateral;       /* refused: faint layer against its own source sheet */
    size_t not_ridge;     /* refused: weak but not a probability ridge */
    int    max_step;      /* deepest accepted growth step */
} HysteresisStats;

/* The pipeline profile (pipeline_constants.h PH_*). */
void Hysteresis_default_params(HysteresisParams *hp);

/* Voxels a window must extend beyond a region for exact results there. */
int Hysteresis_margin(const HysteresisParams *hp);

/* 6-connected labels of mask (nonzero = foreground): 1..n, numbered in index
 * order of each component's first voxel; 0 = background.  Deterministic. */
int Hysteresis_label6(Arena_T arena, const uint8_t *mask, int D, int H, int W,
                      int32_t *label, size_t *n_out);

/* label: [D*H*W], > 0 = strong voxel of that component.  prob: [D*H*W].
 * label_size: [max label + 1] strong-voxel count of each component over the
 * WHOLE grid (a window sees only part of it), or NULL to count in this grid;
 * components under hp->min_source do not grow (they still bound others).
 * valid: [D*H*W] nonzero where the probability is data, or NULL for all.  The
 * probability is zero outside the data and the smoothed field is zero there
 * too (as beyond the grid), so a window padded over absent cubes and a volume
 * ending at its own edge measure alike.  out: [D*H*W], written 255 (strong),
 * PRED_GROWN_VALUE (added) or 0 -- any consumer thresholding > 0 sees one mask;
 * the mesher's split stage reads grown voxels as fold evidence.  Scratch from
 * `arena` is restored before returning.  Returns 0, or -1 on bad arguments. */
int Hysteresis_grow(Arena_T arena, const int32_t *label, const int64_t *label_size,
                    const float *prob, const uint8_t *valid,
                    int D, int H, int W, const HysteresisParams *hp,
                    uint8_t *out, HysteresisStats *st);

/* Synthetic fixtures: continuation + leash, flank shell refused, lateral faint
 * layer refused, two components never fused while one component is joined,
 * threshold boundary, window-exactness, determinism, degenerate input.
 * Returns the failure count. */
int Hysteresis_selftest(void);

#endif
