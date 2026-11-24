#ifndef PRED_RIDGE_INCLUDED
#define PRED_RIDGE_INCLUDED

/* ============================================================================
 * pred_ridge.h -- the F0 probability's sheet centres as a thin-band binary
 * prediction (2026-11-06; the user: "I would also like the rest of that bay
 * filled").  Where layers are packed a few voxels apart the F0 model's
 * probability stays under its threshold but keeps a faint streak along every
 * layer; the centres of those streaks are the layers (runs/ridge3d_probe.py:
 * the close-up's own surface lies on them, median 0.59 vox).
 *
 * A centre voxel x, on g = the probability smoothed by a Gaussian of sigma:
 *   - the Hessian of g (central differences of central differences) has its
 *     most negative eigenvalue l1 < 0, with unit eigenvector n (across the sheet);
 *   - |l2| <= ratio |l1| (l2: the middle eigenvalue): a sheet, not a tube or blob;
 *   - g(x) >= p_lo, and g(x) >= g(x + n), g(x) >= g(x - n) (trilinear): a maximum
 *     across the sheet;
 *   - g(x) - (g(x + 2n) + g(x - 2n)) / 2 >= prominence: above the haze around it
 *     (0 by default: measured harmful where layers are packed 4 vox apart);
 *   - |grad g - (grad g . n) n| <= tangent |l1|: flat along the sheet (the haze's
 *     squiggles and the cross-links between layers are not).
 * The band is round(x + t n) for t = -half_thick .. half_thick.
 *
 * PredRidge_brick(arena, P, D, H, W, opts, out, stats): P is a padded brick of
 * probability (z, y, x order, D*H*W) with PredRidge_halo(opts) voxels of context
 * on every side; out receives its core ((D-2h)*(H-2h)*(W-2h), 0 or 255).  The
 * core of a brick is exactly what the same computation on the whole volume gives
 * there (the halo covers the Gaussian, the Hessian, the prominence and the band),
 * so a grid processed brick by brick has no seams at the brick faces.  Scratch in
 * `arena` (restored on return).  Returns 0, or -1 on bad arguments.
 * ==========================================================================*/

#include <stddef.h>
#include <stdint.h>
#include "../common/arena.h"

typedef struct PredRidgeOpts {
    double sigma, p_lo, ratio, prominence, tangent;
    int half_thick;
} PredRidgeOpts;

typedef struct PredRidgeStats {
    size_t centres;      /* centre voxels in the core */
    size_t band;         /* band voxels written in the core */
} PredRidgeStats;

void PredRidgeOpts_default(PredRidgeOpts *o);
int  PredRidge_radius(const PredRidgeOpts *o);   /* the Gaussian kernel's radius: (int)(4 sigma + 0.5) */
int  PredRidge_halo(const PredRidgeOpts *o);     /* radius + 3 + half_thick */
int  PredRidge_brick(Arena_T arena, const float *P, int D, int H, int W, const PredRidgeOpts *o,
                     uint8_t *out, PredRidgeStats *st);
/* the Gaussian-smoothed probability g (D*H*W, indices clamped at the faces), as PredRidge_brick computes it */
int  PredRidge_smooth(Arena_T arena, const float *P, int D, int H, int W, const PredRidgeOpts *o, float *g);

/* float16 bits -> float (NaN and negative probabilities are the caller's to clamp) */
float PredRidge_half(uint16_t h);

int PredRidge_selftest(void);

#endif
