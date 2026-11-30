/* asm_wrap_rays -- LOCAL layer counting by ray batches (2026-10-16; the user: "it's fine to shoot a little batch of
 * rays in a 3x3x3 region of cubes and see what we get", a local umbilicus as a tie-breaker, nothing global).
 *
 * Phase 1 streams every chart once (the indexed ASR, one chart's geometry in memory at a time), cuts it at the
 * planes z = z0 + k dz and records where the rays of that plane, shot from the axis point of the plane every
 * dtheta degrees, cross it: (ray, r, chart, sign of the normal against the ray).  The crossings of a box are a few
 * million 16-byte records whatever its size.
 *
 * Phase 2 labels the charts of every window of `window`^3 cubes on its own.  Along one ray the window's crossings
 * are a stack; two consecutive crossings farther apart than dup_fraction of the window's median gap are adjacent
 * layers (label difference 1, the count never needs a pitch), closer ones are one surface (difference 0).  Rays
 * relate only charts stacked along them, so the window's kept seams (relate's joins, stage2_pairs.csv kept = 1)
 * join laterally adjacent charts as the same layer.  The window's integer labels are the exact weighted-L1
 * synchronisation of those votes (src/common/l1sync.h).  A window's labels carry their own gauge: the only thing
 * a consumer reads is the label DIFFERENCE of two charts inside one window, through everything else in it -- the
 * tie-breaker for a candidate join (0 = one layer), a stacked pair (1), a fold's two legs (1 with opposed signs).
 *
 * Outputs in <out_dir>: wrap_rays_labels.csv (window,chart,label,rays,violated,total,component),
 * wrap_rays_pairs.csv (window,chart_a,chart_b,delta,kept,rays_a,rays_b,same_component,sign_agree) for every
 * relate pair and every close chart pair seen from chart_a's home window, wrap_rays_windows.csv (one row per
 * window), wrap_rays_eyes.csv (the crossings of every eyes_every-th slice, for the pictures) and
 * wrap_rays.json (the receipt).  Deterministic. */
#ifndef ASM_WRAP_RAYS_H
#define ASM_WRAP_RAYS_H

#include <stddef.h>
#include <stdint.h>

typedef struct AsmWrapRaysOpts {
    double dz;           /* slice spacing, vox */
    double dtheta_deg;   /* ray spacing about the axis point, degrees */
    int    window;       /* cubes per window edge (odd) */
    double dup_fraction; /* consecutive crossings closer than this fraction of the window's median gap are one surface */
    double seam_weight;  /* a kept seam's weight against one ray vote */
    double near_gaps;    /* chart pairs whose boxes lie within this many median gaps are reported as close pairs */
    int    eyes_every;   /* every n-th slice's crossings go to wrap_rays_eyes.csv (0 = none) */
    int    normal_rays;  /* 1: each window shoots its own lattice of rays along its mean sheet normal (crushed scrolls);
                          * 0: the rays of each plane from the axis point (a round scroll) */
} AsmWrapRaysOpts;

void AsmWrapRays_default_opts(AsmWrapRaysOpts *o);

/* <inventory_asr> = <inventory_dir>/stage4_inventory.asr (the index file is written beside the outputs);
 * stage2_pairs.csv is read from the inventory directory when present.  Returns 0 on success. */
int AsmWrapRays_case(const char *inventory_asr, const char *axis_csv, const char *out_dir, const AsmWrapRaysOpts *o);

int AsmWrapRays_selftest(void);

#endif
