#ifndef ASM_LEVEL_INCLUDED
#define ASM_LEVEL_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "../common/arena.h"
#include "asm_axis.h"

/* ============================================================================
 * asm_level.h -- straighten an assembled piece for reading.
 *
 * Text lines run across the scroll axis, so on a sheet that reads straight
 * the axial direction points up the page (-v) everywhere.  An assembled piece
 * is a set of charts placed by rigid fits to their seams; nothing ties it to
 * the axis, so small turns accumulate and the piece bends (PHerc1203 z-tall
 * region 700, 2026-10-06: lines of constant axial height arch by ~2,500 px
 * over 40,724 px while the charts' heights stay flat).
 *
 * AsmLevel_piece turns every chart so its axial gradient points up -- the
 * turn fitted per chart from its own vertices, then smoothed over the
 * piece's closed seams -- and re-solves the chart translations by least
 * squares over the seam correspondences (TAUCS), so the seams stay as closed
 * as the new turns allow.  Each chart's own flattening and the 3-D geometry
 * are untouched: only rigid chart motions in the layout.
 * ==========================================================================*/

typedef struct AsmLevelOpts {
    double seam_vox;   /* a seam correspondence: boundary vertices of two charts this close in 3-D, vox */
    double closed_px;  /* ... and this close in the layout now (an open slit stays open), px */
    double smooth;     /* turn smoothing across one saturated seam, relative to one median chart's own fit */
    double seam_sat;   /* correspondences at which a seam's smoothing weight saturates */
    int    sample;     /* every sample-th vertex enters a chart's axial-gradient fit */
} AsmLevelOpts;

typedef struct AsmLevelStats {
    size_t charts;                 /* rigid units in the piece */
    size_t fitted;                 /* charts with an axial-gradient fit */
    size_t boundary;               /* boundary vertices */
    size_t pairs;                  /* seam correspondences (closed seams) */
    size_t edges;                  /* chart pairs joined by them */
    double turn_p50, turn_p95, turn_max;             /* |turn| applied, degrees */
    double seam_before, seam_after, seam_after_p95;  /* layout distance of the correspondences, px (rms, rms, p95) */
    double seam_change;                              /* rms change of a correspondence's offset against its certified
                                                      * offset turned with its charts, px (the distortion the turns cost) */
    double arch_before, arch_after;                  /* rms over u bins of the mean residual of v against the axial
                                                      * coordinate (charts' centroids), px */
    double seconds;
} AsmLevelStats;

/* The shape of a piece, measured without moving it: how far its charts' axial
 * directions disagree and how far its axial lines bend.  Both are invariant
 * to turning the whole piece (the reading layout turns each piece upright). */
typedef struct AsmLevelShape {
    size_t charts, fitted;
    double spread_deg;   /* weighted circular spread of the charts' fitted turns, degrees */
    double arch;         /* AsmLevelStats.arch_before with the piece turned by its mean fitted turn, px */
    double extent;       /* extent of the chart centroids across the axis after that turn, px */
} AsmLevelShape;

void AsmLevel_defaults(AsmLevelOpts *o);

/* Measures one piece (arguments as AsmLevel_piece); nothing moves.  0 = success. */
int AsmLevel_measure(Arena_T arena, const float *xyz, const double *uv, size_t nv, const int32_t *chart, const AsmAxis *axis,
                     const AsmLevelOpts *o, AsmLevelShape *shape);

/* Levels one piece in place: uv[2*nv] (layout, double), xyz[3*nv] (z,y,x),
 * faces[3*nf], chart[nv] (rigid units; any int32 ids, negative = not moved).
 * The piece's centroid in the layout is kept.  0 = success (a piece without
 * fitted charts is left as it is). */
int AsmLevel_piece(Arena_T arena, const float *xyz, double *uv, size_t nv, const int32_t *faces, size_t nf,
                   const int32_t *chart, const AsmAxis *axis, const AsmLevelOpts *o, AsmLevelStats *st);

/* The case: the piece `region` of a finished run (vmesh with its
 * <stem>_chart.i32 sidecar and the run's region_pack.csv) is cut out, written
 * as <out>/orig_r<region>.vmesh, levelled, and written as
 * <out>/level_r<region>.vmesh (+ _chart.i32 sidecars and level_r<region>.json).
 * 0 = success. */
int AsmLevel_case(const char *vmesh, const char *region_pack, long region, const AsmAxis *axis, const char *out_dir);

int AsmLevel_selftest(void);

#endif
