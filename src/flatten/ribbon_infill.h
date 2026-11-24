#ifndef RIBBON_INFILL_H
#define RIBBON_INFILL_H
#include "ridge_track.h"
#define RIBBON_INFILL_REVISION 11

typedef struct RibbonInfillReport {
    size_t attempted, accepted, cells, rejected_material, rejected_ct, guided;
    size_t on_before, on_after;
    size_t continued_cells;
    double maximum_move, length_sum;
} RibbonInfillReport;

/* Recover missing cross-sections from CT between measured endpoints. Positions
 * and sampler use the same checked coordinate frame. Accepted sites remain
 * synthetic; ct_supported is evidence for fitting, never source provenance.
 * Each complete interval is accepted or left unchanged. */
int RibbonInfill_solve(Arena_T arena, RidgeTrackSampler sample, void *context, float *pos,
                       const uint8_t *observed, const int32_t *material, const float *phase,
                       double axis_y, double axis_x, int height, int width, double du,
                       uint8_t *ct_supported, RibbonInfillReport *report);
int RibbonInfill_selftest(void);
typedef struct RibbonInfillConstraint {
    const float *reference;
    const uint8_t *supported, *known;
    int32_t *hint;
    int width;
    double step;
    const uint8_t *segments; /* validated CT-supported edges of each reference row */
} RibbonInfillConstraint;
void RibbonInfill_project(void *context, const double *current, double *candidate, size_t n);
/* Ordered row correspondence. Writes at most 2*(height-1)*(width-1) triangles.
 * The caller still applies its ordinary evidence and edge gates. No vertex is
 * moved, duplicated, deleted, or reordered along a measured cross-section. */
size_t RibbonInfill_stitch(Arena_T arena, const float *positions, const uint8_t *keep,
                           const int32_t *material, int height, int width, int32_t *triangles);
/* Diagnostic cross-section probe; writes a CSV, not a surface. */
int RibbonInfill_trace_zarr(const char *raw, const double a[3], const double b[3], int steps,
                            double du, const char *csv_path);
#endif
