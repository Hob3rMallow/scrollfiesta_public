#ifndef QUAD_RIBBON_CHECK_INCLUDED
#define QUAD_RIBBON_CHECK_INCLUDED

#include "quad_ribbon_fit.h"

/* Sorted by component, row, column and original face. Only complete source
 * cells participate. All other triangles must be emitted unchanged. */
typedef struct { int32_t chart,x,y,face; } QuadRibbonObservation;

typedef struct {
    double maximum;
    size_t overlaps, rejected;
} QuadRibbonCheckReport;

/* Audit the float triangles as stored, independent of the field solver.
 * A structural or provenance failure returns -1. A geometric violation
 * requests refinement of its output cell via retry, with no publication. */
int QuadRibbonCheck_run(Arena_T scratch, const MeshBinData *source,
    const int32_t *component, const uint8_t *retained, const uint8_t *anchor,
    const QuadRibbonObservation *ordered, size_t count, double grid,
    const double *budget, double tolerance, const QuadRibbonFitOutput *out,
    uint8_t *retry, size_t cells, QuadRibbonCheckReport *report);

#endif
