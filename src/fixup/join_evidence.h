#ifndef JOIN_EVIDENCE_INCLUDED
#define JOIN_EVIDENCE_INCLUDED

#include "join_paint.h"

/* CT-supported rescue for curved gaps, not a calibrated probability.
 * Fits only the central plane, in equal-arclength samples; validates the SAME
 * selected curve ONCE in z +/- 2,4. Never refit following validation failure.
 * Interrupted CT may qualify only with positive support in >=3 length spans
 * and >=3 neighboring planes, PLUS a strong (>=3-confirmation) endpoint track.
 * Neighbor recurrence alone cannot supply this positive material evidence. */
typedef struct JoinEvidence {
    float coverage, contrast, intensity, neighbor_coverage;
    int32_t supporting_planes;
    int32_t supporting_spans; /* five equal-length subintervals, >=2/5 samples each */
    int32_t requires_track;   /* interrupted CT: only provisional or tracked pairs */
} JoinEvidence;

enum { JOINEVIDENCE_REACH = 32 };

int JoinEvidence_fit(const uint8_t *raw, const int32_t *all_labels,
                      int D, int H, int W, int z,
                      const SliceTraceEndpoint *a, const SliceTraceEndpoint *b,
                      int paint_radius, int allow_partial, JoinPaintCurve *curve,
                      JoinEvidence *evidence);
int JoinEvidence_selftest(void);

#endif
