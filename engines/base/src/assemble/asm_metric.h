#ifndef ASM_METRIC_INCLUDED
#define ASM_METRIC_INCLUDED
#include "asm_types.h"
#include "../common/pipeline_constants.h"
#include <float.h>
#include <math.h>

/* Shared by admission, deformation, encoding and independent auditing.
 * Keep raw singular values in reports; only comparisons absorb roundoff. */
static inline int AsmMetric_in_band(double lo,double hi,double lower,double upper)
{ return lo<=hi+ASM_METRIC_ROUNDOFF && lo>=lower-ASM_METRIC_ROUNDOFF && hi<=upper+ASM_METRIC_ROUNDOFF; }
static inline int AsmMetric_within10(double lo,double hi)
{ return AsmMetric_in_band(lo,hi,.90,1.10); }
static inline int AsmMetric_within25(double lo,double hi)
{ return AsmMetric_in_band(lo,hi,.75,1.25); }

/* A separate recovery policy, never a redefinition of within10/within25.
 * Connectivity may be retained with distortion left for a later joint solve.
 * Callers must still check orientation, source seams and material contacts. */
static inline int AsmMetric_connection_bound(double lo,double hi,double ratio)
{ return isfinite(ratio) && ratio>1 && lo>0 && isfinite(hi) && AsmMetric_in_band(lo,hi,1/ratio,ratio); }

/* The checkpoint declares a bound, not a certificate. Audits recompute every
 * source face under this bound and retain the literal historical statistics. */
static inline double AsmMetric_chart_connection_ratio(const AsmChart *chart)
{ return chart->flags&ASM_CHART_CONNECTION_150 ? ASM_CONNECTION_METRIC_RATIO : 0; }
static inline uint32_t AsmMetric_connection_flags(double ratio)
{ return ratio>1 && ratio<=ASM_CONNECTION_METRIC_RATIO ? ASM_CHART_CONNECTION_150 : 0; }

/* A pre-existing bad face has no free distortion budget. Preserve each side
 * of its old band independently; improvement in stretch cannot buy collapse
 * in the perpendicular direction. Passing faces retain the nominal band. */
int AsmMetric_face_preserved(double before_lo, double before_hi, double after_lo, double after_hi);

/* Immutable original-triangle metric. The second coordinate uses the norm of
 * a 3-D cross product, avoiding cancellation in a thin triangle's Gram matrix. */
typedef struct AsmMetricFace { double length, along, height, area; } AsmMetricFace;

/* (2026-11-05, vesuvius-c-4c; the user, via vesuvius-c-28: "fix the check... this is indeed a rounding issue or a numerical
 * precision issue.") How precisely an audit can measure a face's singular values, so that round-off at the band's edge does
 * not disqualify a run while a real violation still does.
 * sigma comes from the Jacobian J = [du1/L, (du2 - a du1/L)/h] of the face's placed sheet coordinates (double) over its
 * rest triangle (L the first edge, a the third vertex's offset along it, h its height). The rest triangle is the float32
 * source triangle, the same numbers the repair solved against, so its float32 rounding never separates what was solved
 * from what is audited. Placing a chart is a rigid motion, exact in theory; in double each placed coordinate carries a
 * rounding of at most 16 eps M, M the face's largest |coordinate| (the rotation's products, the translation and the
 * differences), and J divides it by L and h:
 *     |d sigma| <= ||dJ||_F <= 16 eps M (1/L + (1 + |a|/L)/h),
 * the bound the packer already applies to a rigid move (asm_metric.c, AsmMetric_encoded_faces_preserved_parity). The repair's own target
 * is the band's edge +- ASM_METRIC_ROUNDOFF, so a face is measured outside the band only beyond ASM_METRIC_ROUNDOFF plus
 * this bound. A well-shaped face (L, h ~0.3 vox) at the PHerc1203 crop's |uv| ~7e4 gets ~2e-9, below ASM_METRIC_ROUNDOFF,
 * so nothing changes for it; the crop's needle (chart 45843 face 3949: h 1.86e-4 vox, sigma_max 1.2500000915) gets 2.46e-6;
 * sigma_max 1.2501 fails for any face whose bound is below 1e-4 (at |uv| 7e4, any face higher than ~5e-6 vox). */
static inline double AsmMetric_placement_roundoff(const AsmMetricFace *m,double magnitude)
{
    double r=16*DBL_EPSILON*magnitude*(1/m->length+(1+fabs(m->along)/m->length)/m->height);
    return isfinite(r) && r>0 ? r : 0;
}
/* AsmMetric_in_band with a face's own measurement precision (AsmMetric_placement_roundoff) added to ASM_METRIC_ROUNDOFF. */
static inline int AsmMetric_in_band_measured(double lo,double hi,double lower,double upper,double roundoff)
{
    double e=ASM_METRIC_ROUNDOFF+roundoff;
    return lo<=hi+e && lo>=lower-e && hi<=upper+e;
}
typedef struct AsmMetricStats {
    double area, within10, within25, minimum, maximum;
    size_t invalid;
} AsmMetricStats;

/* Caller owns ref[nf]. Source geometry and UVs are never modified. */
int AsmMetric_prepare(const AsmChart *chart, AsmMetricFace *ref);
void AsmMetric_measure(const AsmChart *chart, const AsmMetricFace *ref,
                       const float *uv, AsmMetricStats *out);
/* Measure the actual encoded global coordinates. The layout's explicit
 * mirror parity is allowed; additional flips or collapsed faces are not. */
void AsmMetric_measure_encoded(const AsmChart *chart, const AsmMetricFace *ref,
                               const float *uv, AsmMetricStats *out);
void AsmMetric_measure_encoded_uv64(const AsmChart *chart, const AsmMetricFace *ref,
                                    const double *uv, AsmMetricStats *out);
/* Preserve passing original-chart limits. Existing failures may improve or
 * remain unchanged; a large neighbour cannot supply another chart's budget. */
int AsmMetric_preserved(const AsmMetricStats *before, const AsmMetricStats *after);
/* Guard a local-UV face throughout a deformation, including the individual
 * strict metric certificate that chart area fractions cannot replace. */
int AsmMetric_local_face_preserved(const AsmChart *chart, size_t face,
                                  const AsmMetricFace *ref, const float *trial);
/* Every previously strict-valid original face must remain strict-valid in the
 * actual encoded field; a chart's area fractions cannot hide a lost face. */
int AsmMetric_encoded_faces_preserved(const AsmChart *chart, const AsmMetricFace *ref, const double *encoded);
/* The same guard when the encoded coordinates carry a different mirror parity
 * than the chart's current one (a whole-piece presentation reflection that
 * also toggles ASM_CHART_MIRROR): encoded_mirror is the parity they must show. */
int AsmMetric_encoded_faces_preserved_parity(const AsmChart *chart, const AsmMetricFace *ref, const double *encoded,
                                             int encoded_mirror);
/* The same test for a RIGID move (the region pack): faces without a 3-D reference or whose
 * determinant before the move is at rounding level are left to AsmMetric_preserved;
 * *bad_face (optional) names a refusing face. */
int AsmMetric_rigid_faces_preserved_parity(const AsmChart *chart, const AsmMetricFace *ref, const double *encoded,
                                           int encoded_mirror, size_t *bad_face);
int AsmMetric_selftest(void);
#endif
