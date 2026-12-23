/* Validate the retained source triangles before committing a proxy displacement.
 * The whole chart may reflect at a mirrored join. A previously sound face may
 * not reverse, collapse or leave the original 3-D metric band. Existing bad
 * faces may recover but cannot buy further stretch by improving another face.
 * Required source seams are checked on the same trial. Nothing here
 * moves vertices, removes faces, or relaxes the established proxy/seam gates. */
#include "../flatten/progressive_embedding.h"   /* (2026-11-01, flex3) the fine polish untangles reversed faces first */
typedef struct AgjFineStats {
    size_t faces, bad_before, bad_after, new_bad, nonfinite;
    size_t metric_bad_before, metric_bad_after, metric_new_bad, metric_worsened, metric_invalid;
    size_t charts, charts_bad_before, charts_bad_after, charts_regressed;
    size_t seams, seams_bad_before, seams_bad_after, seams_regressed, seams_unmeasured, seams_external;
    double step; int limited;
} AgjFineStats;

static int agj_fine_failed(const AgjFineStats *s)
{
    return s->new_bad || s->nonfinite || s->limited || s->metric_new_bad || s->metric_worsened ||
           s->metric_invalid || s->charts_regressed || s->seams_regressed || s->seams_unmeasured || s->seams_external;
}

/* (2026-10-28, relax pilot) a failed fine check that this round's relaxation tolerates (ASM_RELAX_FINE_FRAC): only faces
 * leaving / worsening the 25% band and regressed chart certificates, at most floor(frac x checked faces) of them -- never a
 * reversal, a non-finite or path-limited vertex, an invalid face or a required seam.  0 at level 0 (strict) */
static int agj_fine_within_budget(const AgjFineStats *s)
{
    if (!agj_relax_level || s->new_bad || s->nonfinite || s->limited || s->metric_invalid || s->seams_regressed ||
        s->seams_unmeasured || s->seams_external) return 0;
    size_t used = s->metric_new_bad+s->metric_worsened+s->charts_regressed;
    return (double)used <= floor(agj_relax_fine_frac()*(double)s->faces);
}

/* The audit's original-triangle Jacobian, without a proxy's small-face cutoff.
 * Reflection changes orientation but not these material singular values. */
static int agj_fine_sigma(const double *uv, const int32_t *f, const AsmMetricFace *r, double *lo, double *hi)
{
    double u = uv[2*(size_t)f[0]], v = uv[2*(size_t)f[0]+1];
    double a = (uv[2*(size_t)f[1]]-u)/r->length, c = (uv[2*(size_t)f[1]+1]-v)/r->length;
    double b = (uv[2*(size_t)f[2]]-u-r->along*a)/r->height;
    double d = (uv[2*(size_t)f[2]+1]-v-r->along*c)/r->height;
    *hi = .5*(hypot(a+d,c-b)+hypot(a-d,c+b));
    *lo = *hi > 0 ? fabs(a*d-b*c)/ *hi : 0;
    return isfinite(*lo) && isfinite(*hi) && *lo > 0 && *lo <= *hi+ASM_METRIC_ROUNDOFF;
}

/* First singularity along one straight transfer, including one hidden between
 * two orientation-preserving endpoints. The 0.8 margin is SLIM's line search. */
static double agj_fine_face_step(const double *uv, const double *trial, const int32_t *f)
{
    const double *p = uv+2*(size_t)f[0], *q = uv+2*(size_t)f[1], *r = uv+2*(size_t)f[2];
    const double *a2 = trial+2*(size_t)f[0], *b2 = trial+2*(size_t)f[1], *c2 = trial+2*(size_t)f[2];
    double x = q[0]-p[0], y = q[1]-p[1], u = r[0]-p[0], v = r[1]-p[1];
    double dx = (b2[0]-a2[0])-x, dy = (b2[1]-a2[1])-y, du = (c2[0]-a2[0])-u, dv = (c2[1]-a2[1])-v;
    double c = x*v-y*u, a = dx*dv-dy*du, b = x*dv+dx*v-y*du-dy*u, root = 1.25;
    if (c < 0) { a = -a; b = -b; c = -c; }
    if (fabs(a) < 1e-300) { if (b < 0) root = fmin(root, -c/b); }
    else {
        double disc = b*b-4*a*c;
        if (disc >= 0) {
            double q2 = -.5*(b+(b >= 0 ? 1 : -1)*sqrt(disc));
            double r1 = q2/a, r2 = q2 != 0 ? c/q2 : INFINITY;
            if (r1 > 0) root = fmin(root, r1);
            if (r2 > 0) root = fmin(root, r2);
        }
    }
    return fmin(1, .8*root);
}

static double agj_fine_det(const double *uv, const int32_t *f, double *tolerance)
{
    const double *a = uv+2*(size_t)f[0], *b = uv+2*(size_t)f[1], *c = uv+2*(size_t)f[2];
    double x = b[0]-a[0], y = b[1]-a[1], u = c[0]-a[0], v = c[1]-a[1];
    double scale = fmax(fmax(fabs(a[0]), fabs(a[1])), fmax(fmax(fabs(b[0]), fabs(b[1])), fmax(fabs(c[0]), fabs(c[1]))));
    *tolerance = 64*DBL_EPSILON*(fabs(x*v)+fabs(y*u)+scale*(fabs(x)+fabs(y)+fabs(u)+fabs(v)));
    return x*v-y*u;
}

/* (2026-10-29, relax pilot) the RECOVERED STRAIN.  A face's own Jacobian measures its triangle's shape as much as the
 * material: a needle's singular values are its vertices' noise over a tiny height, and any smooth re-flattening moves them
 * out of any band (C4 2026-10-29: the source faces failing after the transfer was made continuous had a median aspect 10.8,
 * p90 49).  At each vertex the strain is recovered from its incident faces instead (superconvergent patch recovery,
 * Zienkiewicz-Zhu): the area-weighted mean of their maps from 3-D to the layout, read in the vertex's tangent plane; a
 * needle's area gives it no say.  A vertex whose faces hold under ASM_RELAX_STRAIN_MIN_AREA carries no material to measure. */
static void agj_face_map(const double *uv, const int32_t *f, const float *xyz, const AsmMetricFace *r, double m[6])
{
    /* m [2 x 3] row-major: the face's affine map from 3-D vectors in its plane to layout vectors */
    double u = uv[2*(size_t)f[0]], v = uv[2*(size_t)f[0]+1];
    double a = (uv[2*(size_t)f[1]]-u)/r->length, c = (uv[2*(size_t)f[1]+1]-v)/r->length;
    double b = (uv[2*(size_t)f[2]]-u-r->along*a)/r->height, d = (uv[2*(size_t)f[2]+1]-v-r->along*c)/r->height;
    double ex[3], ey[3];
    for (int q = 0; q < 3; q++) {
        ex[q] = ((double)xyz[3*(size_t)f[1]+(size_t)q]-xyz[3*(size_t)f[0]+(size_t)q])/r->length;
        ey[q] = ((double)xyz[3*(size_t)f[2]+(size_t)q]-xyz[3*(size_t)f[0]+(size_t)q]-r->along*ex[q])/r->height;
    }
    for (int q = 0; q < 3; q++) { m[q] = a*ex[q]+b*ey[q]; m[3+q] = c*ex[q]+d*ey[q]; }
}

/* the singular values of a 2 x 2 map */
static void agj_sv2(double a, double b, double c, double d, double *lo, double *hi)
{
    *hi = .5*(hypot(a+d,c-b)+hypot(a-d,c+b));
    *lo = *hi > 0 ? fabs(a*d-b*c)/ *hi : 0;
}

static VES_THREAD_LOCAL double *agj_strain_buf;
static VES_THREAD_LOCAL size_t agj_strain_cap;

static int agj_fine_check_recovered(const AsmChart *ch, const double *trial, int mirror, AgjFineStats *stats)
{
    if (!ch->placed_uv) return 0;
    double signed_area = 0;
    for (size_t t = 0; t < ch->nf; t++) {
        const int32_t *f = ch->faces+3*t; double tol = 0, d = agj_fine_det(ch->placed_uv, f, &tol);
        if (!isfinite(d) || fabs(d) <= tol) continue;
        const float *a = ch->xyz+3*(size_t)f[0], *b = ch->xyz+3*(size_t)f[1], *c = ch->xyz+3*(size_t)f[2];
        double x[3], y[3], cr[3];
        for (int q = 0; q < 3; q++) { x[q] = (double)b[q]-a[q]; y[q] = (double)c[q]-a[q]; }
        for (int q = 0; q < 3; q++) cr[q] = x[(q+1)%3]*y[(q+2)%3]-x[(q+2)%3]*y[(q+1)%3];
        signed_area += copysign(sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]), d);
    }
    double orientation = signed_area < 0 ? -1 : 1, after_orientation = mirror ? -orientation : orientation;
    size_t need = 16*(ch->nv ? ch->nv : 1);           /* per vertex: two 2 x 3 maps (12), the area (1), a normal (3) */
    if (need > agj_strain_cap) {
        double *nb = realloc(agj_strain_buf, need*sizeof *nb);
        if (!nb) { stats->metric_invalid++; return 1; }
        agj_strain_buf = nb; agj_strain_cap = need;
    }
    double *m0 = agj_strain_buf, *m1 = m0+6*ch->nv, *wa = m1+6*ch->nv, *nrm = wa+ch->nv;
    memset(agj_strain_buf, 0, need*sizeof *agj_strain_buf);
    size_t bad = 0; double area = 0, within10_before = 0, within10_after = 0;
    for (size_t v = 0; v < ch->nv; v++) if (!isfinite(trial[2*v]) || !isfinite(trial[2*v+1])) { stats->nonfinite++; bad++; }
    for (size_t t = 0; t < ch->nf; t++) {
        const int32_t *f = ch->faces+3*t; double tol0 = 0, tol1 = 0;
        double d0 = agj_fine_det(ch->placed_uv, f, &tol0), d1 = agj_fine_det(trial, f, &tol1);
        int before = !(isfinite(d0) && orientation*d0 > tol0);
        int after = !(isfinite(d1) && after_orientation*d1 > tol1);
        stats->faces++; stats->bad_before += before; stats->bad_after += after;
        if (!mirror && !before && isfinite(d1)) {
            double step = agj_fine_face_step(ch->placed_uv, trial, f);
            if (step < 1 && (!stats->limited || step < stats->step)) { stats->step = step; stats->limited = 1; }
        }
        if (!before && after) { stats->new_bad++; bad++; }
        AsmChart triangle = *ch; AsmMetricFace ref; double lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
        triangle.faces = (int32_t *)f; triangle.nf = 1;
        if (AsmMetric_prepare(&triangle,&ref) != 0) continue;
        int valid0 = agj_fine_sigma(ch->placed_uv,f,&ref,&lo0,&hi0), valid1 = agj_fine_sigma(trial,f,&ref,&lo1,&hi1);
        area += ref.area;                                     /* the chart certificate: area-weighted, as before */
        if (valid0 && !before && AsmMetric_within10(lo0,hi0)) within10_before += ref.area;
        if (valid1 && !after && AsmMetric_within10(lo1,hi1)) within10_after += ref.area;
        double fm0[6], fm1[6], cr[3], e1[3], e2[3];
        agj_face_map(ch->placed_uv, f, ch->xyz, &ref, fm0); agj_face_map(trial, f, ch->xyz, &ref, fm1);
        for (int q = 0; q < 3; q++) {
            e1[q] = (double)ch->xyz[3*(size_t)f[1]+(size_t)q]-ch->xyz[3*(size_t)f[0]+(size_t)q];
            e2[q] = (double)ch->xyz[3*(size_t)f[2]+(size_t)q]-ch->xyz[3*(size_t)f[0]+(size_t)q];
        }
        for (int q = 0; q < 3; q++) cr[q] = e1[(q+1)%3]*e2[(q+2)%3]-e1[(q+2)%3]*e2[(q+1)%3];
        for (int k = 0; k < 3; k++) {
            size_t v = (size_t)f[k];
            for (int q = 0; q < 6; q++) { m0[6*v+(size_t)q] += ref.area*fm0[q]; m1[6*v+(size_t)q] += ref.area*fm1[q]; }
            for (int q = 0; q < 3; q++) nrm[3*v+(size_t)q] += cr[q];
            wa[v] += ref.area;
        }
    }
    for (size_t v = 0; v < ch->nv; v++) {
        if (!(wa[v] >= ASM_RELAX_STRAIN_MIN_AREA)) continue;  /* no material to measure here */
        double n[3] = {nrm[3*v], nrm[3*v+1], nrm[3*v+2]}, nl = sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
        if (!(nl > 0)) continue;
        for (int q = 0; q < 3; q++) n[q] /= nl;
        double ax[3] = {fabs(n[0]) < .9 ? 1 : 0, fabs(n[0]) < .9 ? 0 : 1, 0}, t1[3], t2[3];
        t1[0] = n[1]*ax[2]-n[2]*ax[1]; t1[1] = n[2]*ax[0]-n[0]*ax[2]; t1[2] = n[0]*ax[1]-n[1]*ax[0];
        double tl = sqrt(t1[0]*t1[0]+t1[1]*t1[1]+t1[2]*t1[2]); for (int q = 0; q < 3; q++) t1[q] /= tl;
        t2[0] = n[1]*t1[2]-n[2]*t1[1]; t2[1] = n[2]*t1[0]-n[0]*t1[2]; t2[2] = n[0]*t1[1]-n[1]*t1[0];
        const double *a0 = m0+6*v, *a1 = m1+6*v; double J0[4] = {0, 0, 0, 0}, J1[4] = {0, 0, 0, 0};
        for (int q = 0; q < 3; q++) {
            J0[0] += a0[q]*t1[q]; J0[1] += a0[q]*t2[q]; J0[2] += a0[3+q]*t1[q]; J0[3] += a0[3+q]*t2[q];
            J1[0] += a1[q]*t1[q]; J1[1] += a1[q]*t2[q]; J1[2] += a1[3+q]*t1[q]; J1[3] += a1[3+q]*t2[q];
        }
        double lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
        for (int q = 0; q < 4; q++) { J0[q] /= wa[v]; J1[q] /= wa[v]; }
        agj_sv2(J0[0], J0[1], J0[2], J0[3], &lo0, &hi0); agj_sv2(J1[0], J1[1], J1[2], J1[3], &lo1, &hi1);
        int valid0 = isfinite(lo0) && isfinite(hi0) && lo0 > 0, valid1 = isfinite(lo1) && isfinite(hi1) && lo1 > 0;
        int metric0 = valid0 && AsmMetric_within25(lo0,hi0), metric1 = valid1 && AsmMetric_within25(lo1,hi1);
        stats->metric_bad_before += !metric0; stats->metric_bad_after += !metric1;
        if (!valid0 && !metric1) { stats->metric_invalid++; bad++; }
        else if (metric0 && !metric1) { stats->metric_new_bad++; bad++; }
        else if (valid0 && !AsmMetric_face_preserved(lo0,hi0,lo1,hi1)) { stats->metric_worsened++; bad++; }
    }
    if (area > 0) {
        double roundoff = 32*DBL_EPSILON*area;
        stats->charts++;
        stats->charts_bad_before += within10_before+roundoff < ASM_CHART_WITHIN10_MIN_FRACTION*area;
        stats->charts_bad_after += within10_after+roundoff < ASM_CHART_WITHIN10_MIN_FRACTION*area;
        if (within10_after+roundoff < fmin(ASM_CHART_WITHIN10_MIN_FRACTION*area,within10_before)) { stats->charts_regressed++; bad++; }
    }
    return bad != 0 || stats->limited;
}

static int agj_fine_check(const AsmChart *ch, const double *trial, int mirror, AgjFineStats *stats)
{
    if (agj_relax_level) return agj_fine_check_recovered(ch, trial, mirror, stats);   /* (relax pilot) */
    if (!ch->placed_uv) return 0;
    double signed_area = 0;
    for (size_t t = 0; t < ch->nf; t++) {
        const int32_t *f = ch->faces+3*t; double tol = 0, d = agj_fine_det(ch->placed_uv, f, &tol);
        if (!isfinite(d) || fabs(d) <= tol) continue;
        const float *a = ch->xyz+3*(size_t)f[0], *b = ch->xyz+3*(size_t)f[1], *c = ch->xyz+3*(size_t)f[2];
        double x[3], y[3], cr[3];
        for (int q = 0; q < 3; q++) { x[q] = (double)b[q]-a[q]; y[q] = (double)c[q]-a[q]; }
        for (int q = 0; q < 3; q++) cr[q] = x[(q+1)%3]*y[(q+2)%3]-x[(q+2)%3]*y[(q+1)%3];
        signed_area += copysign(sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]), d);
    }
    double orientation = signed_area < 0 ? -1 : 1, after_orientation = mirror ? -orientation : orientation;
    size_t bad = 0; double area = 0, within10_before = 0, within10_after = 0;
    for (size_t v = 0; v < ch->nv; v++) if (!isfinite(trial[2*v]) || !isfinite(trial[2*v+1])) { stats->nonfinite++; bad++; }
    for (size_t t = 0; t < ch->nf; t++) {
        const int32_t *f = ch->faces+3*t; double tol0 = 0, tol1 = 0;
        double d0 = agj_fine_det(ch->placed_uv, f, &tol0), d1 = agj_fine_det(trial, f, &tol1);
        int before = !(isfinite(d0) && orientation*d0 > tol0);
        int after = !(isfinite(d1) && after_orientation*d1 > tol1);
        stats->faces++; stats->bad_before += before; stats->bad_after += after;
        AsmChart triangle = *ch; AsmMetricFace ref; double lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
        triangle.faces = (int32_t *)f; triangle.nf = 1;
        int reference_ok = AsmMetric_prepare(&triangle,&ref) == 0;
        int valid0 = reference_ok && agj_fine_sigma(ch->placed_uv,f,&ref,&lo0,&hi0);
        int valid1 = reference_ok && agj_fine_sigma(trial,f,&ref,&lo1,&hi1);
        int metric0 = valid0 && AsmMetric_within25(lo0,hi0), metric1 = valid1 && AsmMetric_within25(lo1,hi1);
        if (reference_ok) {
            area += ref.area;
            if (valid0 && !before && AsmMetric_within10(lo0,hi0)) within10_before += ref.area;
            if (valid1 && !after && AsmMetric_within10(lo1,hi1)) within10_after += ref.area;
        }
        stats->metric_bad_before += !metric0; stats->metric_bad_after += !metric1;
        if (!reference_ok || (!valid0 && !metric1)) { stats->metric_invalid++; bad++; }
        else if (metric0 && !metric1) { stats->metric_new_bad++; bad++; }
        else if (valid0 && !AsmMetric_face_preserved(lo0,hi0,lo1,hi1)) { stats->metric_worsened++; bad++; }
        if (!mirror && !before && isfinite(d1)) {
            double step = agj_fine_face_step(ch->placed_uv, trial, f);
            if (step < 1 && (!stats->limited || step < stats->step)) { stats->step = step; stats->limited = 1; }
        }
        if (!before && after) { stats->new_bad++; bad++; }
    }
    if (area > 0) {
        double roundoff = 32*DBL_EPSILON*area;
        stats->charts++;
        stats->charts_bad_before += within10_before+roundoff < ASM_CHART_WITHIN10_MIN_FRACTION*area;
        stats->charts_bad_after += within10_after+roundoff < ASM_CHART_WITHIN10_MIN_FRACTION*area;
        /* The canonical chart certificate is independent of every face's 25%
         * ceiling. An already-bad chart has no free area-loss budget. */
        if (within10_after+roundoff < fmin(ASM_CHART_WITHIN10_MIN_FRACTION*area,within10_before)) {
            stats->charts_regressed++; bad++;
        }
    }
    return bad != 0 || stats->limited;
}

static int agj_fine_report(const char *phase, int32_t group, const AgjFineStats *s)
{
    int failed = agj_fine_failed(s);
    if (failed) {
#pragma omp critical(agj_fine_log)
        fprintf(stderr, "[fine transfer] %s group %d: %zu source faces, bad %zu -> %zu, %zu new, %zu nonfinite, path limited %d; "
                "metric outside25 %zu -> %zu, %zu new, %zu worsened, %zu invalid; charts below90%%within10 %zu -> %zu, %zu regressed; "
                "required seams %zu, bad %zu -> %zu, %zu regressed, %zu unmeasured, %zu external; %s\n",
                phase, (int)group, s->faces, s->bad_before, s->bad_after, s->new_bad, s->nonfinite, s->limited,
                s->metric_bad_before,s->metric_bad_after,s->metric_new_bad,s->metric_worsened,s->metric_invalid,
                s->charts_bad_before,s->charts_bad_after,s->charts_regressed,
                s->seams,s->seams_bad_before,s->seams_bad_after,s->seams_regressed,s->seams_unmeasured,s->seams_external,
                ASM_GJ_FINE_TRANSFER_GUARD ? "refused" : "audit only");
    }
    return ASM_GJ_FINE_TRANSFER_GUARD && failed;
}

/* (2026-10-28, relax pilot; analysis only) VESUVIUS_FINE_WITNESS=<path>: each source face agj_fine_check counts against a
 * transfer attempt -- flags 1 reversed, 2 left the 25% band, 4 worsened an old bad face, 8 invalid -- with its rest shape,
 * singular values before / after, each vertex's transfer branch (agj_solid_disp_b) and the largest displacement difference
 * across an edge relative to the edge's layout length; 'C' rows: the chart certificates that regressed.  The same per-face
 * tests as agj_fine_check, which stays the one that decides. */
static FILE *agj_witness_fp;
static int agj_witness_state = -1;
static int agj_witness_round = -1;           /* the rows' round (agj_relax_set) */
static FILE *agj_fine_witness_file(void)
{
    FILE *f = NULL;
#pragma omp critical(agj_fine_witness)
    {
        if (agj_witness_state < 0) {
            const char *path = getenv("VESUVIUS_FINE_WITNESS");
            agj_witness_fp = path && *path ? fopen(path, "w") : NULL;
            if (agj_witness_fp)
                fprintf(agj_witness_fp, "kind,group,chart,face,attempt,share,flags,area,edge_min,edge_max,lo0,hi0,lo1,hi1,"
                                        "branch0,branch1,branch2,ddiff_rel,dmax,chart_faces,within10_before,within10_after,round\n");
            agj_witness_state = agj_witness_fp != NULL;
        }
        f = agj_witness_state > 0 ? agj_witness_fp : NULL;
    }
    return f;
}

static void agj_fine_witness(FILE *wf, const AsmChart *ch, size_t chart, const double *trial, const uint8_t *branch,
                             const double *disp, int32_t g, int attempt, double share)
{
    if (!wf || !ch->placed_uv) return;
    double signed_area = 0;
    for (size_t t = 0; t < ch->nf; t++) {
        const int32_t *f = ch->faces+3*t; double tol = 0, d = agj_fine_det(ch->placed_uv, f, &tol);
        if (!isfinite(d) || fabs(d) <= tol) continue;
        const float *a = ch->xyz+3*(size_t)f[0], *b = ch->xyz+3*(size_t)f[1], *c = ch->xyz+3*(size_t)f[2];
        double x[3], y[3], cr[3];
        for (int q = 0; q < 3; q++) { x[q] = (double)b[q]-a[q]; y[q] = (double)c[q]-a[q]; }
        for (int q = 0; q < 3; q++) cr[q] = x[(q+1)%3]*y[(q+2)%3]-x[(q+2)%3]*y[(q+1)%3];
        signed_area += copysign(sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]), d);
    }
    double orientation = signed_area < 0 ? -1 : 1, area = 0, w10b = 0, w10a = 0;
    for (size_t t = 0; t < ch->nf; t++) {
        const int32_t *f = ch->faces+3*t; double tol0 = 0, tol1 = 0;
        double d0 = agj_fine_det(ch->placed_uv, f, &tol0), d1 = agj_fine_det(trial, f, &tol1);
        int before = !(isfinite(d0) && orientation*d0 > tol0), after = !(isfinite(d1) && orientation*d1 > tol1);
        AsmChart triangle = *ch; AsmMetricFace ref; double lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
        triangle.faces = (int32_t *)f; triangle.nf = 1;
        int reference_ok = AsmMetric_prepare(&triangle,&ref) == 0;
        int valid0 = reference_ok && agj_fine_sigma(ch->placed_uv,f,&ref,&lo0,&hi0);
        int valid1 = reference_ok && agj_fine_sigma(trial,f,&ref,&lo1,&hi1);
        int metric0 = valid0 && AsmMetric_within25(lo0,hi0), metric1 = valid1 && AsmMetric_within25(lo1,hi1), flags = 0;
        if (reference_ok) {
            area += ref.area;
            if (valid0 && !before && AsmMetric_within10(lo0,hi0)) w10b += ref.area;
            if (valid1 && !after && AsmMetric_within10(lo1,hi1)) w10a += ref.area;
        }
        if (!reference_ok || (!valid0 && !metric1)) flags |= 8;
        else if (metric0 && !metric1) flags |= 2;
        else if (valid0 && !AsmMetric_face_preserved(lo0,hi0,lo1,hi1)) flags |= 4;
        if (!before && after) flags |= 1;
        if (!flags) continue;
        double emin = INFINITY, emax = 0, ddiff = 0, dmax = 0;
        for (int e = 0; e < 3; e++) {
            size_t p = (size_t)f[e], q = (size_t)f[(e+1)%3]; double l3 = 0;
            for (int k = 0; k < 3; k++) { double s = (double)ch->xyz[3*p+(size_t)k]-ch->xyz[3*q+(size_t)k]; l3 += s*s; }
            l3 = sqrt(l3); emin = fmin(emin, l3); emax = fmax(emax, l3);
            double luv = hypot(ch->placed_uv[2*p]-ch->placed_uv[2*q], ch->placed_uv[2*p+1]-ch->placed_uv[2*q+1]);
            double dd = hypot(disp[2*p]-disp[2*q], disp[2*p+1]-disp[2*q+1]);
            if (luv > 0) ddiff = fmax(ddiff, dd/luv);
            dmax = fmax(dmax, hypot(disp[2*p], disp[2*p+1]));
        }
#pragma omp critical(agj_fine_witness)
        fprintf(wf, "F,%d,%zu,%zu,%d,%.6g,%d,%.6g,%.6g,%.6g,%.9g,%.9g,%.9g,%.9g,%d,%d,%d,%.6g,%.6g,%zu,,,%d\n", (int)g, chart, t, attempt,
                share, flags, reference_ok ? ref.area : -1.0, emin, emax, lo0, hi0, lo1, hi1, branch[f[0]], branch[f[1]], branch[f[2]],
                ddiff, dmax, ch->nf, agj_witness_round);
    }
    if (area > 0) {
        double roundoff = 32*DBL_EPSILON*area;
        if (w10a+roundoff < fmin(ASM_CHART_WITHIN10_MIN_FRACTION*area, w10b)) {
#pragma omp critical(agj_fine_witness)
            fprintf(wf, "C,%d,%zu,,%d,%.6g,,%.6g,,,,,,,,,,,,%zu,%.9g,%.9g,%d\n", (int)g, chart, attempt, share, area, ch->nf, w10b/area, w10a/area,
                    agj_witness_round);
        }
    }
}

/* One transaction's immutable source witnesses. Include all required neighbors,
 * even if they belong to another group; local field omission must not hide a
 * touching obligation. Passing required seams already define indivisible grow
 * groups. An old-invalid cross-group requirement is eligible only in a joint
 * transaction owning both ends: a parallel neighbor may otherwise change after
 * a trial measures it. Decide that from immutable membership, before reading UVs.
 * Only UVs of the proposed source charts are overwritten.
 * The context and its copied UVs live in the caller's transaction arena. */
typedef struct AgjFineSeams {
    AsmField *field;
    AsmSeamMeasure *before;
    uint8_t *affected;
    size_t invalid, external;
} AgjFineSeams;

static void agj_fine_seams_new(Arena_T arena, const AsmRun *run, size_t n_source,
                              const size_t *one, size_t n_one, const size_t *two, size_t n_two, AgjFineSeams *out)
{
    memset(out,0,sizeof *out);
    if (!run->n_rels) return;
    size_t nc = run->n_charts;
    uint8_t *changed = ARENA_CALLOC(arena,nc ? nc : 1,1), *member = ARENA_CALLOC(arena,nc ? nc : 1,1);
    for (size_t k = 0; k < n_one; k++) if (one[k] < n_source && one[k] < nc) changed[one[k]] = member[one[k]] = 1;
    for (size_t k = 0; k < n_two; k++) if (two[k] < n_source && two[k] < nc) changed[two[k]] = member[two[k]] = 1;
    size_t wanted = 0;
    for (size_t i = 0; i < run->n_rels; i++) {
        const AsmRelation *r = run->rels+i;
        if (!AsmField_relation_required(r)) continue;
        int a = r->a >= 0 && (size_t)r->a < nc, b = r->b >= 0 && (size_t)r->b < nc;
        if (!(a && changed[r->a]) && !(b && changed[r->b])) continue;
        wanted++;
        if (!a || !b || (size_t)r->a >= n_source || (size_t)r->b >= n_source) { out->invalid++; continue; }
        if (!changed[r->a] || !changed[r->b]) out->external++;
        member[r->a] = member[r->b] = 1;
    }
    if (!wanted || out->invalid || out->external) return;
    AsmField *f = AsmField_new_local_seams(arena,run,member);
    if (!f) { out->invalid++; return; }
    out->field = f;
    out->before = ARENA_CALLOC(arena,f->n_seams ? f->n_seams : 1,sizeof *out->before);
    out->affected = ARENA_CALLOC(arena,f->n_seams ? f->n_seams : 1,1);
    size_t found = 0;
    for (size_t i = 0; i < f->n_seams; i++) {
        const AsmFieldSeam *s = f->seams+i;
        if (!s->required || (!changed[s->a] && !changed[s->b])) continue;
        out->affected[i] = 1; found++;
        AsmField_seam(f,i,f->uv,out->before+i);
    }
    if (found != wanted) out->invalid++;
}

static void agj_fine_seams_chart(AgjFineSeams *s, size_t chart, const double *trial, size_t nv)
{
    if (!s || !s->field) return;
    size_t base = s->field->vertex_offset[chart];
    if (base == SIZE_MAX || nv > s->field->nv-base) { s->invalid++; return; }
    memcpy(s->field->uv+2*base,trial,2*nv*sizeof *trial);
}

static void agj_fine_seams_check(const AgjFineSeams *s, AgjFineStats *stats)
{
    if (!s) return;
    stats->seams_unmeasured += s->invalid;
    stats->seams_external += s->external;
    if (!s->field) return;
    const AsmField *f = s->field;
    for (size_t i = 0; i < f->n_seams; i++) if (s->affected[i]) {
        const AsmFieldSeam *seam = f->seams+i; const AsmSeamMeasure *before = s->before+i; AsmSeamMeasure after;
        AsmField_seam(f,i,f->uv,&after);
        stats->seams++; stats->seams_bad_before += !before->pass; stats->seams_bad_after += !after.pass;
        if (!seam->complete || !seam->parity || !seam->source_run || before->invalid || !before->observations ||
            !(before->mass > 0) || !isfinite(before->rms)) { stats->seams_unmeasured++; continue; }
        double mass_tol = 32*DBL_EPSILON*before->mass;
        if ((before->pass && !after.pass) || after.invalid > before->invalid || !isfinite(after.rms) ||
            (!before->pass && (after.rms > before->rms+1e-9 || after.support+mass_tol < before->support)))
            stats->seams_regressed++;
    }
}

/* ---- (2026-11-01, PHerc0358 fragmentation; flex2) the whole join's FINE POLISH (pipeline_constants.h ASM_GJ_FINE_POLISH) ----
 * A whole join re-flattens both groups on coarse proxies and moves every source vertex by the sampled displacement field.
 * Where that field bends a few source faces out of agj_fine_check's tests, the polish re-solves those faces' neighbourhood
 * by SLIM with its rim pinned at the transfer, instead of the join being refused for them.  The check then judges the
 * polished chart exactly as before; the moved vertices go to the proxy's override table, which the contact transaction
 * (agj_contact_group) and the commit (the merge step) apply after the same field, so all three see one layout. */
static int agj_fine_polish_on = ASM_GJ_FINE_POLISH;       /* VESUVIUS_GJ_FINE_POLISH, read once per grow-join run */
typedef struct AgjPolishTally {
    size_t charts, polished, unpolishable, slim_refused, reverted, too_large, target_faces, patch_faces, free_vertices, moved;
    size_t untangled, untangle_failed;                     /* (flex3) patches with reversed faces: progressive embedding */
    double seconds;
} AgjPolishTally;
static AgjPolishTally agj_polish_tally;                   /* this round's (omp critical agj_polish); the round loop prints it */

static void agj_fine_stats_add(AgjFineStats *d, const AgjFineStats *s)
{
    d->faces += s->faces; d->bad_before += s->bad_before; d->bad_after += s->bad_after; d->new_bad += s->new_bad;
    d->nonfinite += s->nonfinite; d->metric_bad_before += s->metric_bad_before; d->metric_bad_after += s->metric_bad_after;
    d->metric_new_bad += s->metric_new_bad; d->metric_worsened += s->metric_worsened; d->metric_invalid += s->metric_invalid;
    d->charts += s->charts; d->charts_bad_before += s->charts_bad_before; d->charts_bad_after += s->charts_bad_after;
    d->charts_regressed += s->charts_regressed; d->seams += s->seams; d->seams_bad_before += s->seams_bad_before;
    d->seams_bad_after += s->seams_bad_after; d->seams_regressed += s->seams_regressed; d->seams_unmeasured += s->seams_unmeasured;
    d->seams_external += s->seams_external;
    if (s->limited && (!d->limited || s->step < d->step)) { d->step = s->step; d->limited = 1; }
}

/* the orientation agj_fine_check reads a chart's layout in: the sign of its faces' 3-D areas signed by the layout */
static double agj_fine_orientation(const AsmChart *ch)
{
    double signed_area = 0;
    for (size_t t = 0; t < ch->nf; t++) {
        const int32_t *f = ch->faces+3*t; double tol = 0, d = agj_fine_det(ch->placed_uv, f, &tol);
        if (!isfinite(d) || fabs(d) <= tol) continue;
        const float *a = ch->xyz+3*(size_t)f[0], *b = ch->xyz+3*(size_t)f[1], *c = ch->xyz+3*(size_t)f[2];
        double x[3], y[3], cr[3];
        for (int q = 0; q < 3; q++) { x[q] = (double)b[q]-a[q]; y[q] = (double)c[q]-a[q]; }
        for (int q = 0; q < 3; q++) cr[q] = x[(q+1)%3]*y[(q+2)%3]-x[(q+2)%3]*y[(q+1)%3];
        signed_area += copysign(sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]), d);
    }
    return signed_area < 0 ? -1 : 1;
}

/* agj_fine_check's per-face tests (strict, unreflected) as flags: 1 reversed, 2 left the 25% band, 4 an already-bad face
 * worsened, 8 invalid (beyond any polish), 16 within10 before but not after; *area the face's 3-D area (0 without a
 * reference), *w10b / *w10a whether it counts toward the chart certificate before / after */
static int agj_fine_face_flags(const AsmChart *ch, const double *trial, size_t t, double orientation, double *area, int *w10b, int *w10a)
{
    const int32_t *f = ch->faces+3*t; double tol0 = 0, tol1 = 0;
    double d0 = agj_fine_det(ch->placed_uv, f, &tol0), d1 = agj_fine_det(trial, f, &tol1);
    int before = !(isfinite(d0) && orientation*d0 > tol0), after = !(isfinite(d1) && orientation*d1 > tol1), flags = 0;
    *area = 0; *w10b = *w10a = 0;
    if (!before && after) flags |= 1;
    AsmChart triangle = *ch; AsmMetricFace ref; double lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
    triangle.faces = (int32_t *)f; triangle.nf = 1;
    if (AsmMetric_prepare(&triangle, &ref) != 0) return flags | 8;
    int valid0 = agj_fine_sigma(ch->placed_uv, f, &ref, &lo0, &hi0), valid1 = agj_fine_sigma(trial, f, &ref, &lo1, &hi1);
    int metric0 = valid0 && AsmMetric_within25(lo0, hi0), metric1 = valid1 && AsmMetric_within25(lo1, hi1);
    *area = ref.area;
    *w10b = valid0 && !before && AsmMetric_within10(lo0, hi0);
    *w10a = valid1 && !after && AsmMetric_within10(lo1, hi1);
    if (!valid0 && !metric1) flags |= 8;
    else if (metric0 && !metric1) flags |= 2;
    else if (valid0 && !AsmMetric_face_preserved(lo0, hi0, lo1, hi1)) flags |= 4;
    if (*w10b && !*w10a) flags |= 16;
    return flags;
}

static int agj_ovr_cmp(const void *x, const void *y)
{
    const AgjFineOvr *a = x, *b = y;
    return a->chart != b->chart ? (a->chart > b->chart)-(a->chart < b->chart) : (a->vertex > b->vertex)-(a->vertex < b->vertex);
}

/* the override table's positions for one chart over uv [2 nv] (the transfer's result); nothing without a table */
static void agj_fine_ovr_apply(const AgjProxy *px, size_t chart, double *uv)
{
    if (!px || !px->n_ovr) return;
    size_t lo = 0, hi = px->n_ovr;
    while (lo < hi) { size_t mid = lo+(hi-lo)/2; if ((size_t)px->ovr[mid].chart < chart) lo = mid+1; else hi = mid; }
    for (; lo < px->n_ovr && (size_t)px->ovr[lo].chart == chart; lo++) {
        uv[2*(size_t)px->ovr[lo].vertex] = px->ovr[lo].u; uv[2*(size_t)px->ovr[lo].vertex+1] = px->ovr[lo].v;
    }
}

static void agj_polish_tally_add(AgjPolishTally *a, const AgjPolishTally *tl)
{
#pragma omp critical(agj_polish)
    {
        a->charts += tl->charts; a->polished += tl->polished; a->unpolishable += tl->unpolishable; a->slim_refused += tl->slim_refused;
        a->reverted += tl->reverted; a->too_large += tl->too_large; a->target_faces += tl->target_faces; a->patch_faces += tl->patch_faces;
        a->free_vertices += tl->free_vertices; a->moved += tl->moved; a->seconds += tl->seconds;
        a->untangled += tl->untangled; a->untangle_failed += tl->untangle_failed;
    }
}

/* (2026-11-02, flex4) the patch core of every polish: tgt[nf] marks the target faces of chart ch (its xyz the 3-D rest, its
 * faces); trial [2 nv] in/out, wound `orientation` (+1 / -1).  The patch: the targets' vertices and ASM_GJ_FINE_POLISH_RINGS
 * vertex rings around them (the outer ring pinned), its faces those with a free vertex.  (flex3) A patch holding reversed or
 * crushed faces is first made injective by progressive embedding (Shen et al. 2019, ProgEmbed_repair: local collapses and
 * re-insertions with the rim fixed); one it cannot repair is left to the check.  Then SLIM (symmetric Dirichlet on the 3-D
 * rest).  The moved vertices go to px's table (chart id `chart`).  Returns the vertices moved (0: the trial is unchanged),
 * -1 on allocation failure (the trial unchanged); tl records the outcome. */
static long agj_patch_polish(Arena_T arena, const AsmChart *ch, const uint8_t *tgt, double orientation, double *trial, size_t chart,
                             AgjProxy *px, AgjPolishTally *tl)
{
    const size_t nf = ch->nf, nv = ch->nv; const int R = ASM_GJ_FINE_POLISH_RINGS; long moved = 0;
    Arena_Mark mark = Arena_save(arena);
    for (int z = 0; z < 1; z++) {                                  /* one pass; break = give up with the trial unchanged */
        /* the rings: 0 = a target's vertices; ring r+1 = the other vertices of the faces at ring r */
        uint8_t *ring = ARENA_ALLOC(arena, nv); memset(ring, 255, nv);
        size_t *vs = ARENA_CALLOC(arena, nv+1, sizeof *vs);
        for (size_t t = 0; t < 3*nf; t++) vs[(size_t)ch->faces[t]+1]++;
        for (size_t v = 0; v < nv; v++) vs[v+1] += vs[v];
        size_t *vf = ARENA_ALLOC(arena, (3*nf ? 3*nf : 1)*sizeof *vf), *fill = ARENA_ALLOC(arena, nv*sizeof *fill);
        memcpy(fill, vs, nv*sizeof *fill);
        for (size_t t = 0; t < nf; t++) for (int q = 0; q < 3; q++) vf[fill[ch->faces[3*t+(size_t)q]]++] = t;
        for (size_t t = 0; t < nf; t++)
            if (tgt[t]) { tl->target_faces++; for (int q = 0; q < 3; q++) ring[ch->faces[3*t+(size_t)q]] = 0; }
        for (int r = 0; r < R; r++)
            for (size_t v = 0; v < nv; v++) if (ring[v] == r)
                for (size_t k = vs[v]; k < vs[v+1]; k++) for (int q = 0; q < 3; q++) {
                    int32_t w = ch->faces[3*vf[k]+(size_t)q];
                    if (ring[w] == 255) ring[w] = (uint8_t)(r+1);
                }
        /* the patch: faces with a free vertex (ring < R); its vertices dense in chart order (deterministic) */
        int32_t *lid = ARENA_ALLOC(arena, nv*sizeof *lid);
        for (size_t v = 0; v < nv; v++) lid[v] = -1;
        size_t npf = 0, np = 0;
        for (size_t t = 0; t < nf; t++) {
            const int32_t *f = ch->faces+3*t;
            if (ring[f[0]] < R || ring[f[1]] < R || ring[f[2]] < R) { npf++; for (int q = 0; q < 3; q++) lid[f[q]] = 0; }
        }
        if (!npf) break;
        if (npf > ASM_GJ_FINE_POLISH_MAX_FACES) { tl->too_large = 1; break; }
        for (size_t v = 0; v < nv; v++) if (!lid[v]) lid[v] = (int32_t)np++;
        float *pv = ARENA_ALLOC(arena, 3*np*sizeof *pv); double *uin = ARENA_ALLOC(arena, 2*np*sizeof *uin);
        double *uout = ARENA_ALLOC(arena, 2*np*sizeof *uout); uint8_t *fixed = ARENA_ALLOC(arena, np);
        int32_t *pf = ARENA_ALLOC(arena, 3*npf*sizeof *pf); size_t *gid = ARENA_ALLOC(arena, np*sizeof *gid);
        for (size_t v = 0; v < nv; v++) if (lid[v] >= 0) {
            size_t l = (size_t)lid[v]; gid[l] = v;
            for (int q = 0; q < 3; q++) pv[3*l+(size_t)q] = ch->xyz[3*v+(size_t)q];
            /* SLIM normalizes a negatively wound component by reflecting v and returns it so: reflect it here, and back */
            uin[2*l] = trial[2*v]; uin[2*l+1] = orientation < 0 ? -trial[2*v+1] : trial[2*v+1];
            fixed[l] = (uint8_t)(ring[v] >= R); if (!fixed[l]) tl->free_vertices++;
        }
        for (size_t t = 0, m = 0; t < nf; t++) {
            const int32_t *f = ch->faces+3*t;
            if (ring[f[0]] < R || ring[f[1]] < R || ring[f[2]] < R) { for (int q = 0; q < 3; q++) pf[3*m+(size_t)q] = lid[f[q]]; m++; }
        }
        tl->patch_faces += npf;
        {   /* (flex3) reversed or crushed patch faces (after the reflection SLIM's orientation is positive): untangle first */
            size_t reversed = 0;
            for (size_t m = 0; m < npf; m++) {
                const double *p0 = uin+2*(size_t)pf[3*m], *p1 = uin+2*(size_t)pf[3*m+1], *p2 = uin+2*(size_t)pf[3*m+2];
                double det = (p1[0]-p0[0])*(p2[1]-p0[1])-(p1[1]-p0[1])*(p2[0]-p0[0]);
                reversed += !(det > 0);
            }
            if (reversed) {
                double *rest = ARENA_ALLOC(arena, 3*npf*sizeof *rest);   /* each face's 3-D triangle: length, along, height */
                for (size_t m = 0; m < npf; m++) {
                    const float *a = pv+3*(size_t)pf[3*m], *b = pv+3*(size_t)pf[3*m+1], *c = pv+3*(size_t)pf[3*m+2];
                    double e1[3], e2[3], l = 0, al = 0, h2 = 0;
                    for (int q = 0; q < 3; q++) { e1[q] = (double)b[q]-a[q]; e2[q] = (double)c[q]-a[q]; l += e1[q]*e1[q]; }
                    l = sqrt(l);
                    if (l > 0) for (int q = 0; q < 3; q++) al += e2[q]*e1[q]/l;
                    for (int q = 0; q < 3; q++) { double d = e2[q]-(l > 0 ? al*e1[q]/l : 0); h2 += d*d; }
                    rest[3*m] = l; rest[3*m+1] = al; rest[3*m+2] = sqrt(h2);
                }
                ProgEmbedMesh pm = ProgEmbed_mesh_new(arena, pf, npf, np);
                ProgEmbedParams pp; ProgEmbed_default_params(&pp); ProgEmbedStats ps; memset(&ps, 0, sizeof ps);
                if (ProgEmbed_repair(arena, pm, rest, uin, NULL, fixed, &pp, &ps) != 0) { tl->untangle_failed = 1; break; }
                tl->untangled = 1;
            }
        }
        SlimRefineOpts o; SlimRefine_defaults(&o);
        o.iterations = ASM_GJ_FINE_POLISH_ITERS; o.strip_pack = 0; o.threads = 1; o.fixed_vertices = fixed;
        SlimRefineStats ss; memset(&ss, 0, sizeof ss);
        if (SlimRefine_run_double(arena, pv, np, pf, npf, uin, &o, uout, &ss) != 0) { tl->slim_refused = 1; break; }
        if (ss.reverted) {                                        /* SLIM gained nothing: its input stands */
            tl->reverted = 1;
            if (!tl->untangled) break;                            /* the trial as it was */
            memcpy(uout, uin, 2*np*sizeof *uout);                 /* (flex3) the untangled patch, for the check to judge */
        }
        size_t n_move = 0;
        for (size_t l = 0; l < np; l++) {
            if (fixed[l]) continue;
            double u = uout[2*l], v = orientation < 0 ? -uout[2*l+1] : uout[2*l+1];
            if (!isfinite(u) || !isfinite(v)) { n_move = SIZE_MAX; break; }
            if (u != trial[2*gid[l]] || v != trial[2*gid[l]+1]) n_move++;
        }
        if (n_move == SIZE_MAX) { tl->slim_refused = 1; break; }
        if (px->n_ovr+n_move > px->cap_ovr) {                     /* room first: the trial changes only once it is all recorded */
            size_t cap = px->cap_ovr ? px->cap_ovr : 64;
            while (cap < px->n_ovr+n_move) cap *= 2;
            AgjFineOvr *ov = realloc(px->ovr, cap*sizeof *ov);
            if (!ov) { moved = -1; break; }
            px->ovr = ov; px->cap_ovr = cap;
        }
        for (size_t l = 0; l < np; l++) {
            if (fixed[l]) continue;
            double u = uout[2*l], v = orientation < 0 ? -uout[2*l+1] : uout[2*l+1]; size_t g = gid[l];
            if (u == trial[2*g] && v == trial[2*g+1]) continue;
            trial[2*g] = u; trial[2*g+1] = v;
            px->ovr[px->n_ovr++] = (AgjFineOvr){(int32_t)chart, (int32_t)g, u, v};
            moved++;
        }
        tl->polished = moved > 0; tl->moved = moved > 0 ? (size_t)moved : 0;
    }
    Arena_restore(arena, mark);
    return moved;
}

/* Polish one source chart's transfer (flex2/flex3, VESUVIUS_GJ_FINE_POLISH).  view: the chart with placed_uv = the transfer's
 * base (its layout before the displacement, in the trial's frame); trial [2 nv] in/out.  Targets: faces flagged 1, 2 or 4,
 * and the 16s when the chart certificate regresses; an invalid face (8: no 3-D reference) anywhere in the chart leaves it to
 * the check.  The patch work is agj_patch_polish's.  Returns the vertices moved (0: the trial is unchanged), -1 on
 * allocation failure (the trial unchanged). */
static long agj_fine_polish(Arena_T arena, const AsmChart *view, double *trial, size_t chart, AgjProxy *px)
{
    if (!agj_fine_polish_on || !px || !view->placed_uv || !view->nf || !view->nv) return 0;
    double t0 = ves_clock_sec();
    const size_t nf = view->nf;
    Arena_Mark mark = Arena_save(arena);
    const double orientation = agj_fine_orientation(view);
    uint8_t *flag = ARENA_CALLOC(arena, nf, 1), *tgt = ARENA_CALLOC(arena, nf, 1);
    double area = 0, w10b = 0, w10a = 0; int beyond = 0, any = 0; long moved = 0;
    for (size_t t = 0; t < nf; t++) {
        double a = 0; int b = 0, c = 0, fl = agj_fine_face_flags(view, trial, t, orientation, &a, &b, &c);
        flag[t] = (uint8_t)fl; area += a; if (b) w10b += a; if (c) w10a += a;
        beyond |= fl & 8; any |= fl & (1 | 2 | 4);                 /* (flex3) a reversal is a target, untangled first */
    }
    int regressed = area > 0 && w10a+32*DBL_EPSILON*area < fmin(ASM_CHART_WITHIN10_MIN_FRACTION*area, w10b);
    AgjPolishTally tl; memset(&tl, 0, sizeof tl); tl.charts = 1;
    if (beyond) tl.unpolishable = 1;
    else if (any || regressed) {
        for (size_t t = 0; t < nf; t++) tgt[t] = (uint8_t)((flag[t] & (1 | 2 | 4)) || (regressed && (flag[t] & 16)));
        moved = agj_patch_polish(arena, view, tgt, orientation, trial, chart, px, &tl);
    }
    tl.seconds = ves_clock_sec()-t0;
    agj_polish_tally_add(&agj_polish_tally, &tl);
    Arena_restore(arena, mark);
    return moved;
}

/* ---- (2026-11-02, PHerc0358 fragmentation; flex4) the GENERATED-material polish (VESUVIUS_GJ_GEN_POLISH) ----
 * Measured on flex2's full 0358 run, round 1: of the big-big (both groups >= 1M source vox^2) non-rigid joins whose seam solve
 * passed (flex_ok / flex_ok_zone), 90 of 92 were then refused by the final transaction -- 55 by the generated material's
 * native [0.5, 2] envelope (agj_material_geometry), 35 by the contact walk -- while 2 joined.  The window proxy's displacement
 * moves the growth and fill inside the window; a few of their fine faces end out of the envelope (or flipped).  As for the
 * source (agj_fine_polish), those faces and the rings around them are re-solved by SLIM with the rim pinned at the transfer,
 * in the transaction's trial; the material check and the contact walk then judge the polished trial exactly as before, and
 * the commit takes the same vertices (the override table of the side's proxy). */
static int agj_gen_polish_on = ASM_GJ_GEN_POLISH;         /* VESUVIUS_GJ_GEN_POLISH, read once per grow-join run */
static AgjPolishTally agj_gen_polish_tally;               /* this round's (omp critical agj_polish); the round loop prints it */

/* agj_material_geometry's tests as targets on one generated chart: before / trial [2 nv] (the transaction's), mirror = the
 * second side of a mirrored join.  Targets: a face flipped (or crushed) against its before winding, one whose straight path
 * from before passes a singularity (unmirrored), one moved out of [0.5, 2] or further out.  A face with no 3-D reference
 * that moved, a non-finite trial, or a before face with no valid map that moved, leaves the chart to the check. */
static long agj_gen_polish(Arena_T arena, const AsmChart *ch, const double *before, double *trial, int mirror, size_t chart, AgjProxy *px)
{
    if (!agj_gen_polish_on || !px || !ch->nf || !ch->nv) return 0;
    double t0 = ves_clock_sec();
    const size_t nf = ch->nf;
    Arena_Mark mark = Arena_save(arena);
    uint8_t *tgt = ARENA_CALLOC(arena, nf, 1);
    int beyond = 0, any = 0; long moved = 0; double wind = 0;
    for (size_t v = 0; v < 2*ch->nv; v++) if (!isfinite(trial[v])) beyond = 1;
    for (size_t t = 0; t < nf && !beyond; t++) {
        const int32_t *f = ch->faces+3*t; double tol0 = 0, tol1 = 0;
        double d0 = agj_fine_det(before, f, &tol0), d1 = agj_fine_det(trial, f, &tol1);
        int changed = 0;                                          /* (agj_material_face_changed's test, defined later) */
        for (int k = 0; k < 3; k++) if (memcmp(before+2*(size_t)f[k], trial+2*(size_t)f[k], 2*sizeof(double))) changed = 1;
        if (isfinite(d0) && fabs(d0) > tol0) {
            double sign = d0 < 0 ? -1 : 1; if (mirror) sign = -sign;
            wind += sign*fabs(d0);                                /* the winding the trial should keep */
            if (!(sign*d1 > tol1)) { tgt[t] = 1; any = 1; }
            else if (!mirror && agj_fine_face_step(before, trial, f) < 1) { tgt[t] = 1; any = 1; }
        } else if (changed) { beyond = 1; break; }
        AsmChart one = *ch; AsmMetricFace ref; one.nf = 1; one.faces = (int32_t *)f;
        double lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
        if (AsmMetric_prepare(&one, &ref) != 0) { if (changed) { beyond = 1; break; } continue; }
        int a = agj_fine_sigma(before, f, &ref, &lo0, &hi0), b = agj_fine_sigma(trial, f, &ref, &lo1, &hi1);
        if (!a && changed) { beyond = 1; break; }
        if (!b) { tgt[t] = 1; any = 1; continue; }                /* crushed in the trial: untangled with the rest */
        if (a && (lo1+ASM_METRIC_ROUNDOFF < fmin(.5, lo0) || hi1-ASM_METRIC_ROUNDOFF > fmax(2, hi0))) { tgt[t] = 1; any = 1; }
    }
    AgjPolishTally tl; memset(&tl, 0, sizeof tl); tl.charts = any || beyond;
    if (beyond) tl.unpolishable = any;
    else if (any) moved = agj_patch_polish(arena, ch, tgt, wind < 0 ? -1 : 1, trial, chart, px, &tl);
    tl.seconds = ves_clock_sec()-t0;
    if (tl.charts) agj_polish_tally_add(&agj_gen_polish_tally, &tl);
    Arena_restore(arena, mark);
    return moved;
}

/* Whole joins move source vertices by the same rigid motion and sampled field
 * as their eventual commit. Windowed joins keep source vertices rigid.
 * (2026-11-01, flex2) px is the side's proxy: a chart failing the check is polished first (agj_fine_polish) and judged
 * polished; px's override table holds this attempt's polished vertices, sorted, for the transaction and the commit. */
static void agj_fine_group(Arena_T arena, const AsmRun *run, const size_t *charts, size_t n,
                          size_t n_source, const AgjMotion *motion, AgjProxy *px, AgjFineSeams *seams, AgjFineStats *out)
{
    Arena_Mark mark = Arena_save(arena); size_t capacity = 0;
    for (size_t k = 0; k < n; k++) if (charts[k] < n_source && run->charts[charts[k]].nv > capacity) capacity = run->charts[charts[k]].nv;
    double *trial = capacity ? ARENA_ALLOC(arena, 2*capacity*sizeof *trial) : NULL;
    double *base = motion && capacity ? ARENA_ALLOC(arena, 2*capacity*sizeof *base) : NULL;
    AgjFineStats stats = {0};
    if (px) px->n_ovr = 0;                                         /* (flex2) this attempt's polish only */
    for (size_t k = 0; k < n; k++) {
        if (charts[k] >= n_source) continue;
        const AsmChart *ch = run->charts+charts[k]; if (!ch->placed_uv) continue;
        for (size_t v = 0; v < ch->nv; v++) {
            const double *p = ch->placed_uv+2*v; double q[2] = {p[0], p[1]}, d[2] = {0, 0};
            if (motion) agj_apply(motion, p, q);
            if (base) { base[2*v] = q[0]; base[2*v+1] = q[1]; }
            agj_proxy_disp(px, p, d); trial[2*v] = q[0]+d[0]; trial[2*v+1] = q[1]+d[1];
        }
        AsmChart view = *ch; if (base) view.placed_uv = base;
        AgjFineStats one = {0};
        if (agj_fine_check(&view, trial, 0, &one) && agj_fine_polish_on && agj_fine_polish(arena, &view, trial, charts[k], px) > 0) {
            memset(&one, 0, sizeof one);                           /* (flex2) the polished chart is the one judged */
            agj_fine_check(&view, trial, 0, &one);
        }
        agj_fine_stats_add(&stats, &one);
        agj_fine_seams_chart(seams,charts[k],trial,ch->nv);
    }
    if (px && px->n_ovr > 1) qsort(px->ovr, px->n_ovr, sizeof *px->ovr, agj_ovr_cmp);
    *out = stats; Arena_restore(arena, mark);
}

static int agj_selftest_fine_transfer(void)
{
    float xyz[27] = {0}; double before[18] = {0}, trial[18] = {0}, snapshot[18] = {0};
    int32_t faces[9] = {0,1,2,3,4,5,6,7,8}; AsmChart ch; memset(&ch, 0, sizeof ch);
    ch.nv = 9; ch.nf = 3; ch.xyz = xyz; ch.faces = faces; ch.placed_uv = before;
    for (int k = 0; k < 3; k++) {
        size_t v = (size_t)(3*k); double x = 75000+4*k, y = -55000;
        before[2*v] = x; before[2*v+1] = y;
        before[2*(v+1)] = x+1; before[2*(v+1)+1] = y;
        before[2*(v+2)] = x; before[2*(v+2)+1] = y+(k == 2 ? -1 : 1);
        xyz[3*(v+1)+1] = 1; xyz[3*(v+2)+2] = 1;
    }
    memcpy(snapshot, before, sizeof before); memcpy(trial, before, sizeof trial);
    int fails = 0; AgjFineStats s = {0};
    if (agj_fine_check(&ch, trial, 0, &s) || s.bad_before != 1 || s.bad_after != 1) fails++;
    trial[5] = -55001; memset(&s, 0, sizeof s);
    if (!agj_fine_check(&ch, trial, 0, &s) || s.new_bad != 1) fails++;
    trial[5] = -55000; memset(&s, 0, sizeof s);
    if (!agj_fine_check(&ch, trial, 0, &s) || s.new_bad != 1) fails++;
    memcpy(trial, before, sizeof trial); trial[17] = -54999; memset(&s, 0, sizeof s);
    if (agj_fine_check(&ch, trial, 0, &s) || s.bad_after) fails++;
    for (int v = 0; v < 9; v++) trial[2*v] = -before[2*v];
    memset(&s, 0, sizeof s); if (agj_fine_check(&ch, trial, 1, &s)) fails++;
    memset(&s, 0, sizeof s); if (!agj_fine_check(&ch, trial, 0, &s)) fails++;
    trial[0] = NAN; memset(&s, 0, sizeof s);
    if (!agj_fine_check(&ch, trial, 1, &s) || !s.nonfinite) fails++;
    if (memcmp(before, snapshot, sizeof before)) fails++;
    {
        double p[6] = {0,0,1,0,0,1}, q[6] = {0,0,-1,0,0,-2}; int32_t f[3] = {0,1,2};
        double step = agj_fine_face_step(p, q, f);
        if (!(step > .266 && step < .267)) fails++; /* both endpoints positive; first collapse is at 1/3 */
        AsmChart path = ch; path.nv = 3; path.nf = 1; path.placed_uv = p; path.faces = f;
        memset(&s, 0, sizeof s);
        if (!agj_fine_check(&path, q, 0, &s) || !s.limited || s.new_bad) fails++;
        for (int v = 0; v < 3; v++) { q[2*v] = p[2*v]+75000; q[2*v+1] = p[2*v+1]-55000; }
        if (agj_fine_face_step(p, q, f) != 1) fails++;
    }
    {
        /* Positive determinants alone admit arbitrarily stretched ink. The
         * fine metric, unlike the coarse proxy, must reject every such face. */
        float x[9] = {0,0,0, 0,1,0, 0,0,1};
        double uv[6] = {0,0,1,0,0,1}, q[6]; int32_t f[3] = {0,1,2};
        AsmChart face = {0}; face.nv = 3; face.nf = 1; face.xyz = x; face.faces = f; face.placed_uv = uv;
        const double maps[4][4] = {{2,0,0,1},{1,0,0,.5},{1,1,0,1},{113,0,0,.001}};
        for (int k = 0; k < 4; k++) {
            q[0] = q[1] = 0; q[2] = maps[k][0]; q[3] = maps[k][2]; q[4] = maps[k][1]; q[5] = maps[k][3];
            memset(&s,0,sizeof s);
            /* The near-collapse extreme can also trigger the interval margin;
             * the other positive endpoints isolate the new metric gate. */
            if (!agj_fine_check(&face,q,0,&s) || s.new_bad || (k < 3 && s.limited) ||
                s.metric_new_bad != 1 || !agj_fine_failed(&s)) fails++;
        }
        /* A single share admits a useful partial step; no source is mutated. */
        double share = 1; int accepted = 0;
        for (int k = 0; k < 8; k++) {
            memcpy(q,uv,sizeof q); q[2] += share; memset(&s,0,sizeof s);
            if (!agj_fine_check(&face,q,0,&s)) { accepted = 1; break; }
            share *= .5;
        }
        if (!accepted || share != .0625 || q[2] != 1.0625 || uv[2] != 1) fails++;
        /* Existing bad material remains explicitly bad. Improvement in one
         * singular direction must not purchase damage in the other. */
        uv[2] = 1.4; uv[5] = .6; memcpy(q,uv,sizeof q); memset(&s,0,sizeof s);
        if (agj_fine_check(&face,q,0,&s) || s.metric_bad_before != 1 || s.metric_bad_after != 1) fails++;
        q[2] = 1.3; q[5] = .5; memset(&s,0,sizeof s);
        if (!agj_fine_check(&face,q,0,&s) || s.metric_worsened != 1 || s.metric_new_bad) fails++;
        q[5] = .7; memset(&s,0,sizeof s);
        if (agj_fine_check(&face,q,0,&s) || s.metric_bad_after != 1) fails++;
        q[2] = 1.2; q[5] = .8; memset(&s,0,sizeof s);
        if (agj_fine_check(&face,q,0,&s) || s.metric_bad_after) fails++;
        /* Tiny original triangles are still metric evidence. */
        x[4] = x[8] = 1e-4f; uv[2] = (double)x[4]; uv[5] = (double)x[8];
        memcpy(q,uv,sizeof q); q[2] *= 2; memset(&s,0,sizeof s);
        if (!agj_fine_check(&face,q,0,&s) || s.metric_new_bad != 1 || s.metric_invalid) fails++;
    }
    {
        /* Three 15%-stretched faces out of 20 pass every strict25 test but fail
         * the source chart's 90%-within10 area certificate. Two are allowed.
         * A chart already below 90% cannot spend a fresh 10% area budget. */
        float x[180] = {0}; double uv[120] = {0}, q[120]; int32_t f[60];
        for (int t = 0; t < 20; t++) {
            int v = 3*t; f[v] = v; f[v+1] = v+1; f[v+2] = v+2;
            x[3*(v+1)+1] = 1; x[3*(v+2)+2] = 1;
            uv[2*(v+1)] = 1; uv[2*(v+2)+1] = 1;
        }
        AsmChart face = {0}; face.nv = 60; face.nf = 20; face.xyz = x; face.faces = f; face.placed_uv = uv;
        memcpy(q,uv,sizeof q); q[2] = q[8] = q[14] = 1.15; memset(&s,0,sizeof s);
        if (!agj_fine_check(&face,q,0,&s) || s.metric_new_bad || s.charts_regressed != 1 || s.charts_bad_before || s.charts_bad_after != 1) fails++;
        q[14] = 1; memset(&s,0,sizeof s);
        if (agj_fine_check(&face,q,0,&s) || s.charts_regressed || s.charts_bad_after) fails++;
        uv[2] = uv[8] = uv[14] = 1.15; memcpy(q,uv,sizeof q); q[20] = 1.15; memset(&s,0,sizeof s);
        if (!agj_fine_check(&face,q,0,&s) || s.metric_new_bad || s.charts_bad_before != 1 || s.charts_regressed != 1) fails++;
        q[20] = 1; memset(&s,0,sizeof s);
        if (agj_fine_check(&face,q,0,&s) || s.charts_regressed || s.charts_bad_after != 1) fails++;
        q[8] = 1; memset(&s,0,sizeof s);
        if (agj_fine_check(&face,q,0,&s) || s.charts_bad_after) fails++;
    }
    {
        /* The canonical seam calculation, including incomplete witnesses.
         * This check is independent of metric and proxy objective gains. */
        double uv[4] = {0,0,0,0}; AsmWitness witness[6] = {{0}};
        AsmFieldSeam seam = {0}; seam.count = 6; seam.complete = seam.parity = seam.source_run = seam.required = 1;
        for (int k = 0; k < 6; k++) {
            AsmWitness *w = witness+k; w->valid = w->required = 1; w->weight = 2;
            w->vertex[0][0] = 0; w->vertex[0][3] = 1; w->coefficient[0][0] = 1;
            w->vertex[1][0] = 1; w->vertex[1][3] = 0; w->coefficient[1][0] = 1;
        }
        AsmField field = {0}; field.uv = uv; field.n_seams = 1; field.seams = &seam; field.witness = witness;
        AsmSeamMeasure before; AsmField_seam(&field,0,uv,&before);
        uint8_t affected = 1; AgjFineSeams guard = {&field,&before,&affected,0};
        memset(&s,0,sizeof s); agj_fine_seams_check(&guard,&s);
        if (!before.pass || agj_fine_failed(&s) || s.seams != 1) fails++;
        uv[2] = 2*ASM_SEAM_TOLERANCE_VOX; memset(&s,0,sizeof s); agj_fine_seams_check(&guard,&s);
        if (!agj_fine_failed(&s) || s.seams_regressed != 1) fails++;
        AsmField_seam(&field,0,uv,&before); uv[2] *= .75; memset(&s,0,sizeof s); agj_fine_seams_check(&guard,&s);
        if (agj_fine_failed(&s) || s.seams_bad_before != 1 || s.seams_bad_after != 1) fails++;
        uv[2] *= 2; memset(&s,0,sizeof s); agj_fine_seams_check(&guard,&s);
        if (!agj_fine_failed(&s) || s.seams_regressed != 1) fails++;
        seam.complete = 0; memset(&s,0,sizeof s); agj_fine_seams_check(&guard,&s);
        if (!agj_fine_failed(&s) || s.seams_unmeasured != 1) fails++;
    }
    {
        /* Neither independent endpoint transaction may sample a potentially
         * changing neighbor of an old-invalid required seam. Once both ends
         * are owned, missing witnesses are still an explicit refusal. */
        Arena_T arena = Arena_new(); AsmChart charts[3] = {{0}}; AsmRelation rels[2] = {{0}};
        float x[9] = {0,0,0,0,1,0,0,0,1}, uv[6] = {0,0,1,0,0,1};
        double placed[6] = {0,0,1,0,0,1}; int32_t f[3] = {0,1,2};
        for (int k = 0; k < 3; k++) {
            charts[k].id = k; charts[k].nv = 3; charts[k].nf = 1;
            charts[k].xyz = x; charts[k].uv = uv; charts[k].placed_uv = placed; charts[k].faces = f;
            charts[k].placed = 1; charts[k].placement_state = ASM_PLACE_SEAM;
        }
        for (int k = 0; k < 2; k++) {
            rels[k].a = k; rels[k].b = k+1; rels[k].continuity = ASM_CONT_SOURCE | ASM_CONT_REQUIRED;
            rels[k].corr_first = -1;
        }
        AsmRun run = {0}; run.charts = charts; run.n_charts = 3; run.rels = rels; run.n_rels = 2;
        size_t moving = 0; AgjFineSeams guard;
        agj_fine_seams_new(arena,&run,3,&moving,1,NULL,0,&guard);
        memset(&s,0,sizeof s); agj_fine_seams_check(&guard,&s);
        if (guard.field || s.seams_external != 1 || !agj_fine_failed(&s)) fails++;
        moving = 1; agj_fine_seams_new(arena,&run,3,&moving,1,NULL,0,&guard);
        memset(&s,0,sizeof s); agj_fine_seams_check(&guard,&s);
        if (guard.field || s.seams_external != 2 || !agj_fine_failed(&s)) fails++;
        size_t both[2] = {0,1}; run.n_rels = 1;
        agj_fine_seams_new(arena,&run,3,both,2,NULL,0,&guard);
        memset(&s,0,sizeof s); agj_fine_seams_check(&guard,&s);
        if (!guard.field || guard.field->vertex_offset[0] == SIZE_MAX ||
            guard.field->vertex_offset[1] == SIZE_MAX || guard.field->vertex_offset[2] != SIZE_MAX ||
            s.seams != 1 || s.seams_unmeasured != 1 || s.seams_external || !agj_fine_failed(&s)) fails++;
        Arena_dispose(&arena);
    }
    {
        float x[9] = {0,0,0,0,1,0,0,0,1}; double uv[6] = {0,0,1,0,0,1}, q[6] = {0,0,2,0,0,1};
        int32_t f[3] = {0,1,2}; uint8_t fixed[3] = {0,0,0};
        double dir[2] = {0.7071067811865475,0.7071067811865475}, weight[1] = {2};
        AgjProxy px; memset(&px, 0, sizeof px); px.nv = 3; px.nf = 1; px.xyz = x; px.faces = f; px.fixed = fixed;
        if (fabs(agj_proxy_energy(&px, uv, uv)-2) > 1e-12) fails++;
        if (fabs(agj_proxy_energy(&px, q, uv)-(3.125+ASM_GJ_PIN_FREE)) > 1e-12) fails++;
        px.fib_dir = dir; px.fib_w = weight;
        if (fabs(agj_proxy_energy(&px, uv, uv)-3) > 1e-12) fails++;
        if (fabs(agj_proxy_energy(&px, q, uv)-(3.765+ASM_GJ_PIN_FREE)) > 1e-12) fails++;
        fixed[1] = 1;
        if (fabs(agj_proxy_energy(&px, q, uv)-(3.765+ASM_GJ_PIN_FIXED)) > 1e-9) fails++;
        {
            AgjMotion frame = {.8,.6,75000,-55000,0}, inv = agj_inverse(&frame);
            double local[6], scratch[6];
            for (int v = 0; v < 3; v++) agj_apply(&inv, q+2*v, local+2*v);
            double energy = agj_proxy_frame_energy(&px, local, uv, &frame, scratch);
            if (fabs(energy-agj_proxy_energy(&px, q, uv)) > 1e-5) fails++;
        }
        q[2] = -1; if (isfinite(agj_proxy_energy(&px, q, uv))) fails++;
    }
    ch.nv = ch.nf = 0; memset(&s, 0, sizeof s); if (agj_fine_check(&ch, trial, 0, &s)) fails++;
    fprintf(stderr, "  Fine source transfer controls: reversal, collapse, per-face metric, tiny triangles, old-invalid nonregression, "
                    "source chart area, required seams, backtracking, reflection, nonfinite, translation, empty, no mutation: %d failures\n", fails);
    return fails;
}

/* (2026-11-01, flex2) the fine polish on a flat 12 x 12 grid chart (unit cells, 242 faces) whose centre vertex the base layout
 * already stretches 45% in u (its six faces outside the 25% band): a transfer that stretches it further (worsened faces) is
 * refused by the check, polished, then passes; vertices past the rings never move; the override table re-applied to the
 * unpolished trial gives the polished one bit for bit; the mirrored chart the same; a reversed face is left to the check
 * (trial unchanged); a clean transfer moves nothing. */
static int agj_selftest_fine_polish(void)
{
    enum { K = 12, NV = K*K, NF = 2*(K-1)*(K-1) };
    static float xyz[3*NV]; static int32_t faces[3*NF]; static double base[2*NV], trial[2*NV], keep[2*NV], again[2*NV];
    for (int j = 0; j < K; j++) for (int i = 0; i < K; i++) {
        size_t v = (size_t)(j*K+i); xyz[3*v] = 0; xyz[3*v+1] = (float)j; xyz[3*v+2] = (float)i;
        base[2*v] = i; base[2*v+1] = j;
    }
    for (int j = 0, t = 0; j < K-1; j++) for (int i = 0; i < K-1; i++) {
        int32_t a = j*K+i, b = a+1, c = a+K+1, d = a+K;
        faces[3*t] = a; faces[3*t+1] = b; faces[3*t+2] = c; t++;
        faces[3*t] = a; faces[3*t+1] = c; faces[3*t+2] = d; t++;
    }
    const size_t centre = (size_t)(6*K+6), far_v = 0;           /* far_v: (0, 0), past three rings of the centre's faces */
    int fails = 0, was = agj_fine_polish_on; agj_fine_polish_on = 1;
    Arena_T arena = Arena_new(); AgjProxy px; memset(&px, 0, sizeof px);
    for (int mirror = 0; mirror < 2; mirror++) {
        double sgn = mirror ? -1 : 1;
        for (size_t v = 0; v < NV; v++) { base[2*v] = sgn*(double)(v%K); base[2*v+1] = (double)(v/K); }
        base[2*centre] = sgn*6.45;                               /* already bad: hi ~1.45 */
        memcpy(trial, base, sizeof trial); trial[2*centre] = sgn*6.55;   /* worse: an already-bad face worsened */
        AsmChart ch; memset(&ch, 0, sizeof ch); ch.nv = NV; ch.nf = NF; ch.xyz = xyz; ch.faces = faces; ch.placed_uv = base;
        AgjFineStats s = {0};
        if (!agj_fine_check(&ch, trial, 0, &s) || !s.metric_worsened || s.new_bad) fails++;
        memcpy(keep, trial, sizeof keep); px.n_ovr = 0;
        long moved = agj_fine_polish(arena, &ch, trial, 7, &px);
        memset(&s, 0, sizeof s);
        if (moved <= 0 || agj_fine_check(&ch, trial, 0, &s)) fails++;
        if (trial[2*far_v] != keep[2*far_v] || trial[2*far_v+1] != keep[2*far_v+1]) fails++;
        if (fabs(trial[2*centre]-sgn*6.0) > 0.25) fails++;       /* pulled back toward the isometric place */
        if (px.n_ovr != (size_t)moved) fails++;
        qsort(px.ovr, px.n_ovr, sizeof *px.ovr, agj_ovr_cmp);
        memcpy(again, keep, sizeof again); agj_fine_ovr_apply(&px, 7, again);
        if (memcmp(again, trial, sizeof again)) fails++;
        memcpy(again, keep, sizeof again); agj_fine_ovr_apply(&px, 8, again);   /* another chart's id: nothing */
        if (memcmp(again, keep, sizeof again)) fails++;
    }
    for (int mirror = 0; mirror < 2; mirror++) {   /* (flex3) reversed faces: untangled by progressive embedding, then SLIM */
        double sgn = mirror ? -1 : 1;
        for (size_t v = 0; v < NV; v++) { base[2*v] = sgn*(double)(v%K); base[2*v+1] = (double)(v/K); }
        memcpy(trial, base, sizeof trial); trial[2*centre] = sgn*7.6;   /* past its right neighbour: faces reverse */
        AsmChart ch; memset(&ch, 0, sizeof ch); ch.nv = NV; ch.nf = NF; ch.xyz = xyz; ch.faces = faces; ch.placed_uv = base;
        AgjFineStats s = {0};
        if (!agj_fine_check(&ch, trial, 0, &s) || !s.new_bad) fails++;
        memcpy(keep, trial, sizeof keep); px.n_ovr = 0;
        long moved = agj_fine_polish(arena, &ch, trial, 7, &px);
        memset(&s, 0, sizeof s);
        if (moved <= 0 || agj_fine_check(&ch, trial, 0, &s) || s.new_bad) fails++;
        if (trial[2*far_v] != keep[2*far_v] || trial[2*far_v+1] != keep[2*far_v+1]) fails++;
        if (fabs(trial[2*centre]-sgn*6.0) > 0.25) fails++;
        memcpy(trial, base, sizeof trial); px.n_ovr = 0;         /* a clean transfer: nothing to polish */
        if (agj_fine_polish(arena, &ch, trial, 7, &px) != 0 || memcmp(base, trial, sizeof trial) || px.n_ovr) fails++;
    }
    {   /* an invalid face (a 3-D triangle with no area): left to the check, the trial unchanged */
        static float flat[3*NV]; memcpy(flat, xyz, sizeof flat);
        size_t v21 = (size_t)(1*K+2), v22 = (size_t)(2*K+2);
        for (int q = 0; q < 3; q++) flat[3*v22+(size_t)q] = flat[3*v21+(size_t)q];   /* (2,2) onto (2,1): its shared faces collapse */
        for (size_t v = 0; v < NV; v++) { base[2*v] = (double)(v%K); base[2*v+1] = (double)(v/K); }
        memcpy(trial, base, sizeof trial); trial[2*centre] = 6.55;
        AsmChart ch; memset(&ch, 0, sizeof ch); ch.nv = NV; ch.nf = NF; ch.xyz = flat; ch.faces = faces; ch.placed_uv = base;
        memcpy(keep, trial, sizeof keep); px.n_ovr = 0;
        if (agj_fine_polish(arena, &ch, trial, 7, &px) != 0 || memcmp(keep, trial, sizeof keep) || px.n_ovr) fails++;
    }
    agj_proxy_free(&px); Arena_dispose(&arena); agj_fine_polish_on = was;
    memset(&agj_polish_tally, 0, sizeof agj_polish_tally);
    fprintf(stderr, "  whole-join fine polish (worsened face polished then passes, rim and far vertices fixed, override table bit for "
                    "bit, mirrored chart, reversed faces untangled then pass (both windings), clean transfer untouched, invalid 3-D face "
                    "left to the check): %s\n", fails ? "FAIL" : "ok");
    return fails;
}

int AsmRepair_fine_transfer_selftest(void) { return agj_selftest_fine_transfer(); }
