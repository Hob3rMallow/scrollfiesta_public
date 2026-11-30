#ifndef METRIC_CONE_INCLUDED
#define METRIC_CONE_INCLUDED

#include <float.h>
#include <math.h>

/* Orthogonal Frobenius projection onto a convex INNER part of a 2x2 physical
 * singular interval: sym(Q^T J) >= lower I and ||Q^T J||_2 <= upper, where Q
 * is the proper polar frame of base (after the requested row reflection).
 * This is sufficient for the physical interval, conservative about rotation.
 * upper == 0 requests only the orientation half. Formula reused from the
 * existing fiber-map cone; it changes no fiber-map caller or production path.
 * Returns -1 for invalid input. out must hold four row-major doubles. */
static inline int MetricCone_project(const double input[4], const double base[4],
                                      double lower, double upper, int reversed, double out[4])
{
    double sign = reversed ? -1 : 1;
    double cs = base[0] + sign * base[3], sn = sign * base[2] - base[1];
    double norm = hypot(cs, sn);
    if (!(lower > 0) || !isfinite(lower) || !(norm > 0) || !isfinite(norm) ||
        !isfinite(upper) || (upper != 0 && upper < lower)) return -1;
    for (int k = 0; k < 4; k++) if (!isfinite(input[k])) return -1;
    cs /= norm; sn /= norm;
    double a = cs * input[0] + sn * sign * input[2], b = cs * input[1] + sn * sign * input[3];
    double c = -sn * input[0] + cs * sign * input[2], d = -sn * input[1] + cs * sign * input[3];
    double p = .5 * (a + d), q = .5 * (c - b), r = .5 * (a - d), s = .5 * (b + c), t = hypot(r, s);
    double pp = p, qq = q, rr = r, ss = s, z = p - lower;
    if (z < t) {
        double next = z <= -t ? 0 : .5 * (z + t), scale = t > 0 ? next / t : 0;
        pp = lower + next; rr = scale * r; ss = scale * s;
    }
    if (upper == 0 || hypot(pp, qq) + hypot(rr, ss) <= upper) goto rotate;
    double h = hypot(p, q), hh = h, tt = t;
    if (h + t > upper) {
        if (h - t >= upper) { hh = upper; tt = 0; }
        else if (t - h >= upper) { hh = 0; tt = upper; }
        else { double shift = .5 * (h + t - upper); hh = h - shift; tt = t - shift; }
    }
    pp = h > 0 ? p * (hh / h) : 0; qq = h > 0 ? q * (hh / h) : 0;
    rr = t > 0 ? r * (tt / t) : 0; ss = t > 0 ? s * (tt / t) : 0;
    if (pp >= lower + tt) goto rotate;
    double low = 0, high = .5 * (upper - lower), sum = upper + lower, aq = fabs(q);
    if (t == 0 || high == 0) tt = 0;
    else if (aq == 0) tt = fmax(0, fmin(high, .5 * (p + t + upper)));
    else {
        for (int step = 0; step < DBL_MANT_DIG; step++) {
            double middle = .5 * (low + high), height = sqrt(fmax(0, sum * (upper - lower - 2 * middle)));
            double derivative = height > 0 ? 2 * middle - p - t - upper + sum * aq / height : INFINITY;
            if (derivative > 0) high = middle; else low = middle;
        }
        tt = .5 * (low + high);
    }
    pp = lower + tt; qq = copysign(sqrt(fmax(0, sum * (upper - lower - 2 * tt))), q);
    rr = t > 0 ? r * (tt / t) : 0; ss = t > 0 ? s * (tt / t) : 0;
rotate:
    a = pp + rr; b = ss - qq; c = ss + qq; d = pp - rr;
    out[0] = cs * a - sn * c; out[1] = cs * b - sn * d;
    out[2] = sign * (sn * a + cs * c); out[3] = sign * (sn * b + cs * d);
    for (int k = 0; k < 4; k++) if (!isfinite(out[k])) return -1;
    return 0;
}

#endif
